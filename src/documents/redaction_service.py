"""
Orchestration layer for the redaction (desensitisation) workflow.

This module ties the pure PDF engine in :mod:`documents.redaction` to the
Django models and permissions workflow:

* :func:`prepare_redaction_copy` validates the submission against the chosen
  source, renders the immutable redacted PDF, verifies it and persists a
  :class:`~documents.models.RedactionCopy`;
* :func:`review_redaction_copy` records the second-librarian approval/rejection;
* :func:`withdraw_redaction_copy` revokes an approval;
* :func:`resolve_redaction_share` performs the strict serving-time guards used
  by the public ``/share/<slug>/`` endpoint.

Nothing here ever falls back to the document's original or archive file when a
redaction artifact is missing, failed verification or no longer approved.
"""

from __future__ import annotations

import logging
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from django.utils import timezone

from documents import redaction as engine
from documents.models import Document
from documents.models import RedactionCopy
from documents.models import ShareLink
from paperless.db import GnuPG

logger = logging.getLogger("paperless.redaction_service")


class RedactionWorkflowError(Exception):
    """Base class for workflow-level failures carrying an HTTP status."""

    code = "redaction_workflow_error"
    http_status = 400


def resolve_source_path(document: Document, source_kind: str) -> Path:
    """
    Return the filesystem path of the chosen source PDF.

    GPG-encrypted originals are decrypted into a temporary file whose lifetime
    is managed by the caller via :func:`source_pdf_path` context manager.
    For plain files the returned path is the document's own source/archive path.
    """
    if source_kind == RedactionCopy.SourceKind.ORIGINAL:
        return document.source_path
    if source_kind == RedactionCopy.SourceKind.ARCHIVE:
        if not document.has_archive_version or document.archive_path is None:
            raise engine.SourceUnavailable(
                "The document has no archived PDF to use as the redaction source",
            )
        return document.archive_path
    raise engine.InvalidRedactionSpec(f"Unknown source kind: {source_kind!r}")


@contextmanager
def source_pdf_path(document: Document, source_kind: str):
    """
    Yield a readable path to the chosen source PDF.

    Handles GPG-encrypted originals by decrypting to a temporary directory;
    plain sources yield their storage path directly.
    """
    if (
        source_kind == RedactionCopy.SourceKind.ORIGINAL
        and document.storage_type == Document.STORAGE_TYPE_GPG
    ):
        with document.source_file as handle:
            decrypted = GnuPG.decrypted(handle)
        if not decrypted:
            raise engine.SourceUnavailable(
                "The GPG-encrypted original could not be decrypted",
            )
        with tempfile.TemporaryDirectory(prefix="paperless-redaction-") as tmp_dir:
            tmp_path = Path(tmp_dir) / "source.pdf"
            tmp_path.write_bytes(decrypted)
            yield tmp_path
    else:
        yield resolve_source_path(document, source_kind)


def prepare_redaction_copy(
    *,
    document: Document,
    prepared_by,
    source_kind: str,
    pages_payload: list[dict[str, Any]],
) -> RedactionCopy:
    """
    Validate, generate, verify and persist a new redaction copy.

    Raises :class:`engine.RedactionError` subclasses (with ``code`` and
    ``http_status``) on explicit failure.  A :class:`RedactionCopy` row is
    always persisted for a submission that passed shape validation, with
    ``status=FAILED`` if generation/verification fails.
    """
    # 1. Shape / coordinate validation (before touching the source or DB row).
    selections = engine.parse_pages_spec({"pages": pages_payload})
    canonical_spec = engine.canonical_spec({"pages": pages_payload})

    # 2. Source availability, readability/decryptability and page numbers.
    with source_pdf_path(document, source_kind) as source_path:
        source = engine.open_source_document(source_path)
        try:
            engine.validate_selections_against_source(selections, source)
            source_checksum = engine.sha256_file(source_path)
        finally:
            source.close()

        # 3. Persist the copy row (draft) so background/async callers have a
        #    handle even if rendering fails.
        copy = RedactionCopy.objects.create(
            document=document,
            source_kind=source_kind,
            source_checksum=source_checksum,
            spec=canonical_spec,
            status=RedactionCopy.Status.DRAFT,
            prepared_by=prepared_by if getattr(prepared_by, "pk", None) else None,
            error="",
        )

        generate_copy_artifact(copy)
        return copy


def generate_copy_artifact(copy: RedactionCopy) -> RedactionCopy:
    """
    Render and verify the PDF for an existing copy row, persisting results.

    Used both by the synchronous prepare path and the optional Celery task.
    On engine failure the row is marked ``FAILED`` with the reason and the
    exception is re-raised; a failed copy can never be approved or served.
    """
    canonical_spec = copy.spec or []
    try:
        with _source_path_for_copy(copy) as source_path:
            report = engine.build_redacted_pdf(
                source_path,
                canonical_spec,
                copy.storage_path,
            )
        verification = engine.verify_redacted_pdf(
            copy.storage_path,
            canonical_spec,
        )
        output_checksum = engine.sha256_file(copy.storage_path)
        output_size = copy.storage_path.stat().st_size
    except engine.RedactionError as exc:
        copy.status = RedactionCopy.Status.FAILED
        copy.error = str(exc)
        copy.save(update_fields=["status", "error", "updated"])
        logger.warning(
            "Redaction copy %s generation/verification failed: %s",
            copy.pk,
            exc,
        )
        raise
    except Exception as exc:  # pragma: no cover - defensive
        copy.status = RedactionCopy.Status.FAILED
        copy.error = f"Unexpected generation error: {exc}"
        copy.save(update_fields=["status", "error", "updated"])
        raise engine.RedactionGenerationError(
            f"Redaction generation failed: {exc}",
        ) from exc

    copy.output_checksum = output_checksum
    copy.output_size = output_size
    copy.verification = {**report, **verification}
    copy.status = RedactionCopy.Status.DRAFT
    copy.error = ""
    copy.save(
        update_fields=[
            "output_checksum",
            "output_size",
            "verification",
            "status",
            "error",
            "updated",
        ],
    )
    logger.info(
        "Redaction copy %s artifact generated (status=draft, %s)",
        copy.pk,
        output_checksum[:12],
    )
    return copy


@contextmanager
def _source_path_for_copy(copy: RedactionCopy):
    """Yield a readable path to the source recorded for a copy (GPG-aware)."""
    document = Document.global_objects.filter(pk=copy.document_id).first()
    if document is None:
        raise engine.SourceUnavailable(
            f"Source document {copy.document_id} no longer exists for copy {copy.pk}",
        )
    with source_pdf_path(document, copy.source_kind) as path:
        yield path


def review_redaction_copy(
    *,
    copy: RedactionCopy,
    reviewer,
    decision: str,
    note: str = "",
) -> RedactionCopy:
    """
    Record a reviewer decision on a specific copy.

    Approval re-runs the artifact integrity guard so a tampered/missing file
    can never be approved.  The caller is responsible for the permission and
    "different account" checks.
    """
    if copy.status != RedactionCopy.Status.DRAFT:
        raise RedactionWorkflowError(
            f"Copy #{copy.pk} is already {copy.status}; create a new version "
            "for another review",
        )

    if decision == "approve":
        assert_copy_artifact(copy)
        copy.status = RedactionCopy.Status.APPROVED
        copy.reviewed_by = reviewer if getattr(reviewer, "pk", None) else None
        copy.reviewed_at = timezone.now()
        copy.review_note = (note or "")[:500]
        copy.save(
            update_fields=[
                "status",
                "reviewed_by",
                "reviewed_at",
                "review_note",
                "updated",
            ],
        )
        logger.info(
            "Redaction copy %s approved by user %s",
            copy.pk,
            getattr(reviewer, "username", "?"),
        )
    elif decision == "reject":
        copy.status = RedactionCopy.Status.REJECTED
        copy.reviewed_by = reviewer if getattr(reviewer, "pk", None) else None
        copy.reviewed_at = timezone.now()
        copy.review_note = (note or "")[:500]
        copy.save(
            update_fields=[
                "status",
                "reviewed_by",
                "reviewed_at",
                "review_note",
                "updated",
            ],
        )
        logger.info(
            "Redaction copy %s rejected by user %s: %s",
            copy.pk,
            getattr(reviewer, "username", "?"),
            note,
        )
    else:
        raise RedactionWorkflowError(f"Unknown review decision: {decision!r}")

    return copy


def withdraw_redaction_copy(copy: RedactionCopy) -> RedactionCopy:
    """
    Withdraw approval of a copy.

    All share links bound to the copy immediately stop serving because the
    public read path requires ``status == approved`` plus artifact guards.
    """
    if copy.status == RedactionCopy.Status.WITHDRAWN:
        return copy
    if copy.status != RedactionCopy.Status.APPROVED:
        raise RedactionWorkflowError(
            f"Only an approved copy can be withdrawn (current status: {copy.status})",
        )
    copy.status = RedactionCopy.Status.WITHDRAWN
    copy.save(update_fields=["status", "updated"])
    logger.info("Approval withdrawn for redaction copy %s", copy.pk)
    return copy


def assert_copy_artifact(copy: RedactionCopy) -> None:
    """
    Verify the persisted copy file exists and matches its recorded checksum.

    Raises :class:`engine.RedactionVerificationError` when the artifact is
    missing or altered.  This is the last line of defence against serving
    anything other than the exact approved PDF.
    """
    path = copy.storage_path
    if not path.is_file() or path.stat().st_size == 0:
        raise engine.RedactionVerificationError(
            f"Redaction copy #{copy.pk} file is missing: {path}",
        )
    if not copy.output_checksum:
        raise engine.RedactionVerificationError(
            f"Redaction copy #{copy.pk} has no recorded output checksum",
        )
    actual = engine.sha256_file(path)
    if actual != copy.output_checksum:
        raise engine.RedactionVerificationError(
            f"Redaction copy #{copy.pk} checksum mismatch "
            f"(recorded {copy.output_checksum[:12]}, actual {actual[:12]})",
        )


def evaluate_redaction_share(
    share_link: ShareLink,
) -> tuple[str | None, RedactionCopy | None]:
    """
    Evaluate a redaction share link at read time.

    Returns ``(reason, copy)`` where ``reason`` is ``None`` when the link may
    serve ``copy`` (a verified, approved copy of a live document).  Otherwise
    ``reason`` is one of ``"not_found"``, ``"revoked"`` or ``"unavailable"``
    describing why access must be denied.  The caller must never serve the
    underlying original/archive as a fallback.
    """
    document = Document.global_objects.filter(pk=share_link.document_id).first()
    if document is None or document.deleted_at is not None:
        return "revoked", None

    copy = RedactionCopy.global_objects.filter(pk=share_link.redaction_copy_id).first()
    if copy is None or copy.document_id != document.pk:
        return "revoked", None

    if copy.status != RedactionCopy.Status.APPROVED:
        # Draft, rejected, withdrawn or failed copies are never public.
        return "revoked", copy

    try:
        assert_copy_artifact(copy)
    except engine.RedactionError:
        logger.exception(
            "Redaction share %s points at an unusable copy %s",
            share_link.slug,
            copy.pk,
        )
        return "unavailable", copy

    return None, copy
