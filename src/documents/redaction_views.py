"""
HTTP API entries for the redaction workflow.

Routes (mounted under the existing ``/api/documents/`` prefix in
``paperless/urls.py``):

* ``GET  /api/documents/<doc>/redactions/``            list copies
* ``POST /api/documents/<doc>/redactions/``           prepare a new copy
* ``GET  /api/documents/<doc>/redactions/<copy>/``    copy detail
* ``GET  /api/documents/<doc>/redactions/<copy>/preview/``
                                                       internal PDF preview
* ``POST /api/documents/<doc>/redactions/<copy>/review/``
                                                       second-librarian review
* ``POST /api/documents/<doc>/redactions/<copy>/withdraw/``
                                                       withdraw approval
* ``GET  /api/documents/<doc>/redaction-links/``      list redaction links
* ``POST /api/documents/<doc>/redaction-links/``       bind a copy to a new link
* ``POST /api/documents/<doc>/redaction-links/<link>/switch/``
                                                       switch link to another
                                                       approved copy
* ``POST /api/documents/<doc>/redaction-links/<link>/revoke/``
                                                       revoke (soft-delete) link

External access continues to use the original share mechanism at
``/share/<slug>/`` (see :class:`documents.views.SharedLinkView`).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from urllib.parse import quote

from django.http import FileResponse
from django.utils.crypto import get_random_string
from drf_spectacular.utils import OpenApiResponse
from drf_spectacular.utils import OpenApiTypes
from drf_spectacular.utils import extend_schema
from drf_spectacular.utils import extend_schema_view
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from documents import redaction as engine
from documents import redaction_service as service
from documents.models import Document
from documents.models import RedactionCopy
from documents.models import ShareLink
from documents.permissions import has_perms_owner_aware
from documents.serialisers import RedactionCopySerializer
from documents.serialisers import RedactionLinkBindSerializer
from documents.serialisers import RedactionLinkSwitchSerializer
from documents.serialisers import RedactionPrepareSerializer
from documents.serialisers import RedactionReviewSerializer
from documents.serialisers import ShareLinkSerializer

if TYPE_CHECKING:
    from rest_framework.request import Request

logger = logging.getLogger("paperless.redaction_views")


def _live_document(document_pk: int) -> Document | None:
    """Fetch a non-deleted document; ``None`` when missing or trashed."""
    return Document.objects.select_related("owner").filter(pk=document_pk).first()


def _has_document_perm(user, document: Document, codename: str) -> bool:
    if not user or not getattr(user, "is_authenticated", False):
        return False
    if user.is_superuser:
        return True
    return has_perms_owner_aware(user, codename, document)


def _require_document_perm(
    request: Request,
    document: Document,
    codename: str,
) -> Response | None:
    if not _has_document_perm(request.user, document, codename):
        return Response(
            {"detail": f"You do not have '{codename}' permission on this document."},
            status=status.HTTP_403_FORBIDDEN,
        )
    return None


def _error_response(exc: Exception) -> Response:
    if isinstance(exc, engine.RedactionError):
        return Response(
            {"detail": str(exc), "code": exc.code},
            status=exc.http_status,
        )
    if isinstance(exc, service.RedactionWorkflowError):
        return Response(
            {"detail": str(exc), "code": exc.code},
            status=exc.http_status,
        )
    logger.exception("Unexpected redaction API error")
    return Response(
        {"detail": "An unexpected error occurred while processing the redaction."},
        status=status.HTTP_500_INTERNAL_SERVER_ERROR,
    )


def _serve_copy_pdf(
    copy: RedactionCopy,
    *,
    disposition: str = "inline",
) -> FileResponse:
    handle = copy.storage_path.open("rb")
    response = FileResponse(handle, content_type="application/pdf")
    filename = f"redaction-doc{copy.document_id}-copy{copy.pk}.pdf"
    response["Content-Disposition"] = (
        f"{disposition}; filename=\"{filename}\"; filename*=utf-8''{quote(filename)}"
    )
    response["Cache-Control"] = "no-store"
    return response


@extend_schema_view(
    get=extend_schema(
        operation_id="redaction_copy_list",
        description="List the redaction copies prepared for a document.",
        responses=RedactionCopySerializer(many=True),
    ),
    post=extend_schema(
        operation_id="redaction_copy_prepare",
        description=(
            "Prepare a new redaction copy from the chosen source (original or "
            "archive PDF), validating the page order and normalized rectangles "
            "and generating the verified image-only redacted PDF."
        ),
        request=RedactionPrepareSerializer,
        responses={
            201: RedactionCopySerializer,
            400: OpenApiResponse(description="Invalid specification."),
            403: OpenApiResponse(description="Missing document change permission."),
            404: OpenApiResponse(description="Document not found or deleted."),
            422: OpenApiResponse(description="Source unreadable/encrypted."),
            500: OpenApiResponse(description="Generation/verification failed."),
        },
    ),
)
class RedactionCopyListCreateView(APIView):
    permission_classes = (IsAuthenticated,)

    def get(self, request: Request, document_pk: int) -> Response:
        document = _live_document(document_pk)
        if document is None:
            return Response(
                {"detail": "Document not found."},
                status=status.HTTP_404_NOT_FOUND,
            )
        denied = _require_document_perm(request, document, "view_document")
        if denied is not None:
            return denied

        copies = RedactionCopy.objects.filter(document=document).order_by("-created")
        return Response(RedactionCopySerializer(copies, many=True).data)

    def post(self, request: Request, document_pk: int) -> Response:
        document = _live_document(document_pk)
        if document is None:
            return Response(
                {"detail": "Document not found."},
                status=status.HTTP_404_NOT_FOUND,
            )
        # Preparing sharing material is a modification of the document's
        # shareable artifacts; the maker must hold change permission (which in
        # Paperless's permission model is paired with view).
        denied = _require_document_perm(request, document, "change_document")
        if denied is not None:
            return denied

        serializer = RedactionPrepareSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                {
                    "detail": "Invalid redaction specification.",
                    "errors": serializer.errors,
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            copy = service.prepare_redaction_copy(
                document=document,
                prepared_by=request.user,
                source_kind=serializer.validated_data["source"],
                pages_payload=serializer.validated_data["pages"],
            )
        except (engine.RedactionError, service.RedactionWorkflowError) as exc:
            response = _error_response(exc)
            # If a FAILED copy row was persisted, surface its id for retry/inspection.
            return response

        return Response(
            RedactionCopySerializer(copy).data,
            status=status.HTTP_201_CREATED,
        )


class RedactionCopyDetailView(APIView):
    permission_classes = (IsAuthenticated,)

    @extend_schema(
        operation_id="redaction_copy_retrieve",
        description="Retrieve a single redaction copy.",
        responses=RedactionCopySerializer,
    )
    def get(self, request: Request, document_pk: int, copy_pk: int) -> Response:
        document = _live_document(document_pk)
        if document is None:
            return Response(
                {"detail": "Document not found."},
                status=status.HTTP_404_NOT_FOUND,
            )
        denied = _require_document_perm(request, document, "view_document")
        if denied is not None:
            return denied
        copy = RedactionCopy.objects.filter(pk=copy_pk, document=document).first()
        if copy is None:
            return Response(
                {"detail": "Redaction copy not found."},
                status=status.HTTP_404_NOT_FOUND,
            )
        return Response(RedactionCopySerializer(copy).data)


class RedactionCopyPreviewView(APIView):
    """
    Internal preview of the exact PDF that would be published.

    Available to any authenticated account with view permission on the source
    document (the reviewing librarian uses this to inspect the final content).
    """

    permission_classes = (IsAuthenticated,)

    @extend_schema(
        operation_id="redaction_copy_preview",
        description=(
            "Download the exact generated redacted PDF for internal review. This is "
            "the final public content the reviewer inspects before approving."
        ),
        responses={
            200: OpenApiResponse(
                response=OpenApiTypes.BINARY,
                description="The redacted PDF (image-only, application/pdf).",
            ),
            404: OpenApiResponse(description="Document or copy not found."),
            409: OpenApiResponse(description="The PDF artifact is missing."),
        },
    )
    def get(self, request: Request, document_pk: int, copy_pk: int):
        document = _live_document(document_pk)
        if document is None:
            return Response(
                {"detail": "Document not found."},
                status=status.HTTP_404_NOT_FOUND,
            )
        denied = _require_document_perm(request, document, "view_document")
        if denied is not None:
            return denied
        copy = RedactionCopy.objects.filter(pk=copy_pk, document=document).first()
        if copy is None:
            return Response(
                {"detail": "Redaction copy not found."},
                status=status.HTTP_404_NOT_FOUND,
            )
        if not copy.file_exists:
            return Response(
                {
                    "detail": "The redacted PDF file is not available.",
                    "code": "file_missing",
                },
                status=status.HTTP_409_CONFLICT,
            )
        return _serve_copy_pdf(copy, disposition="inline")


class RedactionCopyReviewView(APIView):
    """
    Approve or reject a specific copy.

    The reviewer must be a *different* account from the preparer and must hold
    both view and change permissions on the source document.
    """

    permission_classes = (IsAuthenticated,)

    @extend_schema(
        operation_id="redaction_copy_review",
        description=(
            "Approve or reject a specific redaction copy. The reviewer must be a "
            "different account from the preparer and hold both view and change "
            "permissions on the source document."
        ),
        request=RedactionReviewSerializer,
        responses={
            200: RedactionCopySerializer,
            400: OpenApiResponse(
                description="Invalid decision or copy not reviewable.",
            ),
            403: OpenApiResponse(description="Missing permissions or self-review."),
            404: OpenApiResponse(description="Document or copy not found."),
            422: OpenApiResponse(description="Artifact verification failed."),
        },
    )
    def post(self, request: Request, document_pk: int, copy_pk: int) -> Response:
        document = _live_document(document_pk)
        if document is None:
            return Response(
                {"detail": "Document not found."},
                status=status.HTTP_404_NOT_FOUND,
            )

        if not _has_document_perm(request.user, document, "view_document") or not (
            _has_document_perm(request.user, document, "change_document")
        ):
            return Response(
                {
                    "detail": (
                        "Reviewing a redaction copy requires both view and change "
                        "permissions on the document."
                    ),
                    "code": "reviewer_permissions_required",
                },
                status=status.HTTP_403_FORBIDDEN,
            )

        copy = RedactionCopy.objects.filter(pk=copy_pk, document=document).first()
        if copy is None:
            return Response(
                {"detail": "Redaction copy not found."},
                status=status.HTTP_404_NOT_FOUND,
            )

        if copy.prepared_by_id is not None and copy.prepared_by_id == request.user.pk:
            return Response(
                {
                    "detail": (
                        "The librarian who prepared a copy cannot review it; another "
                        "account with view and change permissions must approve it."
                    ),
                    "code": "self_review_forbidden",
                },
                status=status.HTTP_403_FORBIDDEN,
            )

        serializer = RedactionReviewSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        try:
            copy = service.review_redaction_copy(
                copy=copy,
                reviewer=request.user,
                decision=serializer.validated_data["decision"],
                note=serializer.validated_data.get("note", ""),
            )
        except (engine.RedactionError, service.RedactionWorkflowError) as exc:
            return _error_response(exc)

        return Response(RedactionCopySerializer(copy).data, status=status.HTTP_200_OK)


class RedactionCopyWithdrawView(APIView):
    """Withdraw the approval of a copy; all bound links stop serving."""

    permission_classes = (IsAuthenticated,)

    @extend_schema(
        operation_id="redaction_copy_withdraw",
        description=(
            "Withdraw the approval of a copy. Every share link bound to the copy "
            "stops serving immediately."
        ),
        request=None,
        responses={
            200: RedactionCopySerializer,
            400: OpenApiResponse(description="Copy is not approved."),
            403: OpenApiResponse(description="Missing document change permission."),
            404: OpenApiResponse(description="Document or copy not found."),
        },
    )
    def post(self, request: Request, document_pk: int, copy_pk: int) -> Response:
        document = _live_document(document_pk)
        if document is None:
            return Response(
                {"detail": "Document not found."},
                status=status.HTTP_404_NOT_FOUND,
            )
        denied = _require_document_perm(request, document, "change_document")
        if denied is not None:
            return denied

        copy = RedactionCopy.objects.filter(pk=copy_pk, document=document).first()
        if copy is None:
            return Response(
                {"detail": "Redaction copy not found."},
                status=status.HTTP_404_NOT_FOUND,
            )

        try:
            copy = service.withdraw_redaction_copy(copy)
        except service.RedactionWorkflowError as exc:
            return _error_response(exc)

        return Response(RedactionCopySerializer(copy).data, status=status.HTTP_200_OK)


def _redaction_links_for_document(document: Document):
    return (
        ShareLink.objects.filter(
            document=document,
            file_version=ShareLink.FileVersion.REDACTION,
        )
        .select_related("redaction_copy")
        .order_by("-created")
    )


@extend_schema_view(
    get=extend_schema(
        operation_id="redaction_link_list",
        description="List redaction share links for a document.",
        responses=ShareLinkSerializer(many=True),
    ),
    post=extend_schema(
        operation_id="redaction_link_bind",
        description=(
            "Create a share link bound to an already-approved redaction copy. "
            "External delivery stays on the existing /share/<slug>/ route."
        ),
        request=RedactionLinkBindSerializer,
        responses={
            201: ShareLinkSerializer,
            400: OpenApiResponse(description="Invalid binding."),
            403: OpenApiResponse(description="Missing document change permission."),
            404: OpenApiResponse(description="Document not found or deleted."),
            409: OpenApiResponse(
                description="Copy is not approved or its artifact is unusable.",
            ),
        },
    ),
)
class RedactionLinkListCreateView(APIView):
    """
    List redaction share links for a document or create a new one bound to an
    already-approved copy.  This is the "link binding" entry point that reuses
    the existing ``/share/<slug>/`` delivery mechanism.
    """

    permission_classes = (IsAuthenticated,)

    def get(self, request: Request, document_pk: int) -> Response:
        document = _live_document(document_pk)
        if document is None:
            return Response(
                {"detail": "Document not found."},
                status=status.HTTP_404_NOT_FOUND,
            )
        denied = _require_document_perm(request, document, "view_document")
        if denied is not None:
            return denied
        links = _redaction_links_for_document(document)
        return Response(ShareLinkSerializer(links, many=True).data)

    def post(self, request: Request, document_pk: int) -> Response:
        document = _live_document(document_pk)
        if document is None:
            return Response(
                {"detail": "Document not found."},
                status=status.HTTP_404_NOT_FOUND,
            )
        denied = _require_document_perm(request, document, "change_document")
        if denied is not None:
            return denied

        serializer = RedactionLinkBindSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        copy = serializer.validated_data["redaction_copy"]
        if copy.document_id != document.pk:
            return Response(
                {"redaction_copy": ["The copy belongs to a different document."]},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if copy.status != RedactionCopy.Status.APPROVED:
            return Response(
                {
                    "redaction_copy": [
                        "Only an approved redaction copy can be bound to a share link.",
                    ],
                    "code": "copy_not_approved",
                },
                status=status.HTTP_409_CONFLICT,
            )
        try:
            service.assert_copy_artifact(copy)
        except engine.RedactionError as exc:
            return _error_response(exc)

        link = ShareLink.objects.create(
            document=document,
            file_version=ShareLink.FileVersion.REDACTION,
            redaction_copy=copy,
            owner=request.user if getattr(request.user, "pk", None) else None,
            slug=get_random_string(50),
            expiration=serializer.validated_data.get("expiration"),
        )
        return Response(ShareLinkSerializer(link).data, status=status.HTTP_201_CREATED)


class RedactionLinkSwitchView(APIView):
    """
    Explicitly switch an existing redaction share link to another *approved*
    copy.  Until this call the link keeps serving the copy it was bound to
    (the last approved copy at binding/switch time).
    """

    permission_classes = (IsAuthenticated,)

    @extend_schema(
        operation_id="redaction_link_switch",
        description=(
            "Explicitly switch an existing redaction share link to another "
            "approved copy. The link keeps serving its current copy until this call."
        ),
        request=RedactionLinkSwitchSerializer,
        responses={
            200: ShareLinkSerializer,
            400: OpenApiResponse(description="Invalid target copy."),
            403: OpenApiResponse(description="Missing document change permission."),
            404: OpenApiResponse(description="Document or link not found."),
            409: OpenApiResponse(description="Target copy is not approved."),
        },
    )
    def post(self, request: Request, document_pk: int, link_pk: int) -> Response:
        document = _live_document(document_pk)
        if document is None:
            return Response(
                {"detail": "Document not found."},
                status=status.HTTP_404_NOT_FOUND,
            )
        denied = _require_document_perm(request, document, "change_document")
        if denied is not None:
            return denied

        link = ShareLink.objects.filter(
            pk=link_pk,
            document=document,
            file_version=ShareLink.FileVersion.REDACTION,
        ).first()
        if link is None:
            return Response(
                {"detail": "Redaction share link not found."},
                status=status.HTTP_404_NOT_FOUND,
            )

        serializer = RedactionLinkSwitchSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        copy = serializer.validated_data["redaction_copy"]
        if copy.document_id != document.pk:
            return Response(
                {"redaction_copy": ["The copy belongs to a different document."]},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if copy.status != RedactionCopy.Status.APPROVED:
            return Response(
                {
                    "redaction_copy": [
                        "Only an approved redaction copy can be bound to a share link.",
                    ],
                    "code": "copy_not_approved",
                },
                status=status.HTTP_409_CONFLICT,
            )
        try:
            service.assert_copy_artifact(copy)
        except engine.RedactionError as exc:
            return _error_response(exc)

        link.redaction_copy = copy
        link.save(update_fields=["redaction_copy"])
        return Response(ShareLinkSerializer(link).data)


class RedactionLinkRevokeView(APIView):
    """Revoke a redaction share link itself (soft-delete it)."""

    permission_classes = (IsAuthenticated,)

    @extend_schema(
        operation_id="redaction_link_revoke",
        description="Revoke a redaction share link by soft-deleting it.",
        request=None,
        responses={
            200: OpenApiResponse(description="Link revoked."),
            403: OpenApiResponse(description="Missing document change permission."),
            404: OpenApiResponse(description="Document or link not found."),
        },
    )
    def post(self, request: Request, document_pk: int, link_pk: int) -> Response:
        document = _live_document(document_pk)
        if document is None:
            return Response(
                {"detail": "Document not found."},
                status=status.HTTP_404_NOT_FOUND,
            )
        denied = _require_document_perm(request, document, "change_document")
        if denied is not None:
            return denied

        link = ShareLink.objects.filter(
            pk=link_pk,
            document=document,
            file_version=ShareLink.FileVersion.REDACTION,
        ).first()
        if link is None:
            return Response(
                {"detail": "Redaction share link not found."},
                status=status.HTTP_404_NOT_FOUND,
            )

        link.delete()
        return Response({"result": "OK", "id": link_pk}, status=status.HTTP_200_OK)
