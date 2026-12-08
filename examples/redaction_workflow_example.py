#!/usr/bin/env python3
"""
Redaction (desensitisation) workflow — API call example and executable demo.

This script demonstrates the complete workflow added to Paperless-ngx:

    1. a librarian prepares a redaction copy from the document original or the
       archived PDF, submitting the ordered pages to keep and the normalized
       rectangles to black out (coordinates are fractions of the *displayed*
       page, origin top-left);
    2. a *different* librarian who has both view and change permissions on the
       document previews the exact generated PDF and approves the copy;
    3. the maker binds the approved copy to a share link (the existing
       ``/share/<slug>/`` mechanism);
    4. an anonymous caller downloads the PDF through the share link and the
       script actually opens the bytes and checks page count, black blocks
       and the absence of a text layer / attachments.

Two modes:

* Real server (the "call example")::

    export PAPERLESS_BASE_URL=https://paperless.example.test
    export PAPERLESS_MAKER_USER=archivist
    export PAPERLESS_MAKER_PASSWORD=...
    export PAPERLESS_REVIEWER_USER=reviewer
    export PAPERLESS_REVIEWER_PASSWORD=...
    export PAPERLESS_DOCUMENT_ID=123
    python examples/redaction_workflow_example.py

  Tokens can alternatively be supplied via ``PAPERLESS_MAKER_TOKEN`` /
  ``PAPERLESS_REVIEWER_TOKEN``.  The page/rectangle specification is read
  from ``--spec spec.json`` (see ``SPEC_EXAMPLE`` below); if omitted a small
  demo spec targeting page 1 is used.

* In-process self-test (no running server; builds a rotated sample PDF and
  drives the real Django URL stack via the test client)::

    python examples/redaction_workflow_example.py --selftest

The self-test is also executed in CI-adjacent verification; the authoritative
backend coverage lives in ``src/documents/tests/test_redactions.py``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
from pathlib import Path

# Make the project source importable when run straight from the checkout.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


SPEC_EXAMPLE = {
    "source": "archive",  # "original" or "archive"
    "pages": [
        {
            "page": 1,  # 1-based source page number
            "rectangles": [
                # x, y, width, height are fractions of the DISPLAYED page;
                # (0, 0) is the top-left corner as a viewer shows it (rotation
                # already applied).
                {"x": 0.08, "y": 0.10, "width": 0.42, "height": 0.06},
            ],
        },
        {
            "page": 2,
            "rectangles": [
                {"x": 0.78, "y": 0.08, "width": 0.12, "height": 0.55},
            ],
        },
    ],
}


def verify_downloaded_pdf(
    data: bytes,
    expected_pages: int,
    rects_per_page: list[list[dict]],
) -> None:
    """Open the downloaded PDF and assert its redaction invariants."""
    import pymupdf as fitz
    from PIL import Image
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    assert len(reader.pages) == expected_pages, (
        f"expected {expected_pages} pages, got {len(reader.pages)}"
    )
    assert len(reader.attachments) == 0, "unexpected attachments"
    for index, page in enumerate(reader.pages):
        assert not (page.extract_text() or "").strip(), (
            f"page {index + 1} has a text layer"
        )

    doc = fitz.open(stream=data, filetype="pdf")
    try:
        assert doc.page_count == expected_pages
        assert doc.embfile_count() == 0
        for index, rects in enumerate(rects_per_page):
            pixmap = doc[index].get_pixmap(dpi=150, alpha=False)
            image = Image.frombytes(
                "RGB",
                (pixmap.width, pixmap.height),
                pixmap.samples,
            )
            width, height = image.size
            for rect in rects:
                x0 = int(rect["x"] * width)
                y0 = int(rect["y"] * height)
                x1 = int((rect["x"] + rect["width"]) * width)
                y1 = int((rect["y"] + rect["height"]) * height)
                crop = image.crop(
                    (
                        x0 + (x1 - x0) // 5,
                        y0 + (y1 - y0) // 5,
                        x1 - (x1 - x0) // 5,
                        y1 - (y1 - y0) // 5,
                    ),
                ).convert("L")
                histogram = crop.histogram()
                dark = sum(histogram[:17])
                ratio = dark / max(1, crop.width * crop.height)
                assert ratio >= 0.99, (
                    f"rect {rect} on output page {index + 1} is not black ({ratio})"
                )
        print(
            f"  verified {expected_pages} page(s), {sum(map(len, rects_per_page))} black block(s)",
        )
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# Real HTTP mode
# ---------------------------------------------------------------------------


def http_main(args: argparse.Namespace) -> int:
    import requests

    base = os.environ.get("PAPERLESS_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    document_id = args.document_id or os.environ.get("PAPERLESS_DOCUMENT_ID")
    if not document_id:
        print("error: provide --document-id or PAPERLESS_DOCUMENT_ID", file=sys.stderr)
        return 2

    spec = json.loads(Path(args.spec).read_text()) if args.spec else SPEC_EXAMPLE

    def token_for(role: str) -> str:
        token = os.environ.get(f"PAPERLESS_{role.upper()}_TOKEN")
        if token:
            return token
        username = os.environ.get(f"PAPERLESS_{role.upper()}_USER")
        password = os.environ.get(f"PAPERLESS_{role.upper()}_PASSWORD")
        if not username or not password:
            raise SystemExit(
                f"Provide PAPERLESS_{role.upper()}_TOKEN or "
                f"PAPERLESS_{role.upper()}_USER/_PASSWORD",
            )
        response = requests.post(
            f"{base}/api/token/",
            json={"username": username, "password": password},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()["token"]

    maker_token = token_for("maker")
    reviewer_token = token_for("reviewer")
    maker_headers = {"Authorization": f"Token {maker_token}"}
    reviewer_headers = {"Authorization": f"Token {reviewer_token}"}
    doc_url = f"{base}/api/documents/{document_id}/redactions/"

    print("1) Prepare redaction copy as maker ...")
    response = requests.post(doc_url, json=spec, headers=maker_headers, timeout=300)
    if response.status_code >= 400:
        print(
            f"   prepare failed {response.status_code}: {response.text}",
            file=sys.stderr,
        )
        return 1
    copy = response.json()
    copy_id = copy["id"]
    print(
        f"   copy #{copy_id} status={copy['status']} checksum={copy['output_checksum'][:12]}",
    )

    print("2) Download internal preview (the exact PDF the reviewer sees) ...")
    preview = requests.get(
        f"{doc_url}{copy_id}/preview/",
        headers=maker_headers,
        timeout=120,
    )
    preview.raise_for_status()
    assert preview.content[:4] == b"%PDF", "preview is not a PDF"
    print(f"   preview {len(preview.content)} bytes")

    print("3) Reviewer (different account, view+change) approves ...")
    response = requests.post(
        f"{doc_url}{copy_id}/review/",
        json={"decision": "approve", "note": "Reviewed via example script"},
        headers=reviewer_headers,
        timeout=60,
    )
    if response.status_code == 403:
        print(f"   reviewer rejected: {response.text}", file=sys.stderr)
        return 1
    response.raise_for_status()
    print(
        f"   copy status={response.json()['status']} by {response.json()['reviewed_by_username']}",
    )

    print("4) Bind the approved copy to a share link ...")
    response = requests.post(
        f"{base}/api/documents/{document_id}/redaction-links/",
        json={"redaction_copy": copy_id},
        headers=maker_headers,
        timeout=60,
    )
    response.raise_for_status()
    link = response.json()
    slug = link["slug"]
    print(f"   share URL: {base}/share/{slug}/")

    print("5) Anonymous external download through the original share mechanism ...")
    share = requests.get(f"{base}/share/{slug}/", timeout=120, allow_redirects=False)
    if share.status_code != 200:
        print(
            f"   share download failed: {share.status_code} -> {share.headers.get('Location')}",
            file=sys.stderr,
        )
        return 1
    out_path = Path(args.output or f"redacted-share-{slug}.pdf")
    out_path.write_bytes(share.content)
    print(f"   saved {out_path} ({len(share.content)} bytes)")

    rects_per_page = [[r for r in page["rectangles"]] for page in spec["pages"]]
    print("6) Verify downloaded PDF content ...")
    verify_downloaded_pdf(share.content, len(spec["pages"]), rects_per_page)
    print("OK: redaction workflow example completed and PDF verified.")
    return 0


# ---------------------------------------------------------------------------
# In-process self-test
# ---------------------------------------------------------------------------


def selftest_main() -> int:
    os.environ.setdefault("PAPERLESS_DISABLE_DBHANDLER", "true")
    os.environ.setdefault(
        "PAPERLESS_CACHE_BACKEND",
        "django.core.cache.backends.locmem.LocMemCache",
    )
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "paperless.settings")

    import django

    django.setup()

    from django.contrib.auth.models import User
    from django.test.runner import DiscoverRunner
    from django.test.utils import override_settings
    from guardian.shortcuts import assign_perm
    from rest_framework.test import APIClient

    from documents.models import Document
    from documents.models import RedactionCopy
    from documents.tests.test_redactions import build_pdf
    from documents.tests.test_redactions import displayed_text_rect
    from documents.tests.test_redactions import response_body

    runner = DiscoverRunner(verbosity=0)
    runner.setup_test_environment()
    old_config = runner.setup_databases()
    tmp = Path(tempfile.mkdtemp(prefix="redaction-example-"))
    media = tmp / "media"
    originals = media / "documents" / "originals"
    archive = media / "documents" / "archive"
    for directory in (originals, archive, media / "documents" / "thumbnails"):
        directory.mkdir(parents=True, exist_ok=True)

    try:
        with override_settings(
            MEDIA_ROOT=media,
            ORIGINALS_DIR=originals,
            ARCHIVE_DIR=archive,
            THUMBNAIL_DIR=media / "documents" / "thumbnails",
        ):
            source = tmp / "rotated-sample.pdf"
            build_pdf(
                source,
                [
                    {
                        "texts": [
                            {"text": "EXAMPLE_SECRET", "x": 60, "y": 120, "size": 26},
                            {"text": "EXAMPLE_PUBLIC", "x": 60, "y": 320, "size": 26},
                        ],
                    },
                    {
                        "rotation": 90,
                        "texts": [
                            {
                                "text": "EXAMPLE_ROTATED_SECRET",
                                "x": 60,
                                "y": 120,
                                "size": 26,
                            },
                        ],
                    },
                ],
            )
            rect1 = displayed_text_rect(source, 0, "EXAMPLE_SECRET")
            rect2 = displayed_text_rect(source, 1, "EXAMPLE_ROTATED_SECRET")

            maker = User.objects.create_superuser("example_maker", password="x")
            reviewer = User.objects.create_user("example_reviewer", password="x")
            doc = Document.objects.create(
                title="Example document",
                mime_type="application/pdf",
                checksum="example-checksum-0001",
                owner=maker,
            )
            doc.source_path.write_bytes(source.read_bytes())
            assign_perm("view_document", reviewer, doc)
            assign_perm("change_document", reviewer, doc)

            maker_client = APIClient()
            maker_client.force_authenticate(maker)
            reviewer_client = APIClient()
            reviewer_client.force_authenticate(reviewer)
            anon = APIClient()

            print("selftest: prepare ...")
            response = maker_client.post(
                f"/api/documents/{doc.pk}/redactions/",
                data={
                    "source": "original",
                    "pages": [
                        {"page": 1, "rectangles": [rect1]},
                        {"page": 2, "rectangles": [rect2]},
                    ],
                },
                format="json",
            )
            assert response.status_code == 201, response.content
            copy_id = response.json()["id"]

            print("selftest: self-review must be forbidden ...")
            response = maker_client.post(
                f"/api/documents/{doc.pk}/redactions/{copy_id}/review/",
                data={"decision": "approve"},
                format="json",
            )
            assert (
                response.status_code == 403
                and response.json()["code"] == "self_review_forbidden"
            )

            print("selftest: reviewer approves ...")
            response = reviewer_client.post(
                f"/api/documents/{doc.pk}/redactions/{copy_id}/review/",
                data={"decision": "approve", "note": "selftest"},
                format="json",
            )
            assert response.status_code == 200, response.content
            assert response.json()["status"] == RedactionCopy.Status.APPROVED

            print("selftest: bind link ...")
            response = maker_client.post(
                f"/api/documents/{doc.pk}/redaction-links/",
                data={"redaction_copy": copy_id},
                format="json",
            )
            assert response.status_code == 201, response.content
            slug = response.json()["slug"]

            print("selftest: anonymous download and verify ...")
            download = anon.get(f"/share/{slug}/")
            assert download.status_code == 200, download.status_code
            data = response_body(download)
            verify_downloaded_pdf(data, 2, [[rect1], [rect2]])

            print("selftest: withdraw invalidates the link ...")
            response = maker_client.post(
                f"/api/documents/{doc.pk}/redactions/{copy_id}/withdraw/",
                format="json",
            )
            assert response.status_code == 200, response.content
            blocked = anon.get(f"/share/{slug}/")
            assert (
                blocked.status_code == 302
                and "sharelink_revoked" in blocked["Location"]
            )

            print(
                "SELFTEST OK — full prepare/review/bind/download/verify/withdraw chain works.",
            )
            return 0
    finally:
        runner.teardown_databases(old_config)
        runner.teardown_test_environment()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="run the in-process demo",
    )
    parser.add_argument("--spec", help="path to a page/rectangle JSON specification")
    parser.add_argument("--document-id", type=int, help="Paperless document id")
    parser.add_argument("--output", help="where to save the downloaded PDF")
    args = parser.parse_args()
    if args.selftest:
        return selftest_main()
    return http_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
