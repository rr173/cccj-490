"""
Tests for the secure redaction (desensitisation) workflow.

These tests exercise the real HTTP API through Django/DRF and then actually
download the produced PDFs through the original ``/share/<slug>/`` mechanism,
opening the bytes with PyMuPDF / pypdf / pikepdf and inspecting pixels and
PDF objects.  Covered scenarios include:

* rotated pages (``/Rotate``) with normalized displayed-coordinate rectangles;
* only selected pages, in the requested order, with visible content preserved;
* irreversible black blocks (image-only output, no text layer / fonts /
  attachments / source metadata);
* the two-librarian review rule (different account with view + change);
* source replacement producing a new copy that needs its own approval while the
  existing link keeps serving the old approved copy;
* explicitly switching a link between two approved copies with different visible
  content;
* document deletion invalidating links and restore not reviving redaction shares;
* approval withdrawal / missing file / checksum mismatch never falling back to
  the original;
* all explicit validation failures (empty/degenerate rectangles, out-of-bounds
  rects, invalid page numbers, unreadable/encrypted sources);
* ordinary original/archive share links continuing to work.
"""

from __future__ import annotations

import hashlib
import io
import math
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
import pikepdf
import pymupdf as fitz
from django.contrib.auth.models import User
from django.http import StreamingHttpResponse
from guardian.shortcuts import assign_perm
from PIL import Image
from pypdf import PdfReader
from rest_framework import status
from rest_framework.test import APIClient
from rest_framework.test import APITestCase

from documents import redaction as redaction_engine
from documents.models import Document
from documents.models import RedactionCopy
from documents.models import ShareLink
from documents.tests.utils import DirectoriesMixin


def response_body(response) -> bytes:
    """Read the full body of either a normal or a streaming (File) response."""
    if isinstance(response, StreamingHttpResponse):
        return b"".join(response.streaming_content)
    return response.content


# ---------------------------------------------------------------------------
# PDF fixture / inspection helpers
# ---------------------------------------------------------------------------


def _pdf_color(
    color: tuple[int, int, int] | tuple[float, float, float],
) -> tuple[float, float, float]:
    """Normalize a 0-255 (or already 0-1) RGB tuple to PyMuPDF's 0-1 range."""
    if max(color) > 1:
        return tuple(channel / 255.0 for channel in color)  # type: ignore[return-value]
    return tuple(float(channel) for channel in color)  # type: ignore[return-value]


def build_pdf(path: Path, pages: list[dict], metadata: dict | None = None) -> Path:
    """
    Build a multi-page PDF with PyMuPDF.

    Each page spec supports ``width``/``height`` (native mediabox in points),
    ``rotation`` (0/90/180/270), ``texts`` (inserted at native top-left
    coordinates) and ``shapes`` (filled ``rect``/``circle`` markers).
    Colors may be given as 0-255 RGB tuples.
    """
    doc = fitz.open()
    for page_spec in pages:
        page = doc.new_page(
            width=page_spec.get("width", 595),
            height=page_spec.get("height", 842),
        )
        for shape in page_spec.get("shapes", []):
            rect = fitz.Rect(*shape["rect"])
            fill = _pdf_color(shape.get("fill", (0, 0, 0)))
            edge = _pdf_color(shape.get("edge", shape.get("fill", (0, 0, 0))))
            if shape["kind"] == "rect":
                page.draw_rect(rect, color=edge, fill=fill, width=1)
            elif shape["kind"] == "circle":
                page.draw_circle(
                    rect,
                    color=edge,
                    fill=fill,
                    width=1,
                )
        for text_spec in page_spec.get("texts", []):
            page.insert_text(
                (text_spec["x"], text_spec["y"]),
                text_spec["text"],
                fontsize=text_spec.get("size", 24),
                color=_pdf_color(text_spec.get("color", (0, 0, 0))),
                fontname="helv",
            )
        if page_spec.get("rotation"):
            page.set_rotation(page_spec["rotation"])
    if metadata:
        doc.set_metadata(metadata)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path), garbage=4, deflate=True)
    doc.close()
    return path


def build_encrypted_pdf(path: Path, password: str = "test-pass") -> Path:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 120), "ENCRYPTED_SECRET", fontsize=28)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(
        str(path),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        user_pw=password,
        owner_pw=f"owner-{password}",
    )
    doc.close()
    return path


def displayed_text_rect(
    pdf_path: Path,
    page_index: int,
    needle: str,
    *,
    margin: float = 10.0,
) -> dict:
    """
    Return the normalized displayed-orientation rectangle of ``needle``.

    Text bboxes from PyMuPDF are in native (unrotated) coordinates; the page
    rotation matrix maps them into the displayed space, matching the coordinate
    convention of the redaction API.
    """
    doc = fitz.open(str(pdf_path))
    try:
        page = doc[page_index]
        bbox = None
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    if needle in span["text"]:
                        bbox = fitz.Rect(span["bbox"])
        assert bbox is not None, f"text {needle!r} not found on page {page_index}"

        native = fitz.Rect(
            bbox.x0 - margin,
            bbox.y0 - margin,
            bbox.x1 + margin,
            bbox.y1 + margin,
        )
        matrix = page.rotation_matrix
        corners = [native.tl, native.tr, native.bl, native.br]
        displayed = [point * matrix for point in corners]
        xs = [point.x for point in displayed]
        ys = [point.y for point in displayed]
        width_pt, height_pt = page.rect.width, page.rect.height
        rect = {
            "x": max(0.0, min(xs)) / width_pt,
            "y": max(0.0, min(ys)) / height_pt,
            "width": (max(xs) - min(xs)) / width_pt,
            "height": (max(ys) - min(ys)) / height_pt,
        }
        return rect
    finally:
        doc.close()


def render_pdf_bytes(data: bytes, page_index: int, dpi: int = 200) -> Image.Image:
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        page = doc[page_index]
        pixmap = page.get_pixmap(dpi=dpi, alpha=False)
        return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    finally:
        doc.close()


def pixel_box(image: Image.Image, rect: dict) -> tuple[int, int, int, int]:
    width, height = image.size
    return (
        math.floor(rect["x"] * width),
        math.floor(rect["y"] * height),
        math.ceil((rect["x"] + rect["width"]) * width),
        math.ceil((rect["y"] + rect["height"]) * height),
    )


def black_ratio(image: Image.Image, rect: dict, *, central: float = 0.6) -> float:
    """Fraction of near-black pixels in the rect's central area.

    The central crop avoids edge antialiasing / re-sampling of the block
    boundary when the downloaded PDF is rendered at a different DPI.
    """
    x0, y0, x1, y1 = pixel_box(image, rect)
    box_w, box_h = x1 - x0, y1 - y0
    if central and box_w > 8 and box_h > 8:
        inset_x = int(box_w * (1 - central) / 2)
        inset_y = int(box_h * (1 - central) / 2)
        x0 += inset_x
        y0 += inset_y
        x1 -= inset_x
        y1 -= inset_y
    crop = np.asarray(image.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.int16)
    if crop.size == 0:
        return 0.0
    return float((crop.max(axis=2) <= 16).mean())


def dark_text_ratio(image: Image.Image, rect: dict) -> float:
    box = pixel_box(image, rect)
    crop = np.asarray(image.crop(box).convert("RGB"), dtype=np.int16)
    if crop.size == 0:
        return 0.0
    return float((crop.max(axis=2) <= 100).mean())


def color_pixel_count(
    image: Image.Image,
    target: tuple[int, int, int],
    tol: int = 60,
) -> int:
    arr = np.asarray(image.convert("RGB"), dtype=np.int16)
    distance = np.abs(arr - np.array(target, dtype=np.int16)).sum(axis=2)
    return int((distance <= tol).sum())


def pdf_page_count(data: bytes) -> int:
    return len(PdfReader(io.BytesIO(data)).pages)


def assert_pdf_is_clean_image_only(testcase, data: bytes, expected_pages: int) -> None:
    """Shared security assertions for a delivered redaction PDF."""
    reader = PdfReader(io.BytesIO(data))
    testcase.assertEqual(len(reader.pages), expected_pages)
    testcase.assertEqual(
        len(reader.attachments),
        0,
        "output PDF must not carry attachments",
    )
    for index, page in enumerate(reader.pages):
        testcase.assertEqual(
            (page.extract_text() or "").strip(),
            "",
            f"page {index + 1} must have no extractable text layer",
        )
        resources = page.get("/Resources")
        if resources is not None:
            testcase.assertIsNone(
                resources.get("/Font"),
                f"page {index + 1} must not contain font objects",
            )

    doc = fitz.open(stream=data, filetype="pdf")
    try:
        testcase.assertEqual(doc.page_count, expected_pages)
        testcase.assertEqual(doc.embfile_count(), 0)
        for index, page in enumerate(doc):
            testcase.assertEqual(page.get_text("text").strip(), "")
            testcase.assertEqual(
                page.get_fonts(),
                [],
                f"page {index + 1} must not reference fonts",
            )
        metadata = doc.metadata or {}
        for key in ("title", "author", "subject", "keywords"):
            testcase.assertEqual(
                metadata.get(key, ""),
                "",
                f"output metadata field {key} must be empty",
            )
    finally:
        doc.close()

    with pikepdf.open(io.BytesIO(data)) as pdf:
        names = pdf.Root.get("/Names")
        if names is not None:
            testcase.assertIsNone(
                names.get("/EmbeddedFiles"),
                "output PDF must not contain embedded files via pikepdf",
            )


# ---------------------------------------------------------------------------
# Test case
# ---------------------------------------------------------------------------


class TestRedactionWorkflow(DirectoriesMixin, APITestCase):
    def setUp(self) -> None:
        super().setUp()
        self.maker = User.objects.create_superuser(
            username="librarian_maker",
            email="maker@example.test",
            password="password",
        )
        self.reviewer = User.objects.create_user(
            username="librarian_reviewer",
            password="password",
        )
        self.viewer = User.objects.create_user(
            username="librarian_viewer",
            password="password",
        )
        self.client = APIClient()
        self.client.force_authenticate(user=self.maker)
        self.anonymous = APIClient()
        self.fixture_dir = Path(self.dirs.media_dir) / "fixtures"
        self.fixture_dir.mkdir(parents=True, exist_ok=True)

    # -- helpers ------------------------------------------------------------

    def grant_reviewer_perms(self, document: Document, *, both: bool = True) -> None:
        assign_perm("view_document", self.reviewer, document)
        if both:
            assign_perm("change_document", self.reviewer, document)
        assign_perm("view_document", self.viewer, document)

    def create_document_from_pdf(
        self,
        pdf_path: Path,
        *,
        archive: bool = False,
        checksum: str | None = None,
        owner=None,
    ) -> Document:
        data = Path(pdf_path).read_bytes()
        document = Document.objects.create(
            title="Redaction test document",
            mime_type="application/pdf",
            checksum=checksum or uuid.uuid4().hex,
            owner=owner or self.maker,
        )
        if archive:
            archive_name = f"{document.pk:07}-archive.pdf"
            Document.objects.filter(pk=document.pk).update(
                archive_filename=archive_name,
            )
            document.refresh_from_db()
            target = document.archive_path
        else:
            target = document.source_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return document

    def prepare(
        self,
        document: Document,
        pages: list[dict],
        *,
        source: str = "original",
    ):
        return self.client.post(
            f"/api/documents/{document.pk}/redactions/",
            data={"source": source, "pages": pages},
            format="json",
        )

    def review(self, copy_id: int, decision: str, *, user=None, note: str = "reviewed"):
        client = APIClient()
        client.force_authenticate(user=user or self.reviewer)
        return client.post(
            f"/api/documents/{self._doc_id_for_copy(copy_id)}/redactions/{copy_id}/review/",
            data={"decision": decision, "note": note},
            format="json",
        )

    def _doc_id_for_copy(self, copy_id: int) -> int:
        return RedactionCopy.objects.get(pk=copy_id).document_id

    def bind_link(
        self,
        document: Document,
        copy_id: int,
        *,
        user=None,
        expiration=None,
    ):
        client = self.client if user is None else APIClient()
        if user is not None:
            client.force_authenticate(user=user)
        payload = {"redaction_copy": copy_id}
        if expiration is not None:
            payload["expiration"] = expiration
        return client.post(
            f"/api/documents/{document.pk}/redaction-links/",
            data=payload,
            format="json",
        )

    def switch_link(self, document: Document, link_id: int, copy_id: int):
        return self.client.post(
            f"/api/documents/{document.pk}/redaction-links/{link_id}/switch/",
            data={"redaction_copy": copy_id},
            format="json",
        )

    def withdraw_copy(self, document: Document, copy_id: int):
        return self.client.post(
            f"/api/documents/{document.pk}/redactions/{copy_id}/withdraw/",
            format="json",
        )

    def download_share(self, slug: str, *, follow: bool = False):
        return self.anonymous.get(f"/share/{slug}/", follow=follow)

    def approve_copy(self, copy_id: int) -> RedactionCopy:
        response = self.review(copy_id, "approve", note="I checked the exact PDF")
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)
        return RedactionCopy.objects.get(pk=copy_id)

    # -- main end-to-end: rotation, order, security, permissions ------------

    def test_full_workflow_rotation_order_and_content_security(self):
        # Build a four-page source with unique public markers and secrets.
        source_path = self.fixture_dir / "main_source.pdf"
        build_pdf(
            source_path,
            [
                {
                    # Page 1: normal portrait
                    "texts": [
                        {"text": "SECRET_ALPHA_HIDE", "x": 60, "y": 120, "size": 26},
                        {"text": "PUBLIC_ALPHA_KEEP", "x": 60, "y": 320, "size": 26},
                    ],
                    "shapes": [
                        {
                            "kind": "rect",
                            "rect": (420, 700, 540, 800),
                            "fill": (0, 166, 26),
                        },
                    ],
                },
                {
                    # Page 2: rotated 90 degrees (displayed landscape)
                    "rotation": 90,
                    "texts": [
                        {
                            "text": "SECRET_BETA_ROTATE_HIDE",
                            "x": 60,
                            "y": 120,
                            "size": 26,
                        },
                        {"text": "PUBLIC_BETA_KEEP", "x": 60, "y": 720, "size": 26},
                    ],
                    "shapes": [
                        {
                            "kind": "rect",
                            "rect": (90, 340, 210, 460),
                            "fill": (255, 140, 0),
                        },
                    ],
                },
                {
                    # Page 3: normal portrait
                    "texts": [
                        {"text": "SECRET_GAMMA_HIDE", "x": 60, "y": 120, "size": 26},
                        {"text": "PUBLIC_GAMMA_KEEP", "x": 60, "y": 520, "size": 26},
                    ],
                    "shapes": [
                        {
                            "kind": "rect",
                            "rect": (60, 700, 200, 800),
                            "fill": (128, 26, 179),
                        },
                    ],
                },
                {
                    # Page 4: omitted from the redaction copy
                    "texts": [
                        {"text": "OMITTED_DELTA_PAGE", "x": 60, "y": 120, "size": 26},
                    ],
                    "shapes": [
                        {
                            "kind": "rect",
                            "rect": (200, 300, 400, 500),
                            "fill": (0, 204, 217),
                        },
                    ],
                },
            ],
            metadata={"title": "SOURCE_META_SECRET_TITLE", "author": "Source Author"},
        )

        rect_alpha = displayed_text_rect(source_path, 0, "SECRET_ALPHA_HIDE")
        rect_beta = displayed_text_rect(source_path, 1, "SECRET_BETA_ROTATE_HIDE")
        rect_gamma = displayed_text_rect(source_path, 2, "SECRET_GAMMA_HIDE")
        public_alpha = displayed_text_rect(
            source_path,
            0,
            "PUBLIC_ALPHA_KEEP",
            margin=6,
        )
        public_beta = displayed_text_rect(source_path, 1, "PUBLIC_BETA_KEEP", margin=6)

        document = self.create_document_from_pdf(source_path)
        self.grant_reviewer_perms(document)

        # Select pages in non-native order: source page 3, then 1, then 2.
        pages_spec = [
            {"page": 3, "rectangles": [rect_gamma]},
            {"page": 1, "rectangles": [rect_alpha]},
            {"page": 2, "rectangles": [rect_beta]},
        ]

        # --- prepare as the maker -------------------------------------------
        response = self.prepare(document, pages_spec)
        self.assertEqual(
            response.status_code,
            status.HTTP_201_CREATED,
            response.content,
        )
        copy_data = response.json()
        copy_id = copy_data["id"]
        self.assertEqual(copy_data["status"], RedactionCopy.Status.DRAFT)
        self.assertEqual(copy_data["source_kind"], "original")
        copy = RedactionCopy.objects.get(pk=copy_id)
        self.assertTrue(copy.file_exists)
        self.assertTrue(copy.verification["verified"])
        self.assertEqual(copy.verification["output_pages"], 3)
        self.assertEqual(copy.prepared_by_id, self.maker.pk)

        # --- internal preview is the exact final PDF for the reviewer --------
        preview = self.client.get(
            f"/api/documents/{document.pk}/redactions/{copy_id}/preview/",
        )
        self.assertEqual(preview.status_code, status.HTTP_200_OK)
        self.assertEqual(preview["Content-Type"], "application/pdf")
        preview_bytes = response_body(preview)
        self.assertEqual(
            hashlib.sha256(preview_bytes).hexdigest(),
            copy.output_checksum,
        )

        # --- review rules: maker cannot self-approve -------------------------
        self.client.force_authenticate(user=self.maker)
        response = self.review(copy_id, "approve", user=self.maker)
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
        self.assertEqual(response.json()["code"], "self_review_forbidden")

        # --- view-only account cannot review --------------------------------
        response = self.review(copy_id, "approve", user=self.viewer)
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
        self.assertEqual(response.json()["code"], "reviewer_permissions_required")

        # --- a link cannot be bound before approval --------------------------
        response = self.bind_link(document, copy_id)
        self.assertEqual(response.status_code, status.HTTP_409_CONFLICT)
        self.assertEqual(
            response.json()["redaction_copy"][0],
            "Only an approved redaction copy can be bound to a share link.",
        )

        # --- the other librarian (view + change) approves the exact copy -----
        approved = self.approve_copy(copy_id)
        self.assertEqual(approved.status, RedactionCopy.Status.APPROVED)
        self.assertEqual(approved.reviewed_by_id, self.reviewer.pk)
        self.assertIsNotNone(approved.reviewed_at)
        self.assertIn("checked", approved.review_note)

        # --- bind through the existing share-link mechanism ------------------
        response = self.bind_link(document, copy_id, user=self.maker)
        self.assertEqual(
            response.status_code,
            status.HTTP_201_CREATED,
            response.content,
        )
        link_data = response.json()
        slug = link_data["slug"]
        link_id = link_data["id"]
        self.assertEqual(link_data["file_version"], ShareLink.FileVersion.REDACTION)
        self.assertEqual(link_data["redaction_copy"], copy_id)
        self.assertEqual(link_data["share_url"], f"/share/{slug}/")

        # The link is listed via the document-scoped API.
        listing = self.client.get(f"/api/documents/{document.pk}/redaction-links/")
        self.assertEqual(listing.status_code, status.HTTP_200_OK)
        self.assertEqual(len(listing.json()), 1)
        self.assertEqual(listing.json()[0]["id"], link_id)
        self.assertEqual(listing.json()[0]["slug"], slug)

        # --- anonymous external download through /share/<slug>/ --------------
        download = self.download_share(slug)
        self.assertEqual(download.status_code, status.HTTP_200_OK)
        self.assertEqual(download["Content-Type"], "application/pdf")
        self.assertIn("inline", download["Content-Disposition"])
        data = response_body(download)
        self.assertEqual(hashlib.sha256(data).hexdigest(), copy.output_checksum)

        # --- content / security verification of the downloaded PDF -----------
        assert_pdf_is_clean_image_only(self, data, expected_pages=3)

        images = [render_pdf_bytes(data, i, dpi=200) for i in range(3)]

        # Output order follows the submission: source page 3 (purple marker),
        # source page 1 (green marker), source page 2 rotated (orange marker).
        self.assertGreater(color_pixel_count(images[0], (128, 26, 179)), 2000)
        self.assertLess(color_pixel_count(images[0], (0, 166, 26)), 100)
        self.assertGreater(color_pixel_count(images[1], (0, 166, 26)), 2000)
        self.assertGreater(color_pixel_count(images[2], (255, 140, 0)), 2000)
        self.assertGreater(
            images[2].width,
            images[2].height,
            "rotated page stays landscape",
        )

        # The omitted fourth page's cyan marker must appear nowhere.
        for image in images:
            self.assertLess(color_pixel_count(image, (0, 204, 217)), 50)

        # Every submitted rectangle is a solid black block at the correct
        # displayed location on the corresponding output page.
        self.assertGreaterEqual(black_ratio(images[0], rect_gamma), 0.99)
        self.assertGreaterEqual(black_ratio(images[1], rect_alpha), 0.99)
        self.assertGreaterEqual(black_ratio(images[2], rect_beta), 0.99)

        # Public content outside the blocks remains visibly present.
        self.assertGreater(dark_text_ratio(images[1], public_alpha), 0.02)
        self.assertGreater(dark_text_ratio(images[2], public_beta), 0.02)

        # Secret strings are absent from every extractable/object layer.
        raw = data
        for secret in (
            b"SECRET_ALPHA_HIDE",
            b"SECRET_BETA_ROTATE_HIDE",
            b"SECRET_GAMMA_HIDE",
            b"OMITTED_DELTA_PAGE",
            b"SOURCE_META_SECRET_TITLE",
        ):
            self.assertNotIn(secret, raw)

        # The source document itself is untouched and still serves normally via
        # the existing document download permission path for the maker.
        source_resp = self.client.get(f"/api/documents/{document.pk}/download/")
        self.assertEqual(source_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(response_body(source_resp), source_path.read_bytes())

    # -- source change: old/new approvals and link switching ----------------

    def test_source_change_new_approval_and_link_switch_visible_content(self):
        def version_pdf(path: Path, tag: str, marker_rgb: tuple[int, int, int]) -> Path:
            return build_pdf(
                path,
                [
                    {
                        "texts": [
                            {"text": f"SECRET_{tag}", "x": 60, "y": 120, "size": 26},
                            {
                                "text": f"PUBLIC_MARKER_{tag}",
                                "x": 60,
                                "y": 220,
                                "size": 30,
                            },
                        ],
                        "shapes": [
                            {
                                "kind": "rect",
                                "rect": (100, 320, 495, 620),
                                "fill": marker_rgb,
                            },
                        ],
                    },
                ],
            )

        v1_path = self.fixture_dir / "archive_v1.pdf"
        v2_path = self.fixture_dir / "archive_v2.pdf"
        version_pdf(v1_path, "V1", (200, 20, 20))
        version_pdf(v2_path, "V2", (20, 60, 200))
        rect_v1 = displayed_text_rect(v1_path, 0, "SECRET_V1")
        rect_v2 = displayed_text_rect(v2_path, 0, "SECRET_V2")

        document = self.create_document_from_pdf(v1_path, archive=True)
        self.grant_reviewer_perms(document)

        # Copy A from archive v1, reviewed and bound.
        resp = self.prepare(
            document,
            [{"page": 1, "rectangles": [rect_v1]}],
            source="archive",
        )
        self.assertEqual(resp.status_code, 201, resp.content)
        copy_a = RedactionCopy.objects.get(pk=resp.json()["id"])
        self.approve_copy(copy_a.pk)

        bind = self.bind_link(document, copy_a.pk)
        self.assertEqual(bind.status_code, 201, bind.content)
        link = ShareLink.objects.get(pk=bind.json()["id"])

        def downloaded_marker(
            slug: str,
            rect: dict,
        ) -> tuple[Image.Image, float, float, float]:
            data = response_body(self.download_share(slug))
            self.assertEqual(pdf_page_count(data), 1)
            image = render_pdf_bytes(data, 0, dpi=150)
            return (
                image,
                black_ratio(image, rect),
                color_pixel_count(image, (200, 20, 20)),
                color_pixel_count(image, (20, 60, 200)),
            )

        image_a, black_a, red_a, blue_a = downloaded_marker(link.slug, rect_v1)
        self.assertGreaterEqual(black_a, 0.99)
        self.assertGreater(red_a, 5000, "copy A must show the V1 red marker")
        self.assertLess(blue_a, 200)

        # Replace/regenerate the internal archive file with a different source.
        document.archive_path.write_bytes(v2_path.read_bytes())
        document.refresh_from_db()

        # Copy A is immutable and keeps its v1 source checksum / approval.
        copy_a.refresh_from_db()
        self.assertEqual(copy_a.status, RedactionCopy.Status.APPROVED)
        self.assertNotEqual(
            copy_a.source_checksum,
            hashlib.sha256(document.archive_path.read_bytes()).hexdigest(),
        )

        # Copy B is prepared from the new source and needs its own review.
        resp = self.prepare(
            document,
            [{"page": 1, "rectangles": [rect_v2]}],
            source="archive",
        )
        self.assertEqual(resp.status_code, 201, resp.content)
        copy_b = RedactionCopy.objects.get(pk=resp.json()["id"])
        self.assertNotEqual(copy_b.source_checksum, copy_a.source_checksum)
        self.assertEqual(copy_b.status, RedactionCopy.Status.DRAFT)
        self.assertIsNone(copy_b.reviewed_by_id)

        # The old approval must not cover the new copy; binding B early fails.
        early = self.bind_link(document, copy_b.pk)
        self.assertEqual(early.status_code, status.HTTP_409_CONFLICT)

        # The existing link still serves the last approved specific copy (A).
        data = response_body(self.download_share(link.slug))
        image = render_pdf_bytes(data, 0, dpi=150)
        self.assertGreater(color_pixel_count(image, (200, 20, 20)), 5000)
        self.assertLess(color_pixel_count(image, (20, 60, 200)), 200)

        # Reviewer approves B independently.
        self.approve_copy(copy_b.pk)

        # Explicit switch: the link now points at B with different content.
        switched = self.switch_link(document, link.pk, copy_b.pk)
        self.assertEqual(switched.status_code, 200, switched.content)
        link.refresh_from_db()
        self.assertEqual(link.redaction_copy_id, copy_b.pk)

        data = response_body(self.download_share(link.slug))
        image = render_pdf_bytes(data, 0, dpi=150)
        self.assertGreater(
            color_pixel_count(image, (20, 60, 200)),
            5000,
            "switched link must show V2 blue marker",
        )
        self.assertLess(color_pixel_count(image, (200, 20, 20)), 200)
        self.assertGreaterEqual(black_ratio(image, rect_v2), 0.99)

        # Switch back to A: the two approved versions remain available.
        back = self.switch_link(document, link.pk, copy_a.pk)
        self.assertEqual(back.status_code, 200, back.content)
        data = response_body(self.download_share(link.slug))
        image = render_pdf_bytes(data, 0, dpi=150)
        self.assertGreater(color_pixel_count(image, (200, 20, 20)), 5000)
        self.assertLess(color_pixel_count(image, (20, 60, 200)), 200)

    # -- deletion / restore semantics ---------------------------------------

    def _approved_redaction_link(self, *, source="original"):
        source_path = self.fixture_dir / f"delete_{uuid.uuid4().hex[:8]}.pdf"
        build_pdf(
            source_path,
            [
                {
                    "texts": [
                        {"text": "DELETE_TEST_SECRET", "x": 60, "y": 120, "size": 26},
                    ],
                    "shapes": [
                        {
                            "kind": "rect",
                            "rect": (100, 400, 400, 600),
                            "fill": (10, 10, 10),
                        },
                    ],
                },
            ],
        )
        rect = displayed_text_rect(source_path, 0, "DELETE_TEST_SECRET")
        document = self.create_document_from_pdf(
            source_path,
            archive=(source == "archive"),
        )
        self.grant_reviewer_perms(document)
        resp = self.prepare(
            document,
            [{"page": 1, "rectangles": [rect]}],
            source=source,
        )
        copy_id = resp.json()["id"]
        self.approve_copy(copy_id)
        bind = self.bind_link(document, copy_id)
        slug = bind.json()["slug"]
        link_id = bind.json()["id"]
        return document, copy_id, link_id, slug

    def test_document_delete_invalidates_links_and_restore_does_not_revive(self):
        document, copy_id, _link_id, slug = self._approved_redaction_link()

        ok = self.download_share(slug)
        self.assertEqual(ok.status_code, 200)

        # Delete the source document through the existing API (soft trash).
        deleted = self.client.delete(f"/api/documents/{document.pk}/")
        self.assertEqual(
            deleted.status_code,
            status.HTTP_204_NO_CONTENT,
            deleted.content,
        )
        self.assertTrue(Document.deleted_objects.filter(pk=document.pk).exists())

        # The redaction link is immediately invalid: slug lookup fails.
        response = self.download_share(slug)
        self.assertEqual(response.status_code, 302)
        self.assertIn("sharelink_notfound=1", response["Location"])
        followed = self.download_share(slug, follow=True)
        self.assertContains(followed, "Share link was not found.")

        # Management endpoints refuse a deleted document.
        self.assertEqual(
            self.client.get(f"/api/documents/{document.pk}/redactions/").status_code,
            status.HTTP_404_NOT_FOUND,
        )
        self.assertEqual(
            self.client.post(
                f"/api/documents/{document.pk}/redactions/",
                data={"source": "original", "pages": [{"page": 1, "rectangles": []}]},
                format="json",
            ).status_code,
            status.HTTP_404_NOT_FOUND,
        )
        self.assertEqual(
            self.client.post(
                f"/api/documents/{document.pk}/redaction-links/",
                data={"redaction_copy": copy_id},
                format="json",
            ).status_code,
            status.HTTP_404_NOT_FOUND,
        )

        # Restore the document via the existing trash endpoint.
        restore = self.client.post(
            "/api/trash/",
            data={"action": "restore", "documents": [document.pk]},
            format="json",
        )
        self.assertEqual(restore.status_code, status.HTTP_200_OK, restore.content)
        self.assertTrue(Document.objects.filter(pk=document.pk).exists())

        # Restoring the document must NOT revive the redaction share.
        self.assertFalse(ShareLink.objects.filter(slug=slug).exists())
        self.assertTrue(ShareLink.deleted_objects.filter(slug=slug).exists())
        response = self.download_share(slug)
        self.assertEqual(response.status_code, 302)
        self.assertIn("sharelink_notfound=1", response["Location"])

    # -- withdrawal and artifact failure guards ------------------------------

    def test_withdraw_approval_invalidates_all_links(self):
        document, copy_id, _link_id1, slug1 = self._approved_redaction_link()
        bind2 = self.bind_link(document, copy_id)
        self.assertEqual(bind2.status_code, 201)
        slug2 = bind2.json()["slug"]

        self.assertEqual(self.download_share(slug1).status_code, 200)
        self.assertEqual(self.download_share(slug2).status_code, 200)

        withdrawn = self.withdraw_copy(document, copy_id)
        self.assertEqual(withdrawn.status_code, 200, withdrawn.content)
        self.assertEqual(
            RedactionCopy.objects.get(pk=copy_id).status,
            RedactionCopy.Status.WITHDRAWN,
        )

        for slug in (slug1, slug2):
            response = self.download_share(slug)
            self.assertEqual(response.status_code, 302)
            self.assertIn("sharelink_revoked=1", response["Location"])
            followed = self.download_share(slug, follow=True)
            self.assertContains(
                followed,
                "This share link has been revoked or the document is no longer available.",
            )

    def test_missing_file_and_checksum_mismatch_never_fall_back_to_original(self):
        document, copy_id, _link_id, slug = self._approved_redaction_link()
        copy = RedactionCopy.objects.get(pk=copy_id)
        original_bytes = document.source_path.read_bytes()

        # 1) Artifact file removed from disk.
        copy.storage_path.unlink()
        response = self.download_share(slug)
        self.assertEqual(response.status_code, 302)
        self.assertIn("sharelink_unavailable=1", response["Location"])
        self.assertNotEqual(response.content, original_bytes)

        # Restore a file but with mismatching content (checksum/verify failure).
        copy.storage_path.parent.mkdir(parents=True, exist_ok=True)
        copy.storage_path.write_bytes(b"corrupted-not-the-redacted-pdf")
        response = self.download_share(slug)
        self.assertEqual(response.status_code, 302)
        self.assertIn("sharelink_unavailable=1", response["Location"])
        self.assertNotEqual(response.content, original_bytes)

        # The original document bytes are never served through the redaction slug.
        self.assertNotIn(b"%PDF", response.content or b"")

    def test_generation_failure_marks_copy_failed_and_blocks_workflow(self):
        source_path = self.fixture_dir / "gen_fail.pdf"
        build_pdf(source_path, [{"texts": [{"text": "X", "x": 60, "y": 120}]}])
        document = self.create_document_from_pdf(source_path)
        self.grant_reviewer_perms(document)

        with mock.patch(
            "documents.redaction.build_redacted_pdf",
            side_effect=redaction_engine.RedactionGenerationError(
                "simulated render failure",
            ),
        ):
            response = self.prepare(
                document,
                [
                    {
                        "page": 1,
                        "rectangles": [
                            {"x": 0.1, "y": 0.1, "width": 0.2, "height": 0.05},
                        ],
                    },
                ],
            )
        self.assertEqual(response.status_code, status.HTTP_500_INTERNAL_SERVER_ERROR)
        self.assertEqual(response.json()["code"], "redaction_generation_failed")

        copy = RedactionCopy.objects.get(document=document)
        self.assertEqual(copy.status, RedactionCopy.Status.FAILED)
        self.assertIn("simulated render failure", copy.error)

        # A failed copy cannot be reviewed or bound.
        review = self.review(copy.pk, "approve")
        self.assertEqual(review.status_code, status.HTTP_400_BAD_REQUEST)
        bind = self.bind_link(document, copy.pk)
        self.assertEqual(bind.status_code, status.HTTP_409_CONFLICT)

    # -- validation matrix ---------------------------------------------------

    def test_prepare_validation_failures_are_explicit(self):
        source_path = self.fixture_dir / "validation_source.pdf"
        build_pdf(
            source_path,
            [
                {"texts": [{"text": "PAGE_ONE_SECRET", "x": 60, "y": 120}]},
                {"texts": [{"text": "PAGE_TWO_SECRET", "x": 60, "y": 120}]},
                {"texts": [{"text": "PAGE_THREE_SECRET", "x": 60, "y": 120}]},
            ],
        )
        document = self.create_document_from_pdf(source_path)

        valid_rect = {"x": 0.1, "y": 0.1, "width": 0.2, "height": 0.05}

        def post(pages, source="original"):
            return self.prepare(document, pages, source=source)

        # Empty page selection.
        resp = post([])
        self.assertEqual(resp.status_code, 400)

        # Invalid / zero / negative / non-integer page numbers (shape validation).
        for bad_page in (0, -1, "abc", True):
            resp = post([{"page": bad_page, "rectangles": []}])
            self.assertEqual(resp.status_code, 400, f"page={bad_page!r}")

        # Page number beyond the source page count (semantic validation).
        resp = post([{"page": 99, "rectangles": []}])
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.json()["code"], "invalid_redaction_spec")
        self.assertIn("3 page(s)", resp.json()["detail"])

        # Empty/degenerate rectangles.
        for bad_rect in (
            {"x": 0.1, "y": 0.1, "width": 0.0, "height": 0.05},
            {"x": 0.1, "y": 0.1, "width": 0.2, "height": 0.0},
            {"x": 0.1, "y": 0.1, "width": -0.2, "height": 0.05},
        ):
            resp = post([{"page": 1, "rectangles": [bad_rect]}])
            self.assertEqual(resp.status_code, 400, f"rect={bad_rect}")

        # Out-of-bounds rectangles.
        for bad_rect in (
            {"x": 0.9, "y": 0.1, "width": 0.2, "height": 0.05},
            {"x": 0.1, "y": 0.95, "width": 0.2, "height": 0.1},
            {"x": -0.05, "y": 0.1, "width": 0.2, "height": 0.05},
        ):
            resp = post([{"page": 1, "rectangles": [bad_rect]}])
            self.assertEqual(resp.status_code, 400, f"rect={bad_rect}")

        # Missing coordinate field.
        resp = post([{"page": 1, "rectangles": [{"x": 0.1, "y": 0.1, "width": 0.2}]}])
        self.assertEqual(resp.status_code, 400)

        # Unknown source kind is rejected by the serializer choices.
        resp = self.client.post(
            f"/api/documents/{document.pk}/redactions/",
            data={"source": "scan", "pages": [{"page": 1, "rectangles": [valid_rect]}]},
            format="json",
        )
        self.assertEqual(resp.status_code, 400)

        # No copy rows were persisted for any rejected submission.
        self.assertEqual(RedactionCopy.objects.count(), 0)

    def test_encrypted_and_unreadable_sources_fail_explicitly(self):
        # Encrypted source with a non-empty user password.
        encrypted_path = self.fixture_dir / "encrypted.pdf"
        build_encrypted_pdf(encrypted_path)
        enc_doc = self.create_document_from_pdf(encrypted_path)
        resp = self.prepare(
            enc_doc,
            [
                {
                    "page": 1,
                    "rectangles": [{"x": 0.1, "y": 0.1, "width": 0.3, "height": 0.05}],
                },
            ],
        )
        self.assertEqual(resp.status_code, 422)
        self.assertEqual(resp.json()["code"], "source_unavailable")
        self.assertIn("encrypted", resp.json()["detail"].lower())
        self.assertEqual(RedactionCopy.objects.filter(document=enc_doc).count(), 0)

        # Garbage bytes where a PDF should be.
        garbage_doc = Document.objects.create(
            title="garbage",
            mime_type="application/pdf",
            checksum=uuid.uuid4().hex,
            owner=self.maker,
        )
        garbage_doc.source_path.parent.mkdir(parents=True, exist_ok=True)
        garbage_doc.source_path.write_bytes(b"this is definitely not a PDF file")
        resp = self.prepare(
            garbage_doc,
            [
                {
                    "page": 1,
                    "rectangles": [{"x": 0.1, "y": 0.1, "width": 0.3, "height": 0.05}],
                },
            ],
        )
        self.assertIn(resp.status_code, (400, 422))
        self.assertEqual(resp.json()["code"], "source_unavailable")

        # Archive source selected but the document has no archive PDF.
        plain_path = self.fixture_dir / "plain_no_archive.pdf"
        build_pdf(plain_path, [{"texts": [{"text": "P", "x": 60, "y": 120}]}])
        no_archive = self.create_document_from_pdf(plain_path)
        resp = self.prepare(
            no_archive,
            [{"page": 1, "rectangles": []}],
            source="archive",
        )
        self.assertEqual(resp.status_code, 422)
        self.assertEqual(resp.json()["code"], "source_unavailable")

    # -- ordinary shares keep their existing rules --------------------------

    def test_ordinary_original_and_archive_shares_unchanged(self):
        original_bytes = b"%PDF-1.4 ordinary original payload"
        archive_bytes = b"%PDF-1.4 ordinary archive payload"

        document = Document.objects.create(
            title="ordinary share doc",
            mime_type="application/pdf",
            checksum=uuid.uuid4().hex,
            owner=self.maker,
        )
        document.source_path.parent.mkdir(parents=True, exist_ok=True)
        document.source_path.write_bytes(original_bytes)
        Document.objects.filter(pk=document.pk).update(
            archive_filename=f"{document.pk:07}.pdf",
        )
        document.refresh_from_db()
        document.archive_path.parent.mkdir(parents=True, exist_ok=True)
        document.archive_path.write_bytes(archive_bytes)

        # Generic existing share-link API still creates original/archive links.
        orig_resp = self.client.post(
            "/api/share_links/",
            data={"document": document.pk, "file_version": "original"},
            format="json",
        )
        self.assertEqual(orig_resp.status_code, 201, orig_resp.content)
        orig_slug = orig_resp.json()["slug"]

        arch_resp = self.client.post(
            "/api/share_links/",
            data={"document": document.pk, "file_version": "archive"},
            format="json",
        )
        self.assertEqual(arch_resp.status_code, 201, arch_resp.content)
        arch_slug = arch_resp.json()["slug"]

        original_download = self.download_share(orig_slug)
        self.assertEqual(original_download.status_code, 200)
        self.assertEqual(original_download.content, original_bytes)

        archive_download = self.download_share(arch_slug)
        self.assertEqual(archive_download.status_code, 200)
        self.assertEqual(archive_download.content, archive_bytes)

        # A redaction choice without a bound copy is rejected by the serializer.
        bad = self.client.post(
            "/api/share_links/",
            data={"document": document.pk, "file_version": "redaction"},
            format="json",
        )
        self.assertEqual(bad.status_code, 400)
        self.assertIn("redaction_copy", bad.json())
