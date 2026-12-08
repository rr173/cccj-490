"""
Secure redaction / desensitisation copies for Paperless-ngx documents.

A librarian prepares a *redaction copy* from either the document's original
file or its archived PDF.  The submission describes, in output order, the
source pages to keep and the opaque rectangles to paint on each page.

Coordinate convention (see task specification):

* the origin ``(0, 0)`` is the **top-left corner of the page as displayed**
  by a PDF viewer, i.e. after applying the page's ``/Rotate`` value;
* ``x`` grows to the right and ``y`` grows downwards;
* all coordinates and sizes are fractions of the *displayed* page width and
  height, so every value is in ``[0, 1]``.

Security model
--------------
The produced PDF is built from scratch as an image-only document:

1. every selected source page is rasterised in displayed orientation at high
   DPI (this bakes rotation into the pixels);
2. the requested rectangles are painted solid black onto the raster;
3. a brand-new PDF is assembled from the resulting images, one page per
   selected page in the requested order.

Because the output contains only full-page images, it carries no text layer,
no source content streams or objects, no attachments/embedded files and no
source metadata.  Omitted pages are never rendered and therefore cannot be
recovered from the copy.  The redaction blocks replace the underlying pixels
before encoding, so the covered content is not present in the image data.

The module is deliberately framework-agnostic apart from the
:class:`~documents.models.RedactionCopy` persistence helpers in
:func:`generate_copy`; the pure :func:`build_redacted_pdf` /
:func:`verify_redacted_pdf` functions can be used from tests, management
commands or a Celery task.
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf as fitz
from PIL import Image
from PIL import ImageDraw

logger = logging.getLogger("paperless.redaction")

#: Rasterisation resolution for the page images embedded in the copy.
DEFAULT_RENDER_DPI = 200

#: Resolution used for the post-generation pixel verification.
VERIFY_RENDER_DPI = 150

#: Maximum absolute coordinate error tolerated at the unit boundary.
_EPS = 1e-9


class RedactionError(Exception):
    """Base class for all redaction workflow failures."""

    code = "redaction_error"
    http_status = 400


class InvalidRedactionSpec(RedactionError):
    """The submitted page/rectangle specification is malformed or out of range."""

    code = "invalid_redaction_spec"
    http_status = 400


class SourceUnavailable(RedactionError):
    """The chosen source file is missing, unreadable or encrypted."""

    code = "source_unavailable"
    http_status = 422


class RedactionGenerationError(RedactionError):
    """Rendering or assembly of the redacted PDF failed."""

    code = "redaction_generation_failed"
    http_status = 500


class RedactionVerificationError(RedactionError):
    """The generated copy failed its content/security verification."""

    code = "redaction_verification_failed"
    http_status = 500


@dataclass(frozen=True)
class RedactionRect:
    x: float
    y: float
    width: float
    height: float

    def pixel_box(
        self,
        pixel_width: int,
        pixel_height: int,
    ) -> tuple[int, int, int, int]:
        """Return an inclusive-ish integer pixel box covering the rect.

        The start coordinates are floored and the end coordinates are ceiled so
        that even a rectangle that only covers a fraction of a pixel fully
        covers every underlying pixel it intersects.
        """
        x0 = math.floor(self.x * pixel_width)
        y0 = math.floor(self.y * pixel_height)
        x1 = math.ceil((self.x + self.width) * pixel_width)
        y1 = math.ceil((self.y + self.height) * pixel_height)
        return (
            max(0, x0),
            max(0, y0),
            min(pixel_width, x1),
            min(pixel_height, y1),
        )


@dataclass(frozen=True)
class PageSelection:
    source_page: int  # 1-based source page number
    rectangles: tuple[RedactionRect, ...]


def _as_number(value: Any, field: str) -> float:
    # bool is a subclass of int but is not a valid coordinate
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidRedactionSpec(
            f"Rectangle field '{field}' must be a number, got {value!r}",
        )
    number = float(value)
    if not math.isfinite(number):
        raise InvalidRedactionSpec(f"Rectangle field '{field}' must be finite")
    return number


def parse_pages_spec(payload: Any) -> list[PageSelection]:
    """
    Validate and normalise the raw ``pages`` submission.

    The accepted shape is::

        {"pages": [
            {"page": 1, "rectangles": [
                {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.05},
            ]},
            {"page": 3, "rectangles": []},
        ]}

    The list order is the output page order.  Rectangle coordinates are
    normalized fractions of the displayed page.
    """
    raw_pages = payload.get("pages") if isinstance(payload, dict) else payload

    if not isinstance(raw_pages, list) or len(raw_pages) == 0:
        raise InvalidRedactionSpec(
            "'pages' must be a non-empty list of page selections",
        )

    selections: list[PageSelection] = []
    for index, entry in enumerate(raw_pages):
        location = f"pages[{index}]"
        if not isinstance(entry, dict):
            raise InvalidRedactionSpec(f"{location} must be an object")

        raw_page = entry.get("page")
        if isinstance(raw_page, bool) or not isinstance(raw_page, int):
            raise InvalidRedactionSpec(
                f"{location}.page must be an integer source page number, got {raw_page!r}",
            )
        if raw_page < 1:
            raise InvalidRedactionSpec(
                f"{location}.page must be >= 1 (pages are 1-based), got {raw_page}",
            )

        raw_rects = entry.get("rectangles", [])
        if raw_rects is None:
            raw_rects = []
        if not isinstance(raw_rects, list):
            raise InvalidRedactionSpec(
                f"{location}.rectangles must be a list",
            )

        rects: list[RedactionRect] = []
        for rect_index, raw_rect in enumerate(raw_rects):
            rect_location = f"{location}.rectangles[{rect_index}]"
            if not isinstance(raw_rect, dict):
                raise InvalidRedactionSpec(f"{rect_location} must be an object")

            x = _as_number(raw_rect.get("x"), f"{rect_location}.x")
            y = _as_number(raw_rect.get("y"), f"{rect_location}.y")
            width = _as_number(
                raw_rect.get("width"),
                f"{rect_location}.width",
            )
            height = _as_number(
                raw_rect.get("height"),
                f"{rect_location}.height",
            )

            # A blank/degenerate rectangle (zero or negative size) is rejected.
            if width <= 0 or height <= 0:
                raise InvalidRedactionSpec(
                    f"{rect_location} has empty size "
                    f"(width={width}, height={height}); rectangles must have "
                    "positive width and height",
                )
            # Out-of-bounds: the rect must lie within the unit page.  A tiny
            # tolerance covers floating point round-off from clients.
            if x < -_EPS or y < -_EPS:
                raise InvalidRedactionSpec(
                    f"{rect_location} starts outside the page: x={x}, y={y}",
                )
            if x + width > 1.0 + _EPS or y + height > 1.0 + _EPS:
                raise InvalidRedactionSpec(
                    f"{rect_location} extends beyond the page bounds "
                    f"(x+width={x + width}, y+height={y + height}); "
                    "all coordinates must be within [0, 1]",
                )
            x = max(0.0, x)
            y = max(0.0, y)
            width = min(width, 1.0 - x)
            height = min(height, 1.0 - y)
            rects.append(RedactionRect(x=x, y=y, width=width, height=height))

        selections.append(PageSelection(source_page=raw_page, rectangles=tuple(rects)))

    return selections


def open_source_document(source_path: Path | str) -> fitz.Document:
    """
    Open a source PDF, rejecting missing/unreadable/encrypted files explicitly.

    PDFs protected with an empty user password (or no password at all but a
    permissions password) are opened; genuinely password-protected sources
    raise :class:`SourceUnavailable`.
    """
    path = Path(source_path)
    if not path.is_file():
        raise SourceUnavailable(f"Source PDF does not exist: {path}")

    try:
        doc = fitz.open(path)
    except Exception as exc:  # pragma: no cover - defensive, varies by lib version
        raise SourceUnavailable(f"Source PDF could not be read: {exc}") from exc

    try:
        if doc.needs_pass:
            # Try the empty password first: many "encrypted" PDFs only carry
            # an owner/permissions password and can be opened without one.
            auth_result = doc.authenticate("")
            if not auth_result:
                doc.close()
                raise SourceUnavailable(
                    "Source PDF is encrypted and cannot be decrypted with the "
                    "available credentials",
                )
        if doc.page_count == 0:
            doc.close()
            raise SourceUnavailable("Source PDF contains no pages")
    except SourceUnavailable:
        raise
    except Exception as exc:
        doc.close()
        raise SourceUnavailable(f"Source PDF could not be parsed: {exc}") from exc

    return doc


def validate_selections_against_source(
    selections: list[PageSelection],
    source: fitz.Document,
) -> None:
    """Check every referenced source page number exists."""
    page_count = source.page_count
    for selection in selections:
        if selection.source_page > page_count:
            raise InvalidRedactionSpec(
                f"Requested source page {selection.source_page} does not exist; "
                f"the source PDF has {page_count} page(s)",
            )


def _render_displayed_page(
    page: fitz.Page,
    dpi: int,
) -> tuple[Image.Image, int, int]:
    """
    Render a page in its displayed (rotation-applied) orientation.

    Returns the PIL RGB image together with the displayed page size in points
    derived from the raster dimensions.
    """
    zoom = dpi / 72.0
    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    if pixmap.n not in (1, 3):
        # Greyscale or unexpected colorspace: convert through PIL.
        mode = "L" if pixmap.n == 1 else "RGB"
        image = Image.frombytes(mode, (pixmap.width, pixmap.height), pixmap.samples)
        if mode == "L":
            image = image.convert("RGB")
    else:
        image = Image.frombytes(
            "RGB",
            (pixmap.width, pixmap.height),
            pixmap.samples,
        )

    displayed_width_pt = pixmap.width * 72.0 / dpi
    displayed_height_pt = pixmap.height * 72.0 / dpi
    return image, displayed_width_pt, displayed_height_pt


def _paint_redactions(image: Image.Image, rects: tuple[RedactionRect, ...]) -> None:
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for rect in rects:
        x0, y0, x1, y1 = rect.pixel_box(width, height)
        if x1 <= x0 or y1 <= y0:
            # Should not happen after validation, but never emit a no-op block.
            raise RedactionGenerationError(
                f"Redaction rectangle {rect!r} maps to an empty pixel box",
            )
        # Opaque pure black: the covered pixels are replaced, not overlaid in a
        # recoverable layer.
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(0, 0, 0))


def build_redacted_pdf(
    source_path: Path | str,
    selections: list[PageSelection] | list[dict[str, Any]],
    output_path: Path | str,
    *,
    dpi: int = DEFAULT_RENDER_DPI,
) -> dict[str, Any]:
    """
    Build the redacted, image-only PDF at ``output_path``.

    Returns a small report with the number of output pages and the DPI used.
    The caller is responsible for :func:`verify_redacted_pdf` and persistence.
    """
    if selections and isinstance(selections[0], dict):
        selections = parse_pages_spec({"pages": selections})  # type: ignore[arg-type]

    source = open_source_document(source_path)
    try:
        validate_selections_against_source(selections, source)

        output = fitz.open()
        try:
            for selection in selections:
                page = source[selection.source_page - 1]
                image, width_pt, height_pt = _render_displayed_page(page, dpi)
                _paint_redactions(image, selection.rectangles)

                buffer = io.BytesIO()
                image.save(buffer, format="PNG", optimize=True)
                png_bytes = buffer.getvalue()

                out_page = output.new_page(width=width_pt, height=height_pt)
                # The raster already matches the displayed page aspect ratio.
                out_page.insert_image(
                    out_page.rect,
                    stream=png_bytes,
                    keep_proportion=False,
                )

            # Start from completely empty metadata / outline state.
            output.set_metadata(
                {
                    "title": "",
                    "author": "",
                    "subject": "",
                    "keywords": "",
                    "creator": "",
                    "producer": "",
                    "creationDate": "",
                    "modDate": "",
                },
            )
            output.set_toc([])

            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            # garbage=4 removes unused objects; clean sanitises content streams.
            output.save(
                str(output_path),
                garbage=4,
                deflate=True,
                clean=True,
            )
        finally:
            output.close()
    finally:
        source.close()

    report = {
        "output_pages": len(selections),
        "render_dpi": dpi,
        "rectangles_painted": sum(len(s.rectangles) for s in selections),
    }
    logger.info(
        "Built redaction copy %s: %d page(s), %d rectangle(s)",
        output_path,
        report["output_pages"],
        report["rectangles_painted"],
    )
    return report


def _is_black_region(
    image: Image.Image,
    rect: RedactionRect,
    *,
    dpi_scale: float,
) -> bool:
    """Check the central area of a redacted region is uniformly black."""
    width, height = image.size
    x0, y0, x1, y1 = rect.pixel_box(width, height)
    # Inspect the central 60% of the box to avoid edge antialiasing concerns.
    box_w = x1 - x0
    box_h = y1 - y0
    if box_w < 4 or box_h < 4:
        # Very small rectangles: inspect whatever pixels exist.
        crop = image.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
    else:
        cx = int(box_w * 0.2)
        cy = int(box_h * 0.2)
        crop = image.crop((x0 + cx, y0 + cy, x1 - cx, y1 - cy))

    if crop.width == 0 or crop.height == 0:
        return False
    # Luminance histogram: bins 0..16 count as near-black (max channel <= 16
    # corresponds to luminance well inside the first few bins).
    gray = crop.convert("L")
    histogram = gray.histogram()
    dark_pixels = sum(histogram[:17])
    total_pixels = crop.width * crop.height
    return dark_pixels / total_pixels >= 0.999


def verify_redacted_pdf(
    output_path: Path | str,
    selections: list[PageSelection] | list[dict[str, Any]],
    *,
    dpi: int = VERIFY_RENDER_DPI,
) -> dict[str, Any]:
    """
    Reopen the produced PDF and assert the security/visual invariants.

    Checks:

    * page count equals the number of selected pages;
    * every submitted rectangle is a solid black block at the expected
      displayed location on the corresponding output page;
    * the output has no extractable text layer;
    * the output carries no embedded files/attachments;
    * the output has no non-empty document metadata.

    Raises :class:`RedactionVerificationError` on any mismatch.
    """
    if selections and isinstance(selections[0], dict):
        selections = parse_pages_spec({"pages": selections})  # type: ignore[arg-type]

    path = Path(output_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise RedactionVerificationError(f"Redacted PDF is missing or empty: {path}")

    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise RedactionVerificationError(
            f"Redacted PDF cannot be reopened: {exc}",
        ) from exc

    checks: dict[str, Any] = {}
    try:
        if doc.needs_pass:
            raise RedactionVerificationError("Redacted PDF is encrypted")
        if doc.page_count != len(selections):
            raise RedactionVerificationError(
                f"Redacted PDF has {doc.page_count} pages, expected {len(selections)}",
            )

        rectangles_checked = 0
        for index, selection in enumerate(selections):
            page = doc[index]
            image, _w, _h = _render_displayed_page(page, dpi)
            for rect in selection.rectangles:
                if not _is_black_region(image, rect, dpi_scale=dpi / 72.0):
                    raise RedactionVerificationError(
                        f"Page {index + 1} (output): redaction rectangle "
                        f"{rect!r} is not a solid black block in the final PDF",
                    )
                rectangles_checked += 1

            text = page.get_text("text") or ""
            if text.strip():
                raise RedactionVerificationError(
                    f"Output page {index + 1} still contains an extractable text layer",
                )

        if doc.embfile_count() != 0:
            raise RedactionVerificationError(
                "Redacted PDF contains embedded files/attachments",
            )

        metadata = doc.metadata or {}
        # PyMuPDF may record its own producer; that is not source metadata and
        # is allowed, but any title/author/subject/keywords from the source
        # must be gone.
        for key in ("title", "author", "subject", "keywords"):
            if metadata.get(key):
                raise RedactionVerificationError(
                    f"Redacted PDF carries source metadata field '{key}': "
                    f"{metadata[key]!r}",
                )

        checks = {
            "page_count": doc.page_count,
            "rectangles_checked": rectangles_checked,
            "text_layer_present": False,
            "embedded_file_count": doc.embfile_count(),
            "metadata": {k: v for k, v in metadata.items() if v},
            "verified": True,
        }
    finally:
        doc.close()

    # Cross-check with pypdf: attachments and text extraction must agree.
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        if len(reader.pages) != len(selections):
            raise RedactionVerificationError(
                f"pypdf reports {len(reader.pages)} pages, expected {len(selections)}",
            )
        attachments = getattr(reader, "attachments", {})
        if attachments:
            raise RedactionVerificationError(
                f"Redacted PDF has attachments via pypdf: {list(attachments)}",
            )
        for index, page in enumerate(reader.pages):
            if (page.extract_text() or "").strip():
                raise RedactionVerificationError(
                    f"pypdf extracted text from output page {index + 1}",
                )
    except RedactionVerificationError:
        raise
    except Exception as exc:
        raise RedactionVerificationError(f"pypdf verification failed: {exc}") from exc

    return checks


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_spec(spec: Any) -> list[dict[str, Any]]:
    """
    Return the JSON-storable normalized spec for a parsed/raw submission.
    """
    selections = parse_pages_spec(spec)
    return [
        {
            "page": selection.source_page,
            "rectangles": [
                {
                    "x": rect.x,
                    "y": rect.y,
                    "width": rect.width,
                    "height": rect.height,
                }
                for rect in selection.rectangles
            ],
        }
        for selection in selections
    ]
