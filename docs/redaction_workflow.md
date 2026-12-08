# Redacted sharing copies (脱敏副本)

Paperless-ngx can prepare **redacted copies** of a document for external
reviewers. A librarian selects one source PDF — either the document's
**original file** or its **archived PDF** — submits the ordered list of pages
to keep and the rectangles to black out on each page, and a second librarian
with both view and change permissions on the document reviews the exact
generated PDF and approves it. Only an approved copy can be bound to a share
link, and external access continues to use the existing `/share/<slug>/`
mechanism.

## Workflow

```
Librarian (maker)                 Reviewer (another account)        External reader
        |                                      |                            |
        |-- POST /api/documents/<id>/redactions/ ---------------->  builds the
        |                                      |                    image-only
        |                                      |                    redacted PDF
        |<-- 201 copy (status=draft) ----------|                    + verifies
        |                                      |                            |
        |-- GET .../redactions/<cid>/preview/ (internal PDF) ------> reviewer checks
        |                                      |                            |
        |                                      |-- POST .../review/ approve
        |                                      |   (requires view+change and
        |                                      |    a different account)
        |<-- 200 approved ---------------------|
        |
        |-- POST .../redaction-links/ {redaction_copy: <cid>}
        |<-- 201 share link {slug}
        |                                                               |
        |                                                        GET /share/<slug>/
        |                                                        (anonymous, existing
        |                                                         share mechanism)
        |<-----------------------------------------------------  redacted PDF bytes
```

A librarian may prepare as many new versions as needed. An existing link keeps
serving the **specific approved copy** it is bound to until the librarian
explicitly switches it (`.../redaction-links/<link>/switch/`) to another
**approved** copy.

## Coordinate convention

Rectangles are normalized fractions of the page **as displayed**:

- origin `(0, 0)` is the top-left corner of the page after applying its
  `/Rotate` value (so rotated pages are handled in the orientation the reader
  sees);
- `x` grows right, `y` grows down;
- `x`, `y`, `width`, `height` are all fractions of the displayed page width /
  height and lie within `[0, 1]`;
- a rectangle with zero/negative width or height, a rectangle extending past
  the page bounds, a non-positive or out-of-range page number, an empty page
  list, and an unreadable or encrypted source all fail with a clear `400` /
  `422` response and a stable `code`.

Example request:

```json
{
  "source": "archive",
  "pages": [
    {
      "page": 1,
      "rectangles": [
        {"x": 0.08, "y": 0.10, "width": 0.42, "height": 0.06}
      ]
    },
    {
      "page": 3,
      "rectangles": [
        {"x": 0.78, "y": 0.08, "width": 0.12, "height": 0.55}
      ]
    }
  ]
}
```

The `pages` array order is the output page order; page numbers are 1-based
source pages. `rectangles` may be an empty list for a page that is kept
without masking.

## Why the black blocks cannot be recovered

The delivery PDF is built from scratch as an **image-only** document:

1. every selected source page is rasterized at 200 DPI in displayed orientation
   (rotation is baked into the pixels);
2. the requested rectangles are painted opaque pure black onto the raster —
   the underlying pixels are replaced, not covered by an overlay;
3. a new PDF is assembled from the resulting images, one page per selected
   page in the requested order, with empty metadata/outline and garbage
   collection.

Consequently the delivered PDF has no text layer (text extraction returns
empty), no font or source content objects, no attachments/embedded files and
no source metadata. Omitted pages are never rendered. The pipeline re-opens the
result with PyMuPDF and pypdf and verifies page count, solid-black blocks at
every requested location, absence of text/fonts/attachments and clean
metadata before the copy is marked ready for review. The same checksum and
artifact guards run again when a share link is read.

## Permissions and lifecycle rules

- Preparation, link binding/switching and approval withdrawal require the
  document's existing **change** permission (ownership or guardian object
  permission; superusers included).
- Listing copies and the internal preview require **view** permission.
- Review requires **both** `view_document` and `change_document` on the
  document **and** a different account from the one that prepared the copy.
  The maker cannot self-approve; a view-only account cannot approve.
- Approval is bound to one `RedactionCopy` row and its output SHA-256.
  Replacing or regenerating the document's original/archive file never modifies
  an existing copy and never transfers an old review to a copy built from the
  new source — each new copy needs its own review.
- Creating, switching and reading redaction links requires the source document
  to be live (not in trash). Deleting the document invalidates its redaction
  links; restoring the document does **not** restore the redaction shares
  (the links are detached from the soft-delete/restore transaction).
- Withdrawing an approval
  (`.../redactions/<cid>/withdraw/`) makes every link bound to that copy stop
  serving immediately. Revoking a single link is available at
  `.../redaction-links/<lid>/revoke/` (and the generic
  `DELETE /api/share_links/<id>/`).
- If background generation fails, the file is missing, or the checksum/
  verification does not match at read time, the share endpoint returns an
  error redirect (`sharelink_revoked` / `sharelink_unavailable`) and **never**
  falls back to the document's original or archive file.
- Ordinary original and archive share links (`file_version: "original"` /
  `"archive"`) keep their existing behavior unchanged. Redaction links use
  `file_version: "redaction"` plus a `redaction_copy` reference and are also
  manageable through the existing `/api/share_links/` endpoint.

## API reference (document-scoped)

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/documents/<id>/redactions/` | List copies (view permission) |
| `POST` | `/api/documents/<id>/redactions/` | Prepare + generate a new copy (change) |
| `GET` | `/api/documents/<id>/redactions/<cid>/` | Copy detail |
| `GET` | `/api/documents/<id>/redactions/<cid>/preview/` | Download the internal review PDF (view) |
| `POST` | `/api/documents/<id>/redactions/<cid>/review/` | `{"decision":"approve|reject","note":""}` (other account, view+change) |
| `POST` | `/api/documents/<id>/redactions/<cid>/withdraw/` | Withdraw approval (change) |
| `GET` | `/api/documents/<id>/redaction-links/` | List redaction share links |
| `POST` | `/api/documents/<id>/redaction-links/` | Bind an approved copy to a new link (`{"redaction_copy": <cid>, "expiration"?: ...}`) |
| `POST` | `/api/documents/<id>/redaction-links/<lid>/switch/` | Switch a link to another approved copy |
| `POST` | `/api/documents/<id>/redaction-links/<lid>/revoke/` | Revoke (soft-delete) a link |

External delivery: `GET /share/<slug>/` (unauthenticated, existing route).

## Tests and examples

- Backend tests with real PDF downloads and content/object inspection:
  `src/documents/tests/test_redactions.py` (9 tests covering rotated pages,
  validation failures, the two-reviewer rule, source change with old/new
  approvals, link switching with different visible content, delete/restore,
  withdrawal, missing/corrupt artifacts and ordinary shares).
- Runnable call example with an in-process self-test:
  `python examples/redaction_workflow_example.py --selftest`; against a live
  server see the module docstring of
  `examples/redaction_workflow_example.py`.
- A Celery task `documents.tasks.generate_redaction_copy(copy_id)` runs the
  same generation/verification service for queue/background use; the HTTP
  prepare path executes it synchronously so the maker gets an immediate draft.
