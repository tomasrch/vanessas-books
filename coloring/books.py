"""Books: her chosen "good" pages, in her order, as one Word (.docx) file.

books/<book_id>/meta.json   {id, name, created, updated, items: [{page, n}]}
books/<book_id>/book.docx   the last document built (rebuilt on every download)
books/_archived/            "Remove" moves a book here; nothing is deleted

The .docx is written directly (a zip of a few XML parts), so the app needs no extra
library. One page per picture, in page-number order, US Letter:
- coloring pages: the 7.5 x 10 in drawing area of page.png inside 0.5 in margins,
  exactly as the PDF prints;
- covers: the whole page, edge to edge (no margins), as designed;
- landscape pages get a landscape page.
Every picture keeps its 300 dpi pixels; nothing is resampled.
"""
from __future__ import annotations

import io
import re
import secrets
import shutil
import time
import zipfile
from xml.sax.saxutils import escape

from PIL import Image

from . import config, store

BOOK_ID_RE = re.compile(r"^b\d{14}-[0-9a-f]{6}$")
BOOKS = config.ROOT / "books"
MAX_ITEMS = 500

EMU_PER_IN = 914400
TWIPS_PER_IN = 1440


# --- storage -------------------------------------------------------------------

def book_dir(book_id: str):
    if not BOOK_ID_RE.match(book_id):
        raise ValueError("bad book id")
    return BOOKS / book_id


def new_book(name: str) -> dict:
    book_id = time.strftime("b%Y%m%d%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)
    d = BOOKS / book_id
    d.mkdir(parents=True)
    now = time.time()
    meta = {"id": book_id, "name": name.strip(), "created": now, "updated": now, "items": []}
    store._write_json(d / "meta.json", meta)
    return meta


def get_book(book_id: str) -> dict | None:
    return store._read_json(book_dir(book_id) / "meta.json")


def save_book(meta: dict) -> None:
    meta["updated"] = time.time()
    store._write_json(book_dir(meta["id"]) / "meta.json", meta)


def list_books() -> list[dict]:
    if not BOOKS.is_dir():
        return []
    out = [m for d in BOOKS.iterdir() if BOOK_ID_RE.match(d.name) and (m := store._read_json(d / "meta.json"))]
    return sorted(out, key=lambda m: m["updated"], reverse=True)


def archive_book(book_id: str) -> None:
    src = book_dir(book_id)
    dst = BOOKS / "_archived" / f"{book_id}--{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
    dst.parent.mkdir(exist_ok=True)
    shutil.move(str(src), str(dst))


def good_pages() -> list[dict]:
    """Every finished page she marked good, newest first (all of them, not just the latest 200)."""
    return [p for p in store.list_pages(limit=10**6)
            if p.get("status") == "done" and (p.get("feedback") or {}).get("rating") == "good"]


def filename(name: str) -> str:
    """A safe .docx file name that keeps her accents: "Camino Boricua: Tomo 1" -> "Camino Boricua - Tomo 1.docx"."""
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " - ", name).strip(" .-") or "libro"
    return re.sub(r"\s+", " ", s)[:120] + ".docx"


# --- pictures ------------------------------------------------------------------

def _picture(page: dict) -> tuple[bytes, float, float, bool, bool]:
    """(png bytes, width in, height in, landscape, full_bleed) for one page."""
    path = store.page_dir(page["id"]) / "page.png"
    img = Image.open(path)
    img.load()
    landscape = img.width > img.height
    cover = page.get("kind") == "cover"
    if not cover:
        m = config.MARGIN_PX           # page.png = Letter with the drawing centred inside the margins
        img = img.crop((m, m, img.width - m, img.height - m))
    buf = io.BytesIO()
    img.save(buf, "PNG", dpi=(config.DPI, config.DPI), optimize=not cover)
    return buf.getvalue(), img.width / config.DPI, img.height / config.DPI, landscape, cover


# --- the .docx -----------------------------------------------------------------

def _sect(landscape: bool, full_bleed: bool) -> str:
    w, h = (11, 8.5) if landscape else (8.5, 11)
    m = 0 if full_bleed else round(config.MARGIN_PX / config.DPI * TWIPS_PER_IN)
    orient = ' w:orient="landscape"' if landscape else ""
    return (f'<w:sectPr><w:pgSz w:w="{round(w * TWIPS_PER_IN)}" w:h="{round(h * TWIPS_PER_IN)}"{orient}/>'
            f'<w:pgMar w:top="{m}" w:right="{m}" w:bottom="{m}" w:left="{m}" w:header="0" w:footer="0" w:gutter="0"/>'
            f'</w:sectPr>')


def _drawing(rid: str, n: int, w_in: float, h_in: float, name: str) -> str:
    # A hair under the page area: a picture exactly as tall as the page can tip Word into a blank page.
    cx, cy = round((w_in - 0.01) * EMU_PER_IN), round((h_in - 0.01) * EMU_PER_IN)
    name = escape(name, {'"': "&quot;"})
    return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{n}" name="{name}"/>'
            f'<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{n}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
            f'</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')


NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')

CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Default Extension="png" ContentType="image/png"/>'
    '<Override PartName="/word/document.xml" '
    'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
    '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
    '</Types>')

ROOT_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
    'Target="word/document.xml"/>'
    '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" '
    'Target="docProps/core.xml"/>'
    '</Relationships>')


def _core(title: str) -> str:
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f'<dc:title>{escape(title)}</dc:title><dc:creator>Vanessa</dc:creator>'
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>'
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>'
            '</cp:coreProperties>')


def ordered_pages(book: dict) -> tuple[list[dict], list[str]]:
    """(pages in page-number order, ids of chosen pages that are gone or not finished)."""
    pages, missing = [], []
    for it in sorted(book["items"], key=lambda i: i["n"]):
        try:
            p = store.get_page(it["page"])
        except ValueError:
            p = None
        if p and p.get("status") == "done" and (store.page_dir(p["id"]) / "page.png").is_file():
            pages.append(p)
        else:
            missing.append(it["page"])
    return pages, missing


def build_docx(title: str, pages: list[dict]) -> bytes:
    if not pages:
        raise ValueError("no pages")
    body, rels, media = [], [], []
    for i, p in enumerate(pages, start=1):
        png, w_in, h_in, landscape, bleed = _picture(p)
        rid = f"rIdImg{i}"
        media.append((f"word/media/page{i:03d}.png", png))
        rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                    f'Target="media/page{i:03d}.png"/>')
        sect = _sect(landscape, bleed)
        # Each picture is its own section (orientation and margins per page). The section
        # break lives inside the picture's paragraph, so no empty paragraph spills onto a page.
        ppr = '<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/>'
        last = i == len(pages)
        body.append(f'<w:p><w:pPr>{ppr}{"" if last else sect}</w:pPr>'
                    f'{_drawing(rid, i, w_in, h_in, f"Page {i}")}</w:p>')
        if last:
            body.append(sect)
    document = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<w:document {NS}><w:body>{"".join(body)}</w:body></w:document>')
    doc_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                f'{"".join(rels)}</Relationships>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", ROOT_RELS)
        z.writestr("docProps/core.xml", _core(title))
        z.writestr("word/document.xml", document)
        z.writestr("word/_rels/document.xml.rels", doc_rels)
        for name, data in media:
            z.writestr(zipfile.ZipInfo(name, date_time=time.gmtime()[:6]), data, zipfile.ZIP_STORED)  # PNG is compressed already
    return buf.getvalue()
