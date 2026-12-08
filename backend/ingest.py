"""
ingest.py
Document parsing: text PDFs, scanned PDFs and images (Tesseract OCR), DOCX, TXT.
Preserves page numbers, extracts tables (as markdown) and structured info.
"""

import io
import os
import re
import shutil
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from docx import Document
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes")


OCR_MODE = os.getenv("OCR_MODE", "auto").strip().lower()  # auto | always | off
OCR_LANG = os.getenv("OCR_LANG", "eng")
OCR_DPI = int(os.getenv("OCR_DPI", 200))
OCR_MAX_PAGES = int(os.getenv("OCR_MAX_PAGES", 30))
OCR_MIN_CHARS = int(os.getenv("OCR_MIN_CHARS", 30))
EXTRACT_TABLES = _env_bool("EXTRACT_TABLES", True)
MAX_TABLE_PAGES = int(os.getenv("MAX_TABLE_PAGES", 100))
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "").strip()

DOC_EXTENSIONS = {".pdf", ".docx", ".txt"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
SUPPORTED_EXTENSIONS = DOC_EXTENSIONS | IMAGE_EXTENSIONS

_WIN_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


@dataclass
class Page:
    number: Optional[int]          # None for formats without pages (DOCX, TXT)
    text: str
    tables: List[str] = field(default_factory=list)   # markdown tables
    ocr: bool = False


@dataclass
class ParsedDocument:
    pages: List[Page]
    metadata: Dict


# ---------------------------------------------------------------------------
# Tesseract
# ---------------------------------------------------------------------------
_tess = None


def _tesseract():
    """Import pytesseract and verify the Tesseract binary is reachable."""
    global _tess
    if _tess is None:
        try:
            import pytesseract
        except ImportError:
            raise RuntimeError("OCR needs pytesseract: pip install pytesseract pillow pypdfium2")
        cmd = TESSERACT_CMD
        if not cmd and not shutil.which("tesseract") and os.path.exists(_WIN_TESSERACT):
            cmd = _WIN_TESSERACT
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
        try:
            pytesseract.get_tesseract_version()
        except Exception:
            raise RuntimeError(
                "Tesseract is not installed or not found. Install it and add it to PATH, "
                "or set TESSERACT_CMD in backend/.env. Scanned pages were skipped."
            )
        _tess = pytesseract
    return _tess


def _ocr_image(img) -> str:
    from PIL import Image

    tess = _tesseract()
    img = img.convert("L")
    if min(img.size) < 600:  # upscale small images for better accuracy
        img = img.resize((img.width * 2, img.height * 2), Image.Resampling.LANCZOS)
    try:
        return tess.image_to_string(img, lang=OCR_LANG, config="--psm 3", timeout=90).strip()
    except Exception as e:
        raise RuntimeError(f"OCR failed: {e}")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def _table_to_markdown(rows) -> str:
    """Rows of cells -> markdown table ('' if it is not a real multi-column table)."""
    cleaned = []
    for r in rows:
        cells = [re.sub(r"\s+", " ", (c or "")).strip().replace("|", "/") for c in r]
        if any(cells):
            cleaned.append(cells)
    if len(cleaned) < 2 or max(len(r) for r in cleaned) < 2:
        return ""
    width = max(len(r) for r in cleaned)
    cleaned = [r + [""] * (width - len(r)) for r in cleaned]
    header, *body = cleaned
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def _attach_pdf_tables(data: bytes, pages: List[Page]) -> None:
    """Detect tables on text-based pages with pdfplumber. Fails silently."""
    try:
        import pdfplumber
    except ImportError:
        return
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for pg in pages:
                if pg.number > MAX_TABLE_PAGES:
                    break
                if pg.ocr or not pg.text:
                    continue
                try:
                    for rows in pdf.pages[pg.number - 1].extract_tables():
                        md = _table_to_markdown(rows)
                        if md:
                            pg.tables.append(md)
                except Exception:
                    continue
    except Exception:
        return


# ---------------------------------------------------------------------------
# Structured information (regex based, no LLM cost)
# ---------------------------------------------------------------------------
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"(?:https?://|www\.)[^\s)>\]]+")
_PHONE = re.compile(r"(?<![\w/])\+?\d[\d\s().-]{8,17}\d(?![\w/])")
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
_DATE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"
    r"|\d{1,2}(?:st|nd|rd|th)? " + _MONTH + r",? \d{4}"
    r"|" + _MONTH + r" \d{1,2}(?:st|nd|rd|th)?,? \d{4})\b",
    re.I,
)
_AMOUNT = re.compile(
    r"(?<![A-Za-z])(?:[$€£₹]|Rs\.?|INR|USD|EUR|GBP)\s?\d[\d,]*(?:\.\d+)?", re.I
)


def _uniq(items, limit: int = 20) -> List[str]:
    return list(dict.fromkeys(i for i in items if i))[:limit]


def extract_entities(text: str) -> Dict[str, List[str]]:
    text = text[:200_000]
    phones = []
    for m in _PHONE.findall(text):
        if 10 <= len(re.sub(r"\D", "", m)) <= 13:
            phones.append(re.sub(r"\s+", " ", m.strip()))
    return {
        "emails": _uniq(_EMAIL.findall(text)),
        "phones": _uniq(phones),
        "urls": _uniq(u.rstrip(".,;") for u in _URL.findall(text)),
        "dates": _uniq(_DATE.findall(text)),
        "amounts": _uniq(a.strip() for a in _AMOUNT.findall(text)),
    }


# ---------------------------------------------------------------------------
# Format parsers
# ---------------------------------------------------------------------------
def _ocr_pdf_pages(data: bytes, targets: List[Page]) -> None:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        raise RuntimeError("Scanned PDFs need pypdfium2: pip install pypdfium2")
    _tesseract()  # fail early with a clear message
    pdf = pdfium.PdfDocument(data)
    try:
        for pg in targets:
            img = pdf[pg.number - 1].render(scale=OCR_DPI / 72).to_pil()
            text = _ocr_image(img)
            if len(text) > len(pg.text):
                pg.text, pg.ocr = text, True
    finally:
        pdf.close()


def _parse_pdf(data: bytes) -> ParsedDocument:
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
        except Exception:
            unlocked = 0
        if not unlocked:
            raise ValueError("PDF is password-protected.")

    pages: List[Page] = []
    for i, p in enumerate(reader.pages, 1):
        try:
            text = (p.extract_text() or "").strip()
        except Exception:
            text = ""
        pages.append(Page(i, text))

    meta: Dict = {}
    try:
        info = reader.metadata
        if info:
            if info.title:
                meta["title"] = str(info.title).strip()
            if info.author:
                meta["author"] = str(info.author).strip()
            if info.creation_date:
                meta["created"] = info.creation_date.date().isoformat()
    except Exception:
        pass

    warnings: List[str] = []
    if OCR_MODE != "off":
        targets = [p for p in pages if OCR_MODE == "always" or len(p.text) < OCR_MIN_CHARS]
        if len(targets) > OCR_MAX_PAGES:
            warnings.append(
                f"OCR limited to the first {OCR_MAX_PAGES} of {len(targets)} pages that need it."
            )
            targets = targets[:OCR_MAX_PAGES]
        if targets:
            try:
                _ocr_pdf_pages(data, targets)
            except RuntimeError as e:
                warnings.append(str(e))

    if EXTRACT_TABLES:
        _attach_pdf_tables(data, pages)
    if warnings:
        meta["warnings"] = warnings
    return ParsedDocument(pages, meta)


def _parse_docx(data: bytes) -> ParsedDocument:
    doc = Document(io.BytesIO(data))
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    tables: List[str] = []
    for t in doc.tables:
        rows = [[c.text for c in row.cells] for row in t.rows]
        md = _table_to_markdown(rows)
        if md:
            tables.append(md)
        else:  # layout tables: keep their text
            flat = "\n".join(" ".join(c.strip() for c in r if c.strip()) for r in rows)
            if flat.strip():
                text += "\n" + flat
    meta: Dict = {}
    cp = doc.core_properties
    if cp.title:
        meta["title"] = cp.title.strip()
    if cp.author:
        meta["author"] = cp.author.strip()
    if cp.created:
        meta["created"] = cp.created.date().isoformat()
    return ParsedDocument([Page(None, text.strip(), tables)], meta)


def _decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8").strip()
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="ignore").strip()


def _parse_image(data: bytes) -> ParsedDocument:
    if OCR_MODE == "off":
        raise ValueError("OCR is disabled (OCR_MODE=off); images cannot be indexed.")
    try:
        from PIL import Image, ImageOps, ImageSequence
    except ImportError:
        raise RuntimeError("Images need Pillow: pip install pillow")

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise ValueError("Could not read the image file.")

    meta = {"width": img.width, "height": img.height, "image_format": img.format}
    pages: List[Page] = []
    for n, frame in enumerate(ImageSequence.Iterator(img), 1):  # multi-page TIFF
        if n > OCR_MAX_PAGES:
            meta["warnings"] = [f"OCR limited to the first {OCR_MAX_PAGES} frames."]
            break
        frame = ImageOps.exif_transpose(frame)
        pages.append(Page(n, _ocr_image(frame), ocr=True))
    return ParsedDocument(pages, meta)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_document(filename: str, data: bytes) -> ParsedDocument:
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if ext == ".pdf":
        parsed = _parse_pdf(data)
    elif ext == ".docx":
        parsed = _parse_docx(data)
    elif ext == ".txt":
        parsed = ParsedDocument([Page(None, _decode_text(data))], {})
    else:
        parsed = _parse_image(data)

    full = "\n".join(
        [p.text for p in parsed.pages] + [t for p in parsed.pages for t in p.tables]
    )
    if not full.strip():
        extra = ""
        if OCR_MODE == "off":
            extra = " Scanned documents need OCR (OCR_MODE is off)."
        elif parsed.metadata.get("warnings"):
            extra = " " + " ".join(parsed.metadata["warnings"])
        raise ValueError(f"No extractable text found in '{filename}'.{extra}")

    meta = parsed.metadata
    meta["file_type"] = ext.lstrip(".")
    if parsed.pages[0].number is not None:
        meta["page_count"] = len(parsed.pages)
    meta["ocr_pages"] = sum(1 for p in parsed.pages if p.ocr)
    meta["table_count"] = sum(len(p.tables) for p in parsed.pages)
    meta["entities"] = extract_entities(full)
    return parsed