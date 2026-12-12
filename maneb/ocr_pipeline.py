"""
OCR pipeline: scanned MANEB past-paper PDFs -> one text record and one image per page.

The past papers are phone scans with no text layer, so every page is rendered and
read with RapidOCR (PP-OCR, English recognition model, CPU). Per PDF it writes:

    <out>/<doc>/pages.jsonl      {"doc", "page", "text"} per page, lines in reading order
    <out>/<doc>/p0001.jpg ...    the page itself, which the agent reads for diagrams

It is resumable: pages already in pages.jsonl are skipped.

    python ocr_pipeline.py /hopsfs/Users/<me>/maneb_data/*.pdf --out /hopsfs/Resources/maneb
"""

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from rapidocr import LangRec, RapidOCR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("maneb.ocr")

OCR_DPI = 150  # what the recognition model reads
IMAGE_DPI = 110  # what is kept for people and the agent to look at
MIN_CONFIDENCE = 0.5


def doc_id(pdf_path: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "_", pdf_path.stem.lower()).strip("_")


def reading_order(boxes, txts, scores) -> str:
    """Group OCR boxes into lines by their vertical centre, left to right in a line."""
    items = []
    for box, txt, score in zip(boxes, txts, scores):
        if score < MIN_CONFIDENCE or not txt.strip():
            continue
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append(((min(ys) + max(ys)) / 2, min(xs), max(ys) - min(ys), txt.strip()))
    items.sort()
    lines, current, line_y = [], [], None
    for y, x, height, txt in items:
        if line_y is not None and abs(y - line_y) > max(height, 12) * 0.6:
            lines.append(current)
            current = []
            line_y = None
        current.append((x, txt))
        line_y = y if line_y is None else (line_y + y) / 2
    if current:
        lines.append(current)
    return "\n".join("  ".join(t for _, t in sorted(line)) for line in lines)


def run(pdf_path: Path, out_root: Path, ocr: RapidOCR) -> None:
    doc = doc_id(pdf_path)
    out_dir = out_root / doc
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "pages.jsonl"
    done = set()
    if jsonl.exists():
        done = {json.loads(line)["page"] for line in jsonl.read_text().splitlines() if line}
    pdf = pdfium.PdfDocument(str(pdf_path))
    log.info("%s: %d pages, %d already done", doc, len(pdf), len(done))
    with jsonl.open("a") as sink:
        for index in range(len(pdf)):
            page_no = index + 1
            if page_no in done:
                continue
            page = pdf[index]
            image = page.render(scale=OCR_DPI / 72).to_pil().convert("RGB")
            result = ocr(np.array(image))
            text = ""
            if result.txts:
                text = reading_order(result.boxes, result.txts, result.scores)
            small = image.resize(
                (image.width * IMAGE_DPI // OCR_DPI, image.height * IMAGE_DPI // OCR_DPI)
            )
            small.save(out_dir / f"p{page_no:04d}.jpg", quality=80)
            sink.write(json.dumps({"doc": doc, "page": page_no, "text": text}) + "\n")
            sink.flush()
            if page_no % 10 == 0:
                log.info("%s: page %d/%d", doc, page_no, len(pdf))
    log.info("%s: done", doc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pdfs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("/hopsfs/Resources/maneb"))
    args = parser.parse_args()
    ocr = RapidOCR(params={"Rec.lang_type": LangRec.EN, "Global.log_level": "error"})
    for pdf_path in args.pdfs:
        run(pdf_path, args.out, ocr)


if __name__ == "__main__":
    main()
