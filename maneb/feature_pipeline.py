"""
Feature pipeline: OCR'd MANEB past-paper pages -> embeddings in a Hopsworks feature group.

Reads the `pages.jsonl` files the OCR pipeline wrote, works out which paper each page
belongs to (subject, year, paper, subject number, page of the paper) from the cover
pages and the running headers, embeds each page with all-MiniLM-L6-v2 and upserts
the rows into the vector-search feature group `maneb_past_paper_pages`.

It also registers the embedding model in the project's model registry, once; the
agent loads it from there instead of downloading it in the pod.

    python feature_pipeline.py --pages /hopsfs/Resources/maneb

Safe to re-run: rows are keyed by (doc, page), so a later run over more OCR output
adds the new pages and rewrites the old ones.
"""

import argparse
import json
import logging
import re
from pathlib import Path

import hopsworks
import pandas as pd
from hopsworks_agents.protocol.embeddings import (
    load_sentence_transformer,
    register_sentence_transformer,
)
from hsfs.embedding import EmbeddingIndex, SimilarityFunctionType
from hsfs.feature import Feature

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("maneb.features")

EMBEDDING_DIM = 384
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
#: A page of an exam paper runs to 300-450 tokens; the model's default window is 256.
MAX_SEQ_LENGTH = 512
FG_NAME = "maneb_past_paper_pages"
FG_VERSION = 1

SUBJECTS = [
    "agriculture", "biology", "chemistry", "chichewa", "english", "geography",
    "history", "mathematics", "physics", "physical science", "social studies",
]  # fmt: skip
#: MANEB subject numbers, for pages whose cover was not scanned.
SUBJECT_NUMBERS = {"M022": "biology", "M164": "physics"}
#: What a file holds when neither a cover nor a subject number says.
DOC_SUBJECTS = {"2000_2024": "biology", "maneb_physics_ppapers": "physics"}

NOISE = re.compile(r"^\W*(cs\s+)?camscanner\W*$|^\W*cs\W*$|^[回\W]+$", re.IGNORECASE)
YEAR = re.compile(r"\b(19[89]\d|20[0-2]\d)\b")
PAGE_OF = re.compile(r"Page\s*(\d+)\s*of\s*(\d+)", re.IGNORECASE)
# 'M022/I', and what OCR makes of it: 'M164/1I', 'M164/ll', 'M022/'
SUBJECT_NUMBER = re.compile(r"\b([MJ]\d{3})\s*/\s*([I1lL|]{0,3})(?![A-Za-z0-9])")
COVER_PAPER = re.compile(r"\bPAPER\s+([I1l|]{1,3})\b")


def clean(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not NOISE.match(line)).strip()


def is_cover(text: str) -> bool:
    upper = text.upper()
    return "EXAMINATIONS BOARD" in upper and ("SUBJECT NUMBER" in upper or "INSTRUCTIONS" in upper)


def roman(raw: str) -> str:
    return "I" * len(raw) if raw else ""


def annotate(pages: list[dict]) -> list[dict]:
    """Add the paper's metadata to each page of one scanned file, in scan order.

    A cover page starts a paper and says what it is; the pages after it inherit that
    until the next cover. A running header that disagrees (another year, a page
    count that starts again) starts a new paper too, for scans with a missing cover.
    """
    paper: dict = {}
    rows = []
    for record in pages:
        text = clean(record["text"])
        head = "\n".join(text.splitlines()[:4])
        year_match = YEAR.search(head)
        page_of = PAGE_OF.search(head)
        number = SUBJECT_NUMBER.search(text if is_cover(text) else head)

        if is_cover(text):
            upper = text.upper()
            paper = {
                "subject": next((s for s in SUBJECTS if re.search(rf"\b{s.upper()}\b", upper)), None),
                "year": None,
                "exam": "JCE" if "JUNIOR CERTIFICATE" in upper else "MSCE" if "SCHOOL CERTIFICATE" in upper else None,
                "paper": None,
                "subject_number": None,
            }
            cover_year = re.search(r"((?:19|20)\d\d)\s+MALAWI", text, re.IGNORECASE) or YEAR.search(text)
            if cover_year:
                paper["year"] = int(cover_year.group(1))
            if cover_paper := COVER_PAPER.search(text):
                paper["paper"] = "Paper " + roman(cover_paper.group(1))
            paper_page = 1
        else:
            year = int(year_match.group(1)) if year_match else None
            if year and paper.get("year") and year != paper["year"]:
                paper = {"exam": paper.get("exam")}  # another paper, its cover missing
            if year and not paper.get("year"):
                paper["year"] = year
            paper_page = int(page_of.group(1)) if page_of else None

        if number:
            code, suffix = number.group(1).upper(), roman(number.group(2))
            if not paper.get("subject"):
                paper["subject"] = SUBJECT_NUMBERS.get(code)
            if not paper.get("paper") and suffix:
                paper["paper"] = "Paper " + suffix
            if not paper.get("subject_number") and suffix:
                paper["subject_number"] = f"{code}/{suffix}"

        rows.append(
            {
                "doc": record["doc"],
                "page": int(record["page"]),
                "subject": paper.get("subject") or DOC_SUBJECTS.get(record["doc"], ""),
                "year": paper.get("year") or 0,
                "exam": paper.get("exam") or "",
                "paper": paper.get("paper") or "",
                "subject_number": paper.get("subject_number") or "",
                "paper_page": paper_page or 0,
                "is_cover": is_cover(text),
                "text": text,
            }
        )
    return rows


def embedding_text(row: dict) -> str:
    """What is embedded: the paper it is from, then the page."""
    label = " ".join(
        str(part)
        for part in ("MANEB", row["exam"], row["subject"], row["year"] or "", row["paper"])
        if part
    )
    return f"{label}\n{row['text']}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pages", type=Path, default=Path("/hopsfs/Resources/maneb"))
    parser.add_argument("--dry-run", action="store_true", help="print the metadata, write nothing")
    args = parser.parse_args()

    # ── 1. pages and their paper metadata ────────────────────────────────────
    rows: list[dict] = []
    for jsonl in sorted(args.pages.glob("*/pages.jsonl")):
        pages = [json.loads(line) for line in jsonl.read_text().splitlines() if line]
        pages.sort(key=lambda r: r["page"])
        rows.extend(annotate(pages))
        log.info("%s: %d pages", jsonl.parent.name, len(pages))
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No pages under {args.pages}: run ocr_pipeline.py first.")
    # Blank pages and graph paper carry nothing to search for.
    df = df[df["text"].str.len() >= 40].reset_index(drop=True)
    df["chunk_id"] = df["doc"] + "_" + df["page"].map("{:04d}".format)
    log.info("%d pages with text", len(df))
    log.info("Papers:\n%s", df.groupby(["doc", "subject", "year", "paper"]).size().to_string())
    if args.dry_run:
        return

    # ── 2. embeddings ────────────────────────────────────────────────────────
    project = hopsworks.login()
    # registered once here, where there is internet; the agent loads it from the registry
    register_sentence_transformer(EMBEDDING_MODEL, project=project)
    model = load_sentence_transformer(EMBEDDING_MODEL, project=project)
    model.max_seq_length = MAX_SEQ_LENGTH
    vectors = model.encode(
        [embedding_text(row) for row in df.to_dict("records")],
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    df["embedding"] = list(vectors.astype("float32"))  # array<float>, not double

    # ── 3. feature group with a vector index ─────────────────────────────────
    fs = project.get_feature_store()
    index = EmbeddingIndex()
    index.add_embedding(
        name="embedding",
        dimension=EMBEDDING_DIM,
        similarity_function_type=SimilarityFunctionType.COSINE,
    )
    # Declared rather than inferred: the online `text` column would otherwise be a
    # VARCHAR sized to the longest page of the first insert. TEXT is stored off-row,
    # so a page of any length fits RonDB's row size limit.
    features = [
        Feature("chunk_id", "string", "<doc>_<page>, the key", primary=True),
        Feature("doc", "string", "The scanned file the page is from"),
        Feature("page", "bigint", "Page number within the scanned file, from 1"),
        Feature("subject", "string", "Exam subject, lowercase"),
        Feature("year", "bigint", "Exam year; 0 when the scan does not say"),
        Feature("exam", "string", "MSCE or JCE"),
        Feature("paper", "string", "Paper I, Paper II, ..."),
        Feature("subject_number", "string", "MANEB subject number, e.g. M022/I"),
        Feature("paper_page", "bigint", "Page number printed on the paper; 0 when not read"),
        Feature("is_cover", "boolean", "Whether this is a paper's cover page"),
        Feature("text", "string", "OCR text of the page, lines in reading order",
                online_type="text"),
        Feature("embedding", "array<float>",
                "all-MiniLM-L6-v2 embedding of the paper label and the text"),
    ]  # fmt: skip
    fg = fs.get_or_create_feature_group(
        name=FG_NAME,
        version=FG_VERSION,
        description="MANEB past-paper pages: OCR text, paper metadata and "
        "all-MiniLM-L6-v2 embeddings (384d, cosine), one row per scanned page",
        primary_key=["chunk_id"],
        online_enabled=True,
        embedding_index=index,
        features=features,
    )
    log.info("Inserting %d rows ...", len(df))
    fg.insert(df[[f.name for f in features]], write_options={"wait_for_job": True})
    log.info("Done. Vector index ready.")


if __name__ == "__main__":
    main()
