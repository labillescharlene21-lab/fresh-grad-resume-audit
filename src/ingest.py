"""Data ingestion: download both datasets, clean the text, save analysis-ready tables.

    python -m src.ingest                 # both datasets
    python -m src.ingest --skip-linkedin # resume-JD dataset only

Outputs (data/ is git-ignored, so every teammate runs this once):

    data/processed/resume_jd_train.parquet   6,241 rows  \  columns: pair_id, resume, jd, label
    data/processed/resume_jd_test.parquet    1,759 rows  /  label in {No Fit, Potential Fit, Good Fit}
    data/processed/linkedin_postings.parquet ~123k rows     columns: job_id, company_name, title,
                                                            description, experience_level
    data/processed/ingest_report.json        row counts, label mix, unique resumes/JDs, level mix

Sources
  - Resume-JD fit: Muangtoun (2024), Hugging Face "cnamuangtoun/resume-job-description-fit".
  - LinkedIn Job Postings 2023-2024: Koneru (2024). Read from FGA_LINKEDIN_CSV if set (any
    folder, e.g. another drive); otherwise downloaded from the Hugging Face re-upload
    "MichaelYitzchak/LinkedInJobPostings" into data/raw/linkedin_mirror/.

Cleaning (identical for every text field)
  1. ftfy repairs mojibake ("Ã¢â‚¬â€œ" -> "-").
  2. Non-breaking spaces -> spaces; runs of spaces/tabs collapsed; blank lines collapsed.
     Line breaks are KEPT: in the resume dataset each section starts on its own line.
  3. Glued sentences ("deployments.Took") get a space after the punctuation, so tokenisers
     see two words. Done here, once, so originals and variants are tokenised the same later.
Nothing else is changed: no lower-casing, no stop-word removal, no row filtering beyond
dropping rows with an empty resume/JD/description.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from ftfy import fix_text

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"

RESUME_JD_DATASET = "cnamuangtoun/resume-job-description-fit"
LABELS = {"No Fit", "Potential Fit", "Good Fit"}

LINKEDIN_REPO = "MichaelYitzchak/LinkedInJobPostings"
LINKEDIN_CSV = Path(os.environ.get("FGA_LINKEDIN_CSV", DATA_RAW / "linkedin_mirror" / "postings.csv"))
LINKEDIN_COLS = ["job_id", "company_name", "title", "description", "formatted_experience_level"]

_GLUED = re.compile(r"(?<=[a-z0-9\)])([.!?;])(?=[A-Z])")


def clean_text(text) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = fix_text(str(text)).replace(" ", " ")
    text = _GLUED.sub(r"\1 ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


# ------------------------------------------------------------------ resume-JD
def ingest_resume_jd() -> dict:
    from datasets import load_dataset

    report = {}
    for split in ("train", "test"):
        raw = load_dataset(RESUME_JD_DATASET, split=split).to_pandas()
        missing = {"resume_text", "job_description_text", "label"} - set(raw.columns)
        if missing:
            raise SystemExit(f"{split}: unexpected schema, missing columns {missing}")
        df = pd.DataFrame({
            "pair_id": [f"{split}_{i}" for i in range(len(raw))],   # stable id = split + row number
            "resume": raw["resume_text"].map(clean_text),
            "jd": raw["job_description_text"].map(clean_text),
            "label": raw["label"].astype(str).str.strip(),
        })
        bad = set(df["label"]) - LABELS
        if bad:
            raise SystemExit(f"{split}: unexpected labels {bad}")
        n_raw = len(df)
        df = df[(df["resume"] != "") & (df["jd"] != "")].reset_index(drop=True)
        out = DATA_PROC / f"resume_jd_{split}.parquet"
        df.to_parquet(out, index=False)
        report[split] = {
            "file": out.relative_to(ROOT).as_posix(), "rows": len(df), "dropped_empty": n_raw - len(df),
            "labels": df["label"].value_counts().to_dict(),
            "unique_resumes": int(df["resume"].nunique()), "unique_jds": int(df["jd"].nunique()),
        }
        print(f"  {split}: {len(df):,} pairs -> {out.relative_to(ROOT)}")
    return report


# ------------------------------------------------------------------- LinkedIn
def _download_linkedin() -> Path:
    from huggingface_hub import hf_hub_download

    target = LINKEDIN_CSV
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading postings.csv.zip from {LINKEDIN_REPO} (~150 MB) ...")
    zpath = Path(hf_hub_download(LINKEDIN_REPO, "postings.csv.zip", repo_type="dataset",
                                 local_dir=target.parent))
    with zipfile.ZipFile(zpath) as z:
        if z.namelist() != ["postings.csv"]:
            raise SystemExit(f"Unexpected archive contents: {z.namelist()}")
        z.extract("postings.csv", target.parent)
    zpath.unlink()
    if (target.parent / "postings.csv") != target:
        (target.parent / "postings.csv").replace(target)
    return target


def ingest_linkedin() -> dict:
    src = LINKEDIN_CSV if LINKEDIN_CSV.exists() else _download_linkedin()
    print(f"  reading {src} ...")
    raw = pd.read_csv(src, usecols=LINKEDIN_COLS, dtype={"job_id": "int64"})
    n_raw = len(raw)
    raw = raw.dropna(subset=["description"])
    df = pd.DataFrame({
        "job_id": raw["job_id"].to_numpy(),
        "company_name": raw["company_name"].map(clean_text).to_numpy(),
        "title": raw["title"].map(clean_text).to_numpy(),
        "description": raw["description"].map(clean_text).to_numpy(),
        # NaN means LinkedIn shows no level; keep it explicit for later filtering
        "experience_level": raw["formatted_experience_level"].fillna("Not stated").to_numpy(),
    })
    df = df[df["description"] != ""].reset_index(drop=True)
    if df["job_id"].duplicated().any():
        raise SystemExit("Duplicate job_id values in LinkedIn postings")
    out = DATA_PROC / "linkedin_postings.parquet"
    df.to_parquet(out, index=False)
    print(f"  linkedin: {len(df):,} postings -> {out.relative_to(ROOT)}")
    return {
        "file": out.relative_to(ROOT).as_posix(), "source_csv": src.name, "rows": len(df),
        "dropped_no_description": n_raw - len(df),
        "experience_level": df["experience_level"].value_counts().to_dict(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip-linkedin", action="store_true")
    a = ap.parse_args()
    DATA_PROC.mkdir(parents=True, exist_ok=True)

    report = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    print("[1/2] resume-job-description-fit")
    report["resume_jd"] = ingest_resume_jd()
    if not a.skip_linkedin:
        print("[2/2] LinkedIn job postings")
        report["linkedin"] = ingest_linkedin()
    (DATA_PROC / "ingest_report.json").write_text(json.dumps(report, indent=2))
    print(f"Report -> {(DATA_PROC / 'ingest_report.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
