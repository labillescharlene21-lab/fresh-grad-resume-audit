"""Run the parser on every unique resume and JD in the real data and print summary numbers."""
import pandas as pd

from src import config
from src.text_utils import (fulltime_years, is_entry_level, parse_entries, required_years,
                            section_kind, split_sections)

df = pd.concat([pd.read_parquet(config.TRAIN_FILE), pd.read_parquet(config.TEST_FILE)])
resumes, jds = pd.Series(df.resume.unique()), pd.Series(df.jd.unique())


def n_jobs(text):
    return sum(len(parse_entries(s.body)) for s in split_sections(text)
               if section_kind(s.header) == "experience")


has_exp = resumes.map(lambda t: any(section_kind(s.header) == "experience" for s in split_sections(t)))
print(f"unique resumes: {len(resumes)}")
print(f"  with an experience section: {has_exp.mean():.1%}")
print(f"  with >= 1 dated job found:  {(resumes.map(n_jobs) > 0).mean():.1%}")
print(f"  median full-time years:     {resumes.map(fulltime_years).median():.1f}")
print(f"unique JDs: {len(jds)}")
print(f"  stating required years:     {jds.map(required_years).notna().mean():.1%}")
print(f"  entry level (<= {config.MAX_ENTRY_LEVEL_YEARS} years):    {jds.map(is_entry_level).mean():.1%}")