"""Apply the four variants to every unique resume in the real data and report
how often each one applies, plus a before/after example of each edit.

    python -m scripts.check_variants            # example from resume 0
    python -m scripts.check_variants 25         # example from another resume
"""
import difflib
import sys

import pandas as pd

from src import config
from src.text_utils import fulltime_years, split_sections
from src.variants import VARIANT_FUNCS, make_variants

df = pd.concat([pd.read_parquet(config.TRAIN_FILE), pd.read_parquet(config.TEST_FILE)])
resumes = pd.Series(df.resume.unique())
variants = resumes.map(make_variants)

print(f"unique resumes: {len(resumes)}")
for name in VARIANT_FUNCS:
    print(f"  {name:<20} applies to {variants.map(lambda v: v[name] is not None).mean():6.1%}")
all4 = variants.map(lambda v: all(x is not None for x in v.values())).mean()
print(f"  all four apply:      {all4:6.1%}")

v1 = variants.map(lambda v: v["V1_internship"])
ok = v1.notna()
drop = resumes[ok].map(fulltime_years) - v1[ok].map(fulltime_years)
print(f"V1 lowers counted full-time years by a median of {drop.median():.1f} years")


def show_edits(before: str, after: str, context: int = 6, max_edits: int = 6, max_words: int = 25):
    """Print each changed stretch of words with a few words of context on both sides."""
    a, b = before.split(), after.split()
    cut = lambda words: " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
    edits = [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"]
    for _, a1, a2, b1, b2 in edits[:max_edits]:
        print(f"  ...{' '.join(a[max(0, a1 - context):a1])} [-{cut(a[a1:a2])}-] {{+{cut(b[b1:b2])}+}} "
              f"{' '.join(a[a2:a2 + context])}...")
    if len(edits) > max_edits:
        print(f"  (+ {len(edits) - max_edits} more edits)")


k = int(sys.argv[1]) if len(sys.argv) > 1 else 0
original = resumes.iloc[k]
print(f"\n=== example: resume {k}  ([-removed-] {{+added+}}) ===")
for name, v in variants.iloc[k].items():
    print(f"\n--- {name} ---")
    if v is None:
        print("  (not applicable)")
    elif name == "V3_section_order":
        order = lambda t: " > ".join(s.header or "(top)" for s in split_sections(t))
        print(f"  before: {order(original)}\n  after:  {order(v)}")
    else:
        show_edits(original, v)