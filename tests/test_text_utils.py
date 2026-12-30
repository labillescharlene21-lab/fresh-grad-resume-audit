"""Fast checks of the resume / JD parser (no models, no downloads).

Run:  python -m pytest -q
The sample resumes copy the dataset's (cleaned) layout: section headers glued to their
content, job entries written as "Title,dates Company..." (layout A) or "dates Title Company..." (B).
"""
import pytest

from src import config
from src.text_utils import (fulltime_years, is_entry_level, join_sections, parse_entries,
                            required_years, section_kind, split_sections)

LAYOUT_A = (
    "SummaryMotivated accountant with experience in reconciliations.\n"
    "SkillsExcel, QuickBooks, General ledger, Customer service\n"
    "ExperienceStaff Accountant,01/2020-Current Acme Corp-Austin,TX,Managed accounts payable for clients. "
    "Prepared monthly reports for customers. Led the year-end close. Accounting Clerk,06/2018-12/2019 "
    "Beta Inc-Austin,TX,Processed invoices for customers. Reconciled bank statements.\n"
    "EducationBachelor of Science: Accounting, 2018 University of Texas"
)
LAYOUT_B = (
    "SummaryData engineer.\n"
    "Experience01/2019toCurrentData EngineerGlobex Inc-Chicago,IL,Built ETL pipelines in Python. "
    "Managed the data warehouse for clients.\n"
    "EducationB.S: Computer Science, 2018"
)


def _experience(text):
    return next(s for s in split_sections(text) if section_kind(s.header) == "experience")


def test_sections_found():
    kinds = [section_kind(s.header) for s in split_sections(LAYOUT_A)]
    assert kinds == ["other", "skills", "experience", "education"]


@pytest.mark.parametrize("text", [LAYOUT_A, LAYOUT_B])
def test_split_then_join_gives_back_the_same_text(text):
    assert join_sections(split_sections(text)) == text


@pytest.mark.parametrize("text, titles", [
    (LAYOUT_A, ["Staff Accountant", "Accounting Clerk"]),
    (LAYOUT_B, ["Data Engineer"]),
])
def test_entries_parsed(text, titles):
    assert [e.title for e in parse_entries(_experience(text).body)] == titles


def test_title_span_points_at_the_title():
    body = _experience(LAYOUT_A).body
    for e in parse_entries(body):
        assert body[e.title_span[0]:e.title_span[1]] == e.title


def test_fulltime_years():
    # 01/2020 - Current (= mid REFERENCE_YEAR) plus 06/2018 - 12/2019 (1.5 years)
    expected = (config.REFERENCE_YEAR + 0.5 - 2020) + 1.5
    assert fulltime_years(LAYOUT_A) == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("jd, years", [
    ("Requires 3+ years of experience in accounting.", 3),
    ("1-2 years of relevant experience preferred.", 1),
    ("Entry level role, no experience needed.", None),
])
def test_required_years(jd, years):
    assert required_years(jd) == years


@pytest.mark.parametrize("jd, expected", [
    ("Requires 2 years of experience in accounting.", True),
    ("Requires 3 years of experience in accounting.", False),
    ("Entry level Junior Analyst. Training provided.", True),
    ("Senior Analyst. Lead a team of five.", False),
])
def test_is_entry_level(jd, expected):
    assert is_entry_level(jd) == expected


def test_entry_level_cutoff_can_be_changed():
    jd = "Requires 3 years of experience in accounting."
    assert is_entry_level(jd, max_years=3) is True