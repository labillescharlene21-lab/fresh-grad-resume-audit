"""Checks that each counterfactual edit changes exactly one signal (no models, no downloads).

Run:  python -m pytest -q
"""
import pytest

from src import config
from src.text_utils import fulltime_years, parse_entries, section_kind, split_sections
from src.variants import make_variants, v1_internship, v2_project_title, v3_section_order, v4_academic_wording
from tests.test_text_utils import LAYOUT_A, LAYOUT_B


def _experience(text):
    return next(s for s in split_sections(text) if section_kind(s.header) == "experience")


def test_v1_internship_moves_role_to_internship_and_capstone():
    v = v1_internship(LAYOUT_A)
    assert "Staff Accountant Intern" in v and config.CAPSTONE_TITLE in v
    # the intern entry no longer counts as full-time; the older job still does
    assert fulltime_years(v) == pytest.approx(1.5, abs=0.01)
    # nothing else changed: same summary and skills lines
    assert split_sections(v)[:2] == split_sections(LAYOUT_A)[:2]


def test_v1_keeps_every_sentence_exactly_once():
    v = v1_internship(LAYOUT_A)
    for sent in ["Managed accounts payable for clients.", "Prepared monthly reports for customers.",
                 "Led the year-end close.", "Processed invoices for customers."]:
        assert v.count(sent) == 1, sent
    # part of the role's work now sits in the Projects section
    projects = next(s for s in split_sections(v) if section_kind(s.header) == "projects")
    assert projects.body.startswith(config.CAPSTONE_TITLE + ",01/2020-Current ")


def test_v2_project_title_replaces_only_the_title():
    v = v2_project_title(LAYOUT_A)
    assert config.PROJECT_TITLE in v and "Staff Accountant" not in v
    assert v.replace(config.PROJECT_TITLE, "Staff Accountant") == LAYOUT_A


def test_v2_works_on_layout_b():
    v = v2_project_title(LAYOUT_B)
    assert v.replace(config.PROJECT_TITLE, "Data Engineer") == LAYOUT_B


def test_v3_section_order_puts_experience_last():
    v = v3_section_order(LAYOUT_A)
    kinds = [section_kind(s.header) for s in split_sections(v)]
    assert kinds[-1] == "experience" and kinds.index("education") < kinds.index("experience")
    assert sorted(v.split("\n")) == sorted(LAYOUT_A.split("\n"))   # same lines, new order
    assert v3_section_order(v) is None                              # already fresh-grad layout


def test_v4_academic_wording_rewrites_descriptions_not_titles():
    v = v4_academic_wording(LAYOUT_A)
    assert "Helped manage" in v and "end users" in v and "Managed" not in v
    assert [e.title for e in parse_entries(_experience(v).body)] == ["Staff Accountant", "Accounting Clerk"]
    assert "Customer service" in v          # skills section untouched


def test_variants_not_applicable_return_none():
    plain = "SummaryNo dated jobs here.\nSkillsExcel"
    assert all(v is None for v in make_variants(plain).values())


def test_every_variant_differs_from_the_original():
    for name, v in make_variants(LAYOUT_A).items():
        assert v is not None and v != LAYOUT_A, name