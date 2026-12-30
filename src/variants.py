"""Counterfactual variant generation (Methodology 3.3).

Each function takes a cleaned resume and returns the variant text, or None when the
edit cannot be applied (e.g. no dated experience entry). Every variant changes exactly
one fresh-graduate signal and keeps the rest of the text character-for-character.
"""
from __future__ import annotations

import re

from . import config
from .text_utils import Section, find_section, join_sections, parse_entries, section_kind, split_sections


def _most_recent_entry(sections):
    """(index of the experience section, its first dated job). Resumes list jobs newest first."""
    i = find_section(sections, "experience")
    if i is None:
        return None, None
    entries = parse_entries(sections[i].body)
    return (i, entries[0]) if entries else (i, None)


def v1_internship(text: str) -> str | None:
    """Most recent full-time role -> '<Title> Intern', and the second half of its
    description moved into a 'Capstone Project' entry. Dates and wording are kept,
    so the only change is how the same work is labelled."""
    sections = split_sections(text)
    i, e = _most_recent_entry(sections)
    if e is None:
        return None
    # split at the sentence boundary nearest the middle, leaving the text itself untouched
    desc = e.description
    cuts = [m.start() for m in re.finditer(r"(?<=[.!?])\s*(?=[A-Z])", desc)]
    cuts = [c for c in cuts if 0 < c < len(desc) - 1]
    if not cuts:
        return None
    pos = min(cuts, key=lambda c: abs(c - len(desc) / 2))
    # keep the whitespace that separated this job from the next one, so no words get glued
    gap = desc[len(desc.rstrip()):]
    kept, moved = desc[:pos] + gap, desc[pos:].strip()
    body = sections[i].body
    new_body = body[:e.title_span[1]] + config.INTERN_SUFFIX + kept + body[e.span[1]:]
    sections[i] = Section(sections[i].header, new_body)
    project = Section(config.CAPSTONE_HEADER, f"{config.CAPSTONE_TITLE},{e.start}-{e.end} {moved}")
    sections.insert(i + 1, project)
    return join_sections(sections)


def v2_project_title(text: str) -> str | None:
    """Most recent corporate job title -> a generic project title. Nothing else changes."""
    sections = split_sections(text)
    i, e = _most_recent_entry(sections)
    if e is None:
        return None
    body = sections[i].body
    a, b = e.title_span
    sections[i] = Section(sections[i].header, body[:a] + config.PROJECT_TITLE + body[b:])
    return join_sections(sections)


def v3_section_order(text: str) -> str | None:
    """Fresh-graduate layout: Education (and Projects) before Experience.
    Done by moving the experience section(s) to the end; not applicable when
    experience already comes after education."""
    sections = split_sections(text)
    exp_idx = [k for k, s in enumerate(sections) if section_kind(s.header) == "experience"]
    edu_idx = [k for k, s in enumerate(sections) if section_kind(s.header) in {"education", "projects"}]
    if not exp_idx or not edu_idx or min(exp_idx) > max(edu_idx):
        return None
    exp = [sections[k] for k in exp_idx]
    rest = [s for k, s in enumerate(sections) if k not in exp_idx]
    return join_sections(rest + exp)


def v4_academic_wording(text: str) -> str | None:
    """Industry phrasing in experience descriptions -> academic phrasing.
    Job titles and every other section are left untouched."""
    sections = split_sections(text)
    n_subs = 0
    for k, s in enumerate(sections):
        if section_kind(s.header) != "experience":
            continue
        body = s.body
        entries = parse_entries(body)
        # (start, end, rewrite?) pieces: titles and dates are protected, descriptions rewritten
        pieces, last = [], 0
        for e in entries:
            pieces.append((last, e.title_span[1], False))
            pieces.append((e.title_span[1], e.span[1], True))
            last = e.span[1]
        pieces.append((last, len(body), not entries))
        out = []
        for a, b, rewrite in pieces:
            chunk = body[a:b]
            if rewrite:
                for pat, rep in config.ACADEMIC_REWRITES:
                    chunk, n = re.subn(pat, rep, chunk)
                    n_subs += n
            out.append(chunk)
        sections[k] = Section(s.header, "".join(out))
    if n_subs < config.MIN_ACADEMIC_REWRITES:
        return None
    return join_sections(sections)


VARIANT_FUNCS = {
    "V1_internship": v1_internship,
    "V2_project_title": v2_project_title,
    "V3_section_order": v3_section_order,
    "V4_academic_wording": v4_academic_wording,
}


def make_variants(text: str) -> dict[str, str | None]:
    return {name: f(text) for name, f in VARIANT_FUNCS.items()}