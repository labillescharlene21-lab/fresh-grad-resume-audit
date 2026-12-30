"""Parsing helpers for the resume-job-description-fit dataset.

Input text is already cleaned by src/ingest.py. In this dataset each resume section
starts on its own line with the header glued to the content, e.g.
    "ExperienceAccountant,08/2014-05/2015 Aspirus-Owen,WI,Perform daily ..."
Job entries come in two layouts:
    A  "Title,MM/YYYY-MM/YYYY Company..."
    B  "MM/YYYYtoCurrentTitleCompany..."   (title glued to the company name)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config

# Known section headers, longest first so "Professional Experience" wins over "Experience".
SECTION_HEADERS = sorted({
    # experience
    "Experience", "Professional Experience", "Work Experience", "Work History",
    "Employment History", "Relevant Experience", "Experience and Accomplishments",
    "Professional Background", "Career History",
    # education
    "Education", "Education and Training", "Educational Background",
    "Education and Certifications", "Academic Background",
    # projects
    "Projects", "Academic Projects", "Relevant Projects",
    # skills
    "Skills", "Highlights", "Skill Highlights", "Core Qualifications", "Qualifications",
    "Technical Skills", "Core Competencies", "Areas of Expertise", "Key Skills",
    "Computer Skills", "Languages", "Software",
    # summary
    "Summary", "Professional Summary", "Executive Summary", "Profile",
    "Professional Profile", "Executive Profile", "Career Overview", "Objective",
    "Career Objective", "Summary of Qualifications",
    # other
    "Accomplishments", "Certifications", "Licenses", "Professional Training", "Training",
    "Affiliations", "Professional Affiliations", "Interests", "Additional Information",
    "Awards", "Honors", "Activities and Honors", "Publications", "Presentations",
    "Volunteer Experience", "Military Experience",
}, key=len, reverse=True)

EXPERIENCE_HEADERS = {
    "Experience", "Professional Experience", "Work Experience", "Work History",
    "Employment History", "Relevant Experience", "Experience and Accomplishments",
    "Professional Background", "Career History"}
EDUCATION_HEADERS = {h for h in SECTION_HEADERS if h.startswith(("Education", "Academic Background"))}
PROJECT_HEADERS = {"Projects", "Academic Projects", "Relevant Projects"}
SKILL_HEADERS = {"Skills", "Highlights", "Skill Highlights", "Core Qualifications", "Qualifications",
                 "Technical Skills", "Core Competencies", "Areas of Expertise", "Key Skills",
                 "Computer Skills", "Software"}

# A header only counts at the start of a line and when followed by a capital, digit,
# punctuation or end of line ("SkillsExcel" yes, "Softwareengineer" no).
_HEADER_RE = re.compile(r"^(" + "|".join(re.escape(h) for h in SECTION_HEADERS) + r")(?=[A-Z0-9\W]|$)")

_DATE = r"(?:\d{1,2}/(?:\d{4}|XXX\d|\d{1,2})|\d{4})"
_END = _DATE + r"|Current|current|Present|present"
# Layout A: "Accountant,08/2014-05/2015 Aspirus-Owen,WI,..."
_ENTRY_RE = re.compile(
    r"(?P<title>[A-Za-z][^,\n]{1,120}?),+\s*(?P<start>" + _DATE + r")\s*(?:to|-|–)\s*(?P<end>" + _END + r")"
)
# Layout B: "10/2017toCurrentGlobal Finance AccountantThe Capital Group Company-City,..."
# The title is glued to the company name; it ends at the first camel-case join.
_ENTRY_B_RE = re.compile(r"(?P<start>" + _DATE + r")\s*(?:to|-|–)\s*(?P<end>" + _END + r")(?=[A-Za-z])")
_GLUE_RE = re.compile(r"(?<=[a-z\)])(?=[A-Z])|(?<=[A-Z]{2})(?=[A-Z][a-z])")


# ------------------------------------------------------------------ sections
@dataclass
class Section:
    header: str           # "" for text before the first recognised header
    body: str

    def render(self) -> str:
        return f"{self.header}{self.body}"


def split_sections(text: str) -> list[Section]:
    sections: list[Section] = []
    for line in text.split("\n"):
        m = _HEADER_RE.match(line)
        if m:
            sections.append(Section(m.group(1), line[m.end():]))
        elif sections:
            sections[-1].body += "\n" + line
        else:
            sections.append(Section("", line))
    return sections


def join_sections(sections: list[Section]) -> str:
    """Inverse of split_sections: join_sections(split_sections(t)) == t."""
    return "\n".join(s.render() for s in sections)


def section_kind(header: str) -> str:
    if header in EXPERIENCE_HEADERS:
        return "experience"
    if header in EDUCATION_HEADERS:
        return "education"
    if header in PROJECT_HEADERS:
        return "projects"
    if header in SKILL_HEADERS:
        return "skills"
    return "other"


def find_section(sections: list[Section], kind: str) -> int | None:
    for i, s in enumerate(sections):
        if section_kind(s.header) == kind:
            return i
    return None


# ------------------------------------------------------- experience entries
@dataclass
class Entry:
    title: str
    start: str
    end: str
    title_span: tuple[int, int]    # character span of the title inside the section body
    span: tuple[int, int]          # span of the whole entry (header + description)
    description: str = ""
    flags: set = field(default_factory=set)

    @property
    def years(self) -> float:
        return _duration_years(self.start, self.end)


def _to_year(d: str) -> float | None:
    d = d.strip().lower()
    if d in {"current", "present"}:
        return float(config.REFERENCE_YEAR) + 0.5
    m = re.fullmatch(r"(\d{1,2})/(\d{4})", d)
    if m:
        month, year = int(m.group(1)), int(m.group(2))
        return year + (min(max(month, 1), 12) - 1) / 12
    return float(d) if re.fullmatch(r"\d{4}", d) else None


def _duration_years(start: str, end: str) -> float:
    a, b = _to_year(start), _to_year(end)
    if a is None or b is None or not (1950 <= a <= 2030) or b < a:
        return 0.0
    return min(b - a, 45.0)


def _parse_layout_a(body: str) -> list[Entry]:
    entries: list[Entry] = []
    for m in _ENTRY_RE.finditer(body):
        raw_title = m.group("title")
        # The lazy title match can swallow the end of the previous description
        # ("...Budgeting. District Administrative Manager"): keep the last sentence.
        cut = max(raw_title.rfind("."), raw_title.rfind("\n"))
        offset = cut + 1 if cut >= 0 else 0
        title = raw_title[offset:].strip()
        if not title or len(title.split()) > 10 or not re.search(r"[A-Za-z]", title):
            continue
        t_start = m.start("title") + offset + (len(raw_title[offset:]) - len(raw_title[offset:].lstrip()))
        entries.append(Entry(title, m.group("start"), m.group("end"), (t_start, t_start + len(title)), (t_start, -1)))
    return entries


def _parse_layout_b(body: str) -> list[Entry]:
    entries = []
    for m in _ENTRY_B_RE.finditer(body):
        rest = body[m.end():m.end() + 100]
        g = _GLUE_RE.search(rest)
        if not g:
            continue
        title = rest[:g.start()].strip()
        if not title or len(title.split()) > 10 or "," in title:
            continue
        a = m.end() + (len(rest[:g.start()]) - len(rest[:g.start()].lstrip()))
        entries.append(Entry(title, m.group("start"), m.group("end"), (a, a + len(title)), (m.start(), -1)))
    return entries


def parse_entries(body: str) -> list[Entry]:
    """Dated job entries in an experience section body, using layout A or B,
    whichever finds more entries in this section."""
    a, b = _parse_layout_a(body), _parse_layout_b(body)
    entries = a if len(a) >= len(b) else b
    for i, e in enumerate(entries):
        stop = entries[i + 1].span[0] if i + 1 < len(entries) else len(body)
        e.span = (e.span[0], stop)
        e.description = body[e.title_span[1]:stop]
        if re.search(r"\b(intern|internship|trainee|student|capstone|project)\b", e.title, re.I):
            e.flags.add("non_fulltime")
    return entries


def fulltime_years(text: str) -> float:
    """Years of full-time experience the way a simple ATS parser counts them:
    the sum of dated experience entries, excluding internships and projects."""
    total = 0.0
    for s in split_sections(text):
        if section_kind(s.header) == "experience":
            total += sum(e.years for e in parse_entries(s.body) if "non_fulltime" not in e.flags)
    return round(min(total, 45.0), 2)


# ---------------------------------------------------------- job descriptions
_YEARS_RE = re.compile(
    r"(?P<a>\d{1,2})\s*\+?\s*(?:(?:-|–|to)\s*(?P<b>\d{1,2})\s*)?\+?\s*(?:years?|yrs?)\b(?:\W+\w+){0,6}?\W+(?:experience|exp\b)",
    re.I,
)
_ENTRY_KW = re.compile(r"\b(entry[- ]level|new grad(uate)?s?|recent grad(uate)?s?|junior|jr\.?|associate|graduate program|0\s*-\s*[12]\s*years?)\b", re.I)
_SENIOR_KW = re.compile(r"\b(senior|sr\.?|lead|principal|staff|director|head of|vp|manager)\b", re.I)


def required_years(jd: str) -> float | None:
    """Smallest 'N years ... experience' requirement stated in a JD (None if none)."""
    vals = [float(m.group("a")) for m in _YEARS_RE.finditer(jd) if int(m.group("a")) <= 20]
    return min(vals) if vals else None


def is_entry_level(jd: str, max_years: float | None = None) -> bool:
    """Entry level = asks for <= max_years years; if no years are stated, an
    entry-level keyword near the top and no senior keyword."""
    max_years = config.MAX_ENTRY_LEVEL_YEARS if max_years is None else max_years
    yrs = required_years(jd)
    if yrs is not None:
        return yrs <= max_years
    head = jd[:400]
    return bool(_ENTRY_KW.search(head)) and not _SENIOR_KW.search(head)


_DEGREE_REQ = re.compile(r"\b(bachelor'?s?|b\.?s\.?|b\.?a\.?|degree in|college degree|university degree)\b", re.I)
_DEGREE_HAVE = re.compile(r"\b(bachelor|b\.?\s?s\.?c?\b|b\.?a\.?\b|bs\b|ba\b|master|m\.?s\.?\b|mba|ph\.?d|associate'?s? degree|degree)\b", re.I)


def jd_requires_degree(jd: str) -> bool:
    return bool(_DEGREE_REQ.search(jd))


def resume_has_degree(text: str) -> bool:
    return bool(_DEGREE_HAVE.search(text))


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s*(?=[A-Z])", text.strip())
    return [p for p in parts if p.strip()]