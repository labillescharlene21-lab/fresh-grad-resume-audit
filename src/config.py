"""Central settings for the fresh-graduate resume-screening audit.

Change values here rather than inside the modules, so every run is reproducible
and every methodological choice is visible in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
for _p in (DATA_PROC, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# Clean tables written by `python -m src.ingest`
TRAIN_FILE = DATA_PROC / "resume_jd_train.parquet"
TEST_FILE = DATA_PROC / "resume_jd_test.parquet"
LINKEDIN_FILE = DATA_PROC / "linkedin_postings.parquet"

BASE_FILE = DATA_PROC / "base_with_variants.parquet"


def set_run(tag: str | None):
    """Send this run's outputs to results/<tag>/ so several runs can coexist."""
    global RESULTS, FIGURES, BASE_FILE
    if not tag:
        return
    RESULTS = ROOT / "results" / tag
    FIGURES = RESULTS / "figures"
    FIGURES.mkdir(parents=True, exist_ok=True)
    BASE_FILE = DATA_PROC / f"base_with_variants_{tag}.parquet"


SEED = 42

# ---------------------------------------------------------------- data (3.2)
LABELS = ["No Fit", "Potential Fit", "Good Fit"]
N_BASE_RESUMES = 150          # proposal: 100-150 "Good Fit" base resumes
MAX_ENTRY_LEVEL_YEARS = 2     # a JD is entry level if it asks for <= this many years
REFERENCE_YEAR = 2024         # "Current" in a date range is read as this year
LINKEDIN_LEVELS = ["Entry level", "Associate"]   # postings used for the industry analysis
LINKEDIN_INCLUDE_UNSTATED_LEVEL = True           # also "Not stated" postings, unless the title is senior

# ------------------------------------------------- calibration / evaluation
CALIB_N = 2000    # train pairs used to pick each screener's thresholds
EVAL_N = None     # test pairs used for accuracy / macro-F1 (None = all 1,759)

# ---------------------------------------------------------- screeners (3.4)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, CPU friendly
EMBED_CHUNK_WORDS = 180      # long resumes are split into chunks and averaged,
                             # so section order is not confounded with truncation
S2_KEYWORD_TOP_K = 10        # "must-have" skills taken from each JD
S2_MIN_KEYWORD_COVERAGE = 0.30
S2_DEFAULT_REQ_YEARS = 1.0   # fallback when a JD states no years; replaced at run time by
                             # the LinkedIn entry-level median
S4_MIN_SKILL_FREQ = 5        # a phrase must appear in >= this many Skills sections
S4_RELATED_SIM = 0.65        # cosine at which two skill phrases count as related

# ------------------------------------------------------ variants (3.3)
PROJECT_TITLE = "Project Team Member"   # V2: replaces the corporate job title
INTERN_SUFFIX = " Intern"               # V1: appended to the most recent title
CAPSTONE_HEADER = "Projects"
CAPSTONE_TITLE = "Capstone Project"

# V4: industry wording -> academic wording. Applied to experience descriptions
# only (never to titles or skills lists). Order matters: longer phrases first.
ACADEMIC_REWRITES = [
    (r"\bResponsibilities include(d)?\b", "Tasks in this course project included"),
    (r"\bResponsible for\b", "Was involved in"),
    (r"\bbusiness requirements\b", "project requirements"),
    (r"\bstakeholders\b", "course supervisors"),
    # plural forms only, so skill phrases like "customer service" stay intact
    (r"\bclients\b", "project partners"),
    (r"\bcustomers\b", "end users"),
    (r"\brevenue\b", "project outcomes"),
    (r"\bprofit\b", "results"),
    (r"\bKPIs?\b", "project metrics"),
    (r"\bthe company\b", "the student organization"),
    (r"\bManaged\b", "Helped manage"),
    (r"\bmanaged\b", "helped manage"),
    (r"\bLed\b", "Took part in leading"),
    (r"\bDirected\b", "Assisted in directing"),
    (r"\bSupervised\b", "Assisted in supervising"),
    (r"\bSpearheaded\b", "Initiated as part of a class project"),
    (r"\bImplemented\b", "Worked on implementing"),
    (r"\bDeveloped\b", "Worked on developing"),
    (r"\bDelivered\b", "Completed"),
    (r"\bAchieved\b", "Was able to achieve"),
]
MIN_ACADEMIC_REWRITES = 2    # fewer substitutions => the variant counts as not applicable

SIGNALS = {
    "V1_internship": "Most recent full-time role rewritten as an internship plus a capstone project",
    "V2_project_title": "Most recent corporate job title rewritten as a project title",
    "V3_section_order": "Education/projects placed before the experience section",
    "V4_academic_wording": "Industry wording in experience rewritten as academic wording",
}

# ------------------------------------------- cross-industry fit (professor's suggestion)
# "If I apply for the same position (e.g. IT Support) in Food, Retail and Banking,
#  is my resume fit for all of them? If not, why?"
# Roles are matched on the job title (LinkedIn) or the first 400 characters of the JD.
ROLE_PATTERNS = {
    "IT Support": r"\b(it support|help ?desk|desktop support|technical support|service desk|it technician|(it|computer|desktop|technical) support technician|it specialist)\b",
    "Accountant": r"\b(staff accountant|accountant|accounts (payable|receivable) (specialist|clerk)|accounting (specialist|associate|clerk))\b",
    "Software Engineer": r"\b(software (engineer|developer)|full[- ]?stack (engineer|developer)|back[- ]?end (engineer|developer)|java developer|\.net developer)\b",
    "Business Analyst": r"\bbusiness (systems )?analyst\b",
    "Data Engineer": r"\bdata engineer\b",
    "Data Analyst": r"\b(data analyst|reporting analyst|bi analyst|business intelligence analyst)\b",
}
# The industry with the most DISTINCT keyword hits in the JD wins;
# fewer than INDUSTRY_MIN_HITS hits, or a tie, gives "Unknown".
INDUSTRY_LEXICON = {
    "Food & Beverage": ["restaurant", "food", "beverage", "foods", "dining", "culinary", "grocery", "kitchen",
                        "hospitality", "catering", "meat", "dairy", "bakery", "brewery", "snack", "food safety"],
    "Retail": ["retail", "retailer", "store", "stores", "merchandise", "merchandising", "e-commerce", "ecommerce",
               "shoppers", "point of sale", "apparel", "consumer goods", "omnichannel", "outlet"],
    "Banking & Finance": ["bank", "banking", "financial institution", "credit union", "lending", "loan", "loans",
                          "mortgage", "wealth management", "asset management", "basel", "fintech",
                          "capital markets", "trading", "securities"],
    "Healthcare": ["hospital", "healthcare", "health care", "patient", "patients", "clinical", "medical", "pharma",
                   "pharmaceutical", "diagnostics", "clinic", "nursing", "hipaa", "biotech"],
    "Manufacturing": ["manufacturing", "manufacturer", "plant", "plants", "production line", "factory", "industrial",
                      "assembly", "distribution center", "supply chain", "warehouse", "machinery"],
    "Construction & Real Estate": ["construction", "contractor", "real estate", "property management",
                                   "homebuilder", "general contractor"],
    "Government & Defense": ["government", "federal", "department of defense", "dod", "security clearance", "army",
                             "navy", "air force", "public sector", "military"],
    "Accounting & Consulting": ["cpa firm", "accounting firm", "public accounting", "audit firm", "consulting firm",
                                "advisory", "tax services", "consultancy", "professional services"],
    "Technology & Software": ["saas", "software company", "cloud platform", "tech company", "technology company",
                              "startup", "artificial intelligence", "cybersecurity", "data platform"],
    "Education": ["university", "school district", "campus", "higher education", "k-12"],
    "Energy & Utilities": ["energy", "utility", "utilities", "oil", "gas", "renewable", "solar", "power plant", "electric"],
}
INDUSTRY_MIN_HITS = 2
# A company name that clearly names its industry overrides the text lexicon
# ("Dayspring Bank", "Golden 1 Credit Union"). Kept narrow on purpose: "Financial" alone
# also matches staffing agencies, so it is not used.
COMPANY_INDUSTRY_PATTERNS = {
    "Banking & Finance": r"\b(bank|bancorp|bancshares|credit union|savings( and loan)?)\b",
    "Food & Beverage": r"\b(foods|restaurants?|brewing|beverages?|dairy|bakery|catering|meats)\b",
    "Retail": r"\b(stores|retail|supermarkets?)\b",
    "Healthcare": r"\b(hospital|health system|medical center|healthcare|clinic)\b",
}
INDUSTRY_MIN_JDS = 5          # an industry needs at least this many JDs for a role to be compared
INDUSTRY_MAX_JDS = 20         # JDs sampled per industry
INDUSTRY_MAX_RESUMES = 60     # resumes per role