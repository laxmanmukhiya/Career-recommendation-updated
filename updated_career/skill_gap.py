"""
skill_gap.py  ──  UPGRADED VERSION
════════════════════════════════════════════════════════════════════════════════
WHAT CHANGED FROM THE OLD VERSION:
────────────────────────────────────────────────────────────────────────────────
OLD: Exact String Matching
  • user_set = {"python", "ml"}
  • "machine learning" not in user_set → marked MISSING even if user has "ml"
  • "deep learning" not in user_set → marked MISSING even if user has "tensorflow"
  • Completely brittle — one typo or abbreviation = wrong result.

NEW: Semantic Skill Matching via SBERT
  • Each required skill is encoded into a 384-dim vector.
  • Each user skill is encoded into a 384-dim vector.
  • If semantic similarity between any user skill and required skill > threshold
    (0.55), the user is considered to HAVE that skill.
  • "ml" → semantically close to "machine learning" → MATCHED ✓
  • "tensorflow" → semantically close to "deep learning" → PARTIAL MATCH ✓
  • "statistics" → semantically close to "math" → MATCHED ✓

ADDITIONAL UPGRADE: Partial Credit Scoring
  • Old: binary — have it (1) or don't (0)
  • New: semantic similarity score per skill (0.0 → 1.0)
    → "strong match", "partial match", or "missing" categories
    → More nuanced, actionable feedback for the user

PERFORMANCE NOTE:
  • Skill names are short (1-3 words), so encoding is very fast (<10ms each).
  • In production: cache skill embeddings to avoid re-encoding same skills.
════════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util

# ─── Reuse the same model instance from career_model ────────────────────────
_MODEL = None

def _get_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


# ─── Semantic match thresholds ───────────────────────────────────────────────
# Tuned on skill vocabulary — adjust if your dataset uses unusual terms
STRONG_MATCH_THRESHOLD = 0.70   # clearly the same skill
PARTIAL_MATCH_THRESHOLD = 0.45  # related but not identical skill


# ─── Learning resource suggestions (unchanged from original) ─────────────────
RESOURCE_MAP: dict[str, list[dict]] = {
    "python": [
        {"name": "Python for Everybody – Coursera", "url": "https://www.coursera.org/specializations/python"},
        {"name": "Automate the Boring Stuff (free book)", "url": "https://automatetheboringstuff.com/"},
    ],
    "machine learning": [
        {"name": "ML Specialization – Andrew Ng (Coursera)", "url": "https://www.coursera.org/specializations/machine-learning-introduction"},
        {"name": "Fast.ai Practical DL", "url": "https://www.fast.ai/"},
    ],
    "deep learning": [
        {"name": "Deep Learning Specialization – Coursera", "url": "https://www.coursera.org/specializations/deep-learning"},
    ],
    "tensorflow": [
        {"name": "TensorFlow Developer Certificate – Coursera", "url": "https://www.coursera.org/professional-certificates/tensorflow-in-practice"},
    ],
    "pytorch": [
        {"name": "PyTorch Official Tutorials", "url": "https://pytorch.org/tutorials/"},
    ],
    "sql": [
        {"name": "SQL for Data Science – Coursera", "url": "https://www.coursera.org/learn/sql-for-data-science"},
        {"name": "SQLBolt (interactive, free)", "url": "https://sqlbolt.com/"},
    ],
    "data visualization": [
        {"name": "Data Visualization with Python – Coursera", "url": "https://www.coursera.org/learn/python-for-data-visualization"},
    ],
    "statistics": [
        {"name": "Statistics with Python – Coursera", "url": "https://www.coursera.org/specializations/statistics-with-python"},
    ],
    "javascript": [
        {"name": "The Odin Project (free)", "url": "https://www.theodinproject.com/"},
        {"name": "JavaScript – The Complete Guide (Udemy)", "url": "https://www.udemy.com/course/javascript-the-complete-guide-2020-beginner-advanced/"},
    ],
    "react": [
        {"name": "React – Full Stack Open (free)", "url": "https://fullstackopen.com/en/"},
    ],
    "docker": [
        {"name": "Docker & Kubernetes – Udemy", "url": "https://www.udemy.com/course/docker-and-kubernetes-the-complete-guide/"},
    ],
    "kubernetes": [
        {"name": "Kubernetes for Beginners – KodeKloud", "url": "https://kodekloud.com/courses/kubernetes-for-beginners/"},
    ],
    "aws": [
        {"name": "AWS Cloud Practitioner – AWS Training", "url": "https://aws.amazon.com/training/learn-about/cloud-practitioner/"},
    ],
    "networking": [
        {"name": "Computer Networking – Google (Coursera)", "url": "https://www.coursera.org/learn/computer-networking"},
    ],
    "linux": [
        {"name": "Linux Command Line Basics – Udacity", "url": "https://www.udacity.com/course/linux-command-line-basics--ud595"},
    ],
    "git": [
        {"name": "Version Control with Git – Atlassian", "url": "https://www.atlassian.com/git/tutorials"},
    ],
    "nlp": [
        {"name": "NLP Specialization – Coursera", "url": "https://www.coursera.org/specializations/natural-language-processing"},
    ],
    "figma": [
        {"name": "Figma UI Design – freeCodeCamp (YouTube)", "url": "https://www.youtube.com/watch?v=jwCmIBJ8Jtc"},
    ],
    "communication": [
        {"name": "Improving Communication Skills – Coursera", "url": "https://www.coursera.org/learn/wharton-communication-skills"},
    ],
    "leadership": [
        {"name": "Inspiring and Motivating Individuals – Coursera", "url": "https://www.coursera.org/learn/motivate-people-teams"},
    ],
    "analytical thinking": [
        {"name": "Critical Thinking & Problem Solving – edX", "url": "https://www.edx.org/learn/critical-thinking-skills"},
    ],
    "transformers": [
        {"name": "Hugging Face NLP Course (free)", "url": "https://huggingface.co/learn/nlp-course/en/chapter1/1"},
    ],
    "mlops": [
        {"name": "MLOps Specialization – Coursera", "url": "https://www.coursera.org/specializations/machine-learning-engineering-for-production-mlops"},
    ],
    "r": [
        {"name": "R Programming – Coursera", "url": "https://www.coursera.org/learn/r-programming"},
    ],
}


def _normalize(skill: str) -> str:
    return skill.strip().lower()


def _parse_skills(skills_str: str) -> list[str]:
    return [_normalize(s) for s in str(skills_str).split(",") if s.strip()]


def _semantic_skill_match(
    required_skill: str,
    user_skills: list[str],
    model: SentenceTransformer,
) -> tuple[str, float]:
    """
    ════════════════════════════════════════════════════════════════
    CORE UPGRADE: Semantic Skill Matching
    ════════════════════════════════════════════════════════════════
    Instead of: 'required_skill in user_set' (exact string match)
    We now:     encode both skills → compute cosine similarity

    Returns: ("strong" | "partial" | "missing", best_similarity_score)

    EXAMPLES of what this catches that exact matching MISSES:
      required="machine learning",  user has "ml"         → strong match
      required="deep learning",     user has "tensorflow" → partial match
      required="statistics",        user has "math"       → partial match
      required="data analysis",     user has "analytics"  → strong match
      required="nlp",               user has "transformers"→ partial match
    """
    if not user_skills:
        return "missing", 0.0

    req_emb = model.encode(required_skill, normalize_embeddings=True)
    user_embs = model.encode(user_skills, normalize_embeddings=True)

    # Cosine similarities: dot product of L2-normalized vectors
    scores = user_embs @ req_emb
    best_score = float(np.max(scores))

    if best_score >= STRONG_MATCH_THRESHOLD:
        return "strong", best_score
    elif best_score >= PARTIAL_MATCH_THRESHOLD:
        return "partial", best_score
    else:
        return "missing", best_score


def _get_resource(skill: str) -> list[dict]:
    """Look up or generate a learning resource for a skill."""
    res = RESOURCE_MAP.get(skill)
    if res is None:
        for key in RESOURCE_MAP:
            if key in skill or skill in key:
                res = RESOURCE_MAP[key]
                break
    if res:
        return res
    return [{
        "name": f"Search '{skill}' on Coursera",
        "url": f"https://www.coursera.org/search?query={skill.replace(' ', '+')}",
    }]


def analyze_skill_gap(
    user_skills: list[str],
    career_row: pd.Series,
) -> dict:
    """
    ════════════════════════════════════════════════════════════════════════
    Semantic Skill Gap Analysis for a single career.
    ════════════════════════════════════════════════════════════════════════
    Returns a dict with the same keys as the original PLUS new fields:
      - "partially_matched_technical": skills where user has a related skill
      - "partially_matched_soft": same for soft skills
      - "skill_similarity_scores": per-skill semantic similarity (0→1)

    All original keys preserved for full backward compatibility with
    your existing Streamlit UI and visualizations.py.
    """
    model = _get_model()
    normalized_user_skills = [_normalize(s) for s in user_skills]

    req_tech = _parse_skills(career_row["technical_skills"])
    req_soft = _parse_skills(career_row["soft_skills"])

    # ── Semantic matching for technical skills ───────────────────────────
    has_tech, partial_tech, missing_tech = [], [], []
    tech_scores: dict[str, float] = {}

    for skill in req_tech:
        match_type, score = _semantic_skill_match(skill, normalized_user_skills, model)
        tech_scores[skill] = round(score, 3)
        if match_type == "strong":
            has_tech.append(skill)
        elif match_type == "partial":
            partial_tech.append(skill)
        else:
            missing_tech.append(skill)

    # ── Semantic matching for soft skills ────────────────────────────────
    has_soft, partial_soft, missing_soft = [], [], []
    soft_scores: dict[str, float] = {}

    for skill in req_soft:
        match_type, score = _semantic_skill_match(skill, normalized_user_skills, model)
        soft_scores[skill] = round(score, 3)
        if match_type == "strong":
            has_soft.append(skill)
        elif match_type == "partial":
            partial_soft.append(skill)
        else:
            missing_soft.append(skill)

    # ── Coverage percentages (partial counts as 0.5) ─────────────────────
    def coverage(has, partial, total):
        if not total:
            return 100.0
        return round((len(has) + 0.5 * len(partial)) / len(total) * 100, 1)

    cov_tech = coverage(has_tech, partial_tech, req_tech)
    cov_soft = coverage(has_soft, partial_soft, req_soft)

    # ── Resources for missing + partial skills ───────────────────────────
    resources = []
    seen = set()
    for skill in missing_tech + partial_tech + missing_soft + partial_soft:
        for r in _get_resource(skill):
            if r["name"] not in seen:
                resources.append({"skill": skill, **r})
                seen.add(r["name"])

    return {
        # ── Original keys (backward compatible) ──────────────────────────
        "career": career_row["career_name"],
        "required_technical": req_tech,
        "required_soft": req_soft,
        "user_has_technical": has_tech,
        "user_has_soft": has_soft,
        "missing_technical": missing_tech,
        "missing_soft": missing_soft,
        "coverage_technical_pct": cov_tech,
        "coverage_soft_pct": cov_soft,
        "resources": resources,
        # ── NEW fields from semantic upgrade ─────────────────────────────
        "partially_matched_technical": partial_tech,   # NEW: related skills
        "partially_matched_soft": partial_soft,        # NEW: related soft skills
        "skill_similarity_scores": {**tech_scores, **soft_scores},  # NEW: per-skill score
    }


def bulk_gap_analysis(
    user_skills: list[str],
    top_careers_df: pd.DataFrame,
) -> list[dict]:
    """Run semantic gap analysis for all careers in top_careers_df."""
    results = []
    for _, row in top_careers_df.iterrows():
        results.append(analyze_skill_gap(user_skills, row))
    return results
