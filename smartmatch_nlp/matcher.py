from __future__ import annotations

from dataclasses import dataclass

from .skill_extractor import SkillExtractor
from .text_utils import term_frequency
from .vectorizer import SimpleTfidfVectorizer, cosine_similarity

SENIORITY_LEVELS = {
    "intern": 0,
    "junior": 1,
    "mid": 2,
    "senior": 3,
    "lead": 4,
    "staff": 5,
}


@dataclass(slots=True)
class MatchBreakdown:
    semantic_similarity: float
    skill_coverage: float
    keyword_coverage: float
    seniority_alignment: float
    matched_skills: list[str]
    missing_skills: list[str]
    bonus_skills: list[str]
    matched_keywords: list[str]


@dataclass(slots=True)
class MatchResult:
    score: float
    label: str
    breakdown: MatchBreakdown


def detect_seniority(text: str) -> str | None:
    normalized_terms = set(term_frequency(text, max_ngram=1))
    for seniority in ("staff", "lead", "senior", "mid", "junior", "intern"):
        if seniority in normalized_terms:
            return seniority
    return None


def seniority_alignment_score(resume_text: str, job_text: str) -> float:
    resume_level = detect_seniority(resume_text)
    job_level = detect_seniority(job_text)

    if not resume_level or not job_level:
        return 0.6

    difference = SENIORITY_LEVELS[resume_level] - SENIORITY_LEVELS[job_level]
    if difference == 0:
        return 1.0
    if difference == 1:
        return 0.9
    if difference == -1:
        return 0.8
    if difference > 1:
        return 0.75
    return 0.45


def score_label(score: float) -> str:
    if score >= 75:
        return "Strong match"
    if score >= 60:
        return "Good match"
    if score >= 40:
        return "Borderline match"
    return "Weak match"


class ResumeJobMatcher:
    def __init__(
        self,
        extractor: SkillExtractor | None = None,
        reference_texts: list[str] | None = None,
    ) -> None:
        self.extractor = extractor or SkillExtractor.from_file()
        self.reference_texts = reference_texts or []

    def _vectorizer_for(self, *texts: str) -> SimpleTfidfVectorizer:
        vectorizer = SimpleTfidfVectorizer(max_ngram=2)
        vectorizer.fit(self.reference_texts + list(texts))
        return vectorizer

    def match(self, resume_text: str, job_text: str) -> MatchResult:
        vectorizer = self._vectorizer_for(resume_text, job_text)
        resume_vector = vectorizer.transform_one(resume_text)
        job_vector = vectorizer.transform_one(job_text)

        resume_skills = set(self.extractor.extract(resume_text))
        job_skills = set(self.extractor.extract(job_text))
        matched_skills = sorted(resume_skills & job_skills)
        missing_skills = sorted(job_skills - resume_skills)
        bonus_skills = sorted(resume_skills - job_skills)

        skill_coverage = (
            len(matched_skills) / len(job_skills) if job_skills else cosine_similarity(resume_vector, job_vector)
        )

        semantic_similarity = cosine_similarity(resume_vector, job_vector)
        semantic_signal = min(1.0, semantic_similarity * 3.0)

        resume_terms = set(term_frequency(resume_text, max_ngram=1))
        job_keywords = vectorizer.top_keywords(job_text, top_k=10, single_terms_only=True)
        matched_keywords = [term for term in job_keywords if term in resume_terms]
        keyword_coverage = len(matched_keywords) / len(job_keywords) if job_keywords else 0.0

        seniority_alignment = seniority_alignment_score(resume_text, job_text)
        weighted_score = 100 * (
            0.75 * skill_coverage
            + 0.1 * semantic_signal
            + 0.1 * keyword_coverage
            + 0.05 * seniority_alignment
        )

        result = MatchResult(
            score=round(weighted_score, 1),
            label=score_label(weighted_score),
            breakdown=MatchBreakdown(
                semantic_similarity=round(semantic_similarity, 3),
                skill_coverage=round(skill_coverage, 3),
                keyword_coverage=round(keyword_coverage, 3),
                seniority_alignment=round(seniority_alignment, 3),
                matched_skills=matched_skills,
                missing_skills=missing_skills,
                bonus_skills=bonus_skills,
                matched_keywords=matched_keywords,
            ),
        )
        return result

    def rank_jobs(self, resume_text: str, jobs: list[dict[str, str]]) -> list[tuple[dict[str, str], MatchResult]]:
        rankings = [(job, self.match(resume_text, job["description"])) for job in jobs]
        return sorted(rankings, key=lambda pair: pair[1].score, reverse=True)
