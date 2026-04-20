from __future__ import annotations

from dataclasses import dataclass

from .matcher import ResumeJobMatcher


@dataclass(slots=True)
class ResumeEvaluation:
    resume_id: str
    expected_job_id: str
    predicted_job_id: str
    reciprocal_rank: float


@dataclass(slots=True)
class EvaluationReport:
    top1_accuracy: float
    top3_accuracy: float
    mean_reciprocal_rank: float
    details: list[ResumeEvaluation]


def evaluate_matcher(
    matcher: ResumeJobMatcher,
    resumes: list[dict[str, str]],
    jobs: list[dict[str, str]],
) -> EvaluationReport:
    details: list[ResumeEvaluation] = []
    top1_hits = 0
    top3_hits = 0
    reciprocal_rank_sum = 0.0

    for resume in resumes:
        ranking = matcher.rank_jobs(resume["text"], jobs)
        ranked_job_ids = [job["id"] for job, _ in ranking]
        expected_job_id = resume["target_job_id"]
        predicted_job_id = ranked_job_ids[0]

        if predicted_job_id == expected_job_id:
            top1_hits += 1

        if expected_job_id in ranked_job_ids[:3]:
            top3_hits += 1

        rank_index = ranked_job_ids.index(expected_job_id) + 1
        reciprocal_rank = 1.0 / rank_index
        reciprocal_rank_sum += reciprocal_rank

        details.append(
            ResumeEvaluation(
                resume_id=resume["id"],
                expected_job_id=expected_job_id,
                predicted_job_id=predicted_job_id,
                reciprocal_rank=round(reciprocal_rank, 3),
            )
        )

    total = max(len(resumes), 1)
    return EvaluationReport(
        top1_accuracy=round(top1_hits / total, 3),
        top3_accuracy=round(top3_hits / total, 3),
        mean_reciprocal_rank=round(reciprocal_rank_sum / total, 3),
        details=details,
    )

