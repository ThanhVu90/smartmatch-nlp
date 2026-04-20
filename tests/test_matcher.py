from __future__ import annotations

import unittest

from smartmatch_nlp.evaluate import evaluate_matcher
from smartmatch_nlp.matcher import ResumeJobMatcher
from smartmatch_nlp.sample_data import get_by_id, load_jobs, load_reference_corpus, load_resumes


class ResumeJobMatcherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.jobs = load_jobs()
        cls.resumes = load_resumes()
        cls.matcher = ResumeJobMatcher(reference_texts=load_reference_corpus())

    def test_relevant_job_scores_higher_than_irrelevant_job(self) -> None:
        resume = get_by_id(self.resumes, "resume_nlp")
        nlp_job = get_by_id(self.jobs, "job_nlp")
        analyst_job = get_by_id(self.jobs, "job_analyst")

        nlp_score = self.matcher.match(resume["text"], nlp_job["description"]).score
        analyst_score = self.matcher.match(resume["text"], analyst_job["description"]).score

        self.assertGreater(nlp_score, analyst_score)

    def test_missing_skills_are_reported(self) -> None:
        resume = get_by_id(self.resumes, "resume_nlp")
        nlp_job = get_by_id(self.jobs, "job_nlp")
        result = self.matcher.match(resume["text"], nlp_job["description"])

        self.assertIn("MLflow", result.breakdown.missing_skills)
        self.assertIn("Python", result.breakdown.matched_skills)

    def test_curated_dataset_retrieval_quality_is_high(self) -> None:
        report = evaluate_matcher(self.matcher, self.resumes, self.jobs)

        self.assertGreaterEqual(report.top1_accuracy, 0.8)
        self.assertGreaterEqual(report.top3_accuracy, 1.0)


if __name__ == "__main__":
    unittest.main()
