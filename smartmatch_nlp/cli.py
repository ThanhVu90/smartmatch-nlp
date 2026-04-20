from __future__ import annotations

import argparse
from pathlib import Path

from .evaluate import evaluate_matcher
from .matcher import MatchResult, ResumeJobMatcher
from .sample_data import get_by_id, load_jobs, load_reference_corpus, load_resumes


def _build_matcher() -> ResumeJobMatcher:
    return ResumeJobMatcher(reference_texts=load_reference_corpus())


def _read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _format_list(values: list[str]) -> str:
    return ", ".join(values) if values else "-"


def print_match_result(
    result: MatchResult,
    resume_label: str,
    job_label: str,
) -> None:
    print("SmartMatch NLP")
    print(f"Resume: {resume_label}")
    print(f"Job: {job_label}")
    print(f"Overall score: {result.score}/100 ({result.label})")
    print()
    print(f"Matched skills : {_format_list(result.breakdown.matched_skills)}")
    print(f"Missing skills : {_format_list(result.breakdown.missing_skills)}")
    print(f"Bonus skills   : {_format_list(result.breakdown.bonus_skills)}")
    print(f"Keywords       : {_format_list(result.breakdown.matched_keywords)}")
    print()
    print("Breakdown")
    print(f"- Skill coverage     : {result.breakdown.skill_coverage}")
    print(f"- Semantic similarity: {result.breakdown.semantic_similarity}")
    print(f"- Keyword coverage   : {result.breakdown.keyword_coverage}")
    print(f"- Seniority alignment: {result.breakdown.seniority_alignment}")


def handle_demo(_: argparse.Namespace) -> None:
    jobs = load_jobs()
    resumes = load_resumes()
    resume = get_by_id(resumes, "resume_nlp")
    job = get_by_id(jobs, "job_nlp")
    matcher = _build_matcher()
    result = matcher.match(resume["text"], job["description"])
    print_match_result(result, resume["candidate_name"], job["title"])


def handle_match(args: argparse.Namespace) -> None:
    jobs = load_jobs()
    resumes = load_resumes()

    if args.resume_file:
        resume_text = _read_text(args.resume_file)
        resume_label = Path(args.resume_file).name
    elif args.resume_id:
        resume = get_by_id(resumes, args.resume_id)
        resume_text = resume["text"]
        resume_label = resume["candidate_name"]
    else:
        raise ValueError("Provide either --resume-file or --resume-id.")

    if args.job_file:
        job_text = _read_text(args.job_file)
        job_label = Path(args.job_file).name
    elif args.job_id:
        job = get_by_id(jobs, args.job_id)
        job_text = job["description"]
        job_label = job["title"]
    else:
        raise ValueError("Provide either --job-file or --job-id.")

    matcher = _build_matcher()
    result = matcher.match(resume_text, job_text)
    print_match_result(result, resume_label, job_label)


def handle_rank(args: argparse.Namespace) -> None:
    jobs = load_jobs()
    resumes = load_resumes()

    if args.resume_file:
        resume_text = _read_text(args.resume_file)
        resume_label = Path(args.resume_file).name
    elif args.resume_id:
        resume = get_by_id(resumes, args.resume_id)
        resume_text = resume["text"]
        resume_label = resume["candidate_name"]
    else:
        raise ValueError("Provide either --resume-file or --resume-id.")

    matcher = _build_matcher()
    rankings = matcher.rank_jobs(resume_text, jobs)

    print("SmartMatch NLP Rankings")
    print(f"Resume: {resume_label}")
    print()
    for index, (job, result) in enumerate(rankings[: args.top_k], start=1):
        print(f"{index}. {job['title']} - {result.score}/100 ({result.label})")


def handle_evaluate(_: argparse.Namespace) -> None:
    matcher = _build_matcher()
    report = evaluate_matcher(matcher, load_resumes(), load_jobs())

    print("SmartMatch NLP Evaluation")
    print(f"Top-1 Accuracy : {report.top1_accuracy}")
    print(f"Top-3 Accuracy : {report.top3_accuracy}")
    print(f"MRR            : {report.mean_reciprocal_rank}")
    print()
    print("Per-resume results")
    for detail in report.details:
        print(
            f"- {detail.resume_id}: expected={detail.expected_job_id}, "
            f"predicted={detail.predicted_job_id}, rr={detail.reciprocal_rank}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Explainable NLP resume-to-job matcher.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser("demo", help="Run the built-in NLP engineer demo.")
    demo_parser.set_defaults(func=handle_demo)

    match_parser = subparsers.add_parser("match", help="Match a resume against a job description.")
    match_parser.add_argument("--resume-file", type=str, help="Path to a resume text file.")
    match_parser.add_argument("--resume-id", type=str, help="Sample resume id from data/resumes.json.")
    match_parser.add_argument("--job-file", type=str, help="Path to a job description text file.")
    match_parser.add_argument("--job-id", type=str, help="Sample job id from data/jobs.json.")
    match_parser.set_defaults(func=handle_match)

    rank_parser = subparsers.add_parser("rank", help="Rank a resume against all sample jobs.")
    rank_parser.add_argument("--resume-file", type=str, help="Path to a resume text file.")
    rank_parser.add_argument("--resume-id", type=str, help="Sample resume id from data/resumes.json.")
    rank_parser.add_argument("--top-k", type=int, default=3, help="Number of jobs to display.")
    rank_parser.set_defaults(func=handle_rank)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate the sample benchmark.")
    evaluate_parser.set_defaults(func=handle_evaluate)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

