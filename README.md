# SmartMatch NLP

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Domain](https://img.shields.io/badge/Domain-NLP-teal)
![Approach](https://img.shields.io/badge/Approach-Explainable%20Matching-1f6feb)
![Tests](https://img.shields.io/badge/Tests-3%20passing-brightgreen)
![License](https://img.shields.io/badge/License-MIT-black)

`SmartMatch NLP` is an explainable resume-to-job matching project built for portfolio and CV usage.
It scores how well a resume fits a job description using a lightweight NLP pipeline:

- text normalization
- skill extraction from a curated taxonomy
- custom TF-IDF vectorization
- keyword coverage scoring
- seniority alignment
- transparent match explanations

This project is intentionally designed to look strong on a junior-to-mid ML/NLP resume: it solves a real business problem, has a clean codebase, includes evaluation, and provides outputs that are easy to demo in interviews.

## Recruiter Snapshot

- Business problem: automate first-pass resume screening against job descriptions
- What I built: an explainable NLP pipeline for skill extraction, ranking, and fit scoring
- Technical signal: custom TF-IDF, taxonomy-based extraction, CLI tooling, benchmark evaluation, unit tests
- Evidence: sample benchmark reaches `Top-1 Accuracy = 1.0`, `Top-3 Accuracy = 1.0`, `MRR = 1.0`

## Results Snapshot

| Area | Evidence |
|---|---|
| Matching quality | `76.6/100` on the built-in NLP engineer demo |
| Retrieval quality | `Top-1 = 1.0`, `Top-3 = 1.0`, `MRR = 1.0` on the curated sample benchmark |
| Engineering quality | modular package structure, CLI commands, sample dataset, automated tests |
| Explainability | matched skills, missing skills, bonus skills, keyword overlap, seniority alignment |

## Tech Stack

- Python 3.10
- NLP preprocessing and taxonomy-based skill extraction
- Custom TF-IDF vectorization and cosine similarity
- CLI tooling with `argparse`
- Unit testing with Python `unittest`
- JSON-based benchmark dataset

## Skills Demonstrated

- NLP pipeline design for a real business problem
- Information extraction from free-text resumes and job descriptions
- Ranking and explainable scoring instead of black-box output
- Evaluation workflow with Top-1, Top-3, and MRR
- Clean project structuring for portfolio presentation

## Business Problem

Recruiters and hiring teams often need a fast first-pass screening layer to:

- rank candidate resumes against a job description
- identify matched and missing skills
- explain why a candidate is or is not a fit

SmartMatch NLP focuses on explainability rather than black-box scoring, which makes it easier to discuss during interviews.

## Features

- Match a resume to a job description with a score from `0-100`
- Extract technical skills such as `Python`, `Transformers`, `SQL`, `Docker`, `FastAPI`, `AWS`
- Highlight `matched skills`, `missing skills`, and `bonus skills`
- Rank one resume against multiple jobs
- Evaluate retrieval quality on a curated benchmark dataset
- Run entirely with the Python standard library

## Architecture

```mermaid
flowchart LR
    A["Resume Text"] --> B["Normalize Text"]
    C["Job Description"] --> B
    B --> D["Skill Extraction"]
    B --> E["TF-IDF Vectorization"]
    E --> F["Semantic Similarity"]
    D --> G["Skill Coverage"]
    B --> H["Keyword Coverage"]
    B --> I["Seniority Alignment"]
    F --> J["Weighted Match Score"]
    G --> J
    H --> J
    I --> J
    J --> K["Explainable Output"]
```

## Project Structure

```text
.
|-- data/
|   |-- jobs.json
|   |-- resumes.json
|   `-- skill_taxonomy.json
|-- docs/
|   `-- CV_BULLETS.md
|-- examples/
|   |-- job_description.txt
|   `-- resume.txt
|-- smartmatch_nlp/
|   |-- cli.py
|   |-- evaluate.py
|   |-- matcher.py
|   |-- sample_data.py
|   |-- skill_extractor.py
|   |-- text_utils.py
|   `-- vectorizer.py
|-- tests/
|   `-- test_matcher.py
`-- pyproject.toml
```

## Quick Start

Run the built-in demo:

```bash
python -m smartmatch_nlp.cli demo
```

Match your own files:

```bash
python -m smartmatch_nlp.cli match --resume-file examples/resume.txt --job-file examples/job_description.txt
```

Rank one resume against all sample jobs:

```bash
python -m smartmatch_nlp.cli rank --resume-id resume_nlp
```

Evaluate the benchmark dataset:

```bash
python -m smartmatch_nlp.cli evaluate
```

Run tests:

```bash
python -m unittest discover -s tests -v
```

## Example Output

```text
SmartMatch NLP
Resume: Linh Nguyen
Job: NLP Engineer
Overall score: 76.6/100 (Strong match)

Matched skills : Docker, FastAPI, Machine Learning, NLP, PyTorch, Python, Transformers, spaCy
Missing skills : MLflow
Bonus skills   : Streamlit
Keywords       : nlp
```

## Interview Talking Points

- Why explainability matters in recruiter tooling and screening workflows
- Why taxonomy-based skill extraction is useful before moving to embedding-based retrieval
- How weighted scoring combines semantic similarity, skill coverage, keyword coverage, and seniority alignment
- How to extend this project into a deployable `FastAPI` service or recruiter-facing dashboard

## What Makes This CV-Worthy

- Real hiring use case with direct business value
- Explainable scoring instead of opaque predictions
- Clean module separation for preprocessing, extraction, ranking, and evaluation
- Benchmark-driven validation through Top-1, Top-3, and MRR metrics
- Easy to extend into a web app, REST API, or embedding-based retrieval system

## Recruiter Notes

- Business use case: recruiter screening and candidate ranking
- Core capability: match resumes to job descriptions with interpretable scoring
- Engineering signal: modular Python package, benchmark evaluation, CLI, tests
- Extension path: embeddings, FastAPI deployment, Streamlit dashboard

## Suggested Next Upgrades

- Add sentence embeddings for stronger semantic retrieval
- Wrap the matcher in `FastAPI` and deploy it as an API
- Build a `Streamlit` dashboard for recruiters
- Export explanations as JSON for downstream analytics

## CV Copy

Ready-to-paste bullets are available in [docs/CV_BULLETS.md](docs/CV_BULLETS.md).

## License

This project is released under the [MIT License](LICENSE).
