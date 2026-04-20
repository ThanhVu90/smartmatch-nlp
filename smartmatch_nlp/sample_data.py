from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def _load_json(filename: str) -> Any:
    path = DATA_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def load_skill_taxonomy() -> list[dict[str, Any]]:
    return _load_json("skill_taxonomy.json")


def load_jobs() -> list[dict[str, Any]]:
    return _load_json("jobs.json")


def load_resumes() -> list[dict[str, Any]]:
    return _load_json("resumes.json")


def load_reference_corpus() -> list[str]:
    resumes = load_resumes()
    jobs = load_jobs()
    return [resume["text"] for resume in resumes] + [job["description"] for job in jobs]


def get_by_id(records: list[dict[str, Any]], record_id: str) -> dict[str, Any]:
    for record in records:
        if record["id"] == record_id:
            return record
    raise KeyError(f"Unknown record id: {record_id}")

