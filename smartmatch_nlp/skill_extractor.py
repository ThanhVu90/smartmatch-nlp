from __future__ import annotations

import re
from pathlib import Path

from .sample_data import DATA_DIR, load_skill_taxonomy
from .text_utils import normalize_text

DEFAULT_TAXONOMY_PATH = DATA_DIR / "skill_taxonomy.json"


class SkillExtractor:
    def __init__(self, taxonomy: list[dict[str, object]]) -> None:
        self.taxonomy = taxonomy
        self.patterns: list[tuple[str, re.Pattern[str]]] = []

        for item in taxonomy:
            canonical_name = str(item["name"])
            aliases = [canonical_name] + [str(alias) for alias in item.get("aliases", [])]
            for alias in aliases:
                normalized_alias = normalize_text(alias)
                if not normalized_alias:
                    continue
                pattern = re.compile(
                    rf"(?<![a-z0-9]){re.escape(normalized_alias)}(?![a-z0-9])"
                )
                self.patterns.append((canonical_name, pattern))

    @classmethod
    def from_file(cls, path: Path | str = DEFAULT_TAXONOMY_PATH) -> "SkillExtractor":
        taxonomy = load_skill_taxonomy() if Path(path) == DEFAULT_TAXONOMY_PATH else []
        if not taxonomy:
            taxonomy = __import__("json").loads(Path(path).read_text(encoding="utf-8"))
        return cls(taxonomy)

    def extract(self, text: str) -> list[str]:
        normalized_text = normalize_text(text)
        matched_names: list[str] = []
        seen = set()

        for canonical_name, pattern in self.patterns:
            if canonical_name in seen:
                continue
            if pattern.search(normalized_text):
                matched_names.append(canonical_name)
                seen.add(canonical_name)

        return matched_names

