"""Progressive disclosure skill loader indexing SKILL.md frontmatter."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

from app.core.logging import get_logger

logger = get_logger(__name__)


class SkillMetadata(BaseModel):
    """Lightweight frontmatter metadata kept in memory for skill routing."""

    name: str
    description: str
    triggers: list[str] = Field(default_factory=list)
    version: str = "1.0"
    path: str


class LoadedSkill(BaseModel):
    """Matched skill with full Markdown instructions loaded on demand."""

    metadata: SkillMetadata
    body: str


def _strip_quotes(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        return text[1:-1]
    return text


def _parse_skill_file(skill_path: Path) -> tuple[SkillMetadata, str]:
    """Parse YAML frontmatter (pure Python) and Markdown body from a SKILL.md file."""
    raw = skill_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    lines = raw.split("\n")
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"Skill file missing YAML frontmatter start: {skill_path}")

    closing_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            closing_idx = idx
            break

    if closing_idx is None:
        raise ValueError(f"Skill file missing YAML frontmatter end: {skill_path}")

    fm_lines = lines[1:closing_idx]
    body = "\n".join(lines[closing_idx + 1 :]).strip()

    parsed: dict[str, object] = {}
    in_triggers_list = False
    triggers: list[str] = []

    for line in fm_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if in_triggers_list and stripped.startswith("- "):
            item = _strip_quotes(stripped[2:])
            if item:
                triggers.append(item)
            continue

        in_triggers_list = False
        if ":" not in stripped:
            continue

        key, raw_val = stripped.split(":", 1)
        key = key.strip()
        val = raw_val.strip()

        if key == "triggers":
            if val.startswith("[") and val.endswith("]"):
                inner = val[1:-1].strip()
                triggers = [
                    _strip_quotes(part)
                    for part in inner.split(",")
                    if _strip_quotes(part)
                ]
            elif not val:
                in_triggers_list = True
                triggers = []
            else:
                triggers = [_strip_quotes(val)]
            parsed["triggers"] = triggers
        else:
            parsed[key] = _strip_quotes(val)

    metadata = SkillMetadata(
        name=str(parsed.get("name", skill_path.parent.name)),
        description=str(parsed.get("description", "")),
        triggers=list(parsed.get("triggers", [])),  # type: ignore[arg-type]
        version=str(parsed.get("version", "1.0")),
        path=str(skill_path),
    )
    return metadata, body


class SkillLoader:
    """Indexes SKILL.md metadata and loads full bodies only for matched queries."""

    def __init__(self, skills_dir: str | Path = "skills") -> None:
        self.skills_dir = Path(skills_dir)
        self._index: dict[str, SkillMetadata] = {}
        if self.skills_dir.is_dir():
            for skill_file in sorted(self.skills_dir.glob("*/SKILL.md")):
                meta, _ = _parse_skill_file(skill_file)
                self._index[meta.name] = meta

    def list_skills(self) -> list[SkillMetadata]:
        """Return lightweight metadata for all indexed skills."""
        return list(self._index.values())

    def match_skills(self, query: str, max_skills: int = 2) -> list[LoadedSkill]:
        """Match query triggers and load full bodies only for relevant skills."""
        query_lower = query.lower()
        scored: list[tuple[int, SkillMetadata]] = []

        for meta in self._index.values():
            hits = sum(1 for trigger in meta.triggers if trigger.lower() in query_lower)
            if hits > 0:
                scored.append((hits, meta))

        scored.sort(key=lambda pair: (-pair[0], pair[1].name))
        selected = scored[:max_skills]

        matched: list[LoadedSkill] = []
        for _, meta in selected:
            _, body = _parse_skill_file(Path(meta.path))
            matched.append(LoadedSkill(metadata=meta, body=body))

        logger.info(
            "Matched progressive disclosure skills",
            extra={
                "stage": "skill_loader",
                "metadata": {
                    "matched_skills": [skill.metadata.name for skill in matched],
                },
            },
        )
        return matched

    def format_skills_for_prompt(self, skills: list[LoadedSkill]) -> str:
        """Format matched skills into a concise prompt section."""
        if not skills:
            return ""
        blocks = [
            f"### Skill: {skill.metadata.name}\n{skill.body.strip()}"
            for skill in skills
        ]
        return "\n\n".join(blocks)


@lru_cache(maxsize=1)
def get_skill_loader() -> SkillLoader:
    """Return the cached SkillLoader singleton."""
    return SkillLoader()
