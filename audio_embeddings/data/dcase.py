"""DCASE 2016 task aliases shared by manifest and experiment routing."""
import re


def dcase_task_number(name: str) -> int | None:
    normalized = re.sub(r"[^a-z0-9]", "", name.lower())
    if normalized in {"dcase", "dcase2016", "dcase20161"}:
        return 1
    if normalized == "dcase20164":
        return 4
    return None
