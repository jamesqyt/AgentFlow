"""Validate the evaluation split and source locations without contacting an LLM."""

import json
import subprocess
from collections import Counter
from functools import cache
from pathlib import Path

REV = "4842c3478033543b68873f68f5e5205f50eba755"
HERE = Path(__file__).resolve().parent


@cache
def lines(path):
    return subprocess.check_output(
        ["git", "show", f"{REV}:{path}"], cwd=HERE
    ).decode("utf-8").splitlines()


def check():
    ids, questions = set(), set()
    for split, per_category in [("dev", 3), ("holdout", 5)]:
        counts = Counter()
        for line in (HERE / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            case = json.loads(line)
            key = case["id"]
            counts[key.split("_")[0]] += 1
            question = case["question"].strip()
            if key in ids or not question or question in questions:
                raise ValueError(key)
            ids.add(key)
            questions.add(question)
            for field in ("required_facts", "evidence", "forbidden_claims"):
                values = case[field]
                if not isinstance(values, list) or not values or not all(v.strip() for v in values):
                    raise ValueError((key, field))
            for ref in case["evidence"]:
                path, span = ref.rsplit(":", 1)
                start, end = map(int, span.split("-"))
                source = lines(path)
                if not (1 <= start <= end <= len(source) and any(source[start-1:end])):
                    raise ValueError((key, ref, len(source)))
        if counts != dict.fromkeys(("code", "docs", "cross", "unknown"), per_category):
            raise ValueError(counts)
        print(split, sum(counts.values()), "OK")


if __name__ == "__main__":
    check()
