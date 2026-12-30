"""D5 评分和数据集约束，不调用外部服务。"""

import json
import unittest
from collections import Counter

from experiment.retrieval.corpus import REPOS, ROOT
from experiment.retrieval.runner import MODES, experiment, score, summary
from src.rag import compressor, retriever
from src.tools.schemas import ToolExecutionResult


class RetrievalEvalTests(unittest.TestCase):
    def test_experiment_isolation(self):
        def stages():
            return (
                retriever._cached_recall,
                retriever._rerank_candidates,
                compressor._choose,
                retriever.decisive,
            )

        original = stages()
        with experiment("auto") as mode:
            self.assertEqual(mode, "auto")
            self.assertEqual(stages(), original)
        for name in MODES[:-1]:
            with self.subTest(name=name):
                with self.assertRaises(TimeoutError), experiment(name):
                    self.assertNotEqual(stages(), original)
                    raise TimeoutError
                self.assertEqual(stages(), original)

    def test_dataset_split(self):
        seen = set()
        queries = set()
        for split, size in (("dev", 80), ("holdout", 40)):
            lines = (ROOT / f"{split}.jsonl").read_text(encoding="utf8").splitlines()
            rows = [json.loads(line) for line in lines]
            self.assertEqual(len(rows), size)
            counts = Counter(row["repository"] for row in rows)
            self.assertEqual(set(counts.values()), {20})
            self.assertTrue(seen.isdisjoint(counts))
            seen.update(counts)
            queries.update(row["question"].casefold().strip() for row in rows)
        self.assertEqual(seen, set(REPOS))
        self.assertEqual(len(queries), 120)

    def test_score_only_counts_visible_evidence(self):
        row = {
            "id": "example",
            "category": "multi",
            "evidence_groups": [
                [["README.md", 1, 3], ["README.md", 7, 8]],
                [["README.md", 9, 10]],
            ],
        }
        # 原始片段覆盖两组，但压缩后只保留了第一组的等价证据。
        match = {
            "path": "README.md",
            "start_line": 1,
            "end_line": 10,
            "selected_ranges": [{"start_line": 7, "end_line": 9}],
        }
        matches = [dict(match, path="other.md"), match]
        result = ToolExecutionResult.from_data("search_docs", {"matches": matches})
        scored = score(row, result)
        self.assertEqual(scored["ranks"], [2, 0])
        stats = summary([scored])
        self.assertEqual((stats["hit1"], stats["hit3"], stats["mrr3"]), (0, 1, 0.5))
        self.assertEqual((stats["covered"], stats["complete"]), (1, 0))
        match["selected_ranges"][0]["end_line"] = 10
        self.assertEqual(summary([score(row, result)])["complete"], 1)

    def test_empty_partial_and_error(self):
        row = {"id": "negative", "category": "neg", "evidence_groups": []}
        results = [
            ToolExecutionResult.from_data("search_docs", {"matches": []}),
            ToolExecutionResult.from_data("search_docs", {"matches": [], "truncated": True}),
            ToolExecutionResult.failure("search_docs", "TIMEOUT", "超时"),
        ]
        stats = summary([score(row, result) for result in results])
        self.assertEqual(stats["rejected"], 1)
        self.assertEqual(stats["partial"], 1)
        self.assertEqual(stats["errors"], 1)
        self.assertIsNone(stats["mrr3"])
