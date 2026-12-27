"""抽取必须能回到 Git 原文，不能破坏代码、步骤或必要条件。"""

import unittest
from uuid import uuid4

from src.rag.chunker import chunk_markdown, count_tokens
from src.rag.compressor import decisive, excerpts

EXAMPLES = """# Examples

Available examples:

**Comparison Task:**
```bash
curl -X POST http://localhost:8000/api/v1/tasks -d '{"prompt": "Compare Redis vs PostgreSQL for caching"}'
```

**Tutorial Task:**
```bash
# Send a request

curl /tasks -d '{"prompt": "Create a beginner tutorial for Docker setup"}'
```

**Analysis Task:**
```bash
curl -X POST http://localhost:8000/api/v1/tasks -d '{"prompt": "Analyze microservices vs monolithic architecture"}'
```"""


class CompressionTests(unittest.TestCase):
    def split(self, text):
        return chunk_markdown(uuid4(), "a" * 40, "README.md", text)[0]

    def options(self, text, query, tight=False):
        chunks = self.split(text)
        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        return list(excerpts(query, chunk, chunk.retrieval_text(), tight=tight))

    def test_code_and_exact_locations(self):
        self.assertGreater(count_tokens(EXAMPLES), 96)
        normal, small = self.options(
            EXAMPLES.replace("\n", "\r\n"), "怎样创建 Tutorial 类型的任务？"
        )
        self.assertEqual(normal[1], [(3, 3), (10, 15)])
        self.assertEqual(small[1], [(10, 15)])
        self.assertEqual(small[0], "Examples\n" + "\n".join(EXAMPLES.splitlines()[9:15]))
        self.assertNotIn("Analysis", normal[0])
        self.assertLess(count_tokens(normal[0]), count_tokens(EXAMPLES) * 0.7)

    def test_guard_and_context(self):
        guarded = EXAMPLES.replace("Available examples:", "Before starting, configure API_KEY.")
        guarded += "\n\nWarning: never run this in production."
        text = self.options(guarded, "Tutorial")[0][0]
        for word in ("Before starting", "Tutorial", "Warning: never"):
            self.assertIn(word, text)

    def test_conservative_fallback(self):
        for query in (
            "怎样提交一个新任务？",
            "如何启动 Docker？",
            "完整 Tutorial 流程",
            "Tutorial and Analysis",
            "curl",
            "Tutorial Analysis",
        ):
            with self.subTest(query=query):
                self.assertIn("Comparison Task", self.options(EXAMPLES, query)[0][0])
        for text in (
            "1. Set up\n2. Tutorial\n3. Finish",
            "- Guide\n  - Tutorial\n- End",
            "Intro\n\nDiagram:\n```mermaid\nTutorial --> Finish\n```",
            "Intro\n\nTutorial:\n```bash\ninstall",
        ):
            self.assertEqual(self.options(text, "Tutorial", True)[0][0], text)

    def test_simple_list_table_and_prose(self):
        table = "| Name | Value |\n|---|---|\n| Alpha | A |\n| Beta | B |\n| Gamma | C |"
        self.assertEqual(self.options(table, "Beta")[0][0], table)
        text, ranges = self.options(table, "Beta", True)[0]
        self.assertEqual(text, "| Name | Value |\n|---|---|\n| Beta | B |")
        self.assertEqual(ranges, [(1, 2), (4, 4)])
        self.assertEqual(self.options("- Alpha\n- Beta\n- Gamma", "Beta", True)[0][0], "- Beta")
        self.assertEqual(
            self.options("Intro\n\nAPI_KEY=1\n\nFooter", "API_KEY", True)[0][0], "API_KEY=1"
        )

    def test_continuations_are_opaque(self):
        for text in (
            "```bash\n" + "echo Alpha\n\necho Beta\n" * 200 + "```",
            "| x | y |\n|---|---|\n" + "|Alpha|B|\n" * 160 + "|Beta|C|",
        ):
            chunks = self.split(text)
            self.assertGreater(len(chunks), 1)
            for chunk in chunks:
                original = chunk.retrieval_text()
                result = list(excerpts("Beta", chunk, original, tight=True))
                self.assertEqual(result[0][0], original)

    def test_adaptive_top_k(self):
        chunks = self.split("# API\nPOST /tasks\n# Help\nOther examples")
        batch = [(c, c.retrieval_text()) for c in chunks]
        scores = {chunks[0].chunk_id: 0.9, chunks[1].chunk_id: 0.2}
        text = batch[0][1]
        self.assertTrue(decisive("如何调用 /tasks 接口？", batch, scores, text))
        self.assertFalse(decisive("如何调用 /tasks 接口？", batch, scores, "POST /tasks/other"))
        self.assertFalse(decisive("介绍 /tasks 完整流程", batch, scores, text))
        self.assertFalse(decisive("如何调用 /tasks 接口？", batch, {}, text))
        self.assertFalse(decisive("比较 /tasks 和 /auth", batch, scores, text))
        self.assertFalse(
            decisive(
                "如何调用 /tasks 接口？", batch + [(chunks[1], "Warning: check auth")], scores, text
            )
        )
        scores[chunks[1].chunk_id] = 0.8
        self.assertFalse(decisive("如何调用 /tasks 接口？", batch, scores, text))
