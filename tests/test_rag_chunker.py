"""本地分块与固定版本回查，不调用外部模型。"""

import subprocess
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from src.rag.chunker import MAX_TOKENS, chunk_markdown, count_tokens
from src.rag.processor import process_documents
from src.repository.code_tools import CodeTools, source_lines
from src.repository.git_provider import GitRepository


class ChunkTests(unittest.TestCase):
    def setUp(self):
        self.repository_id = uuid4()

    def split(self, text):
        chunks, skipped = chunk_markdown(self.repository_id, "a" * 40, "README.md", text)
        lines = source_lines(text)
        covered = set()
        for chunk in chunks:
            self.assertEqual(chunk.content, "\n".join(lines[chunk.start_line - 1 : chunk.end_line]))
            self.assertEqual(chunk.token_count, count_tokens(chunk.retrieval_text()))
            self.assertLessEqual(chunk.token_count, MAX_TOKENS)
            self.assertEqual(chunk.content.count("\n"), chunk.body.count("\n"))
            self.assertNotIn(str(self.repository_id), chunk.retrieval_text())
            covered.update(range(chunk.start_line, chunk.end_line + 1))
        covered.update(item["line"] for item in skipped)
        self.assertTrue(
            all(
                i in covered
                for i, line in enumerate(lines, 1)
                if line.strip() and not line.startswith("#")
            )
        )
        return chunks, skipped

    def test_headings_and_shell_comments(self):
        text = "# 项目\r\n## 启动\r\n```bash\r\n# 注释\r\nrun\r\n```\r\n## 审批\r\nOK"
        chunks, skipped = self.split(text)
        self.assertFalse(skipped)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].heading_path, ["项目", "启动"])
        self.assertEqual(chunks[0].end_line, 6)
        self.assertIn("# 注释", chunks[0].retrieval_text())
        self.assertEqual(chunks[1].heading_path, ["项目", "审批"])
        self.assertEqual(chunks, self.split(text)[0])
        other, _ = chunk_markdown(self.repository_id, "b" * 40, "README.md", text)
        self.assertNotEqual(chunks[0].chunk_id, other[0].chunk_id)
        self.assertEqual(chunks[0].content_hash, other[0].content_hash)

    def test_clean_copy(self):
        text = "# 启动\n![Python](https://img.shields.io/badge/Python-3.13-blue)\n\n---\n\n```bash\ndocker compose up\n```"
        chunks, _ = self.split(text)
        chunk = chunks[0]
        self.assertEqual(chunk.content, text)
        self.assertEqual(chunk.retrieval_text().count("启动"), 1)
        self.assertNotIn("shields.io", chunk.retrieval_text())
        self.assertIn("3.13", chunk.retrieval_text())
        self.assertIn("docker compose up", chunk.retrieval_text())
        self.assertLess(chunk.token_count, count_tokens(text))

    def test_clean_lines_keep_git_offsets(self):
        for escape in ("%0A", "%0D", "%00"):
            with self.subTest(escape=escape):
                text = f"# Guide\n![badge](https://img.shields.io/badge/Python{escape}3-blue)\n\n---\n\nStart"
                chunk = self.split(text)[0][0]
                self.assertEqual(chunk.body.split("\n"), ["", "Python 3", "", "", "", "Start"])
                self.assertEqual(chunk.retrieval_text(), "Guide\nPython 3\n\n\n\nStart")

    def test_long_blocks(self):
        for text in (
            "```mermaid\n" + "a --> b\n" * 420 + "```",
            "| 名字 | 含义 |\n|---|---|\n" + "|id|编号|\n" * 180,
            "自然段。\n" * 350,
            "介绍\n\n" + "- 条目\n" * 300,
        ):
            with self.subTest(text=text[:10]):
                chunks, skipped = self.split(text)
                self.assertFalse(skipped)
                self.assertGreater(len(chunks), 1)
                if text.startswith("|"):
                    self.assertIn("| 名字 | 含义 |", chunks[1].retrieval_text())
                    self.assertNotIn("名字", chunks[1].content)

    def test_oversized_line(self):
        chunks, skipped = self.split("前文\n" + "过长" * 900 + "\n后文")
        self.assertEqual([c.content for c in chunks], ["前文", "后文"])
        self.assertEqual(skipped[0]["line"], 2)

    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = GitRepository(self.repository_id, Path(tmp))
            repo.path.mkdir()

            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "user.email=test@example.org", "-c", "user.name=test", *args],
                    cwd=repo.path,
                )

            git("init", "-q")
            for path, text in {
                "README.md": "# 说明\n\n内容",
                "docs/a.MARKDOWN": "# 说明\n\n内容",
                "evals/README.md": "不应读入",
                "experiment/REPORT.md": "实验报告不应读入",
                ".env/config.md": "敏感路径",
                "empty.md": " ",
                "binary.md": "a\0b",
                "big.md": "x" * 530000,
                "ignore.py": "pass",
            }.items():
                file = repo.path / path
                file.parent.mkdir(exist_ok=True)
                file.write_text(text, encoding="utf8")
            git("add", "-f", ".")
            git("commit", "-qm", "fixture")
            sha = git("rev-parse", "HEAD").decode().strip()
            git("update-ref", "refs/snapshots/" + sha, sha)
            (repo.path / "README.md").write_text("changed")
            result = process_documents(repo, sha)
            self.assertEqual(result.files_found, 7)
            self.assertEqual(result.files_processed, 2)
            self.assertEqual(
                {s["path"] for s in result.skipped if s["reason"] == "EXCLUDED"},
                {"evals/README.md", "experiment/REPORT.md"},
            )
            self.assertEqual(result.stats["duplicate_chunks"], 1)
            self.assertEqual(
                {s["reason"] for s in result.skipped},
                {"EXCLUDED", "EMPTY", "READ_FAILED", "FILE_TOO_LARGE"},
            )
            tools = CodeTools(repo, "https://github.com/test/demo", sha)
            for chunk in result.chunks:
                original = tools.read_file(chunk.path, chunk.start_line, chunk.end_line)
                self.assertEqual(original["content"], chunk.content)
                self.assertIn("内容", chunk.content)
