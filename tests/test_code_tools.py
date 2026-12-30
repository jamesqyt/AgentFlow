"""使用临时 Git 仓库验证只读工具，不依赖网络、数据库或模型。"""

import subprocess
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from src.repository.code_tools import CodeTools
from src.repository.git_provider import (
    GitRepository,
    RestrictedPath,
    SourceNotFound,
    SourceTooLarge,
)


class CodeToolsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.repo = GitRepository(uuid4(), Path(tmp.name))
        cls.repo.path.mkdir()
        cls.url = "https://github.com/demo/example"

        # 测试仓库保留两个不同提交，验证以后提交的代码不会污染旧版本。
        def git(*args):
            return subprocess.check_output(
                ["git", "-c", "user.name=test", "-c", "user.email=test@example.org",
                 "-c", "core.autocrlf=false", "-c", "commit.gpgSign=false", *args],
                cwd=cls.repo.path,
            ).decode().strip()

        git("init", "-q", "-b", "main")
        files = {
            "src/a.py": "def run():\n    return 1\n",
            "src/b.py": "class Job:\n    async def run(self):\n        pass\n",
            "src/use.py": (
                "from a import run as start\nstart()\njob.run()\n"
                "callback = run\n# run()\ntext = 'run()'\n"
            ),
            "src/invalid.py": "def broken(:\n",
            "notes/中文 #1.md": "你好\r\n第二行\r\n第三行\r\n",
            "empty": "",
            "long.txt": "line\n" * 205,
            "huge.txt": "x" * 16001,
            ".env": "secret",
            "keys/private.pem": "secret",
            "binary": "\0binary",
        }
        for name, text in files.items():
            target = cls.repo.path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(text.encode())
        git("add", "-f", ".")
        git("commit", "-qm", "first")
        cls.sha = git("rev-parse", "HEAD")
        cls.repo.snapshot(cls.sha)
        cls.tools = CodeTools(cls.repo, cls.url, cls.sha)
        (cls.repo.path / "src/a.py").write_bytes(b"def changed(): pass\n")
        git("commit", "-qam", "second")
        cls.latest = cls.repo.snapshot(git("rev-parse", "HEAD")).sha

    def test_list_files(self):
        first = self.tools.list_files("src", depth=1, limit=2)
        self.assertEqual(first["files"], ["src/a.py", "src/b.py"])
        self.assertEqual(first["next_offset"], 2)
        self.assertEqual(self.tools.list_files("src/", offset=2)["total"], 4)
        self.assertNotIn("src/a.py", self.tools.list_files(depth=1)["files"])

    def test_literal_search(self):
        result = self.tools.search_code("run()", "src/a.py")
        self.assertEqual(result["matches"][0]["start_line"], 1)
        self.assertFalse(self.tools.search_code(".*")["matches"])
        self.assertTrue(self.tools.search_code("run", limit=1)["truncated"])
        self.assertFalse(self.tools.search_code("changed")["matches"])
        new = CodeTools(self.repo, self.url, self.latest)
        self.assertEqual(new.search_code("changed")["matches"][0]["path"], "src/a.py")

    def test_lines_and_url(self):
        data = self.tools.read_file("notes/中文 #1.md", 2, 3)
        self.assertEqual(data["content"], "第二行\n第三行")
        self.assertEqual(data["total_lines"], 3)
        self.assertIn("%20%231.md#L2-L3", data["url"])
        self.assertEqual(data["commit_sha"], self.sha)
        self.assertEqual(self.tools.read_file("empty")["content"], "")
        self.assertEqual(self.tools.search_code("你好")["matches"][0]["start_line"], 1)

    def test_limits(self):
        result = self.tools.read_file("long.txt")
        self.assertTrue(result["truncated"])
        self.assertEqual(result["next_line"], 201)
        self.assertEqual(self.tools.read_file("long.txt", 201)["end_line"], 205)
        with self.assertRaises(SourceTooLarge):
            self.tools.read_file("huge.txt")
        with self.assertRaises(ValueError):
            self.tools.read_file("src/a.py", 3, 1)
        with self.assertRaises(ValueError):
            self.tools.search_code("one\ntwo")

    def test_definitions(self):
        hits = self.tools.find_definition("run")["matches"]
        self.assertEqual([(h["path"], h["start_line"], h["end_line"]) for h in hits],
                         [("src/a.py", 1, 2), ("src/b.py", 2, 3)])
        self.assertEqual(self.tools.find_definition("Job")["matches"][0]["kind"], "class")
        self.assertTrue(self.tools.find_definition("broken")["skipped"])

    def test_references(self):
        hits = self.tools.find_references("run")["matches"]
        self.assertEqual([(h["start_line"], h["kind"]) for h in hits],
                         [(1, "import"), (2, "call"), (3, "call"), (4, "reference")])

    def test_access(self):
        self.assertNotIn(".env", self.tools.list_files()["files"])
        self.assertFalse(self.tools.search_code("secret")["matches"])
        for path in ("../src/a.py", ".env", "keys/private.pem", ".git/config", "/etc/passwd"):
            with self.assertRaises(RestrictedPath):
                self.tools.read_file(path)
        with self.assertRaises(SourceNotFound):
            self.tools.read_file("absent")
        with self.assertRaises(ValueError):
            CodeTools(self.repo, self.url, "main")
