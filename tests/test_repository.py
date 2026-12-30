"""Run offline with python -m unittest discover -s tests -p test_repository.py."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from src.repository.git_provider import (
    GitRepository,
    RepositoryError,
    canonical_url,
    validate_revision,
)


class RepositoryTests(unittest.TestCase):
    def test_input(self):
        self.assertEqual(canonical_url("https://GitHub.com/Org/Repo.git/"), "https://github.com/org/repo")
        for url in ("http://github.com/a/b", "https://github.com.evil/a/b", "file:///tmp/x",
                    "https://user@github.com/a/b", "https://github.com/o/..", "https://github.com/a/b?x"):
            with self.assertRaises(ValueError):
                canonical_url(url)
        for ref in ("--help", "a..b", "HEAD~1", "main:path", "/tmp", "foo\\bar", "a@{1}", ""):
            with self.assertRaises(ValueError):
                validate_revision(ref)

    def test_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            origin = Path(tmp) / "origin"
            origin.mkdir()
            def git(*args):
                return subprocess.check_output(["git", "-c", "user.email=test@example.org", "-c",
                                                "user.name=test", *args], cwd=origin).decode().strip()

            git("init", "-q", "-b", "main")
            (origin / "demo.py").write_text("first")
            git("add", "demo.py")
            git("commit", "-qm", "first")
            git("tag", "-a", "v1", "-m", "release")
            repo = GitRepository(uuid4(), Path(tmp))
            original = repo.git

            # Use a local fixture instead of HTTPS only for this fetch.
            def local(*args, **kwargs):
                if args[0] != "fetch":
                    return original(*args, **kwargs)
                args = [str(origin) if s == "https://github.com/test/demo.git" else s for s in args]
                return subprocess.check_output(["git", *args], cwd=repo.path, stderr=subprocess.PIPE)

            with patch.object(repo, "git", local):
                first = repo.sync("https://github.com/test/demo", None)
                self.assertEqual(first.sha, git("rev-parse", "HEAD"))
                (origin / "demo.py").write_text("second")
                git("commit", "-qam", "second")
                second = repo.sync("https://github.com/test/demo", "main")
            self.assertNotEqual(first.sha, second.sha)
            self.assertEqual(repo.snapshot("v1").sha, first.sha)
            self.assertEqual(repo.snapshot(first.sha[:8]).sha, first.sha)
            self.assertEqual(repo.read_text(first.sha, "demo.py"), "first")
            self.assertEqual(repo.read_text(second.sha, "demo.py"), "second")
            with self.assertRaises(RepositoryError):
                repo.snapshot("missing")
            for path in ("../demo.py", ".env", "*.py", "/tmp", "missing"):
                with self.assertRaises(RepositoryError):
                    repo.read_text(first.sha, path)
