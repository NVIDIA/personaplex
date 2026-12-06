import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comment_ratchet as ratchet


def write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class CommentRatchetTest(unittest.TestCase):
    def test_python_directive_and_string_are_free(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "a.py", 'import sys\nfrom x import y  # noqa: E402\nx = "a # b"\n')
            self.assertEqual(ratchet.budget_of(root / "a.py"), (0, 0))

    def test_python_comment_and_docstring_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "a.py", '"""one"""\n\n\ndef f():\n    """two\n    lines"""\n    return 1\n')
            self.assertEqual(ratchet.budget_of(root / "a.py"), (2, 3))

    def test_hash_inside_code_is_not_a_comment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "a.py", "value = 'a#b'\n")
            self.assertEqual(ratchet.budget_of(root / "a.py"), (0, 0))

    def test_embedded_shell_comment_counts_shebang_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(
                root,
                "a.py",
                'script = """#!/bin/sh\necho hi\n# keep going\n"""\n',
            )
            self.assertEqual(ratchet.budget_of(root / "a.py"), (1, 1))

    def test_license_header_is_free(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(
                root,
                "a.py",
                "# SPDX-License-Identifier: MIT\n# Permission is hereby granted, free of charge.\n# THE SOFTWARE IS PROVIDED AS IS.\nx = 1\n",
            )
            self.assertEqual(ratchet.budget_of(root / "a.py"), (0, 0))

    def test_ts_block_jsx_and_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(
                root,
                "a.tsx",
                'const url = "https://example.com";\nconst re = /foo/;\nconst n = 1 / 2;\n// @ts-ignore\n/* two\nlines */\nexport const node = <b>{/* jsx */}</b>;\n',
            )
            self.assertEqual(ratchet.budget_of(root / "a.tsx"), (2, 3))

    def test_markdown_heading_is_free_html_comment_is_not(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "a.md", "# Title\n\nProse with a # sign.\n")
            self.assertEqual(ratchet.budget_of(root / "a.md"), (0, 0))
            write(root, "a.md", "# Title\n<!-- hidden -->\n")
            self.assertEqual(ratchet.budget_of(root / "a.md"), (1, 1))

    def test_json_string_slash_is_free(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "a.json", '{ "url": "https://example.com" }\n')
            self.assertEqual(ratchet.budget_of(root / "a.json"), (0, 0))

    def test_unlisted_file_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "free.py", "# not in the ratchet\n")
            write(root, "kept.py", "x = 1\n")
            errors = ratchet.check_files(root, {"kept.py": [0, 0]})
            self.assertEqual(errors, [])

    def test_over_count_and_over_lines_reject(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "a.py", "# one\n# two\n")
            self.assertTrue(ratchet.check_files(root, {"a.py": [1, 1]}))
            write(root, "b.py", '"""one\ntwo"""\n')
            self.assertTrue(ratchet.check_files(root, {"b.py": [1, 1]}))

    def test_under_budget_accepts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "a.py", "# one\n")
            self.assertEqual(ratchet.check_files(root, {"a.py": [2, 2]}), [])

    def test_tighten_lowers_and_does_not_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root, "a.py", "# one\n")
            write(root, "b.py", "# over\n")
            data = {"files": {"a.py": [4, 4], "b.py": [0, 0]}}
            (root / ".comment-ratchet.json").write_text(json.dumps(data), encoding="utf-8")
            errors = ratchet.tighten(root, data)
            self.assertEqual(data["files"]["a.py"], [1, 1])
            self.assertEqual(data["files"]["b.py"], [0, 0])
            self.assertTrue(errors)
            saved = json.loads((root / ".comment-ratchet.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["files"]["a.py"], [1, 1])
            self.assertEqual(saved["files"]["b.py"], [0, 0])


    def test_this_repo_stays_inside_its_ratchet(self) -> None:
        data = ratchet.load_ratchet(ratchet.RATCHET_PATH)
        self.assertNotIn("moshi/moshi/server.py", data["files"])
        self.assertEqual(ratchet.check_files(ratchet.ROOT, data["files"]), [])


if __name__ == "__main__":
    unittest.main()
