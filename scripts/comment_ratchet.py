from __future__ import annotations

import argparse
import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATCHET_PATH = ROOT / ".comment-ratchet.json"

DIRECTIVE_MARKERS = (
    "noqa",
    "type: ignore",
    "type:ignore",
    "pyright:",
    "pylint:",
    "nosec",
    "pragma:",
    "fmt: off",
    "fmt: on",
    "fmt:off",
    "fmt:on",
    "shellcheck",
    "istanbul ignore",
    "c8 ignore",
    "v8 ignore",
    "eslint-disable",
    "eslint-enable",
    "@ts-expect-error",
    "@ts-ignore",
    "@ts-nocheck",
    "@ts-check",
    "prettier-ignore",
    "spdx-",
    "/// <reference",
    "permission is hereby granted",
)

CODING_COOKIE = re.compile(r"coding[:=]\s*[-\w.]+")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def is_directive(text: str) -> bool:
    stripped = text.strip()
    if stripped.startswith("#!"):
        return True
    body = stripped.lstrip("#/* ").lower()
    if CODING_COOKIE.search(body):
        return True
    return any(marker in body for marker in DIRECTIVE_MARKERS)


def _line_span(text: str) -> int:
    if text == "":
        return 1
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def python_docstrings(source: str) -> list[tuple[int, int, str]]:
    tree = ast.parse(source)
    found: list[tuple[int, int, str]] = []

    def take(node: ast.AST) -> None:
        body = getattr(node, "body", None)
        if not body:
            return
        first = body[0]
        if not isinstance(first, ast.Expr) or not isinstance(first.value, ast.Constant):
            return
        if not isinstance(first.value.value, str):
            return
        segment = ast.get_source_segment(source, first) or ""
        found.append((first.lineno, first.end_lineno or first.lineno, segment))

    take(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            take(node)
    return found


def _embedded_shell_comments(source: str, docstring_lines: set[int]) -> list[tuple[int, int, str]]:
    found: list[tuple[int, int, str]] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    except tokenize.TokenError:
        return found
    for token in tokens:
        if token.type != tokenize.STRING:
            continue
        if token.start[0] in docstring_lines:
            continue
        try:
            value = ast.literal_eval(token.string)
        except (SyntaxError, ValueError):
            continue
        if not isinstance(value, str) or "#!" not in value:
            continue
        base = token.start[0]
        for offset, line in enumerate(value.splitlines()):
            if re.match(r"[ \t]*#", line) and not is_directive(line):
                found.append((base + offset, base + offset, line))
    return found


def python_comments(source: str) -> list[tuple[int, int, str, bool]]:
    comments: list[tuple[int, int, str, bool]] = []
    leading: list[tuple[int, int, str]] = []
    seen_code = False
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except tokenize.TokenError as exc:
        raise SystemExit(f"python tokenize failed: {exc}") from exc
    for token in tokens:
        if token.type == tokenize.COMMENT:
            text = token.string
            if not seen_code:
                leading.append((token.start[0], token.end[0], text))
            comments.append((token.start[0], token.end[0], text, is_directive(text)))
        elif token.type in (tokenize.NL, tokenize.NEWLINE, tokenize.ENCODING, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
            continue
        else:
            if token.string.strip():
                seen_code = True
    if leading and any("spdx-license-identifier" in text.lower() for _, _, text in leading):
        license_lines = {start for start, _, _ in leading}
        comments = [
            (start, end, text, True) if start in license_lines else (start, end, text, directive)
            for start, end, text, directive in comments
        ]
    docs = python_docstrings(source)
    doc_lines = set()
    for start, end, text in docs:
        doc_lines.update(range(start, end + 1))
        comments.append((start, end, text, False))
    for start, end, text in _embedded_shell_comments(source, doc_lines):
        comments.append((start, end, text, False))
    return comments


def _skip_js_string(source: str, index: int) -> int:
    quote = source[index]
    index += 1
    length = len(source)
    if quote == "`":
        while index < length:
            char = source[index]
            if char == "\\":
                index += 2
                continue
            if char == "`":
                return index + 1
            if char == "$" and index + 1 < length and source[index + 1] == "{":
                index = _skip_js_braces(source, index + 1)
                continue
            index += 1
        return index
    while index < length:
        char = source[index]
        if char == "\\":
            index += 2
            continue
        if char == quote:
            return index + 1
        if char == "\n":
            return index
        index += 1
    return index


def _skip_js_braces(source: str, index: int) -> int:
    depth = 0
    length = len(source)
    while index < length:
        char = source[index]
        if char in "'\"`":
            index = _skip_js_string(source, index)
            continue
        if char == "/" and index + 1 < length and source[index + 1] in "/*":
            index = _skip_js_comment_span(source, index)
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    return index


def _skip_js_comment_span(source: str, index: int) -> int:
    if source.startswith("//", index):
        end = source.find("\n", index)
        return len(source) if end < 0 else end
    end = source.find("*/", index + 2)
    return len(source) if end < 0 else end + 2


def _previous_code_char(source: str, index: int) -> str:
    index -= 1
    while index >= 0:
        char = source[index]
        if char in " \t\r\n":
            index -= 1
            continue
        return char
    return ""


def _skip_js_regex(source: str, index: int) -> int:
    index += 1
    length = len(source)
    while index < length:
        char = source[index]
        if char == "\\":
            index += 2
            continue
        if char == "[":
            index += 1
            while index < length and source[index] != "]":
                if source[index] == "\\":
                    index += 2
                    continue
                index += 1
            index += 1
            continue
        if char == "/":
            index += 1
            while index < length and source[index].isalpha():
                index += 1
            return index
        if char == "\n":
            return index
        index += 1
    return index


def c_like_comments(source: str) -> list[tuple[int, int, str, bool]]:
    comments: list[tuple[int, int, str, bool]] = []
    index = 0
    length = len(source)
    line = 1
    while index < length:
        char = source[index]
        if char == "\n":
            line += 1
            index += 1
            continue
        if char in "'\"`":
            nxt = _skip_js_string(source, index)
            line += source.count("\n", index, nxt)
            index = nxt
            continue
        if char == "/" and index + 1 < length and source[index + 1] == "/":
            end = source.find("\n", index)
            if end < 0:
                end = length
            text = source[index:end]
            comments.append((line, line, text, is_directive(text)))
            index = end
            continue
        if char == "/" and index + 1 < length and source[index + 1] == "*":
            end = source.find("*/", index + 2)
            if end < 0:
                end = length
                text = source[index:]
            else:
                end += 2
                text = source[index:end]
            lines = _line_span(text)
            comments.append((line, line + lines - 1, text, is_directive(text)))
            line += source.count("\n", index, end)
            index = end
            continue
        if char == "/" and _previous_code_char(source, index) in "([{:;,=!?&|~^+-*%<>":
            nxt = _skip_js_regex(source, index)
            line += source.count("\n", index, nxt)
            index = nxt
            continue
        index += 1
    return comments


def html_comments(source: str) -> list[tuple[int, int, str, bool]]:
    comments: list[tuple[int, int, str, bool]] = []
    for match in HTML_COMMENT.finditer(source):
        start = source.count("\n", 0, match.start()) + 1
        text = match.group(0)
        lines = _line_span(text)
        comments.append((start, start + lines - 1, text, False))
    return comments


def json_comments(source: str) -> list[tuple[int, int, str, bool]]:
    json.loads(source)
    return c_like_comments(source)


def comments_in(path: Path) -> list[tuple[int, int, str, bool]]:
    suffix = path.suffix.lower()
    source = path.read_text(encoding="utf-8")
    if suffix == ".py":
        return python_comments(source)
    if suffix in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}:
        return c_like_comments(source)
    if suffix == ".md":
        return html_comments(source)
    if suffix == ".json":
        return json_comments(source)
    raise SystemExit(f"no comment counter for {path}")


def budget_of(path: Path) -> tuple[int, int]:
    items = [item for item in comments_in(path) if not item[3]]
    lines = sum(end - start + 1 for start, end, _, _ in items)
    return len(items), lines


def parse_budget(value: object) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    if isinstance(value, list) and len(value) == 2 and all(isinstance(part, int) for part in value):
        return value[0], value[1]
    raise SystemExit(f"budget must be N or [comments, lines], got {value!r}")


def check_files(root: Path, files: dict) -> list[str]:
    errors: list[str] = []
    for rel, raw in files.items():
        path = root / rel
        if not path.is_file():
            errors.append(f"{rel}: listed in the ratchet but missing")
            continue
        try:
            count, lines = budget_of(path)
        except (SyntaxError, json.JSONDecodeError, SystemExit) as exc:
            errors.append(f"{rel}: {exc}")
            continue
        cap_count, cap_lines = parse_budget(raw)
        if count > cap_count or lines > cap_lines:
            errors.append(
                f"{rel}: {count} non-directive comments, {lines} lines; budget is {cap_count} comments, {cap_lines} lines"
            )
    return errors


def load_ratchet(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        raise SystemExit("ratchet file needs a files object")
    return data


def write_ratchet(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def tighten(root: Path, data: dict) -> list[str]:
    errors = check_files(root, data["files"])
    updated = False
    for rel, raw in list(data["files"].items()):
        path = root / rel
        if not path.is_file():
            continue
        try:
            count, lines = budget_of(path)
        except (SyntaxError, json.JSONDecodeError, SystemExit):
            continue
        cap_count, cap_lines = parse_budget(raw)
        new_count, new_lines = min(count, cap_count), min(lines, cap_lines)
        if (new_count, new_lines) != (cap_count, cap_lines):
            data["files"][rel] = [new_count, new_lines]
            updated = True
    if updated:
        write_ratchet(RATCHET_PATH if root == ROOT else root / ".comment-ratchet.json", data)
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check non-directive comment budgets for listed files only.")
    parser.add_argument("--tighten", action="store_true", help="Lower listed budgets to the current counts. Never raises a budget and never adds a file.")
    parser.add_argument("--report", action="store_true", help="Print comment and line counts for the paths given.")
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args(argv)
    if args.report:
        for rel in args.paths:
            count, lines = budget_of(ROOT / rel)
            print(f"{rel}\t{count}\t{lines}")
        return 0
    data = load_ratchet(RATCHET_PATH)
    if args.tighten:
        errors = tighten(ROOT, data)
    else:
        errors = check_files(ROOT, data["files"])
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"comment ratchet ok ({len(data['files'])} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
