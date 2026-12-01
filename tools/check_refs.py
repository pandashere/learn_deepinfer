#!/usr/bin/env python3
"""Validate source-code references inside the vLLM course.

Every claim in the course points at a concrete place in the upstream source
tree: `deepinfer/engine/llm_engine.py:889-980`.  This script extracts those
references from Markdown and checks them against a source checkout, so a course
written for one commit can be audited (and repaired) when the checkout moves.

Usage:
    python3 tools/check_refs.py                  # check every lesson + notes
    python3 tools/check_refs.py lessons/09-kv-cache/README.md
    python3 tools/check_refs.py --stats          # per-file reference statistics
    DEEPINFER_SRC=/path/to/deepinfer python3 tools/check_refs.py

Exit code 0 when every reference resolves, 1 otherwise.  Missing files are
errors; out-of-range line numbers are errors; references without line numbers
are only checked for existence.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(os.environ.get("DEEPINFER_SRC", ROOT.parent / ".deepinfer-src")).resolve()

# Directories that contain source we may cite.
IMAGE_SUFFIXES = (".svg", ".png", ".gif", ".webp", ".jpg", ".jpeg")

SOURCE_PREFIXES = (
    "deepinfer/", "deep_cluster/", "csrc/", "doc/", "examples/", "eval/",
    "scripts/", "tests/", "vendor/", "tools/", "3rdparty/",
)
SUFFIXES = (
    "pyi", "py", "md", "cuh", "cu", "cpp", "cc", "cxx", "hpp", "h", "c", "rs",
    "toml", "yaml", "yml", "json", "txt", "cmake", "sh", "pyi", "proto",
)

_REF = re.compile(
    r"(?<![\w/.-])("
    r"(?:" + "|".join(re.escape(p) for p in SOURCE_PREFIXES) + r")"
    r"[A-Za-z0-9_./+-]*\."
    r"(?:" + "|".join(SUFFIXES) + r")"
    r")"
    r"(?::(\d+)(?:-(\d+))?)?"
)

_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
_FENCE = re.compile(r"^\s*```")


def iter_markdown(paths: list[str]) -> list[Path]:
    if paths:
        out = []
        for raw in paths:
            p = Path(raw)
            if not p.is_absolute():
                p = (Path.cwd() / p).resolve()
            if p.is_dir():
                out.extend(sorted(p.rglob("*.md")))
            elif p.is_file():
                out.append(p)
            else:
                print(f"no such path: {raw}", file=sys.stderr)
        return out
    out = []
    for base in (ROOT / "lessons", ROOT / "notes"):
        if base.exists():
            out.extend(sorted(base.rglob("*.md")))
    return out


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.refs = 0
        self.code_fences = 0
        self.internal_links = 0
        self.bad_links = 0
        self.images = 0

    def error(self, where: str, message: str) -> None:
        self.errors.append(f"{where}: {message}")

    def warn(self, where: str, message: str) -> None:
        self.warnings.append(f"{where}: {message}")


def check_file(path: Path, report: Report) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    unique: set[str] = set()
    stats = {"lines": len(lines), "refs": 0, "unique": 0, "fences": 0,
             "with_lines": 0, "images": 0}

    in_fence = False
    for lineno, line in enumerate(lines, 1):
        if _FENCE.match(line):
            stats["fences"] += 1
            in_fence = not in_fence
        for match in _REF.finditer(line):
            target, start, end = match.group(1), match.group(2), match.group(3)
            ref = target + (f":{start}-{end}" if start and end else f":{start}" if start else "")
            stats["refs"] += 1
            unique.add(ref)
            report.refs += 1
            if start:
                stats["with_lines"] += 1
            _check_ref(rel, lineno, target, start, end, report)
    stats["unique"] = len(unique)
    report.code_fences += stats["fences"]

    for match in _LINK.finditer(text):
        href = match.group(1)
        if href.startswith(("http://", "https://", "mailto:", "#")):
            continue
        clean = href.split("#", 1)[0]
        if clean.lower().endswith(IMAGE_SUFFIXES):
            stats["images"] += 1
            report.images += 1
            target = (path.parent / clean).resolve()
            if not target.is_file():
                report.bad_links += 1
                report.error(str(rel), f"missing figure -> {href}")
            continue
        if href.endswith(".md") or ".md#" in href or "/" in href:
            report.internal_links += 1
            target = (path.parent / clean).resolve()
            if not target.exists():
                report.bad_links += 1
                report.error(str(rel), f"broken internal link -> {href}")
    return stats


def _check_ref(where, lineno, target, start, end, report):
    # Course-local documents (docs/course-style.md, lessons/... ) are validated
    # as internal links by the caller, not against the upstream checkout.
    if (ROOT / target).is_file():
        return
    file = (SRC / target).resolve()
    if not file.is_relative_to(SRC):
        report.error(f"{where}:{lineno}", f"reference escapes the source tree: {target}")
        return
    if not file.is_file():
        report.error(f"{where}:{lineno}", f"missing source file: {target}")
        return
    if not start:
        return
    try:
        total = sum(1 for _ in file.open("rb"))
    except OSError as exc:  # pragma: no cover - unreadable file
        report.error(f"{where}:{lineno}", f"cannot read {target}: {exc}")
        return
    lo = int(start)
    hi = int(end) if end else lo
    if lo > hi:
        report.error(f"{where}:{lineno}", f"reversed line range: {target}:{lo}-{hi}")
    if lo < 1 or hi > total:
        report.error(
            f"{where}:{lineno}",
            f"line range out of bounds: {target}:{lo}-{hi} (file has {total} lines)",
        )


def main(argv: list[str]) -> int:
    stats_mode = "--stats" in argv
    paths = [a for a in argv if not a.startswith("-")]
    files = iter_markdown(paths)
    if not files:
        print("no Markdown files found", file=sys.stderr)
        return 1
    if not SRC.is_dir():
        print(f"source checkout not found: {SRC}\nset VLLM_SRC to the vLLM checkout", file=sys.stderr)
        return 1

    report = Report()
    print(f"source: {SRC}")
    for path in files:
        stats = check_file(path, report)
        if stats_mode:
            rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
            print(
                f"  {str(rel):<52} lines={stats['lines']:<5} refs={stats['refs']:<4} "
                f"unique={stats['unique']:<4} located={stats['with_lines']:<4} "
                f"fences={stats['fences']:<3} figures={stats['images']}"
            )

    print(
        f"\nchecked {len(files)} file(s): {report.refs} references "
        f"({report.internal_links} internal links, {report.images} figures)"
    )
    for message in report.warnings:
        print(f"WARN  {message}")
    for message in report.errors:
        print(f"ERROR {message}")
    if report.errors:
        print(f"\n{len(report.errors)} problem(s) found")
        return 1
    print("all references resolve")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
