"""Line coverage of the backend logic, using only the standard library (no coverage package).

Scope ("backend logic", the SRS test-coverage target of at least 80%):
- ``backend/app/**.py`` (API, services, core, database layer);
- ``ml/tracking/**.py`` (the A4 aligner and word tracker the backend calls).

Not in scope: ``backend/tools`` (measurement scripts), ``backend/migrations`` (exercised by the
Alembic tests but not application logic), the ML research code (``ml/acoustic``, ``ml/data``),
which has its own tests, and the frontend.

Method: a ``sys.settrace`` / ``threading.settrace`` hook records executed lines, but only in
frames whose file is in scope, while ``pytest`` runs the given test paths. Executable lines
come from compiling each file and listing the line numbers of its code objects, without
docstrings. The figure is comparable to ``coverage.py`` line coverage but not identical, for
example in how multi-line statements are counted.

Writes ``reports/final/coverage_<UTC timestamp>.json`` with per-file figures and missed lines.

Usage: ``.venv\\Scripts\\python.exe -m backend.tools.measure_coverage backend/tests ml/tests``
"""

from __future__ import annotations

import ast
import json
import sys
import threading
import types
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCOPE = [ROOT / "backend" / "app", ROOT / "ml" / "tracking"]


def in_scope_files() -> list[Path]:
    return sorted(p for d in SCOPE for p in d.rglob("*.py") if "__pycache__" not in p.parts)


def _docstring_lines(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                if isinstance(body[0].value.value, str):
                    lines.update(range(body[0].lineno, (body[0].end_lineno or 0) + 1))
    return lines


def executable_lines(path: Path) -> set[int]:
    source = path.read_text(encoding="utf-8")
    code = compile(source, str(path), "exec")
    lines: set[int] = set()
    stack: list[types.CodeType] = [code]
    while stack:
        co = stack.pop()
        lines.update(line for _, _, line in co.co_lines() if line is not None)
        stack.extend(c for c in co.co_consts if isinstance(c, types.CodeType))
    return lines - _docstring_lines(ast.parse(source))


def main(argv: list[str]) -> int:
    import pytest  # noqa: PLC0415

    files = {str(p.resolve()): p for p in in_scope_files()}
    hits: dict[str, set[int]] = {f: set() for f in files}

    def local(frame, event, arg):
        if event == "line":
            hits[frame.f_code.co_filename].add(frame.f_lineno)
        return local

    def global_trace(frame, event, arg):
        name = frame.f_code.co_filename
        if name in hits:
            hits[name].add(frame.f_lineno)
            return local
        return None

    # Already-imported in-scope modules would miss their import-time lines; pytest imports
    # them under tracing because nothing below imports them first.
    threading.settrace(global_trace)
    sys.settrace(global_trace)
    try:
        exit_code = pytest.main(["-q", "-p", "no:cacheprovider", *argv])
    finally:
        sys.settrace(None)
        threading.settrace(None)  # type: ignore[arg-type]

    per_file = []
    total_exec = total_hit = 0
    for name, path in files.items():
        exe = executable_lines(path)
        hit = hits[name] & exe
        total_exec += len(exe)
        total_hit += len(hit)
        per_file.append(
            {
                "file": path.relative_to(ROOT).as_posix(),
                "executable": len(exe),
                "executed": len(hit),
                "percent": round(100 * len(hit) / len(exe), 1) if exe else 100.0,
                "missed_lines": sorted(exe - hit),
            }
        )
    overall = round(100 * total_hit / total_exec, 1) if total_exec else 100.0
    report = {
        "measured_at": datetime.now(UTC).isoformat(),
        "scope": [p.relative_to(ROOT).as_posix() for p in SCOPE],
        "tests": argv,
        "pytest_exit_code": int(exit_code),
        "method": "stdlib sys.settrace line coverage (not coverage.py)",
        "target_percent": 80,
        "executable_lines": total_exec,
        "executed_lines": total_hit,
        "percent": overall,
        "meets_target": overall >= 80,
        "files": sorted(per_file, key=lambda f: f["percent"]),
    }
    out = ROOT / "reports" / "final"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"coverage_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nbackend logic line coverage: {overall}% ({total_hit}/{total_exec} lines)")
    for f in report["files"][:10]:
        print(f"  {f['percent']:5.1f}%  {f['file']}")
    print(f"report: {path}")
    return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] or ["backend/tests", "ml/tests"]))
