"""Hygiene checks for human-facing docs, CLI copy, and agent instructions."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EM_DASH = "\u2014"
LEAKED_PATH_PATTERNS = (
    "/home/moritz",
    "/home/ttuser",
    "tt-quietbox",
)


def _doc_and_cli_files():
    files = []
    for name in ("README.md", "AGENTS.md", "pyproject.toml"):
        p = ROOT / name
        if p.is_file():
            files.append(p)
    for subdir in ("docs", "skills"):
        d = ROOT / subdir
        if d.is_dir():
            files.extend(sorted(d.rglob("*.md")))
    for rel in ("ttfluid/cli.py", "ttfluid/ax.py", "ttfluid/ux.py"):
        p = ROOT / rel
        if p.is_file():
            files.append(p)
    return files


def test_zero_em_dashes_in_docs_and_cli():
    hits = []
    for path in _doc_and_cli_files():
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if EM_DASH in line:
                hits.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert not hits, "Em dashes (\\u2014) are forbidden in docs, CLI, and agent files:\n" + "\n".join(hits)


def test_zero_em_dashes_in_package_source():
    hits = []
    for path in sorted((ROOT / "ttfluid").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if EM_DASH in line:
                hits.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert not hits, "Em dashes (\\u2014) found in ttfluid source:\n" + "\n".join(hits)


def test_no_leaked_local_paths_in_docs():
    hits = []
    for path in _doc_and_cli_files():
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in LEAKED_PATH_PATTERNS:
                if pat in line:
                    hits.append(f"{path.relative_to(ROOT)}:{lineno}: contains {pat!r}")
    assert not hits, "Local machine paths leaked into public docs/CLI:\n" + "\n".join(hits)


def test_readme_local_links_resolve():
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    missing = []
    for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
        target = match.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel_path = target.split("#", 1)[0]
        if not rel_path:
            continue
        if not (ROOT / rel_path).exists():
            missing.append(target)
    assert not missing, f"Broken local links in README.md: {missing}"


def test_per_dollar_json_in_sync(tmp_path):
    import subprocess
    import sys

    out = tmp_path / "per_dollar.json"
    subprocess.run(
        [sys.executable, str(ROOT / "bench" / "per_dollar.py"), "--results", str(ROOT / "results"), "--json", str(out)],
        check=True, capture_output=True, cwd=ROOT,
    )
    assert out.read_text() == (ROOT / "results" / "per_dollar.json").read_text(), (
        "results/per_dollar.json is stale: run python3 bench/per_dollar.py --json results/per_dollar.json"
    )
