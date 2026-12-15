"""Notebook coherence tests: thin front ends must import the package."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = [
    "lexd_asl_ingestion.ipynb",
    "lexd_asl_ingestion_500.ipynb",
    "lexd_asl_full_corpus.ipynb",
]


def _cells(name: str):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))["cells"]


def _code_source(name: str) -> str:
    return "\n".join(
        "".join(c["source"]) for c in _cells(name) if c["cell_type"] == "code"
    )


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_is_valid_and_thin(name: str) -> None:
    cells = _cells(name)
    assert any(c["cell_type"] == "markdown" for c in cells)
    source = _code_source(name)
    assert "from lexd_sl_src" in source
    assert "run_batch(" in source
    assert "load_config(CONFIG_PATH)" in source
    # Processing logic must live in the package, not be duplicated in notebooks.
    for forbidden in (
        "def compute_frame0_centerline",
        "def resolve_and_download_video",
        "def process_single_sign",
        "def process_sign_provenance",
        "def init_witness_db",
        "def sha256_file",
    ):
        assert forbidden not in source, f"{name} still defines {forbidden}"
    # Config is actually consumed (witness_db comes from default.toml, not a literal).
    assert 'DB_PATH = WORK_DIR / config.witness_db' in source
    assert 'WORK_DIR / "lexd.db"' not in source
    # Stale embedded outputs were cleared so they cannot be mistaken for evidence.
    for cell in cells:
        if cell["cell_type"] == "code":
            assert cell.get("outputs", []) == []
            assert cell.get("execution_count") is None


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_code_cells_compile(name: str) -> None:
    for idx, cell in enumerate(_cells(name)):
        if cell["cell_type"] != "code":
            continue
        lines = []
        for line in "".join(cell["source"]).splitlines():
            lines.append("pass" if line.lstrip().startswith("!") else line)
        compile("\n".join(lines), f"{name}:cell{idx}", "exec")


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_bootstrap_cell_imports_local_checkout_without_network(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)

    def no_network(*args, **kwargs):
        raise AssertionError(f"bootstrap attempted subprocess/network call: {args!r}")

    monkeypatch.setattr(subprocess, "run", no_network)
    # First code cell is the bootstrap cell.
    first_code = "".join(next(c["source"] for c in _cells(name) if c["cell_type"] == "code"))
    assert "PINNED_REF" in first_code and "REPO_URL" in first_code
    pinned = re.search(r'PINNED_REF = "([0-9a-f]{40})"', first_code)
    assert pinned is not None, f"{name} must pin a full 40-hex commit"
    ns: dict = {}
    exec(compile(first_code, f"{name}:bootstrap", "exec"), ns)
    assert ns["config"].witness_db == "lexd.db"
    assert ns["LOCAL_REPO"].resolve() == ROOT
    assert callable(ns["run_batch"])
