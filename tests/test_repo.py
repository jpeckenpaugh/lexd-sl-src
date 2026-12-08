import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_default_config() -> None:
    config_path = ROOT / "config" / "default.toml"
    assert config_path.is_file()
    data = tomllib.loads(config_path.read_text(encoding="utf-8"))
    pipeline = data["pipeline"]
    assert pipeline["master_slice_size"] == 480
    assert pipeline["model_tensor_size"] == 240
    assert pipeline["decimation_factor"] == 2
    assert pipeline["master_slice_size"] // pipeline["decimation_factor"] == pipeline["model_tensor_size"]
    assert data["geometry"]["frame_lock_index"] == 0
    assert data["geometry"]["coronal_centerline_lock"] is True


def test_notebooks_are_valid_json() -> None:
    notebooks = sorted(ROOT.glob("*.ipynb"))
    assert notebooks, "Expected at least one .ipynb notebook in repository root"
    for nb_path in notebooks:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert isinstance(nb.get("cells"), list)
        assert "nbformat" in nb


def test_assets_and_readme_links() -> None:
    banner = ROOT / "docs" / "assets" / "livive-banner.png"
    assert banner.is_file() and banner.stat().st_size > 0
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/assets/livive-banner.png" in readme
    assert "https://www.livive.net/" in readme
    assert "https://getaiatlas.com/api/badge/jpeckenpaugh/lexd-sl-src" in readme
