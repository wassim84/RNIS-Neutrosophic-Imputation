"""
Centralized project paths.

All paths are absolute and derived from the project root, so scripts work
regardless of the current working directory.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT / "config.json"
CONFIGS_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

RESULTS_DIR = ROOT / "results"
PHASE1_DIR = RESULTS_DIR / "phase1"
PHASE2_DIR = RESULTS_DIR / "phase2"
STAT_NEUTRO_DIR = RESULTS_DIR / "phase2_stat_neutro"
COMPARE_DIR = RESULTS_DIR / "compare"
ROWWISE_DIR = RESULTS_DIR / "rowwise"
SENSITIVITY_DIR = RESULTS_DIR / "sensitivity"
PLOTS_DIR = RESULTS_DIR / "plots"


def resolve(path) -> Path:
    """Resolve a path relative to the project root (absolute paths are kept)."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
