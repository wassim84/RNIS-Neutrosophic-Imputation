#!/usr/bin/env python3
"""
Remove generated figures (images only) before a fresh pipeline run.

Only image files are deleted (png, jpg, jpeg, svg, pdf, eps, tif, tiff).
Datasets, CSV and JSON files are never touched, and the protected folders
(datasets/, data/, paper/, reports/) are skipped entirely.

Usage:
    python -m rnis.clean_plots [--config config.json] [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path

from rnis.paths import ROOT

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".svg", ".pdf", ".eps", ".tif", ".tiff"}

# Output folders scanned recursively
OUTPUT_DIRS = ["results"]

# Never descend into these
PROTECTED_DIRS = {"datasets", "data", "paper", "reports", "src", "scripts", ".git", "tests",
                  "__pycache__", "catboost_info"}


def _is_protected(path: Path, root: Path) -> bool:
    try:
        parts = path.resolve().relative_to(root).parts
    except ValueError:
        # Outside the project root: refuse
        return True
    return any(p in PROTECTED_DIRS for p in parts)


def collect_images(project_root: Path, config_path: Path = None):
    root = project_root.resolve()
    dirs = [root / d for d in OUTPUT_DIRS]

    # Add the outdir from config (if any)
    if config_path is not None and config_path.exists():
        try:
            with open(config_path) as f:
                outdir = json.load(f).get("outdir")
            if outdir:
                dirs.append((root / outdir).resolve())
        except Exception as e:
            print(f"Warning: could not read {config_path}: {e}")

    found = set()
    for d in dirs:
        if not d.is_dir() or _is_protected(d, root):
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not _is_protected(p, root):
                found.add(p.resolve())

    # Project root, non-recursive
    for p in root.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            found.add(p.resolve())

    return sorted(found)


def clean_plots(project_root: Path, config_path: Path = None, dry_run: bool = False) -> int:
    root = project_root.resolve()
    files = collect_images(root, config_path)
    if not files:
        print("[clean] No figures to remove.")
        return 0

    verb = "Would remove" if dry_run else "Removing"
    print(f"[clean] {verb} {len(files)} figure(s):")
    errors = 0
    for p in files:
        print(f"  - {p.relative_to(root)}")
        if not dry_run:
            try:
                p.unlink()
            except OSError as e:
                print(f"    ! {e}")
                errors += 1
    if dry_run:
        print("[clean] Dry run: nothing deleted.")
    return 1 if errors else 0


def main():
    parser = argparse.ArgumentParser(description="Remove generated figures (images only)")
    parser.add_argument("--config", default="config.json", help="Path to config.json (for outdir)")
    parser.add_argument("--dry-run", action="store_true", help="List files without deleting")
    args = parser.parse_args()

    config_path = ROOT / args.config
    return clean_plots(ROOT, config_path, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
