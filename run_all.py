#!/usr/bin/env python3
"""
RNIS Pipeline Runner

Usage:
    python run_all.py phase1 [--config config.json]
    python run_all.py phase2 --original data/dataset.csv [--config config.json] [--phase1 results/phase1/best_imputed_dataset.csv]
    python run_all.py plots
    python run_all.py compare [--config config.json]
    python run_all.py ga [--config config.json] [--original data/dataset.csv]
    python run_all.py rowwise [--config config.json] [--original data/dataset.csv] [--regressors Ridge ...] [--seeds 5]

    # Run full sequence (Phase 1 -> Phase 2 -> Plots); old figures are removed first
    python run_all.py full --original data/dataset.csv [--keep-plots]

    # Remove generated figures only (CSV/JSON/datasets untouched)
    python run_all.py clean [--dry-run]

    # Any command accepts --clean-plots to remove old figures before running
"""

import argparse
import subprocess
import sys
import json
import os
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC_DIR))

from rnis.clean_plots import clean_plots
from rnis.paths import PHASE1_DIR

def _run(cmd, cwd: Path) -> int:
    print("\n$ " + " ".join(cmd))
    # flush stdout to ensure order
    sys.stdout.flush()
    # make the rnis package importable in the child process
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC_DIR), env.get("PYTHONPATH")]))
    try:
        p = subprocess.run(cmd, cwd=str(cwd), env=env)
        return int(p.returncode)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 130
    except Exception as e:
        print(f"Error running command: {e}")
        return 1

def run_phase1(args, project_root, python_exe):
    print("\n" + "="*50)
    print("PHASE 1: Classic Imputation & Missingness Analysis")
    print("="*50)
    
    cmd = [python_exe, "-m", "rnis.pipeline.phase1_imputation"]
    if args.config:
        cmd.extend(["--config", args.config])
        
    return _run(cmd, cwd=project_root)

def run_phase2(args, project_root, python_exe):
    print("\n" + "="*50)
    print("PHASE 2: Neutrosophic Imputation (Single Level)")
    print("="*50)
    
    # Check for original dataset
    original_path = args.original
    if not original_path:
        # Try to read from config if not provided
        config_path = project_root / (args.config if args.config else "config.json")
        if config_path.exists():
            try:
                with open(config_path) as f:
                    cfg = json.load(f)
                original_path = cfg.get("dataset_path")
            except:
                pass
    
    if not original_path:
        print("Error: --original <path> is required for Phase 2 (or must be in config.json)")
        return 1
        
    cmd = [python_exe, "-m", "rnis.pipeline.phase2_neutrosophic"]
    if args.config:
        cmd.extend(["--config", args.config])
    
    # Default for phase1 input if not specified
    phase1_input = args.phase1 if hasattr(args, 'phase1') and args.phase1 else str(PHASE1_DIR / "best_imputed_dataset.csv")
    cmd.extend(["--phase1", phase1_input])
    
    cmd.extend(["--original", original_path])
        
    return _run(cmd, cwd=project_root)


def run_plots(args, project_root, python_exe):
    print("\n" + "="*50)
    print("PLOTS: Phase 1 vs Phase 2 Comparison")
    print("="*50)
    
    # List of visualization modules (rnis.plots.*) to run in order
    scripts = [
        "rank_regressors",           # Generates ranking data
        "plot_rankings",             # Visualizes rankings
        "plot_comparison",           # Basic comparison
        "plot_phase2_improvements",  # GA improvements
        "plot_superiority",          # Win/Loss & Radar charts
        "plot_alternative_proofs",   # Boxplots, Slope charts
        "plot_advanced_comparison",  # Advanced metrics
        "plot_3methods_per_regressor",  # Per-regressor curves (plots/per_regressor/)
        "plot_new_comparisons",         # Heatmap, facets, bump chart (plots/new_comparisons/)
        "plot_rowwise"                  # Row-wise correction figures (plots/rowwise/), skipped if not run
    ]

    for script in scripts:
        script_path = SRC_DIR / "rnis" / "plots" / f"{script}.py"
        if script_path.exists():
            print(f"\n[Plotting] Running {script}...")
            rc = _run([python_exe, "-m", f"rnis.plots.{script}"], cwd=project_root)
            if rc != 0:
                print(f"Warning: {script} exited with error code {rc}")
        else:
            print(f"Warning: {script} not found, skipping.")
            
    return 0

def run_compare(args, project_root, python_exe):
    print("\n" + "="*50)
    print("ALTERNATIVE A: Single Master Comparison (Phase 1 + Phase 2 across levels)")
    print("="*50)
    
    cmd = [python_exe, "-m", "rnis.pipeline.compare_phase1_phase2"]
    if args.config:
        cmd.extend(["--config", args.config])
        
    return _run(cmd, cwd=project_root)

def run_ga(args, project_root, python_exe):
    print("\n" + "="*50)
    print("ALTERNATIVE B: Neutrosophic GA across all levels")
    print("="*50)
    
    cmd = [python_exe, "-m", "rnis.pipeline.phase2_neutrosophic_ga", "--phase1_dir", str(PHASE1_DIR)]
    if args.config:
        cmd.extend(["--config", args.config])
        
    if hasattr(args, 'original') and args.original:
        cmd.extend(["--original", args.original])
        
    return _run(cmd, cwd=project_root)

def run_rowwise(args, project_root, python_exe):
    print("\n" + "="*50)
    print("ALTERNATIVE C: Row-wise neutrosophic correction of the whole f_max column")
    print("="*50)

    cmd = [python_exe, "-m", "rnis.pipeline.phase2_rowwise"]
    if args.config:
        cmd.extend(["--config", args.config])
    if getattr(args, "original", None):
        cmd.extend(["--original", args.original])
    if getattr(args, "regressors", None):
        cmd.extend(["--regressors", *args.regressors])
    if getattr(args, "seeds", None) is not None:
        cmd.extend(["--seeds", str(args.seeds)])

    rc = _run(cmd, cwd=project_root)
    if rc != 0:
        return rc

    plot_cmd = [python_exe, "-m", "rnis.plots.plot_rowwise"]
    if args.config:
        plot_cmd.extend(["--config", args.config])
    return _run(plot_cmd, cwd=project_root)

def run_clean(args, project_root):
    print("\n" + "="*50)
    print("CLEAN: Removing generated figures")
    print("="*50)

    config_path = project_root / (args.config if getattr(args, "config", None) else "config.json")
    return clean_plots(project_root, config_path, dry_run=getattr(args, "dry_run", False))

def main():
    parser = argparse.ArgumentParser(description="RNIS Pipeline Runner")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Common arguments
    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument("--config", default="config.json", help="Path to config.json")
    parent_parser.add_argument("--clean-plots", action="store_true", help="Remove old figures before running")
    
    # Phase 1
    p1_parser = subparsers.add_parser("phase1", parents=[parent_parser], help="Run Phase 1 (Classic Imputation)")
    
    # Phase 2
    p2_parser = subparsers.add_parser("phase2", parents=[parent_parser], help="Run Phase 2 (Neutrosophic Imputation)")
    p2_parser.add_argument("--original", help="Path to original complete dataset")
    p2_parser.add_argument("--phase1", default=str(PHASE1_DIR / "best_imputed_dataset.csv"), help="Input from Phase 1")
    
    # Plots
    plots_parser = subparsers.add_parser("plots", parents=[parent_parser], help="Generate Comparison Plots")
    
    # Alternative A: Compare
    compare_parser = subparsers.add_parser("compare", parents=[parent_parser], help="Run Alternative A (Compare Phase1+2)")
    
    # Alternative B: GA
    ga_parser = subparsers.add_parser("ga", parents=[parent_parser], help="Run Alternative B (Neutrosophic GA)")
    ga_parser.add_argument("--original", help="Path to original complete dataset")

    # Alternative C: Row-wise correction of the whole f_max column
    rw_parser = subparsers.add_parser("rowwise", parents=[parent_parser], help="Run Alternative C (row-wise neutrosophic correction)")
    rw_parser.add_argument("--original", help="Path to original complete dataset")
    rw_parser.add_argument("--regressors", nargs="+", help="Regressors to evaluate (default: config rowwise.regressors)")
    rw_parser.add_argument("--seeds", type=int, help="Override number of seeds")

    # Full Sequence
    full_parser = subparsers.add_parser("full", parents=[parent_parser], help="Run Phase 1 -> Phase 2 GA -> Plots")
    full_parser.add_argument("--original", required=True, help="Path to original complete dataset")
    full_parser.add_argument("--keep-plots", action="store_true", help="Keep old figures (default: remove them before Phase 1)")

    # Clean figures
    clean_parser = subparsers.add_parser("clean", parents=[parent_parser], help="Remove generated figures (images only)")
    clean_parser.add_argument("--dry-run", action="store_true", help="List files without deleting")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 0
        
    project_root = Path(__file__).resolve().parent
    python_exe = sys.executable

    if args.command == "clean":
        return run_clean(args, project_root)

    if args.command == "full":
        do_clean = not args.keep_plots or args.clean_plots
    else:
        do_clean = getattr(args, "clean_plots", False)
    if do_clean:
        rc = run_clean(args, project_root)
        if rc != 0: return rc

    if args.command == "phase1":
        return run_phase1(args, project_root, python_exe)
        
    elif args.command == "phase2":
        return run_phase2(args, project_root, python_exe)
        
    elif args.command == "plots":
        return run_plots(args, project_root, python_exe)
        
    elif args.command == "compare":
        return run_compare(args, project_root, python_exe)
        
    elif args.command == "ga":
        return run_ga(args, project_root, python_exe)

    elif args.command == "rowwise":
        return run_rowwise(args, project_root, python_exe)

    elif args.command == "full":
        # 1. Phase 1
        rc = run_phase1(args, project_root, python_exe)
        if rc != 0: return rc
        
        # 2. Neutrosophic GA (Crucial for plots)
        # We run the GA version because it generates the summary CSVs needed by plots
        rc = run_ga(args, project_root, python_exe)
        if rc != 0: return rc
        
        # 3. Plots
        return run_plots(args, project_root, python_exe)
        
    return 0

if __name__ == "__main__":
    sys.exit(main())
