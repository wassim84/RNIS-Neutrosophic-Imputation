import argparse
import shutil
from pathlib import Path


def _safe_delete_path(path: Path, project_root: Path) -> bool:
    try:
        resolved = path.resolve()
        root_resolved = project_root.resolve()
    except Exception:
        return False

    if resolved == root_resolved:
        return False

    if root_resolved not in resolved.parents:
        return False

    if not resolved.exists():
        return True

    if resolved.is_file():
        resolved.unlink(missing_ok=True)
        return True

    shutil.rmtree(resolved, ignore_errors=True)
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Delete generated result folders")
    parser.add_argument("--yes", action="store_true", help="Delete without confirmation")
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parents[2]
    targets = [project_root / "results"]

    existing = [p for p in targets if p.exists()]
    if not existing:
        print("No result folders found.")
        return 0

    if not args.yes:
        print("This will delete:")
        for p in existing:
            print(str(p))
        resp = input("Continue? [y/N]: ").strip().lower()
        if resp not in {"y", "yes"}:
            print("Canceled.")
            return 1

    ok = True
    for p in targets:
        if not _safe_delete_path(p, project_root):
            print(f"Skipped (unsafe): {p}")
            ok = False
            continue

        if p.exists():
            print(f"Failed to delete: {p}")
            ok = False
        else:
            print(f"Deleted: {p}")

    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
