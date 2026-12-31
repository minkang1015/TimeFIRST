"""Run TimeFIRST from source files through the six empirical tables."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "setup" / "contract_hashes.json"


def check_files(prefix):
    errors = []
    for name, expected in json.loads(MANIFEST.read_text()).items():
        if not name.startswith(prefix):
            continue
        path = ROOT / name
        if not path.is_file():
            errors.append(f"missing {name}")
            continue
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            errors.append(f"{name}: expected {expected}, found {actual}")
    if errors:
        raise SystemExit("Paper data verification failed:\n" + "\n".join(errors))
    print(f"Verified {prefix} inputs against {MANIFEST.name}", flush=True)


def run(*args):
    print("+", *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["all", "data", "generation", "evaluation", "tables"],
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="CPU processes for diagnostics and utility",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse this checkout's existing run; keep all inputs and settings unchanged",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if any reported number differs at paper precision",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    if args.stage in ("all", "data"):
        check_files("poc/")
        existing = [
            name for name in ("data", "models", "results") if (ROOT / name).exists()
        ]
        if existing and not args.resume:
            parser.error(
                f"Found {existing}. Use a fresh checkout or --resume with unchanged sources."
            )
        run("build_contract.py")
        check_files("data/")
    if args.stage in ("all", "generation"):
        if args.stage == "generation":
            check_files("data/")
        run("setup/install.py", "--check")
        run("run_expanded.py", "generate")
        run("run_expanded.py", "privacy")
        run("run_expanded.py", "sweep")
    if args.stage in ("all", "evaluation"):
        if args.stage == "evaluation":
            check_files("data/")
        run("run_expanded.py", "evaluate")
        run("-m", "eval.expanded_diagnostics", "--workers", str(args.workers))
        run("eval/utility.py", "--layout", "expanded", "--workers", str(args.workers))
    if args.stage in ("all", "evaluation", "tables"):
        run("-m", "eval.paper", *(["--check"] if args.check else []))


if __name__ == "__main__":
    main()
