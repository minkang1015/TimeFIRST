"""Install the pinned TimeFIRST environments on Linux, or check an existing installation."""

import argparse
from pathlib import Path
import subprocess
import sys

from adapt import adapt

SETUP = Path(__file__).resolve().parent
ROOT = SETUP.parent
UPSTREAMS = {}
for line in (SETUP / "upstreams.txt").read_text().splitlines():
    model, project, revision = line.split()
    UPSTREAMS[model] = (project, revision)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()


def checkout(model, repo, check_only):
    project, revision = UPSTREAMS[model]
    if not repo.exists() and not check_only:
        subprocess.run(["git", "clone", "--no-checkout", f"https://github.com/{project}.git", repo],
                       check=True)
        git(repo, "-c", "core.autocrlf=false", "checkout", "--detach", revision)
    if not (repo / ".git").exists() or git(repo, "rev-parse", "HEAD") != revision:
        raise RuntimeError(f"Expected {project} at {revision} in {repo}")
    adapt(model, repo, check_only)


def install(model, root, check_only):
    if model == "core":
        env = root / ".venv/kaggle"
    else:
        base = root / "baselines" / model
        env = base / "venv"
        repo = base / "repo"
        checkout(model, repo, check_only)

    python = env / "bin/python"
    req = SETUP / "requirements" / f"{model}.txt"
    if not check_only:
        if env.exists() and not (env / "pyvenv.cfg").is_file():
            raise RuntimeError(f"Not a virtual environment: {env}")
        if not env.exists():
            subprocess.run([sys.executable, "-m", "venv", env], check=True)
        pip = [python, "-m", "pip", "install", "--no-deps"]
        # The pinned RCTGAN, RDT and SDMetrics metadata predates Python 3.12.
        flags = ["--ignore-requires-python"] if model == "rctgan" else []
        options = flags.copy()
        if model != "core":
            options.extend(["--extra-index-url", "https://download.pytorch.org/whl/cu128"])
        if model in ("rdbdiff", "reldiff"):
            options.extend(["--find-links", "https://data.pyg.org/whl/torch-2.9.0+cu128.html"])
        subprocess.run([*pip, *options, "-r", req], check=True)
        if model not in ("core", "clavaddpm"):
            subprocess.run([*pip, *flags, "-e", repo], check=True)
    subprocess.run([python, SETUP / "verify.py", req], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", metavar="MODEL",
                        help="core or any model in setup/upstreams.txt (default: all)")
    parser.add_argument("--check", action="store_true", help="Verify only, without installing")
    parser.add_argument("--root", type=Path, default=ROOT, help="TimeFIRST checkout")
    args = parser.parse_args()
    models = ["core", *UPSTREAMS]
    if set(args.models) - set(models):
        parser.error("choose from: " + ", ".join(models))
    if not args.check and (sys.platform != "linux" or sys.version_info[:2] != (3, 12)):
        parser.error("use Python 3.12 on Linux for installation")
    for name in args.models or models:
        print(f"== {name} ==", flush=True)
        install(name, args.root.resolve(), args.check)


if __name__ == "__main__":
    main()
