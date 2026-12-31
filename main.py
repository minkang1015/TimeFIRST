"""Orchestrator — runs baseline adapters as subprocesses in their own venvs. (main env)

Contract: main does not import baseline dependencies; it communicates only via CSVs
in data/{ds}/generating/.

  python3 new/main.py skeleton --ds berka                         # g -> skeleton_useg.csv
  python3 new/main.py train    --method rtf --ds berka [--epochs 50]
  python3 new/main.py train    --method clavaddpm --ds berka --treatment aprime   # A' retrain
  python3 new/main.py generate --method rtf --ds berka --treatment base|sreal|useg
  python3 new/main.py generate --method clavaddpm --ds berka --treatment sreal|useg|aprime
  python3 new/main.py eval     --ds berka --tags sreal_rtf useg_rtf [--coupling rtf]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

NEW = os.path.dirname(os.path.abspath(__file__))
METHODS = [d for d in sorted(os.listdir(os.path.join(NEW, "baselines")))
           if os.path.isdir(os.path.join(NEW, "baselines", d))] if os.path.isdir(os.path.join(NEW, "baselines")) else []


def run_adapter(method, args):
    bdir = os.path.join(NEW, "baselines", method)
    py = os.path.join(bdir, "venv", "bin", "python")
    adapter = os.path.join(bdir, "adapter.py")
    assert os.path.exists(py), f"venv missing: {py} — set up baselines/{method}"
    assert os.path.exists(adapter), f"adapter missing: {adapter}"
    cmd = [py, adapter] + args
    print(f"[main] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=bdir).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["skeleton", "train", "generate", "eval"])
    ap.add_argument("--method", help=f"name under baselines/ (currently: {METHODS})")
    ap.add_argument("--ds", required=True)
    ap.add_argument("--treatment", default="base")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--nmode", default="matched", choices=["matched", "free", "gn"],
                    help="N supply mode: matched=real N (default), free=model's own mechanism, gn=resample g's Ñ")
    ap.add_argument("--tags", nargs="*", help="for eval: list of <arm>_<method>")
    ap.add_argument("--coupling", help="for eval: method name to run the coupling probe on")
    a = ap.parse_args()

    if a.cmd == "skeleton":  # g: generate T' skeleton (main env — needs only numpy/scipy)
        cmd = [sys.executable, os.path.join(NEW, "g", "lgcp_t.py"), a.ds, str(a.seed), a.nmode]
        sys.exit(subprocess.run(cmd).returncode)

    if a.cmd == "eval":
        rc = 0
        if a.tags:
            cmd = [sys.executable, os.path.join(NEW, "eval", "quick_panel.py"), a.ds] + a.tags
            rc |= subprocess.run(cmd).returncode
        if a.coupling:
            cmd = [sys.executable, os.path.join(NEW, "eval", "coupling_probe.py"), a.ds, a.coupling]
            rc |= subprocess.run(cmd).returncode
        sys.exit(rc)

    assert a.method, "--method required"
    args = [a.cmd, "--ds", a.ds, "--seed", str(a.seed)]
    if a.nmode != "matched":
        args += ["--nmode", a.nmode]  # pass only non-default mode (back-compat with adapters that don't support it)
    if a.cmd == "train":
        args += ["--epochs", str(a.epochs)]
        if a.treatment != "base":
            args += ["--treatment", a.treatment]  # e.g. clavaddpm --treatment aprime (A' retrain)
    else:
        args += ["--treatment", a.treatment]
    sys.exit(run_adapter(a.method, args))


if __name__ == "__main__":
    main()
