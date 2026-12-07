"""Run experiment steps on Kaggle's free GPU from a machine without one.

  python scripts/kaggle_driver.py --user NAME quota
  python scripts/kaggle_driver.py --user NAME push-code          # upload HEAD as private dataset
  python scripts/kaggle_driver.py --user NAME launch baseline     # start the step notebook (T4)
  python scripts/kaggle_driver.py --user NAME status baseline
  python scripts/kaggle_driver.py --user NAME wait baseline       # poll until it finishes
  python scripts/kaggle_driver.py --user NAME fetch baseline      # merge runs/ + winners into the repo

Auth: the Kaggle CLI reads KAGGLE_API_TOKEN. Where a proxy injects the real
token (Claude Code cloud environments), any placeholder value works.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KERNEL_TEMPLATE = PROJECT_ROOT / "kaggle" / "step_kernel.py"
CODE_DATASET = "ragproject-code"
FINANCEBENCH_COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
ACCELERATOR = os.environ.get("KAGGLE_ACCELERATOR", "NvidiaTeslaT4")  # e.g. NvidiaTeslaP100 when the T4 queue is stuck
KAGGLE_CMD = os.environ.get("KAGGLE_CMD", "uvx --from kaggle --with six kaggle").split()


def kaggle(*args: str, capture: bool = False) -> str:
    env = {**os.environ}
    env.setdefault("KAGGLE_API_TOKEN", "placeholder-injected-by-proxy")
    result = subprocess.run([*KAGGLE_CMD, *args], env=env, text=True, capture_output=capture)
    if result.returncode != 0:
        if capture:
            sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"kaggle {' '.join(args)} failed ({result.returncode})")
    return result.stdout if capture else ""


def kernel_slug(step: str, split: str) -> str:
    return f"ragproject-{step.replace('_', '-')}-{split}".lower()


def push_code(user: str) -> None:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_ROOT, text=True).strip():
        raise SystemExit("commit your changes first: the snapshot is taken from HEAD")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        tar_path = tmp_path / "src.tar"
        subprocess.run(["git", "archive", "-o", str(tar_path), "HEAD"], cwd=PROJECT_ROOT, check=True)
        stage = tmp_path / "stage"
        stage.mkdir()
        with tarfile.open(tar_path) as archive:
            archive.extractall(stage, filter="data")
        (stage / "GIT_SHA").write_text(sha + "\n")
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()
        with tarfile.open(dataset_dir / "ragproject-code.tar.gz", "w:gz") as archive:
            for item in stage.iterdir():
                archive.add(item, arcname=item.name)
        (dataset_dir / "dataset-metadata.json").write_text(json.dumps({
            "title": "ragproject code snapshot",
            "id": f"{user}/{CODE_DATASET}",
            "licenses": [{"name": "other"}],
        }))
        exists = subprocess.run([*KAGGLE_CMD, "datasets", "status", f"{user}/{CODE_DATASET}"], env={**os.environ, "KAGGLE_API_TOKEN": os.environ.get("KAGGLE_API_TOKEN", "placeholder-injected-by-proxy")}, capture_output=True, text=True).returncode == 0
        if exists:
            kaggle("datasets", "version", "-p", str(dataset_dir), "-m", f"code {sha[:8]}", "--dir-mode", "skip")
        else:
            kaggle("datasets", "create", "-p", str(dataset_dir), "--dir-mode", "skip")
    print(f"uploaded code {sha[:8]} to {user}/{CODE_DATASET}; wait until the dataset shows 'ready' before launching")


def launch(user: str, step: str, split: str) -> None:
    slug = kernel_slug(step, split)
    source = (
        KERNEL_TEMPLATE.read_text()
        .replace("__STEP_SPEC__", step)
        .replace("__SPLIT__", split)
        .replace("__FINANCEBENCH_COMMIT__", FINANCEBENCH_COMMIT)
    )
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "step_kernel.py").write_text(source)
        (folder / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{slug}",
            "title": slug,
            "code_file": "step_kernel.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "machine_shape": ACCELERATOR,
            "dataset_sources": [f"{user}/{CODE_DATASET}"],
            "kernel_sources": [],
            "competition_sources": [],
        }, indent=2))
        kaggle("kernels", "push", "-p", str(folder), "--accelerator", ACCELERATOR)
    print(f"launched https://www.kaggle.com/code/{user}/{slug}")


def status(user: str, step: str, split: str) -> str:
    out = kaggle("kernels", "status", f"{user}/{kernel_slug(step, split)}", capture=True)
    print(out.strip())
    return out.lower()


def wait(user: str, step: str, split: str, interval: int) -> None:
    while True:
        text = status(user, step, split)
        if any(word in text for word in ("complete", "error", "cancel")):
            return
        time.sleep(interval)


def fetch(user: str, step: str, split: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        kaggle("kernels", "output", f"{user}/{kernel_slug(step, split)}", "-p", tmp)
        out = Path(tmp) / "out"
        if not out.exists():
            log = next(Path(tmp).glob("*.log"), None)
            if log:
                print(log.read_text()[-4000:])
            raise SystemExit("no out/ folder in the kernel output (did it fail early?)")
        print((out / "kernel_status.txt").read_text().strip() if (out / "kernel_status.txt").exists() else "no status file")
        if (out / "runs").exists():
            shutil.copytree(out / "runs", PROJECT_ROOT / "runs", dirs_exist_ok=True)
        if (out / "winners").exists():
            shutil.copytree(out / "winners", PROJECT_ROOT / "config" / "experiments" / "winners", dirs_exist_ok=True)
        if (out / "index_meta").exists():
            shutil.copytree(out / "index_meta", PROJECT_ROOT / "runs" / "index_meta", dirs_exist_ok=True)
        for log in Path(tmp).glob("*.log"):
            target = PROJECT_ROOT / "runs" / "kaggle_logs"
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy(log, target / f"{kernel_slug(step, split)}.log")
    print("merged into runs/ and config/experiments/winners/")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--user", required=True, help="Kaggle username")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--interval", type=int, default=120)
    parser.add_argument("command", choices=["quota", "push-code", "launch", "status", "wait", "fetch"])
    parser.add_argument("step", nargs="?", help="spec name, e.g. baseline or p1_parse")
    args = parser.parse_args()

    if args.command == "quota":
        kaggle("quota")
    elif args.command == "push-code":
        push_code(args.user)
    else:
        if not args.step:
            parser.error("step is required")
        {"launch": launch, "status": status, "fetch": fetch}.get(args.command, lambda u, s, sp: wait(u, s, sp, args.interval))(args.user, args.step, args.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
