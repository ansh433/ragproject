"""Kaggle notebook (script kernel) that runs ONE experiment step on a GPU.

Pushed by scripts/kaggle_driver.py, which fills in the three constants below.
Inputs:  the private dataset <user>/ragproject-code (repo snapshot + GIT_SHA).
Outputs: /kaggle/working/out/  -> runs/, winners, index metadata, kernel log.
Everything heavy (FinanceBench PDFs, parse caches, Chroma) lives in /tmp and
is not saved.
"""

import glob
import os
import shutil
import subprocess
import sys
import tarfile
import time

STEP_SPEC = "__STEP_SPEC__"  # e.g. baseline, p1_parse
SPLIT = "__SPLIT__"  # dev | test
FINANCEBENCH_COMMIT = "__FINANCEBENCH_COMMIT__"

WORK = "/tmp/rp"
OUT = "/kaggle/working/out"
PINNED = [
    "chromadb==1.5.9",
    "sentence-transformers==5.5.1",
    "pypdf==7.2.0",
    "pdfplumber==0.11.11",
    "pydantic==2.13.4",
    "pyyaml",
    "python-dotenv",
]


def sh(cmd: str, cwd: str | None = None) -> None:
    print(f"\n$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def unpack_code() -> None:
    if os.path.exists(WORK):
        shutil.rmtree(WORK)
    tarballs = glob.glob("/kaggle/input/**/ragproject-code.tar.gz", recursive=True)
    if tarballs:
        os.makedirs(WORK)
        with tarfile.open(tarballs[0]) as archive:
            archive.extractall(WORK, filter="data")
        return
    # Kaggle may have extracted the archive itself
    for marker in glob.glob("/kaggle/input/**/experiments/runner.py", recursive=True):
        shutil.copytree(os.path.dirname(os.path.dirname(marker)), WORK)
        return
    raise SystemExit("code snapshot not found under /kaggle/input")


def save_outputs() -> None:
    os.makedirs(OUT, exist_ok=True)
    for source, target in (("runs", "runs"), ("config/experiments/winners", "winners")):
        path = os.path.join(WORK, source)
        if os.path.exists(path):
            shutil.copytree(path, os.path.join(OUT, target), dirs_exist_ok=True)
    for meta in glob.glob(f"{WORK}/data/processed/*/index_meta.json"):
        key = os.path.basename(os.path.dirname(meta))
        os.makedirs(f"{OUT}/index_meta", exist_ok=True)
        shutil.copy(meta, f"{OUT}/index_meta/{key}.json")


def main() -> None:
    started = time.time()
    if sys.version_info < (3, 11):
        raise SystemExit(f"Python {sys.version} is too old; the project needs 3.11+")
    unpack_code()
    sh("pip install -q " + " ".join(PINNED))
    sh("nvidia-smi || true")

    fb = f"{WORK}/data/external/financebench"
    sh(f"git clone -q https://github.com/patronus-ai/financebench {fb}")
    sh(f"git -C {fb} checkout -q {FINANCEBENCH_COMMIT}")

    status = "ok"
    try:
        sh(f"python scripts/run_experiment.py --spec {STEP_SPEC} --split {SPLIT} --resume", cwd=WORK)
        if SPLIT == "dev":
            sh(f"python scripts/run_experiment.py --spec {STEP_SPEC} --split {SPLIT} --select", cwd=WORK)
    except subprocess.CalledProcessError as error:
        status = f"failed: {error}"
        raise
    finally:
        save_outputs()
        with open(f"{OUT}/kernel_status.txt", "w") as file:
            file.write(f"{STEP_SPEC} {SPLIT} {status} {time.time() - started:.0f}s\n")
        print(f"finished: {status} after {(time.time() - started) / 60:.1f} min", flush=True)


main()
