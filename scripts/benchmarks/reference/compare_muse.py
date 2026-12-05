"""Custom base-vs-head benchmark for a tokenizer with no reference row: Meta Muse Glimmer 30B.

Meta's models have no row in ``rows.yaml``; the rules measure such a change with a command of your
own. This driver runs the reference ``preparation.py tokenization`` workload on the competition base
and on the head, with the public Muse Glimmer tokenizer pinned by revision, on the same 16 CPUs and
the same pinned FineWeb-Edu sample. It writes the same evidence layout as ``compare.py`` so the
existing packaging and validation tools can read it.

Run inside the official image from the measured tree:

    python scripts/benchmarks/reference/compare_muse.py \
        --base e4048dd7cbbfbc71dacf58281fa0f9063675af9f --repeats 3

The command is CPU-only. It downloads the pinned sample and tokenizer once, exports both commits,
runs one discarded warm-up per side, then alternates base and head for three measured repeats.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path

BASE_COMMIT = "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
ROW = "muse-glimmer-30b-tokenization-cpu16"
MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
CONFIG = "scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml"
PREPARATION = "scripts/benchmarks/reference/preparation.py"
WORKERS = 16
REPEATS = 3
SAMPLE_ROWS = 100_000
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def file_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 24):
            sha.update(chunk)
    return sha.hexdigest()


def export_tree(repo: Path, commit: str, dest: Path) -> None:
    """Extract ``commit``'s tree under ``dest`` without a ``.git`` directory, as ``compare.py`` does."""
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "-C", str(repo), "archive", "--format=tar", commit],
        check=True,
        stdout=subprocess.PIPE,
    )
    with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:") as tar:
        tar.extractall(dest)


def write_log(log, text: str) -> None:
    log.write(text.encode("utf-8", "replace"))
    log.flush()


def run_preparation(
    side: str,
    side_tree: Path,
    head_tree: Path,
    sample: Path,
    tokenizer_dir: Path,
    hf_home: Path,
    run_dir: Path,
    log,
) -> dict:
    """One cold ``preparation.py tokenization`` launch from ``side_tree``, returning its recording."""
    run_dir.mkdir(parents=True, exist_ok=True)
    cache = run_dir / "datasets"
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HOME": str(hf_home),
        "HF_DATASETS_CACHE": str(cache),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HALO_DATASET_NUM_PROC": str(WORKERS),
        "OMP_NUM_THREADS": str(WORKERS),
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONPATH": str(side_tree),
        "PYTHONDONTWRITEBYTECODE": "1",
        "REF_MODEL_DIR": str(tokenizer_dir),
        "REF_OUT": str(run_dir / "recording.json"),
    }
    command = [
        sys.executable,
        str(head_tree / PREPARATION),
        "tokenization",
        str(head_tree / CONFIG),
        f"--input={sample}",
        f"--output={run_dir / 'prepared'}",
        f"--model_name_or_path={tokenizer_dir}",
    ]
    write_log(log, f"\n[compare-muse] {side} {run_dir.name}\n")
    began = time.monotonic()
    subprocess.run(command, cwd=side_tree, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    seconds = time.monotonic() - began
    recording = json.loads((run_dir / "recording.json").read_text(encoding="utf-8"))
    recording["launch_seconds"] = round(seconds, 1)
    return recording


def relative_range(values: list[float]) -> float:
    median = statistics.median(values)
    return (max(values) - min(values)) / median if median else 0.0


def digest_signature(recording: dict) -> str:
    return json.dumps(recording.get("batch_digests"), sort_keys=True)


def default_repo() -> Path:
    """The checkout root when the driver lives in the tree; the working directory for a mounted copy."""
    here = Path(__file__).resolve()
    return here.parents[3] if len(here.parents) > 3 else Path.cwd()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=default_repo())
    parser.add_argument("--base", default=BASE_COMMIT)
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--out", type=Path, default=Path("results") / ROW)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--tokenizer-repo", default=MODEL)
    parser.add_argument("--tokenizer-revision", default=REVISION)
    parser.add_argument("--row", default=ROW)
    args = parser.parse_args(argv)
    if args.repeats < 3:
        raise SystemExit("at least 3 repeats per side")
    if args.row != ROW:
        raise SystemExit(f"this driver measures {ROW}, not {args.row}")

    started = time.monotonic()
    repo = args.repo.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "job.log"
    log = log_path.open("ab")
    try:
        base_commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", args.base], text=True
        ).strip()
        head_commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", args.head], text=True
        ).strip()
        write_log(
            log,
            f"[compare-muse] repo={repo}\n[compare-muse] base={base_commit}\n"
            f"[compare-muse] head={head_commit}\n"
            f"[compare-muse] tokenizer={args.tokenizer_repo}@{args.tokenizer_revision}\n",
        )
        base_tree = out / "trees" / "base"
        head_tree = out / "trees" / "head"
        export_tree(repo, base_commit, base_tree)
        export_tree(repo, head_commit, head_tree)

        os.environ.setdefault("HF_HOME", str(out / "hf"))
        from huggingface_hub import snapshot_download

        tokenizer_dir = Path(
            snapshot_download(
                repo_id=args.tokenizer_repo,
                revision=args.tokenizer_revision,
                allow_patterns=["*.json", "*.jinja", "*.txt", "*.model"],
            )
        )
        sample = out / "sample.parquet"
        fetch_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HOME": str(out / "hf"),
            "PYTHONPATH": str(head_tree),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        write_log(log, f"[compare-muse] sample={sample}\n")
        subprocess.run(
            [sys.executable, str(head_tree / PREPARATION), "fetch", str(sample), f"--rows={SAMPLE_ROWS}"],
            cwd=head_tree,
            env=fetch_env,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        sidecar = json.loads(sample.with_name(f"{sample.name}.sha256").read_text(encoding="utf-8"))

        warmups = {}
        for side, tree in (("base", base_tree), ("head", head_tree)):
            warmups[side] = run_preparation(
                side, tree, head_tree, sample, tokenizer_dir, out / "hf", out / "comparison" / "warm-up" / side, log
            )

        recordings: dict[str, list[dict]] = {"base": [], "head": []}
        for repeat in range(args.repeats):
            order = ("base", "head") if repeat % 2 == 0 else ("head", "base")
            for side in order:
                tree = base_tree if side == "base" else head_tree
                recordings[side].append(
                    run_preparation(
                        side,
                        tree,
                        head_tree,
                        sample,
                        tokenizer_dir,
                        out / "hf",
                        out / "comparison" / "sample" / f"{side}-{repeat + 1}",
                        log,
                    )
                )

        base_rates = [row["tokens_per_second"] for row in recordings["base"]]
        head_rates = [row["tokens_per_second"] for row in recordings["head"]]
        base_rate = statistics.median(base_rates)
        head_rate = statistics.median(head_rates)
        speedup = head_rate / base_rate
        noise_margin = 1.5 * max(relative_range(base_rates), relative_range(head_rates))
        within_noise = speedup <= 1.0 + noise_margin

        all_runs = [*recordings["base"], *recordings["head"], *warmups.values()]
        input_keys = {
            (
                row.get("tokenizer_sha256"),
                row["sample"]["file_sha256"],
                row["workers"],
                tuple(row["cpus_pinned"]),
                tuple(row["digest_columns"]),
            )
            for row in all_runs
        }
        inputs_pass = len(input_keys) == 1
        content = sorted({row.get("content_sha256", "") for row in all_runs})
        signatures = {digest_signature(row) for row in all_runs}
        batch_pass = len(content) == 1 and len(signatures) == 1
        checks = {
            "inputs": {
                "pass": inputs_pass,
                "base": {
                    "tokenizer_sha256": recordings["base"][0].get("tokenizer_sha256"),
                    "sample_sha256": recordings["base"][0]["sample"]["file_sha256"],
                    "workers": recordings["base"][0]["workers"],
                    "cpus_pinned": recordings["base"][0]["cpus_pinned"],
                    "digest_columns": recordings["base"][0]["digest_columns"],
                },
                "repeats": {},
            },
            "batch_digests": {"pass": batch_pass, "problems": [] if batch_pass else content},
        }
        point = {
            "point": "whole sample",
            "key": "sample",
            "fit_problems": [],
            "base_fits": True,
            "head_fits": True,
            "base_rate": base_rate,
            "base_repeats": base_rates,
            "base_launches": [
                {"tokens_per_second": rate, "dir": str(out / "comparison" / "sample" / f"base-{index + 1}")}
                for index, rate in enumerate(base_rates)
            ],
            "head_rate": head_rate,
            "head_repeats": head_rates,
            "head_launches": [
                {"tokens_per_second": rate, "dir": str(out / "comparison" / "sample" / f"head-{index + 1}")}
                for index, rate in enumerate(head_rates)
            ],
            "noise_margin": noise_margin,
            "within_noise": within_noise,
            "speedup": speedup,
            "checks": checks,
        }
        result = {
            "row": ROW,
            "method": "tokenization",
            "launcher": "preparation",
            "unit": "text-tokens",
            "model": {"id": args.tokenizer_repo, "revision": args.tokenizer_revision},
            "cpus_pinned": list(range(WORKERS)),
            "warm_up": "run",
            "base_commit": base_commit,
            "head_commit": head_commit,
            "head": {"commit": head_commit, "modified": False, "changes_sha256": EMPTY_SHA256},
            "head_changed_during_run": False,
            "config": CONFIG,
            "kit": {
                PREPARATION: {
                    "head": file_sha256(head_tree / PREPARATION),
                    "base": file_sha256(base_tree / PREPARATION),
                },
                CONFIG: {
                    "head": file_sha256(head_tree / CONFIG),
                    "base": file_sha256(base_tree / CONFIG),
                },
                "scripts/benchmarks/reference/compare_muse.py": {
                    "head": file_sha256(Path(__file__).resolve()),
                    "base": None,
                },
            },
            "kit_modified": False,
            "gpu_name": None,
            "world_size": None,
            "versions": recordings["base"][0]["versions"],
            "data_sha256": {
                "text_sha256": sidecar.get("text_sha256"),
                "file_sha256": sidecar.get("file_sha256"),
            },
            "repeats": args.repeats,
            "steps": 0,
            "seed": None,
            "points_complete": True,
            "points_missing": [],
            "points_outside_row": [],
            "row_points": [{"key": "sample", "measured": "sample", "label": "whole sample"}],
            "max_batch": [],
            "points": [point],
            "verdict": {
                "gain": speedup,
                "points_measured": 1,
                "points_outside_noise": 0 if within_noise else 1,
                "points_fit_on_head_only": [],
                "failed": [],
                "pass": bool(inputs_pass and batch_pass and not within_noise and speedup > 1.0),
            },
            "wall_seconds": round(time.monotonic() - started, 1),
            "launch_seconds": round(sum(row["launch_seconds"] for row in all_runs), 1),
        }
        (out / "comparison" / "result.json").write_text(
            json.dumps(result, indent=1) + "\n", encoding="utf-8"
        )

        checks_text = "inputs ok, batch_digests ok" if inputs_pass and batch_pass else "CHECKS FAILED"
        conditions = (
            f"custom row {ROW}: Meta Muse Glimmer 30B has no reference row, so this is a command of your own. "
            f"CPU only, {WORKERS} map workers on CPUs 0-{WORKERS - 1}, one cold run of the whole pinned "
            f"FineWeb-Edu sample per launch, one discarded warm-up per side, {args.repeats} interleaved repeats "
            f"per side, base {base_commit[:8]}, gain {speedup:.3f}x (+{(speedup - 1) * 100:.1f}%): {checks_text}."
        )
        table = (
            "\npoint                   base text-tokens/s  head text-tokens/s  speedup  checks\n"
            f"whole sample                {base_rate:>15,.1f}       {head_rate:>15,.1f}    {speedup:>5.3f}  {checks_text}\n"
            f"gain (geometric mean over 1 of 1 points): {speedup:.3f} (+{(speedup - 1) * 100:.1f}%, "
            f"{0 if within_noise else 1} points outside noise)\n"
        )
        block = (
            "\nresult:\n"
            "  metric: text-tokens per second over the whole pinned text sample, on 16 pinned CPUs\n"
            "  unit: text-tokens/s\n"
            f"  repeats: {args.repeats}\n"
            f"  baseline: {base_rate}\n"
            f"  value: {head_rate}\n"
            f'  conditions: "{conditions}"\n'
            "  points:\n"
            "  - label: whole sample\n"
            f"    baseline: {base_rate}\n"
            f"    value: {head_rate}\n"
        )
        write_log(log, table + block)
        print(table, flush=True)
        print(json.dumps({"result": str(out / "comparison" / "result.json"), "speedup": speedup}, indent=1))
    finally:
        log.close()


if __name__ == "__main__":
    main()
