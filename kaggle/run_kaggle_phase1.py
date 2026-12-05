"""
Module: kaggle.run_kaggle_phase1
Dual-GPU (Kaggle T4 x2) parallel runner for Phase 1 Residual QiER-SAC-NMPC.

Usage:
    python kaggle/run_kaggle_phase1.py --preset quick
    python kaggle/run_kaggle_phase1.py --preset full
"""
import argparse
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import torch


FULL_SEEDS_6J = [42, 2032, 2033, 2034, 2035]


def _run_worker(job: tuple[str, list[str], str]) -> tuple[str, float, int]:
    """Launches a subprocess pinned to its assigned CUDA device and capped CPU threads."""
    name, cli_args, device = job
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"

    cmd = [sys.executable, "-u", "train_residual_sac.py", *cli_args, "--device", device]
    print(f"[LAUNCH] {name} on {device}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, check=False)
    dt = time.time() - t0
    print(f"[DONE]   {name} on {device} | exit={proc.returncode} | time={dt:.1f}s", flush=True)
    return name, dt, proc.returncode


def build_jobs(preset: str, gpu_count: int) -> list[tuple[str, list[str], str]]:
    def _dev(idx: int) -> str:
        if gpu_count >= 2:
            return f"cuda:{idx % gpu_count}"
        if gpu_count == 1:
            return "cuda:0"
        return "cpu"

    raw_specs: list[tuple[str, list[str]]] = []
    if preset == "quick":
        raw_specs.append(("nominal_4j_both_s42", ["--mode", "nominal", "--variant", "both", "--seed", "42", "--episodes", "150"]))
        raw_specs.append(("random_6j_both_s42", ["--mode", "6j_single", "--variant", "both", "--seed", "42", "--episodes", "250"]))
    elif preset == "quick_6j":
        raw_specs.append(("random_6j_qier_s42", ["--mode", "6j_single", "--variant", "qier", "--seed", "42", "--episodes", "200"]))
        raw_specs.append(("random_6j_uniform_s42", ["--mode", "6j_single", "--variant", "uniform", "--seed", "42", "--episodes", "200"]))
    elif preset == "full":
        raw_specs.append(("nominal_4j_both_s42", ["--mode", "nominal", "--variant", "both", "--seed", "42", "--episodes", "150"]))
        for s in FULL_SEEDS_6J:
            for v in ("qier", "uniform"):
                raw_specs.append(
                    (f"random_6j_{v}_s{s}", ["--mode", "6j_single", "--variant", v, "--seed", str(s), "--episodes", "300"])
                )
    else:
        raise ValueError(f"Unsupported preset: {preset}")

    return [(name, args, _dev(i)) for i, (name, args) in enumerate(raw_specs)]


def package_outputs() -> Path:
    kaggle_working = Path("/kaggle/working")
    zip_path = (kaggle_working / "kaggle_residual_outputs.zip") if kaggle_working.exists() else Path("kaggle_residual_outputs.zip")

    patterns = [
        ("weights", "residual_*.pt"),
        ("experiments", "residual_*.json"),
        ("experiments", "residual_eval_*.md"),
    ]
    files_to_zip: list[Path] = []
    for folder, pat in patterns:
        p = Path(folder)
        if p.exists():
            files_to_zip.extend(sorted(p.glob(pat)))

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files_to_zip:
            zf.write(f, arcname=f.as_posix())

    print(f"[PACKED] {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB, {len(files_to_zip)} files)", flush=True)
    return zip_path


def main():
    parser = argparse.ArgumentParser(description="Kaggle T4 x2 Phase 1 Residual Parallel Runner")
    parser.add_argument("--preset", type=str, default="quick", choices=["quick", "quick_6j", "full"])
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    max_workers = 2 if gpu_count >= 2 else 1
    print("=" * 84)
    print(f"KAGGLE PHASE 1 RUNNER | preset={args.preset} | GPUs={gpu_count} | workers={max_workers}")
    for g in range(gpu_count):
        print(f"  GPU {g}: {torch.cuda.get_device_name(g)}")
    print("=" * 84, flush=True)

    jobs = build_jobs(args.preset, gpu_count)
    t_all = time.time()

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_worker, j) for j in jobs]
        for fut in as_completed(futs):
            name, dt, rc = fut.result()
            if rc != 0:
                raise RuntimeError(f"Worker '{name}' exited with non-zero code {rc}")

    print(f"\nAll training jobs finished in {time.time() - t_all:.1f}s", flush=True)

    if not args.skip_eval:
        print("\nRunning experiments/eval_residual.py ...", flush=True)
        subprocess.run([sys.executable, "-u", "-m", "experiments.eval_residual", "--device", "cpu"], check=True)

    package_outputs()


if __name__ == "__main__":
    main()
