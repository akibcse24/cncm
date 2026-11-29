"""Private Kaggle TPU v5e-8 (`TpuV5E8`) Launcher for Path A V8 `CNCM-DeltaNet` Sidecar CONCEPT-HEAD training (9-Hour, 2nd account).

Uses the exact Kaggle TPU v5e-8 environment sanitization and staging recipe verified in
`crytonixanonigale/ctx0an-tpu-v5e-8` (KernelWorkerStatus.COMPLETE).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def _find_code_source() -> Path:
    input_root = Path("/kaggle/input")
    if input_root.exists():
        for zf in input_root.rglob("ctx0an_src.zip"):
            return zf
        for match in input_root.rglob("train_sidecar_tpu_v5e8.py"):
            return match.parent
    local_root = Path(__file__).resolve().parents[2]
    if (local_root / "train_sidecar_tpu_v5e8.py").exists():
        return local_root
    raise FileNotFoundError(f"Could not locate `train_sidecar_tpu_v5e8.py` or `ctx0an_src.zip` under {input_root}.")


def _stage_code(src_path: Path, dst_dir: Path) -> Path:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    if src_path.is_file() and src_path.suffix == ".zip":
        with zipfile.ZipFile(src_path, "r") as zf:
            zf.extractall(dst_dir)
    else:
        for item in src_path.iterdir():
            if item.name in (".git", ".venv", ".venv_dml", "__pycache__", ".pytest_cache"):
                continue
            target = dst_dir / item.name
            if item.is_dir():
                shutil.copytree(item, target)
            elif item.suffix == ".zip" and item.name == "ctx0an_src.zip":
                with zipfile.ZipFile(item, "r") as zf:
                    zf.extractall(dst_dir)
            else:
                shutil.copy2(item, target)
    return dst_dir


def _ensure_dependencies() -> None:
    missing: list[str] = []
    for pkg in ("datasets", "tokenizers", "huggingface_hub", "safetensors"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[TPU SETUP] Installing missing packages: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def main() -> None:
    print("================ [ctx0an Path A V7 Sidecar â€” Kaggle TPU v5e-8 9h Launcher] ================", flush=True)
    _ensure_dependencies()

    src_found = _find_code_source()
    work_src = _stage_code(src_found, Path("/tmp/ctx0an_sidecar_tpu_src"))
    print(f"[CODE] Staged clean source from {src_found} -> {work_src}", flush=True)

    out_dir = Path("/kaggle/working/sidecar_tpu_concept_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if not env.get("TPU_HOST_BOUNDS"):
        env["TPU_HOST_BOUNDS"] = "1,1,1"
    if not env.get("TPU_CHIPS_PER_HOST_BOUNDS"):
        cand = env.get("TPU_CHIPS_PER_PROCESS_BOUNDS", "")
        try:
            prod = 1
            for d in cand.split(","):
                prod *= int(d)
        except Exception:
            prod = 0
        env["TPU_CHIPS_PER_HOST_BOUNDS"] = cand if prod >= 8 else "2,4,1"
    if not env.get("TPU_WORKER_ID"):
        env["TPU_WORKER_ID"] = "0"
    for _tpu_var in (
        "TPU_PROCESS_ADDRESSES",
        "TPU_CHIPS_PER_PROCESS_BOUNDS",
        "TPU_PROCESS_BOUNDS",
        "TPU_PROCESS_COUNT",
        "TPU_PROCESS_PORT",
        "TPU_VISIBLE_CHIPS",
        "CLOUD_TPU_TASK_ID",
        "XRT_TPU_CONFIG",
    ):
        env.pop(_tpu_var, None)
    env["PYTHONPATH"] = str(work_src) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PJRT_DEVICE"] = "TPU"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    if not env.get("HF_TOKEN"):
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
            tok = UserSecretsClient().get_secret("HF_TOKEN")
            if tok:
                env["HF_TOKEN"] = str(tok).strip()
        except Exception:
            pass

    resume_v6 = work_src / "sidecar_out_v6" / "llama_L16.sidecar.gguf"
    train_script = str(work_src / "train_sidecar_tpu_v5e8.py")
    cmd = [
        sys.executable,
        train_script,
        "--donor", "HuggingFaceTB/SmolLM2-360M-Instruct",
        "--chunk-size", "16",
        "--prefix-len", "64",
        "--sidecar-layers", "4",
        "--top-k", "16",
        "--ar-draft-steps", "6",
        "--self-feed-prob", "0.15",
        "--concept-weight", "1.0",
        "--kl-weight", "0.5",
        "--ar-draft-weight", "0.5",
        "--corrupt-rate", "0.30",
        "--stage1-steps", "3000",
        "--stage1-batch-size", "32",
        "--stage1-lr", "2e-3",
        "--router-weight", "0.15",
        "--batch-size", "32",
        "--steps", "120000",
        "--lr", "2.0e-4",
        "--weight-decay", "0.05",
        "--target-tokens", "100000000",
        "--log-every", "100",
        "--save-every", "2000",
        "--save-interval-sec", "1500",
        "--limit-hours", "8.5",
        "--quant", "q4_0",
        "--data-dir", "/tmp/sidecar_tpu_data",
        "--out-dir", str(out_dir),
        "--hf-repo", env.get("HF_REPO_ID", "ctx0akib/ctx0an"),
        "--stage-key", "path_a_v8_concept_tpu",
        "--seed", "2027",
    ]
    if resume_v6.exists():
        cmd.extend(["--resume-sidecar", str(resume_v6)])
        print(f"[WARM-START] Resuming from V6 49.58% checkpoint: {resume_v6}", flush=True)

    print(f"[TPU LAUNCH] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(work_src), env=env, check=True)
    print("[TPU DONE] Path A V7 Sidecar TPU v5e-8 9h session exited cleanly.", flush=True)


if __name__ == "__main__":
    main()
