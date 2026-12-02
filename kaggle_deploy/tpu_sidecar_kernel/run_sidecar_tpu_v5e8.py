"""Private Kaggle TPU v5e-8 (`TpuV5E8`) Launcher for Path A V7 `CNCM-DeltaNet` Sidecar (9-Hour Full Power).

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


def _resolve_hf_token(env: dict) -> str:
    """Resolve an HF token for the child process.

    Kaggle script kernels cannot read `kaggle_secrets`, but a private dataset
    mounted at `/kaggle/input` can carry an `hf_token.txt` file.
    """
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        tok = env.get(var)
        if tok and tok.strip():
            return tok.strip()

    input_root = Path("/kaggle/input")
    if input_root.exists():
        for fname in ("hf_token.txt", ".hf_token"):
            try:
                for match in sorted(input_root.rglob(fname)):
                    tok = match.read_text(encoding="utf-8").strip()
                    if tok:
                        env["HF_TOKEN"] = tok
                        print(f"[HF TOKEN] Loaded from {match}", flush=True)
                        return tok
            except OSError:
                continue

    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        tok = UserSecretsClient().get_secret("HF_TOKEN")
        if tok and str(tok).strip():
            env["HF_TOKEN"] = str(tok).strip()
            return env["HF_TOKEN"]
    except Exception:
        pass

    print("[HF TOKEN WARN] No HF token found - checkpoints will stay local only.", flush=True)
    return ""


def _download_hf_artifact(hf_repo: str, filename_in_repo: str, dest: Path, token: str) -> bool:
    """Download a single artifact from the HF Hub (best-effort)."""
    if not token:
        return False
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        got = hf_hub_download(
            repo_id=hf_repo,
            filename=filename_in_repo,
            token=token,
            local_dir=str(dest.parent),
        )
        src = Path(got)
        if src.exists() and src.resolve() != dest.resolve():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        return dest.exists()
    except Exception as exc:
        print(f"[HF DOWNLOAD WARN] {filename_in_repo}: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
        return False


def main() -> None:
    print("================ [ctx0an Path A V7 Sidecar — Kaggle TPU v5e-8 9h Launcher] ================", flush=True)
    _ensure_dependencies()

    src_found = _find_code_source()
    work_src = _stage_code(src_found, Path("/tmp/ctx0an_sidecar_tpu_src"))
    print(f"[CODE] Staged clean source from {src_found} -> {work_src}", flush=True)

    out_dir = Path("/kaggle/working/sidecar_tpu_out")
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

    hf_token = _resolve_hf_token(env)
    if not hf_token:
        print("[HF TOKEN WARN] Continuing without HF sync.", flush=True)

    hf_repo = env.get("HF_REPO_ID", "ctx0akib/ctx0an")
    donor_id = "Qwen/Qwen3-4B-Instruct-2507"
    stage_key = "qwen3_4b_super_v2"

    # Auto-resume from HF Hub if an earlier Qwen3-4B Super-Sidecar v2 session exists!
    warm_start = None
    warm_desc = ""
    prev_local = work_src / "sidecar_out_qwen3_4b" / "qwen3_L16.sidecar.gguf"
    if _download_hf_artifact(hf_repo, f"{stage_key}/qwen3_L16.sidecar.gguf", prev_local, hf_token):
        warm_start = prev_local
        warm_desc = f"{stage_key} checkpoint from HF"

    train_script = str(work_src / "train_sidecar_tpu_v5e8.py")
    cmd = [
        sys.executable,
        train_script,
        "--donor", donor_id,
        "--super-arch",
        "--chunk-size", "16",
        "--prefix-len", "64",
        "--sidecar-layers", "4",
        "--swa-window", "64",
        "--top-k", "32",
        "--ar-draft-steps", "6",
        "--self-feed-prob", "0.15",
        "--self-feed-end", "0.45",
        "--feat-loss-weight", "0.25",
        "--concept-weight", "1.0",
        "--kl-weight", "0.5",
        "--ar-draft-weight", "1.0",
        "--corrupt-rate", "0.30",
        "--router-weight", "0.15",
        "--stage1-steps", "0" if warm_start is not None else "2500",
        "--stage1-batch-size", "16",
        "--stage1-lr", "2e-3",
        "--batch-size", "8",
        "--steps", "120000",
        "--lr", "2.0e-4",
        "--min-lr-ratio", "0.20",
        "--weight-decay", "0.05",
        "--target-tokens", "150000000",
        "--log-every", "100",
        "--save-every", "1000",
        "--save-interval-sec", "1500",
        "--limit-hours", "8.5",
        "--quant", "q4_0",
        "--data-dir", "/tmp/sidecar_qwen3_4b_data",
        "--out-dir", str(out_dir),
        "--hf-repo", hf_repo,
        "--stage-key", stage_key,
        "--seed", "2027",
    ]
    if warm_start is not None:
        cmd.extend(["--resume-sidecar", str(warm_start)])
        print(f"[WARM-START] Resuming from {warm_desc}: {warm_start}", flush=True)
    else:
        print(f"[FRESH START] Training Qwen3-4B Super-Sidecar v2 (All-Mode Joint) from Stage 1!", flush=True)

    print(f"[TPU LAUNCH] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(work_src), env=env, check=True)
    print("[TPU DONE] Path A V7 Sidecar TPU v5e-8 9h session exited cleanly.", flush=True)


if __name__ == "__main__":
    main()
