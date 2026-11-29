"""Modal NVIDIA H100 (80 GB TF32) 1-Hour Full Path A V5 Sidecar Trainer (~52 min, ~$3.80).

Trains the 4-layer `CNCM-DeltaNet` 6-step EAGLE-3 AR + Uncertainty Router Sidecar on
`HuggingFaceTB/SmolLM2-360M-Instruct` across ~45-55 fresh streaming rounds (~90M-110M
unique ChatML + Cosmopedia tokens, NaN-guarded, TF32-accelerated) and downloads the
resulting `~13 MB` `llama_L16.sidecar.gguf` + `sidecar_surgery_report.json` locally.

Usage:
    modal run modal_sidecar_v5.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import modal

APP_NAME = "ctx0an-path-a-sidecar-v5-h100"
ROOT_DIR = Path(__file__).resolve().parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "numpy>=1.26.0",
        "datasets>=2.20.0",
        "tokenizers>=0.19.0",
        "huggingface_hub>=0.24.0",
        "safetensors>=0.4.3",
    )
    .add_local_dir(
        str(ROOT_DIR),
        remote_path="/root/ctx0an",
        ignore=[
            ".git",
            ".venv",
            ".venv_dml",
            "__pycache__",
            ".pytest_cache",
            "kaggle_deploy",
            "cloudflare_kaggle_autopilot",
            "cncm-rs",
            "*.zip",
            "*.pt",
            "*.bin",
            "*.gguf",
            "*.safetensors",
            "out_*",
            "smol360_*",
            "sidecar_out*",
            "tpu_smoke*",
        ],
    )
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name("cncm-checkpoints", create_if_missing=True)


@app.function(gpu="H100", timeout=120 * 60, cpu=8, memory=32768, volumes={"/vol/cncm": vol})
def run_sidecar_v5_h100(
    hf_token: str = "",
    donor: str = "HuggingFaceTB/SmolLM2-360M-Instruct",
    limit_hours: float = 0.88,
    resume_from_vol: str = "",
    out_subdir: str = "sidecar_v5_out",
    stage2_lr: float = 8e-4,
    self_feed_prob: float = 0.0,
    cache_rounds: int = 120,
    seed: int = 42,
) -> Dict[str, bytes]:
    import subprocess
    import sys

    out_dir = Path("/vol/cncm") / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_cache = Path("/tmp/donor_cache")

    env = os.environ.copy()
    env["PYTHONPATH"] = "/root/ctx0an"
    if hf_token:
        env["HF_TOKEN"] = hf_token
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable,
        "/root/ctx0an/universal_surgery.py",
        "--donor", donor,
        "--chunk-size", "16",
        "--prefix-len", "64",
        "--var-prefix-min", "8",
        "--cache-seqs", "24576",
        "--cache-rounds", str(cache_rounds),
        "--limit-hours", str(limit_hours),
        "--cache-batch-size", "512",
        "--stage1-steps", "0",
        "--stage2-steps", "200",
        "--batch-size", "256",
        "--stage2-lr", str(stage2_lr),
        "--weight-decay", "0.05",
        "--concept-weight", "0.0",
        "--kl-weight", "0.0",
        "--ar-draft-weight", "1.0",
        "--ar-draft-steps", "6",
        "--self-feed-prob", str(self_feed_prob),
        "--router-weight", "0.15",
        "--log-every", "100",
        "--seed", str(seed),
        "--gpu-cache",
        "--bf16",
        "--quant", "q4_0",
        "--cache-dir", str(tmp_cache),
        "--out-dir", str(out_dir),
    ]
    if resume_from_vol:
        cmd.extend(["--resume-sidecar", resume_from_vol])
    print("[MODAL H100 V5 LAUNCH]", " ".join(cmd), flush=True)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd="/root/ctx0an",
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            if "[CHECKPOINT]" in line:
                vol.commit()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"universal_surgery.py exited with code {rc}")
    finally:
        vol.commit()
        print(f"[MODAL VOLUME] Committed {out_dir}.", flush=True)

    payload: Dict[str, bytes] = {}
    for fname in ("llama_L16.sidecar.gguf", "sidecar_surgery_report.json"):
        p = out_dir / fname
        if p.exists():
            payload[fname] = p.read_bytes()
            print(f"[RETURN] {fname}: {len(payload[fname]) / (1024*1024):.2f} MiB", flush=True)
    return payload


def _read_local_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok and tok.strip():
        return tok.strip()
    env_file = ROOT_DIR / ".env"
    if env_file.exists():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return ""


@app.local_entrypoint()
def main(
    limit_hours: float = 0.88,
    resume_from_vol: str = "",
    out_subdir: str = "sidecar_v5_out",
    stage2_lr: float = 8e-4,
    self_feed_prob: float = 0.0,
    cache_rounds: int = 120,
    seed: int = 42,
    spawn_only: bool = False,
) -> None:
    hf_token = _read_local_hf_token()
    print(
        f"[LOCAL] Launching Modal H100 Path A training (limit_hours={limit_hours}, "
        f"resume={resume_from_vol or 'none'}, out={out_subdir}, lr={stage2_lr}, ss={self_feed_prob}, spawn={spawn_only})...",
        flush=True,
    )
    if spawn_only:
        call = run_sidecar_v5_h100.spawn(
            hf_token=hf_token,
            limit_hours=limit_hours,
            resume_from_vol=resume_from_vol,
            out_subdir=out_subdir,
            stage2_lr=stage2_lr,
            self_feed_prob=self_feed_prob,
            cache_rounds=cache_rounds,
            seed=seed,
        )
        print(f"[SPAWNED DETACHED] FunctionCall ID: {call.object_id}", flush=True)
        print(f"[SPAWNED DETACHED] Output volume: /vol/cncm/{out_subdir}/llama_L16.sidecar.gguf", flush=True)
        return
    payload = run_sidecar_v5_h100.remote(
        hf_token=hf_token,
        limit_hours=limit_hours,
        resume_from_vol=resume_from_vol,
        out_subdir=out_subdir,
        stage2_lr=stage2_lr,
        self_feed_prob=self_feed_prob,
        cache_rounds=cache_rounds,
        seed=seed,
    )
    local_out = ROOT_DIR / out_subdir
    local_out.mkdir(parents=True, exist_ok=True)
    for fname, data in payload.items():
        dst = local_out / fname
        dst.write_bytes(data)
        print(f"[DOWNLOADED] {dst} ({len(data) / (1024*1024):.2f} MiB)", flush=True)
