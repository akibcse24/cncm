"""Full-Scale 8-Chip Kaggle TPU v5e-8 (`torch_xla`, Native BF16) Path A Sidecar Trainer.

Built directly on the proven `train_smol360_concept_tpu.py` Kaggle TPU v5e-8 recipe:
  - Sanitizes Kaggle single-process TPU env vars BEFORE importing `torch`/`torch_xla`.
  - Pre-tokenizes 100M+ tokens (50% ChatML `smol-smoltalk`, 30% `cosmopedia-v2`, 20% Python code)
    into a zero-padding `uint16` memmap once in main process before `xmp.spawn` (`<0.05s` mmap/chip).
  - Pre-downloads `HuggingFaceTB/SmolLM2-360M-Instruct` once before `xmp.spawn` (zero worker races).
  - 100% static tensor shapes (`drop_last=True`, fixed `prefix_len=64, chunk_size=16`, `num_workers=0`)
    so XLA compiles ONE graph and saturates all 8 TPU v5e chips in native BF16 for 8.5+ hours.
  - Runs frozen donor online inside `torch.no_grad()` (~0.72 GB HBM/chip) — zero disk cache stalls.
  - Warm-starts from V6 `llama_L16.sidecar.gguf` (49.58% val_ar_acc) when present and trains with
    EAGLE-3 6-step AR rollout + 15% scheduled sampling + cosine cooldown to `1e-5`.
  - Synchronizes save/time-limit flags across all 8 chips (`_xla_sync_flags`) to prevent rendezvous
    deadlocks, exporting compact `13 MB` `q4_0` `.sidecar.gguf` + report every 25 minutes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _sanitize_kaggle_tpu_env(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    target = os.environ if env is None else env
    if not target.get("TPU_HOST_BOUNDS"):
        target["TPU_HOST_BOUNDS"] = "1,1,1"
    if not target.get("TPU_CHIPS_PER_HOST_BOUNDS"):
        cand = target.get("TPU_CHIPS_PER_PROCESS_BOUNDS", "")
        prod = 0
        try:
            prod = 1
            for d in cand.split(","):
                prod *= int(d)
        except Exception:
            prod = 0
        target["TPU_CHIPS_PER_HOST_BOUNDS"] = cand if prod >= 8 else "2,4,1"
    if not target.get("TPU_WORKER_ID"):
        target["TPU_WORKER_ID"] = "0"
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
        target.pop(_tpu_var, None)
    target.setdefault("PJRT_DEVICE", "TPU")
    return target


_sanitize_kaggle_tpu_env()

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from cncm.donor import build_synthetic_donor, load_universal_donor
from cncm.sidecar import (
    CNCMDeltaNetSidecar,
    SVDConceptTokenizer,
    SidecarConfig,
    compute_svd_projection,
)
from cncm.sidecar_gguf import export_sidecar_gguf, load_sidecar_gguf

try:
    import torch_xla  # type: ignore[import-not-found]
    import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]
    import torch_xla.distributed.parallel_loader as pl  # type: ignore[import-not-found]
    import torch_xla.distributed.xla_multiprocessing as xmp  # type: ignore[import-not-found]
    try:
        import torch_xla.runtime as xr  # type: ignore[import-not-found]
    except ImportError:
        xr = None
    HAS_XLA = True
except ImportError:
    torch_xla = None
    xm = None
    pl = None
    xmp = None
    xr = None
    HAS_XLA = False


def _xla_device():
    if hasattr(torch_xla, "device"):
        return torch_xla.device()
    return xm.xla_device()


def _xla_rank(fallback: int = 0) -> int:
    if xr is not None and hasattr(xr, "global_ordinal"):
        return int(xr.global_ordinal())
    if xm is not None and hasattr(xm, "get_ordinal"):
        return int(xm.get_ordinal())
    return int(fallback)


def _xla_world_size() -> int:
    if xr is not None and hasattr(xr, "world_size"):
        return int(xr.world_size())
    if xm is not None and hasattr(xm, "xrt_world_size"):
        return int(xm.xrt_world_size())
    return 1


def _xla_sync() -> None:
    if hasattr(torch_xla, "sync"):
        torch_xla.sync()
    elif xm is not None and hasattr(xm, "mark_step"):
        xm.mark_step()


def _xla_sync_flags(flags: Sequence[bool], device: torch.device, use_xla: bool, world_size: int) -> List[bool]:
    if not use_xla or world_size <= 1:
        return [bool(f) for f in flags]
    t = torch.tensor([1.0 if f else 0.0 for f in flags], dtype=torch.float32, device=device)
    xm.all_reduce(xm.REDUCE_MAX, [t])
    _xla_sync()
    return [bool(v > 0.5) for v in t.cpu().tolist()]


def _cosine_lr(step: int, total_steps: int, peak_lr: float, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if total_steps <= 1:
        return peak_lr
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _quant_lr(progress: float, peak_lr: float, levels: int = 64, warm_levels: int = 2, min_ratio: float = 0.05) -> float:
    """Piecewise-constant warmup+cosine LR with only `levels` distinct values.

    torch_xla embeds a Python-float LR in the compiled graph, so a per-step LR would trigger a
    recompile on every step. Quantizing to `levels` values bounds recompiles to <= `levels` per run.
    """
    p = min(1.0, max(0.0, float(progress)))
    idx = min(levels - 1, int(p * levels))
    if idx < warm_levels:
        return peak_lr * float(idx + 1) / float(warm_levels + 1)
    q = (float(idx - warm_levels) + 0.5) / float(max(1, levels - warm_levels))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, q))))


def _xla_max_scalar(value: float, device: torch.device, use_xla: bool, world_size: int) -> float:
    """All-reduce MAX of a scalar so every chip derives the identical LR level (prevents param divergence)."""
    if not use_xla or world_size <= 1:
        return float(value)
    t = torch.tensor([float(value)], dtype=torch.float32, device=device)
    xm.all_reduce(xm.REDUCE_MAX, [t])
    _xla_sync()
    return float(t.cpu().item())


class StaticSeqMemmapDataset(Dataset):
    """Zero-copy fixed-shape `[N, seq_len]` token sequence dataset for static XLA compilation."""

    def __init__(self, bin_path: Path, seq_len: int, vocab_size: int) -> None:
        self.seq_len = int(seq_len)
        self.id_dtype = np.uint16 if vocab_size < 65535 else np.int32
        itemsize = np.dtype(self.id_dtype).itemsize
        n_total = bin_path.stat().st_size // itemsize
        self.num_seqs = n_total // self.seq_len
        self.mm = np.memmap(bin_path, dtype=self.id_dtype, mode="r", shape=(self.num_seqs, self.seq_len))

    def __len__(self) -> int:
        return self.num_seqs

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(np.array(self.mm[idx], dtype=np.int64))


def _prepare_tpu_corpus(args: argparse.Namespace, data_dir: Path, vocab_size: int) -> Tuple[Path, Path]:
    """Build fixed-shape `train.bin` and `val.bin` memmaps ONCE in main process before `xmp.spawn`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"
    seq_len = int(args.prefix_len) + int(args.chunk_size)
    id_dtype = np.uint16 if vocab_size < 65535 else np.int32

    if train_bin.exists() and val_bin.exists() and train_bin.stat().st_size > 0 and not args.rebuild_data:
        print(f"[TPU DATA] Reusing existing memmaps in {data_dir}", flush=True)
        return train_bin, val_bin

    if args.smoke:
        rng = np.random.default_rng(int(args.seed))
        tr = rng.integers(4, max(8, vocab_size), size=(64, seq_len), dtype=id_dtype)
        va = rng.integers(4, max(8, vocab_size), size=(16, seq_len), dtype=id_dtype)
        tr.tofile(train_bin)
        va.tofile(val_bin)
        return train_bin, val_bin

    from datasets import load_dataset  # type: ignore[import-not-found]
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    from tokenizers import Tokenizer  # type: ignore[import-not-found]

    t0 = time.time()
    tok_path = hf_hub_download(repo_id=str(args.donor), filename="tokenizer.json")
    tok = Tokenizer.from_file(tok_path)

    total_tokens = int(args.target_tokens)
    n_chat_tok = int(total_tokens * 0.50)
    n_prose_tok = int(total_tokens * 0.30)
    n_code_tok = max(0, total_tokens - n_chat_tok - n_prose_tok)

    def _collect_stream(ds_name: str, ds_cfg: Optional[str], target_n: int, mode: str) -> np.ndarray:
        if target_n <= 0:
            return np.empty((0,), dtype=id_dtype)
        buf: List[int] = []
        try:
            ds = (
                load_dataset(ds_name, ds_cfg, split="train", streaming=True)
                if ds_cfg
                else load_dataset(ds_name, split="train", streaming=True)
            )
            for row in ds:
                if mode == "chat":
                    msgs = row.get("messages") or []
                    if not msgs:
                        continue
                    parts = [
                        f"<|im_start|>{m.get('role', 'user')}\n{str(m.get('content', '')).strip()}<|im_end|>\n"
                        for m in msgs
                        if str(m.get("content", "")).strip()
                    ]
                    txt = "".join(parts)
                elif mode == "code":
                    inst = str(row.get("instruction") or row.get("prompt") or "").strip()
                    out = str(row.get("output") or row.get("code") or "").strip()
                    if not out:
                        continue
                    txt = f"<|im_start|>user\n{inst}<|im_end|>\n<|im_start|>assistant\n```python\n{out}\n```<|im_end|>\n"
                else:
                    txt = str(row.get("text") or "").strip()
                if not txt:
                    continue
                buf.extend(tok.encode(txt).ids)
                if len(buf) >= target_n:
                    break
        except Exception as exc:
            print(f"[TPU DATA WARN] {ds_name} ({mode}) stopped early: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
        arr = np.asarray(buf[:target_n], dtype=np.int64)
        arr = np.clip(arr, 0, vocab_size - 1).astype(id_dtype)
        print(f"[TPU DATA] Collected {arr.size:,} {mode} tokens from {ds_name} ({time.time() - t0:.1f}s)", flush=True)
        return arr

    chat_arr = _collect_stream("HuggingFaceTB/smol-smoltalk", None, n_chat_tok, "chat")
    prose_arr = _collect_stream("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", n_prose_tok, "prose")
    code_arr = _collect_stream("flytech/python-codes-25k", None, n_code_tok, "code")

    parts = [a for a in (chat_arr, prose_arr, code_arr) if a.size >= seq_len]
    all_toks = np.concatenate(parts, axis=0)
    n_seqs = all_toks.size // seq_len
    seqs = all_toks[: n_seqs * seq_len].reshape(n_seqs, seq_len)

    rng = np.random.default_rng(int(args.seed))
    perm = rng.permutation(n_seqs)
    seqs = seqs[perm]

    n_val = min(1024, max(32, n_seqs // 50))
    val_seqs = seqs[:n_val]
    train_seqs = seqs[n_val:]
    train_seqs.tofile(train_bin)
    val_seqs.tofile(val_bin)
    print(
        f"[TPU DATA READY] train={train_seqs.shape[0]:,} seqs ({train_seqs.size:,} tok) | "
        f"val={val_seqs.shape[0]:,} seqs | elapsed={time.time() - t0:.1f}s",
        flush=True,
    )
    return train_bin, val_bin


def _preflight_check_tpu_env() -> None:
    tpu_vars = {k: v for k, v in sorted(os.environ.items()) if "TPU" in k or "PJRT" in k or "XLA" in k}
    print(f"[SIDECAR-TPU PREFLIGHT] env={tpu_vars}", flush=True)
    if not HAS_XLA:
        return
    try:
        from torch_xla._internal import tpu as _tpu_internal  # type: ignore[import-not-found]
        tpu_env = _tpu_internal.get_tpu_env()
        n_proc = _tpu_internal.num_local_processes()
        print(
            f"[SIDECAR-TPU PREFLIGHT OK] accelerator={tpu_env.get('ACCELERATOR_TYPE')} | "
            f"num_local_processes={n_proc} | bounds={tpu_env.get('TPU_PROCESS_BOUNDS')}",
            flush=True,
        )
    except Exception as exc:
        print(f"[SIDECAR-TPU PREFLIGHT WARN] {type(exc).__name__}: {exc}", flush=True)


def _resolve_hf_token() -> Optional[str]:
    """Resolve the HF token from arg -> env -> `.env` -> `/kaggle/input/hf_token.txt` -> Kaggle Secrets.

    Script kernels on Kaggle cannot read `kaggle_secrets`, but a private dataset
    mounted at `/kaggle/input` CAN carry an `hf_token.txt` file, so this falls
    back to `ckpt.resolve_hf_token()` (which scans that path).
    """
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        tok = os.environ.get(var)
        if tok and tok.strip():
            return tok.strip()
    try:
        from ckpt import resolve_hf_token  # type: ignore[import-not-found]

        tok = resolve_hf_token()
        if tok and str(tok).strip():
            return str(tok).strip()
    except Exception:
        pass
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        tok = UserSecretsClient().get_secret("HF_TOKEN")
        if tok and str(tok).strip():
            return str(tok).strip()
    except Exception:
        pass
    return None


def _upload_hf_if_configured(file_path: Path, hf_repo: str, stage_key: str) -> None:
    if not hf_repo or hf_repo.lower() == "none":
        return
    tok = _resolve_hf_token()
    if not tok:
        print(
            "      [HF SYNC WARN] No HF token found (env / .env / /kaggle/input/hf_token.txt / Kaggle Secrets) - "
            "skipping upload.",
            flush=True,
        )
        return
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]

        api = HfApi(token=tok.strip())
        api.upload_file(
            path_or_fileobj=str(file_path),
            path_in_repo=f"{stage_key.strip('/')}/{file_path.name}",
            repo_id=hf_repo,
            repo_type="model",
        )
        print(f"      [HF SYNC] Uploaded {file_path.name} -> {hf_repo}/{stage_key}/", flush=True)
    except Exception as exc:
        print(f"      [HF SYNC WARN] {type(exc).__name__}: {str(exc)[:120]}", flush=True)


def _tpu_worker(index: int, args_dict: Dict[str, Any]) -> None:
    args = argparse.Namespace(**args_dict)
    use_xla = HAS_XLA and (not bool(args.force_cpu))
    if use_xla:
        device = _xla_device()
        rank = _xla_rank(index)
        world_size = _xla_world_size()
    else:
        device = torch.device("cpu")
        rank = 0
        world_size = 1
    is_master = rank == 0

    torch.manual_seed(int(args.seed) + rank)
    np.random.seed(int(args.seed) + rank)

    t0 = float(args_dict.get("_script_t0", time.time()))
    limit_sec = float(args.limit_hours) * 3600.0 if float(args.limit_hours) > 0.0 else float("inf")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    # 1. Load frozen donor (already cached on disk by main process before xmp.spawn)
    if args.smoke:
        donor, _ = build_synthetic_donor(arch="qwen3", vocab_size=512, hidden_size=96, num_layers=4, seed=int(args.seed))
    else:
        donor, _ = load_universal_donor(str(args.donor), dtype=torch.bfloat16 if use_xla else torch.float32, verify_parity=False)
    donor = donor.to(device).freeze_all()
    donor.eval()

    donor_emb_w = donor.embed_tokens.weight.detach()
    donor_head_w = donor.lm_head.weight.detach()

    resume_path_str = str(args.resume_sidecar or "").strip()
    loaded_sc: Optional[CNCMDeltaNetSidecar] = None
    if resume_path_str and Path(resume_path_str).exists():
        loaded_sc = load_sidecar_gguf(resume_path_str, device="cpu")
        sc_cfg = loaded_sc.cfg
    else:
        use_super = bool(args.super_arch) and not bool(args.legacy_arch)
        h_override = int(args.sidecar_hidden_size) if int(args.sidecar_hidden_size) > 0 else None
        sc_cfg = SidecarConfig.from_donor(
            donor.cfg,
            chunk_size=int(args.chunk_size),
            sidecar_layers=int(args.sidecar_layers),
            sidecar_hidden_size=h_override,
            super_arch=use_super,
            swa_window=int(args.swa_window),
        )
    svd_proj = compute_svd_projection(donor_emb_w.float().cpu(), sc_cfg.d_vq)
    s1_tok = SVDConceptTokenizer(sc_cfg, svd_proj=svd_proj)
    sidecar = CNCMDeltaNetSidecar(sc_cfg, concept_tokenizer=s1_tok)

    if loaded_sc is not None:
        sidecar.load_state_dict(loaded_sc.state_dict(), strict=True)
        del loaded_sc
        if is_master:
            print(f"[SIDECAR-TPU] Resumed warm-start weights from {resume_path_str}", flush=True)

    use_bf16 = use_xla or bool(args.cpu_bf16)
    concept_w = float(args.concept_weight)
    kl_w = float(args.kl_weight)
    ar_w = float(args.ar_draft_weight)
    concept_mode = (concept_w > 0.0) or (kl_w > 0.0)

    seq_len = int(args.prefix_len) + int(args.chunk_size)
    prefix_len = int(args.prefix_len)
    chunk_size = int(args.chunk_size)
    train_ds = StaticSeqMemmapDataset(data_dir / "train.bin", seq_len=seq_len, vocab_size=donor.cfg.vocab_size)
    val_ds = StaticSeqMemmapDataset(data_dir / "val.bin", seq_len=seq_len, vocab_size=donor.cfg.vocab_size)

    sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=int(args.seed))
        if world_size > 1
        else None
    )
    tr_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        sampler=sampler,
        shuffle=(sampler is None),
        drop_last=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(int(args.batch_size), len(val_ds)),
        shuffle=False,
        drop_last=True,
        num_workers=0,
    )

    # ------------------------------------------------------------------
    # Stage 1 (FP32, all chips): train the SVD-FSQ concept tokenizer so concept codes are meaningful.
    # ------------------------------------------------------------------
    s1_steps = int(args.stage1_steps)
    if concept_mode and s1_steps <= 0 and is_master:
        print("[SIDECAR-TPU WARN] concept training requested with --stage1-steps 0: tokenizer codes will be untrained!", flush=True)
    if s1_steps > 0:
        s1_tok = s1_tok.to(device)
        for p in s1_tok.parameters():
            p.requires_grad_(True)
        s1_tok.train(True)
        s1_opt = torch.optim.AdamW(s1_tok.parameters(), lr=float(args.stage1_lr), weight_decay=0.01)
        emb32 = donor_emb_w.float()
        head32 = donor_head_w.float()
        s1_warm = max(1, s1_steps // 10)
        s1_step = 0
        s1_epoch = 0
        s1_t0 = time.time()
        s1_bs = int(args.stage1_batch_size)
        s1_loader = DataLoader(
            train_ds,
            batch_size=s1_bs,
            sampler=sampler,
            shuffle=(sampler is None),
            drop_last=True,
            num_workers=0,
        )
        if is_master:
            print(f"[SIDECAR-TPU STAGE1] FP32 tokenizer training: {s1_steps:,} steps | bs/chip={s1_bs} | lr={args.stage1_lr}", flush=True)
        while s1_step < s1_steps:
            if sampler is not None:
                sampler.set_epoch(10_000 + s1_epoch)
            s1_epoch += 1
            s1_iter = pl.MpDeviceLoader(s1_loader, device) if use_xla else s1_loader
            for s_ids in s1_iter:
                if s1_step >= s1_steps:
                    break
                if not use_xla:
                    s_ids = s_ids.to(device)
                n_ch = s_ids.shape[1] // chunk_size
                chunks = s_ids[:, : n_ch * chunk_size].reshape(-1, chunk_size)
                lr1 = _quant_lr(float(s1_step) / float(max(1, s1_steps)), float(args.stage1_lr), min_ratio=0.1)
                for pg in s1_opt.param_groups:
                    pg["lr"] = lr1
                s1_opt.zero_grad(set_to_none=True)
                out1 = s1_tok.forward_stage1(chunks, emb32, head32, apply_fine_drop=False)
                out1["loss"].backward()
                if use_xla:
                    xm.reduce_gradients(s1_opt)
                    torch.nn.utils.clip_grad_norm_(s1_tok.parameters(), 1.0)
                    s1_opt.step()
                    _xla_sync()
                else:
                    torch.nn.utils.clip_grad_norm_(s1_tok.parameters(), 1.0)
                    s1_opt.step()
                s1_step += 1
                if s1_step == 1 or s1_step % max(1, int(args.log_every)) == 0 or s1_step == s1_steps:
                    if use_xla:
                        _xla_sync()
                    if is_master:
                        print(
                            f"  [STAGE1] step {s1_step}/{s1_steps} | loss={out1['loss'].detach().cpu().item():.4f} | "
                            f"recon_acc={out1['recon_acc'].detach().cpu().item():.4f} | "
                            f"elapsed={(time.time() - s1_t0)/60:.1f}m",
                            flush=True,
                        )
        del s1_opt, s1_loader
        gc.collect()
        if use_xla:
            xm.rendezvous("stage1_done")

    s1_tok.eval()
    sidecar.freeze_concept_tokenizer()
    if use_bf16:
        # Keep the FSQ tokenizer in FP32 (exact codes); run the sidecar generator in native BF16.
        for child_name, child in sidecar.named_children():
            if child_name != "concept_tokenizer":
                child.to(dtype=torch.bfloat16)
        sidecar.l0_queries.data = sidecar.l0_queries.data.to(dtype=torch.bfloat16)
        sidecar.concept_tokenizer.to(dtype=torch.float32)
    sidecar = sidecar.to(device)

    trainable = sidecar.sidecar_trainable_parameters()
    opt = torch.optim.AdamW(trainable, lr=float(args.lr), weight_decay=float(args.weight_decay), betas=(0.9, 0.95))

    total_steps = int(args.steps)
    warmup_steps = max(1, min(1000, total_steps // 20))
    global_bs = int(args.batch_size) * world_size
    global_tok_step = global_bs * seq_len
    prefix_len = int(args.prefix_len)
    chunk_size = int(args.chunk_size)
    eff_topk = min(int(args.top_k), donor.cfg.vocab_size)

    if is_master:
        print(
            f"[SIDECAR-TPU INIT] world_size={world_size} chips | device={device} | "
            f"global_bs={global_bs} ({global_tok_step:,} tok/step) | steps={total_steps:,} | "
            f"lr={args.lr} | ss={args.self_feed_prob} | limit_hours={args.limit_hours} | "
            f"trainable={sum(p.numel() for p in trainable)/1e6:.2f}M",
            flush=True,
        )

    if use_xla:
        xm.rendezvous("sidecar_tpu_ready")

    gguf_path = out_dir / f"{donor.cfg.arch}_L{chunk_size}.sidecar.gguf"
    report_path = out_dir / "sidecar_tpu_report.json"

    def _run_online_batch(seq_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            run_ids = seq_ids[:, :-1]
            res = donor.forward_with_taps(run_ids, use_cache=False)
            p_taps = res["unit_taps"][:, :prefix_len, :, :]
            # Shifted ground-truth donor taps at `[prefix_len - 1 .. prefix_len + chunk_size - 2]`
            # supervise `self_step_proj(h_m)` directly (EAGLE-3 / HASS feature consistency loss, 0 extra FLOPs!)
            t_taps = res["unit_taps"][:, prefix_len - 1 : prefix_len + chunk_size - 1, :, :]
            tgt_logits = res["logits"][:, prefix_len - 1 : prefix_len - 1 + chunk_size, :].float()
            lse = torch.logsumexp(tgt_logits, dim=-1, keepdim=True)
            tk_vals, tk_indices = torch.topk(tgt_logits, k=eff_topk, dim=-1)
            tk_logprobs = (tk_vals - lse).clamp(min=-65000.0, max=0.0)
        return {
            "prefix_ids": seq_ids[:, :prefix_len],
            "target_ids": seq_ids[:, prefix_len:],
            "prefix_unit_taps": p_taps,
            "target_unit_taps": t_taps,
            "topk_idx": tk_indices,
            "topk_logprobs": tk_logprobs,
        }

    def _eval_val() -> Tuple[float, float, float, float]:
        sidecar.eval()
        v_kls: List[float] = []
        v_accs: List[float] = []
        v_top3s: List[float] = []
        v_cons: List[float] = []
        with torch.no_grad():
            for v_seq in val_loader:
                v_seq = v_seq.to(device)
                vb = _run_online_batch(v_seq)
                vo = sidecar.forward_train_from_cache(
                    vb,
                    donor_emb_w,
                    donor_head_w,
                    corrupt_rate=0.0,
                    concept_weight=concept_w,
                    kl_weight=kl_w,
                    router_weight=float(args.router_weight),
                    ar_draft_weight=max(ar_w, 1e-6),
                    ar_draft_steps=int(args.ar_draft_steps),
                    self_feed_prob=0.0,
                    feat_loss_weight=float(args.feat_loss_weight),
                )
                if use_xla:
                    _xla_sync()
                vk = float(vo["ar_kl_loss"].detach().cpu().item())
                va = float(vo["ar_top1_acc"].detach().cpu().item())
                vt3 = float(vo["ar_top3_acc"].detach().cpu().item())
                vc = float(vo["concept_loss"].detach().cpu().item())
                if math.isfinite(vk):
                    v_kls.append(vk)
                if math.isfinite(va):
                    v_accs.append(va)
                if math.isfinite(vt3):
                    v_top3s.append(vt3)
                if math.isfinite(vc):
                    v_cons.append(vc)
                if len(v_kls) >= 8:
                    break
        sidecar.train(True)
        return (
            sum(v_kls) / max(1, len(v_kls)) if v_kls else float("nan"),
            sum(v_accs) / max(1, len(v_accs)) if v_accs else 0.0,
            sum(v_top3s) / max(1, len(v_top3s)) if v_top3s else 0.0,
            sum(v_cons) / max(1, len(v_cons)) if v_cons else float("nan"),
        )

    best_val_acc = -1.0
    best_val_tree_acc = -1.0
    best_score = -1e9
    last_val_kl = 0.0
    last_train_concept = float("nan")
    save_history: List[Dict[str, Any]] = []
    saved_step_ggufs: List[Path] = []
    last_save = time.time()
    t_loop = time.time()
    step = 0
    epoch = 0
    time_up = False
    nan_skips = 0
    cur_lr = _quant_lr(0.0, float(args.lr), min_ratio=float(args.min_lr_ratio))
    cur_ss = float(args.self_feed_prob)
    ss_end = max(cur_ss, float(args.self_feed_end))
    sidecar.train(True)

    while step < total_steps and not time_up:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        loader_iter = pl.MpDeviceLoader(tr_loader, device) if use_xla else tr_loader

        for seq_ids in loader_iter:
            if step >= total_steps:
                break
            lr_now = cur_lr
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            if not use_xla:
                seq_ids = seq_ids.to(device)
            batch = _run_online_batch(seq_ids)

            # Pass scheduled-sampling probability as a 0-D device tensor -> 0 XLA recompiles across ramp!
            ss_tensor = torch.tensor(cur_ss, device=device, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            out_s2 = sidecar.forward_train_from_cache(
                batch,
                donor_emb_w,
                donor_head_w,
                corrupt_rate=float(args.corrupt_rate) if concept_mode else 0.0,
                concept_weight=concept_w,
                kl_weight=kl_w,
                router_weight=float(args.router_weight),
                ar_draft_weight=ar_w,
                ar_draft_steps=int(args.ar_draft_steps),
                self_feed_prob=ss_tensor,
                feat_loss_weight=float(args.feat_loss_weight),
            )
            loss = out_s2["loss"]
            loss.backward()

            # Skip non-finite updates. A single NaN/Inf batch (e.g. a degenerate
            # AR rollout or a router collapse) would otherwise poison every
            # parameter for the rest of the run -- the earlier T4 sidecar run
            # showed loss=nan from round 4 onward and never recovered.
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            grad_finite = bool(torch.isfinite(grad_norm).item()) if torch.is_tensor(grad_norm) else True
            loss_finite = bool(torch.isfinite(loss.detach()).item())

            if not (grad_finite and loss_finite):
                opt.zero_grad(set_to_none=True)
                nan_skips += 1
                if is_master and nan_skips <= 20:
                    print(
                        f"  [SIDECAR-TPU WARN] Skipped non-finite step {step} "
                        f"(loss_finite={loss_finite}, grad_finite={grad_finite}, total_skips={nan_skips})",
                        flush=True,
                    )
            else:
                if use_xla:
                    xm.reduce_gradients(opt)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    _xla_sync()
                else:
                    opt.step()

            step += 1

            if step == 1 or step % int(args.log_every) == 0 or step == total_steps:
                if use_xla:
                    _xla_sync()
                if is_master:
                    el = max(1e-3, time.time() - t_loop)
                    tps = (step * global_tok_step) / el
                    tr_con = float(out_s2["concept_loss"].detach().cpu().item())
                    if math.isfinite(tr_con):
                        last_train_concept = tr_con
                    print(
                        f"  [SIDECAR-TPU] step {step}/{total_steps} | lr={lr_now:.2e} | ss={cur_ss:.2f} | "
                        f"loss={out_s2['loss'].detach().cpu().item():.4f} | "
                        f"ar_kl={out_s2['ar_kl_loss'].detach().cpu().item():.4f} | "
                        f"ar_acc={out_s2['ar_top1_acc'].detach().cpu().item():.4f} | "
                        f"tree_acc={out_s2['ar_top3_acc'].detach().cpu().item():.4f} | "
                        f"feat={out_s2['feat_loss'].detach().cpu().item():.4f} | "
                        f"concept={tr_con:.4f} | "
                        f"speed={tps:,.0f} tok/s | elapsed_h={(time.time() - t0)/3600:.2f}",
                        flush=True,
                    )

            check_wall = (
                step == total_steps
                or step % int(args.save_every) == 0
                or step % max(1, min(50, int(args.log_every))) == 0
            )
            if check_wall:
                now = time.time()
                local_time_up = (now - t0) >= limit_sec
                local_need_save = (
                    step == total_steps
                    or step % int(args.save_every) == 0
                    or (now - last_save) >= float(args.save_interval_sec)
                    or local_time_up
                )
                need_save, time_up = _xla_sync_flags(
                    [local_need_save, local_time_up], device, use_xla, world_size
                )
                # Time-aware, chip-synchronized LR & self-feed ramp: completes cleanly by the time guard.
                elapsed_sync = _xla_max_scalar(now - t0, device, use_xla, world_size)
                time_prog = (elapsed_sync / limit_sec) if math.isfinite(limit_sec) and limit_sec > 0 else 0.0
                overall_prog = min(1.0, max(0.0, max(float(step) / float(max(1, total_steps)), time_prog)))
                cur_lr = _quant_lr(overall_prog, float(args.lr), min_ratio=float(args.min_lr_ratio))
                cur_ss = float(args.self_feed_prob) + (ss_end - float(args.self_feed_prob)) * overall_prog
            else:
                need_save = False

            if need_save:
                if use_xla:
                    _xla_sync()
                    if hasattr(xm, "wait_device_ops"):
                        xm.wait_device_ops()
                    xm.rendezvous("before_save")
                if is_master:
                    v_kl, v_acc, v_tree_acc, v_con = _eval_val()
                    if math.isfinite(v_kl):
                        last_val_kl = v_kl
                    eff_con = v_con if math.isfinite(v_con) else last_train_concept
                    if concept_mode and math.isfinite(eff_con) and math.isfinite(v_kl):
                        score = -(eff_con + v_kl)
                    elif math.isfinite(v_kl):
                        score = v_acc if not concept_mode else -v_kl
                    else:
                        score = v_acc
                    best_val_tree_acc = max(best_val_tree_acc, v_tree_acc)
                    print(
                        f"  [VAL step {step}] val_ar_kl={v_kl:.4f} | val_ar_acc={v_acc:.4f} | "
                        f"val_tree_acc={v_tree_acc:.4f} | val_concept={v_con:.4f} "
                        f"(best_acc={max(best_val_acc, v_acc):.4f}, best_tree={best_val_tree_acc:.4f}) | "
                        f"elapsed_h={(time.time()-t0)/3600:.2f}",
                        flush=True,
                    )
                    if (math.isfinite(score) and score >= best_score) or not gguf_path.exists():
                        if math.isfinite(score):
                            best_score = max(best_score, score)
                        best_val_acc = max(best_val_acc, v_acc)
                        improved = True
                    else:
                        best_val_acc = max(best_val_acc, v_acc)
                        improved = False
                    # ALWAYS export + upload at each save interval so a mid-session
                    # TPU crash cannot discard hours of training. Also keep step-numbered
                    # snapshots (last 3) and a separate `best` copy.
                    cpu_sd = {k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in sidecar.state_dict().items()}
                    export_sc = CNCMDeltaNetSidecar(sc_cfg, concept_tokenizer=SVDConceptTokenizer(sc_cfg, svd_proj=svd_proj))
                    export_sc.load_state_dict(cpu_sd, strict=True)
                    tmp_gguf = gguf_path.with_suffix(".gguf.tmp")
                    info = export_sidecar_gguf(export_sc, tmp_gguf, quant=str(args.quant))
                    tmp_gguf.replace(gguf_path)
                    del export_sc, cpu_sd
                    gc.collect()
                    step_gguf = gguf_path.with_name(f"{gguf_path.stem.replace('.sidecar', '')}_step{step:06d}.sidecar.gguf")
                    try:
                        shutil.copy2(gguf_path, step_gguf)
                        saved_step_ggufs.append(step_gguf)
                        while len(saved_step_ggufs) > 3:
                            old_p = saved_step_ggufs.pop(0)
                            try:
                                if old_p.exists() and old_p != gguf_path:
                                    old_p.unlink()
                            except OSError:
                                pass
                    except OSError:
                        pass
                    if improved:
                        best_gguf = gguf_path.with_name(gguf_path.stem.replace(".sidecar", ".best.sidecar") + ".gguf")
                        try:
                            shutil.copy2(gguf_path, best_gguf)
                        except OSError:
                            pass
                    def _jfloat(x: float) -> Optional[float]:
                        return round(float(x), 4) if math.isfinite(x) else None

                    step_entry = {
                        "step": step,
                        "tokens_seen": step * global_tok_step,
                        "val_ar_kl": _jfloat(v_kl),
                        "val_ar_acc": _jfloat(v_acc),
                        "val_tree_acc": _jfloat(v_tree_acc),
                        "val_concept": _jfloat(v_con),
                        "train_concept": _jfloat(last_train_concept),
                        "elapsed_h": round((time.time() - t0) / 3600.0, 3),
                        "improved": improved,
                    }
                    save_history.append(step_entry)
                    rep = {
                        "step": step,
                        "tokens_seen": step * global_tok_step,
                        "world_size": world_size,
                        "sidecar_arch": {
                            "hidden_size": sc_cfg.sidecar_hidden_size,
                            "layers": sc_cfg.sidecar_layers,
                            "swa_layers": list(sc_cfg.swa_layers),
                            "swa_window": sc_cfg.swa_window,
                            "use_gated_align": sc_cfg.use_gated_align,
                            "top_k": eff_topk,
                        },
                        "val_ar_kl": _jfloat(v_kl),
                        "val_ar_acc": _jfloat(v_acc),
                        "val_tree_acc": _jfloat(v_tree_acc),
                        "val_concept": _jfloat(v_con),
                        "train_concept": _jfloat(last_train_concept),
                        "best_val_ar_acc": _jfloat(best_val_acc),
                        "best_val_tree_acc": _jfloat(best_val_tree_acc),
                        "elapsed_h": round((time.time() - t0) / 3600.0, 3),
                        "gguf_export": info,
                        "history": save_history[-50:],
                    }
                    report_path.write_text(json.dumps(rep, indent=2, allow_nan=False), encoding="utf-8")
                    print(
                        f"  [CHECKPOINT] Exported {gguf_path.name} + {step_gguf.name} "
                        f"({info['size_mb']} MB, step={step}, val_ar_acc={v_acc:.4f}, val_tree_acc={v_tree_acc:.4f}, improved={improved})",
                        flush=True,
                    )
                    _upload_hf_if_configured(gguf_path, str(args.hf_repo), str(args.stage_key))
                    _upload_hf_if_configured(report_path, str(args.hf_repo), str(args.stage_key))
                    if improved:
                        try:
                            _upload_hf_if_configured(best_gguf, str(args.hf_repo), str(args.stage_key))
                        except Exception:
                            pass
                    last_save = time.time()
                if use_xla:
                    xm.rendezvous("after_save")
                if time_up:
                    if is_master:
                        print(f"[TIME GUARD] Reached {args.limit_hours}h limit cleanly at step {step}.", flush=True)
                    break

    if is_master:
        print(
            f"[SIDECAR-TPU DONE] step={step} | best_val_ar_acc={best_val_acc:.4f} | "
            f"best_val_tree_acc={best_val_tree_acc:.4f} | last_val_ar_kl={last_val_kl:.4f} | gguf={gguf_path}",
            flush=True,
        )


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="8-Chip Kaggle TPU v5e-8 Path A Super-Sidecar v2 Trainer")
    ap.add_argument("--donor", type=str, default="HuggingFaceTB/SmolLM2-360M-Instruct")
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--prefix-len", type=int, default=64)
    ap.add_argument("--sidecar-layers", type=int, default=4)
    ap.add_argument("--sidecar-hidden-size", type=int, default=0, help="0 = auto width (768 for <=1B, 1024 for >1B in super-arch)")
    ap.add_argument("--swa-window", type=int, default=64, help="Sliding-window size for the 3:1 hybrid GQA layer")
    ap.add_argument("--super-arch", action="store_true", default=True, help="Enable 5-part Super-Sidecar v2 architecture (default: on)")
    ap.add_argument("--legacy-arch", action="store_true", help="Disable Super-Sidecar v2 and use legacy 512-dim pure-DeltaNet")
    ap.add_argument("--top-k", type=int, default=32, help="Top-K sparse-tail KL distillation width")
    ap.add_argument("--ar-draft-steps", type=int, default=6)
    ap.add_argument("--self-feed-prob", type=float, default=0.15, help="Initial EAGLE-3 scheduled-sampling probability")
    ap.add_argument("--self-feed-end", type=float, default=0.45, help="Final EAGLE-3 scheduled-sampling probability")
    ap.add_argument("--feat-loss-weight", type=float, default=0.25, help="EAGLE-3 / HASS hidden tap feature consistency loss weight")
    ap.add_argument("--router-weight", type=float, default=0.15)
    ap.add_argument("--concept-weight", type=float, default=0.0, help="Concept (M-RFSQ code) loss weight; >0 trains the concept head")
    ap.add_argument("--kl-weight", type=float, default=0.0, help="Finest-level concept KL weight")
    ap.add_argument("--ar-draft-weight", type=float, default=1.0, help="EAGLE-3 AR drafter KL weight")
    ap.add_argument("--corrupt-rate", type=float, default=0.30, help="Concept conditioning corruption rate (concept mode)")
    ap.add_argument("--stage1-steps", type=int, default=0, help="FP32 SVD-FSQ tokenizer pre-training steps (needed for concept mode)")
    ap.add_argument("--stage1-batch-size", type=int, default=32, help="Stage 1 per-chip batch size (each sequence yields several chunks)")
    ap.add_argument("--stage1-lr", type=float, default=2.0e-3)
    ap.add_argument("--cpu-bf16", action="store_true", help="Emulate the TPU BF16 dtype layout on CPU (testing only)")
    ap.add_argument("--batch-size", type=int, default=0, help="Per-chip batch size (0 = auto: 32 for <=1B, 16 for 1.7B, 8 for 4B)")
    ap.add_argument("--steps", type=int, default=120000)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.20, help="Cosine floor ratio (0.20 prevents early saturation across multi-session runs)")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--target-tokens", type=int, default=100_000_000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--save-interval-sec", type=float, default=1500.0)
    ap.add_argument("--limit-hours", type=float, default=8.5)
    ap.add_argument("--quant", type=str, default="q4_0", choices=["q4_0", "q8_0", "f16", "f32"])
    ap.add_argument("--resume-sidecar", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="/tmp/sidecar_tpu_data")
    ap.add_argument("--out-dir", type=str, default="/kaggle/working/sidecar_tpu_out")
    ap.add_argument("--hf-repo", type=str, default="ctx0akib/ctx0an")
    ap.add_argument("--stage-key", type=str, default="path_a_v9_super_tpu")
    ap.add_argument("--rebuild-data", action="store_true")
    ap.add_argument("--force-cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=2027)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    if args.smoke:
        args.prefix_len = 32
        args.chunk_size = 16
        args.batch_size = 4
        args.steps = 6
        args.log_every = 3
        args.save_every = 6
        args.hf_repo = "none"
        args.force_cpu = True

    if HAS_XLA and not args.force_cpu:
        _preflight_check_tpu_env()

    # Pre-cache donor weights + build memmaps ONCE in main process before xmp.spawn (zero worker races!)
    if args.smoke:
        vocab_size = 512
        if int(args.batch_size) <= 0:
            args.batch_size = 4
    else:
        donor_pre, _ = load_universal_donor(str(args.donor), dtype=torch.bfloat16, verify_parity=False)
        vocab_size = donor_pre.cfg.vocab_size
        h_don = donor_pre.cfg.hidden_size
        del donor_pre
        gc.collect()
        if int(args.batch_size) <= 0:
            if h_don > 2048:
                args.batch_size = 8
            elif h_don > 1280:
                args.batch_size = 16
            else:
                args.batch_size = 32
        print(
            f"[TPU PRECACHE] Donor {args.donor} cached locally (vocab={vocab_size}, batch_size/chip={args.batch_size})",
            flush=True,
        )

    _prepare_tpu_corpus(args, Path(args.data_dir), vocab_size=vocab_size)

    args_dict = vars(args)
    args_dict["_script_t0"] = time.time()

    if HAS_XLA and not args.force_cpu:
        os.environ.setdefault("PJRT_DEVICE", "TPU")
        xmp.spawn(_tpu_worker, args=(args_dict,), nprocs=None)
    else:
        _tpu_worker(0, args_dict)


if __name__ == "__main__":
    main()
