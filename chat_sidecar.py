"""Interactive Chat & Benchmark Tester for Path A V3 `CNCM-DeltaNet` Plug-In Sidecar.

100% offline! Loads your local frozen SmolLM2-360M donor + the 13.00 MiB `llama_L16.sidecar.gguf`
and lets you test any prompt interactively across:
  - `ar`      : 100%-Lossless EAGLE-3 AR Speculative (default, ~2.0-2.3 tok/verify-step)
  - `exact`   : Untouched Frozen Donor Exact-AR baseline
  - `concept` : 100%-Lossless Concept Block-AR Speculative
  - `ultra`   : Precision-Ultra Hybrid (Concept prose + Router Exact-AR fallback)

Usage:
    .\.venv\Scripts\python.exe chat_sidecar.py
    .\.venv\Scripts\python.exe chat_sidecar.py --prompt "Write a Python function to reverse a string."
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from cncm.donor import load_universal_donor
from cncm.sidecar_gguf import load_sidecar_gguf


def _format_chatml(user_prompt: str, raw: bool = False) -> str:
    if raw or "<|im_start|>" in user_prompt:
        return user_prompt
    return f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"


def _run_once(
    donor,
    sidecar,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    mode: str,
    max_tokens: int,
    horizon: int,
    temperature: float,
    raw: bool,
) -> None:
    p_str = _format_chatml(prompt, raw=raw)
    p_ids = torch.tensor([tokenizer.encode(p_str).ids], dtype=torch.long)
    eos_id = tokenizer.token_to_id("<|im_end|>")
    if eos_id is None:
        eos_id = donor.cfg.eos_token_id

    t0 = time.perf_counter()
    if mode == "exact":
        out_ids = donor.generate_exact(
            p_ids, max_new_tokens=max_tokens, temperature=temperature, eos_token_id=eos_id
        )
        dt = time.perf_counter() - t0
        gen_ids = out_ids[0, p_ids.shape[1] :].tolist()
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        n_tok = len(gen_ids)
        print(f"\nAI (exact)> {text}")
        print(f"  [{n_tok / max(dt, 1e-6):.1f} tok/s | {dt*1000:.0f} ms | {n_tok} tok | baseline 1.00 tok/pass]\n")
        return

    if mode == "ultra":
        res = sidecar.generate_ultra_precise(
            donor, p_ids, max_new_tokens=max_tokens, draft_horizon=horizon, eos_token_id=eos_id
        )
        dt = time.perf_counter() - t0
        gen_ids = res["token_ids"][0, p_ids.shape[1] :].tolist()
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        n_tok = len(gen_ids)
        v_steps = max(1, int(res.get("verify_steps", 1)))
        tok_per_step = float(n_tok) / float(v_steps)
        state_kb = res.get("sidecar_state_bytes", 0) / 1024.0
        print(f"\nAI (ultra-verified)> {text}")
        print(
            f"  [{n_tok / max(dt, 1e-6):.1f} tok/s | {dt*1000:.0f} ms | {n_tok} tok | "
            f"{tok_per_step:.2f} tok/donor-pass | ultra={res['ultra_tokens']} exact={res['exact_tokens']} | "
            f"state={state_kb:.0f} KB]\n"
        )
        return

    draft_mode = mode if mode in ("concept", "tree") else "ar"
    res = sidecar.generate_speculative_lossless(
        donor,
        p_ids,
        max_new_tokens=max_tokens,
        draft_horizon=horizon,
        draft_mode=draft_mode,
        temperature=temperature,
        eos_token_id=eos_id,
    )
    dt = time.perf_counter() - t0
    gen_ids = res["token_ids"][0, p_ids.shape[1] :].tolist()
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    n_tok = len(gen_ids)
    v_steps = max(1, int(res["verify_steps"]))
    tok_per_step = float(n_tok) / float(v_steps)
    state_kb = res["sidecar_state_bytes"] / 1024.0
    print(f"\nAI (lossless-{draft_mode})> {text}")
    print(
        f"  [{n_tok / max(dt, 1e-6):.1f} tok/s | {dt*1000:.0f} ms | {n_tok} tok | "
        f"accept={res['accepted_tokens']}/{res['drafted_tokens']} ({res['acceptance_rate']*100:.1f}%) | "
        f"{tok_per_step:.2f} tok/donor-pass | state={state_kb:.0f} KB (0 MB KV)]\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive Path A V3 CNCM-DeltaNet Sidecar Tester")
    ap.add_argument("--donor", type=str, default=r"smol360_exports\v4_smol360_moe_concept14k.safetensors")
    ap.add_argument("--sidecar", type=str, default=r"sidecar_out_v3\llama_L16.sidecar.gguf")
    ap.add_argument("--tokenizer", type=str, default=r"smol360_exports\smollm2_instruct_tokenizer.json")
    ap.add_argument("--mode", type=str, default="ar", choices=["ar", "tree", "exact", "concept", "ultra"])
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--raw", action="store_true", help="Do not wrap prompt in ChatML tags")
    ap.add_argument("--prompt", type=str, default="", help="Run a single prompt and exit")
    args = ap.parse_args()

    print(f"[LOADING] Donor: {args.donor}", flush=True)
    donor, _ = load_universal_donor(args.donor, verify_parity=False)
    print(f"[LOADING] Sidecar: {args.sidecar} ({Path(args.sidecar).stat().st_size / (1024*1024):.2f} MiB)", flush=True)
    sidecar = load_sidecar_gguf(args.sidecar)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    print("[READY] Commands: /mode ar|exact|concept|ultra | /horizon <N> | /max <N> | /raw | /quit\n", flush=True)

    if args.prompt:
        _run_once(
            donor, sidecar, tokenizer, args.prompt,
            mode=args.mode, max_tokens=args.max_tokens, horizon=args.horizon,
            temperature=args.temperature, raw=args.raw,
        )
        return

    mode = args.mode
    horizon = args.horizon
    max_tokens = args.max_tokens
    raw = args.raw

    while True:
        try:
            user_in = input(f"You ({mode}, H={horizon})> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_in:
            continue
        if user_in.lower() in ("/quit", "/exit", "quit", "exit"):
            break
        if user_in.startswith("/mode "):
            cand = user_in.split(None, 1)[1].strip().lower()
            if cand in ("ar", "exact", "concept", "ultra"):
                mode = cand
                print(f"Switched mode -> {mode}\n")
            else:
                print("Valid modes: ar, exact, concept, ultra\n")
            continue
        if user_in.startswith("/horizon "):
            horizon = max(1, min(sidecar.cfg.chunk_size, int(user_in.split(None, 1)[1])))
            print(f"Set draft horizon -> {horizon}\n")
            continue
        if user_in.startswith("/max "):
            max_tokens = max(1, int(user_in.split(None, 1)[1]))
            print(f"Set max tokens -> {max_tokens}\n")
            continue
        if user_in == "/raw":
            raw = not raw
            print(f"Raw prompt mode -> {raw}\n")
            continue

        _run_once(
            donor, sidecar, tokenizer, user_in,
            mode=mode, max_tokens=max_tokens, horizon=horizon,
            temperature=args.temperature, raw=raw,
        )


if __name__ == "__main__":
    main()
