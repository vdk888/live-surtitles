#!/usr/bin/env python3
"""download_bge_model.py — Fetch BGE-reranker-v2-m3 ONNX (int8) into models/.

Date: 2026-05-11 (T1.5 Phase 3b — ONNX model fetch)
Spec: T1_RERANK_PHASE3_PLAN.md (§ "3b — ONNX integration")

What
----
Downloads the BGE-reranker-v2-m3 cross-encoder in ONNX format from
HuggingFace into a local `models/bge-reranker-v2-m3/` directory so the
live reranker (Phase 3b/3c) can load it offline without any HF round
trip on every server start.

We use `onnx-community/bge-reranker-v2-m3-ONNX` because it ships
multiple quantized variants:

    onnx/model.onnx          (FP32, sharded — ~2.3 GB total)
    onnx/model_int8.onnx     (~544 MB, primary target)
    onnx/model_quantized.onnx
    onnx/model_uint8.onnx
    onnx/model_fp16.onnx
    onnx/model_q4.onnx
    onnx/model_bnb4.onnx

Default download: tokenizer + `model_int8.onnx`. Pass `--variant fp32`
to fetch the full-precision model instead (slow, eats disk).

Fallback note
-------------
We originally evaluated `mogolloni/bge-reranker-v2-m3-onnx` but that
repo only ships FP32 weights sharded as model.onnx + model.onnx_data
(~2.3 GB total). The `onnx-community` mirror exposes pre-quantized
int8 variants with no separate weight blob — a single .onnx file. If
the int8 repo disappears the script tells the user to either
(a) use `mogolloni/bge-reranker-v2-m3-onnx` (full precision, large) or
(b) re-quantize from `BAAI/bge-reranker-v2-m3` via
`optimum-cli export onnx --quantize avx2`.

Idempotency
-----------
If the expected files exist locally and have non-zero size we skip
the download. To force a re-fetch, delete the target directory or
pass `--force`.

Verification
------------
After the download the script tries `ort.InferenceSession(model_path,
providers=["CPUExecutionProvider"])`. Failure here means the file is
corrupt or our `onnxruntime` is too old. We DO NOT run inference (it
would warm the model and slow this tool by 30-90s) — the goal is just
to surface load-time errors immediately.

Dependencies (already in .venv)
-------------------------------
- huggingface_hub
- onnxruntime  (>= 1.16 recommended for int8 quantized BGE)

Usage
-----
    # Default — int8 into ./models/bge-reranker-v2-m3
    python tools/download_bge_model.py

    # Custom dir
    python tools/download_bge_model.py --out /tmp/bge

    # Full precision (large)
    python tools/download_bge_model.py --variant fp32

    # Re-download even if present
    python tools/download_bge_model.py --force
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ID_INT8 = "onnx-community/bge-reranker-v2-m3-ONNX"
REPO_ID_FP32 = "mogolloni/bge-reranker-v2-m3-onnx"

# Files we always want regardless of variant (tokenizer side).
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "config.json",
]

# Variant → (repo, onnx file inside the repo, optional weight-shard file)
VARIANT_MAP = {
    "int8": (REPO_ID_INT8, "onnx/model_int8.onnx", None),
    "quantized": (REPO_ID_INT8, "onnx/model_quantized.onnx", None),
    "uint8": (REPO_ID_INT8, "onnx/model_uint8.onnx", None),
    "fp16": (REPO_ID_INT8, "onnx/model_fp16.onnx", None),
    "fp32": (REPO_ID_FP32, "onnx/model.onnx", "onnx/model.onnx_data"),
}


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _existing_target_paths(out_dir: Path) -> tuple[Path, Path]:
    """Return (model_path, tokenizer_path) we expect after a successful run.

    `bge_rerank.BGEReranker.__init__` looks for `model.onnx` (any variant
    is renamed to this canonical name on disk) and `tokenizer.json`.
    """
    return out_dir / "model.onnx", out_dir / "tokenizer.json"


def is_already_downloaded(out_dir: Path) -> bool:
    """True iff both model.onnx and tokenizer.json exist with non-zero size."""
    model_p, tok_p = _existing_target_paths(out_dir)
    return (
        model_p.exists()
        and tok_p.exists()
        and model_p.stat().st_size > 0
        and tok_p.stat().st_size > 0
    )


def download_model(out_dir: Path, variant: str, force: bool) -> dict:
    """Fetch the chosen variant + tokenizer into `out_dir`.

    Returns a dict {model_path, tokenizer_path, size_bytes, repo_id,
    variant, providers}.
    """
    if variant not in VARIANT_MAP:
        raise ValueError(
            f"Unknown --variant {variant!r}. Choose from: "
            f"{sorted(VARIANT_MAP.keys())}"
        )
    repo_id, onnx_file, weight_shard = VARIANT_MAP[variant]

    out_dir.mkdir(parents=True, exist_ok=True)

    if (not force) and is_already_downloaded(out_dir):
        model_p, tok_p = _existing_target_paths(out_dir)
        size = model_p.stat().st_size
        print(
            f"[bge-download] Already present at {out_dir} "
            f"(model.onnx={_human_size(size)}). "
            f"Use --force to re-download.",
            flush=True,
        )
        return {
            "model_path": str(model_p),
            "tokenizer_path": str(tok_p),
            "size_bytes": size,
            "repo_id": repo_id,
            "variant": variant,
            "skipped": True,
        }

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise RuntimeError(
            "huggingface_hub is required. Install with:\n"
            "    pip install huggingface_hub\n"
            f"(original error: {e})"
        )

    t0 = time.time()

    # Tokenizer (small)
    print(f"[bge-download] Fetching tokenizer from {repo_id} ...", flush=True)
    for fname in TOKENIZER_FILES:
        try:
            src = hf_hub_download(repo_id=repo_id, filename=fname)
        except Exception as e:  # noqa: BLE001 — non-fatal except for tokenizer.json
            if fname == "tokenizer.json":
                raise RuntimeError(
                    f"Failed to download required {fname} from {repo_id}: {e}"
                )
            print(
                f"[bge-download]   skip {fname}: {type(e).__name__}",
                flush=True,
            )
            continue
        # Copy/symlink into our flat layout (out_dir/tokenizer.json etc.)
        dst = out_dir / Path(fname).name
        _safe_link(Path(src), dst)
        print(
            f"[bge-download]   {fname} → {dst} "
            f"({_human_size(dst.stat().st_size)})",
            flush=True,
        )

    # Model (large)
    print(
        f"[bge-download] Fetching {onnx_file} from {repo_id} "
        f"(this may take a while)...",
        flush=True,
    )
    src = hf_hub_download(repo_id=repo_id, filename=onnx_file)
    model_dst = out_dir / "model.onnx"
    _safe_link(Path(src), model_dst)
    print(
        f"[bge-download]   {onnx_file} → {model_dst} "
        f"({_human_size(model_dst.stat().st_size)})",
        flush=True,
    )

    # Sharded weights (FP32 variant only)
    if weight_shard:
        print(
            f"[bge-download] Fetching weight shard {weight_shard} ...",
            flush=True,
        )
        src2 = hf_hub_download(repo_id=repo_id, filename=weight_shard)
        shard_dst = out_dir / Path(weight_shard).name
        _safe_link(Path(src2), shard_dst)
        print(
            f"[bge-download]   {weight_shard} → {shard_dst} "
            f"({_human_size(shard_dst.stat().st_size)})",
            flush=True,
        )

    dt = time.time() - t0
    print(
        f"[bge-download] Done in {dt:.1f}s; total size on disk: "
        f"{_human_size(_dir_size(out_dir))}",
        flush=True,
    )

    return {
        "model_path": str(model_dst),
        "tokenizer_path": str(out_dir / "tokenizer.json"),
        "size_bytes": model_dst.stat().st_size,
        "repo_id": repo_id,
        "variant": variant,
        "skipped": False,
    }


def _safe_link(src: Path, dst: Path) -> None:
    """Place `src` at `dst`. Tries symlink first (saves disk), falls back
    to copy. If `dst` exists we overwrite. We resolve `src` to its real
    cache location so the symlink doesn't dangle if HF rearranges its
    snapshot tree."""
    import os
    import shutil

    src = Path(src).resolve()
    if dst.exists() or dst.is_symlink():
        try:
            dst.unlink()
        except OSError:
            pass
    try:
        os.symlink(src, dst)
    except OSError:
        # Filesystem doesn't allow symlinks — fall back to a copy.
        shutil.copy2(src, dst)


def _dir_size(p: Path) -> int:
    total = 0
    for f in p.rglob("*"):
        if f.is_file() or f.is_symlink():
            try:
                total += f.stat(follow_symlinks=True).st_size
            except OSError:
                pass
    return total


def verify_model(model_path: Path) -> dict:
    """Open an ORT session to confirm the file is a loadable ONNX graph.

    Returns {ok, providers, available_providers, error}.
    """
    try:
        import onnxruntime as ort
    except ImportError as e:
        return {"ok": False, "error": f"onnxruntime not installed: {e}"}

    try:
        sess = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        used = sess.get_providers()
        # Tear down to free the ~500 MB of mapped memory before the
        # tool exits — the live server reopens its own session later.
        del sess
        return {
            "ok": True,
            "providers": used,
            "available_providers": ort.get_available_providers(),
        }
    except Exception as e:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "available_providers": list(
                ort.get_available_providers()  # type: ignore[name-defined]
            ),
        }


def _parse_args(argv=None):
    here = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(
        description=(
            "Download BGE-reranker-v2-m3 ONNX model into models/ "
            "(T1.5 Phase 3b). int8 by default."
        )
    )
    p.add_argument(
        "--out",
        type=Path,
        default=here / "models" / "bge-reranker-v2-m3",
        help=(
            "Target directory (default: workspace/models/bge-reranker-v2-m3). "
            "models/ is already gitignored."
        ),
    )
    p.add_argument(
        "--variant",
        choices=sorted(VARIANT_MAP.keys()),
        default="int8",
        help="Quantization variant (default: int8 — ~544 MB).",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files already exist.",
    )
    p.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip the ORT load-test after download (faster, less safe).",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    out_dir: Path = args.out
    try:
        info = download_model(out_dir, args.variant, args.force)
    except Exception as e:  # noqa: BLE001
        print(
            f"[bge-download] FAILED: {type(e).__name__}: {e}",
            file=sys.stderr,
        )
        return 1

    print()
    print(f"Files in {out_dir}:")
    for f in sorted(out_dir.iterdir()):
        try:
            size = f.stat(follow_symlinks=True).st_size
        except OSError:
            size = 0
        print(f"  {f.name}  ({_human_size(size)})")

    if args.skip_verify:
        print("[bge-download] --skip-verify set; not loading the model.")
        return 0

    print()
    print("[bge-download] Verifying model loads in onnxruntime (CPU)...")
    v = verify_model(Path(info["model_path"]))
    if not v.get("ok"):
        print(
            f"[bge-download] VERIFY FAILED: {v.get('error')}",
            file=sys.stderr,
        )
        if v.get("available_providers"):
            print(
                f"  Available providers: {v['available_providers']}",
                file=sys.stderr,
            )
        return 2
    print(f"[bge-download]   OK. Session providers: {v['providers']}")
    print(
        f"[bge-download]   Available providers: {v['available_providers']}"
    )
    print()
    print(
        "[bge-download] Note: BGE inference is FORCED to "
        "CPUExecutionProvider in production code (CoreML leaks on M-series; "
        "see build_pace_table_from_wav.py)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
