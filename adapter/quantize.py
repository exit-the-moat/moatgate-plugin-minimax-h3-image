"""Local on-box quantization wrapper for MiniMax-H3-Image (50B DiT + 32B TE + 2D ViT VAE).

Moatgate never hosts or redistributes MiniMax weights. After the user accepts
the upstream MiniMax H3 Community License and downloads MiniMaxAI/MiniMax-H3-Image
directly from Hugging Face into MOATGATE_RAW_WEIGHTS_DIR, this script converts
and quantizes the weights locally into MOATGATE_QUANT_OUT_DIR (precomputed 43.7 MB
7-point AdaLN LUT, BF8/BF4 DiT weights, BF8 2D ViT VAE, and optional TeTP4 shards).
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path


def main() -> int:
    raw_dir = Path(os.environ.get("MOATGATE_RAW_WEIGHTS_DIR", ""))
    out_dir = Path(os.environ.get("MOATGATE_QUANT_OUT_DIR", ""))
    repo = os.environ.get("MOATGATE_MODEL_REPO", "MiniMaxAI/MiniMax-H3-Image")
    qfmt = os.environ.get("MOATGATE_QUANT_FORMAT", "bf8+bf4")

    if not raw_dir.is_dir():
        sys.stderr.write(f"minimax-h3-image quantize: raw HF directory not found: {raw_dir}\n")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"MOATGATE_QUANT_PROGRESS 0.05 Starting local {qfmt} quantization for {repo}", flush=True)

    custom_cmd = os.environ.get("MOATGATE_H3IMG_QUANT_CMD", "").strip()
    if custom_cmd:
        cmd = shlex.split(custom_cmd) + ["--raw-dir", str(raw_dir), "--out-dir", str(out_dir), "--format", qfmt]
        rc = subprocess.call(cmd)
        if rc == 0:
            print("MOATGATE_QUANT_PROGRESS 1.00 Local quantization complete", flush=True)
        return rc

    pylib = Path(os.environ.get("H3IMG_PYLIB_DIR", "/opt/h3img/pylib"))
    prep = pylib / "h3img_prep.py"
    adaln = pylib / "h3img_adaln_cache.py"
    if not prep.is_file():
        sys.stderr.write(
            f"minimax-h3-image quantize: h3img_prep.py not found in {pylib} "
            "(set MOATGATE_H3IMG_QUANT_CMD or H3IMG_PYLIB_DIR)\n"
        )
        return 3

    py = os.environ.get("H3IMG_PYTHON", sys.executable)
    env = dict(os.environ)
    env.setdefault("H3IMG_HF_DIR", str(raw_dir))
    env.setdefault("H3IMG_CACHE_DIR", str(out_dir))
    env.setdefault("H3_QUANT_FORMAT", qfmt)

    if adaln.is_file():
        print("MOATGATE_QUANT_PROGRESS 0.15 Precomputing 7-point AdaLN modulation table (43.7 MB)", flush=True)
        rc = subprocess.call([py, "-u", str(adaln)], env=env)
        if rc != 0:
            return rc

    print(f"MOATGATE_QUANT_PROGRESS 0.35 Quantizing DiT + 2D ViT VAE locally ({qfmt}) -> {out_dir}", flush=True)
    rc = subprocess.call([py, "-u", str(prep)], env=env)
    if rc != 0:
        return rc

    (out_dir / ".quantized_ok").write_text(f"repo={repo}\nformat={qfmt}\nsource={raw_dir}\n", encoding="utf-8")
    print("MOATGATE_QUANT_PROGRESS 1.00 Local quantization complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
