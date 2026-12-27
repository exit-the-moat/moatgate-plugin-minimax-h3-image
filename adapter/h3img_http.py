"""Container-aware HTTP bridge server for MiniMax-H3-Image."""

from __future__ import annotations

import base64
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


HOST = os.environ.get("SERVE_HOST", "127.0.0.1")
PORT = int(os.environ.get("SERVE_PORT", "8093"))
CARDS = os.environ.get("H3IMG_CARDS") or os.environ.get("MOATGATE_CARDS") or "0"
H3IMG_ROOT = Path(os.environ.get("H3IMG_ROOT", str(Path(__file__).resolve().parent.parent / "engine")))
IN_CONTAINER = os.environ.get("H3IMG_IN_CONTAINER") == "1" or Path("/run/.containerenv").exists()


_SECRET_SUBSTRINGS = (
    "PASSWORD", "PASSWD", "SECRET", "TOKEN", "API_KEY", "APIKEY",
    "PRIVATE_KEY", "ACCESS_KEY", "CREDENTIAL", "AUTH", "COOKIE",
    "OIDC", "JWT", "SIGNING_KEY",
)
_SAFE_ENV_EXACT = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "TERM", "TZ", "SHELL",
    "TMPDIR", "TEMP", "TMP", "PYTHONPATH", "PYTHONUNBUFFERED",
    "PYTHONIOENCODING", "PYTHONDONTWRITEBYTECODE", "VIRTUAL_ENV",
    "LD_LIBRARY_PATH", "ARCH_NAME",
    "OMP_NUM_THREADS", "OMP_WAIT_POLICY", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
    "TORCH_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
    "SYSTEMROOT", "COMSPEC", "WINDIR",
})
_SAFE_ENV_PREFIXES = ("LC_", "XDG_", "TT_", "TTNN_", "MOATGATE_", "H3_", "H3IMG_")


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if any(s in ku for s in _SECRET_SUBSTRINGS):
            continue
        if k in _SAFE_ENV_EXACT or ku.startswith(_SAFE_ENV_PREFIXES):
            env[k] = v
    if extra:
        env.update(extra)
    return env


def _resolve_model_dir() -> Path | None:
    for p in os.environ.get("MOATGATE_MODEL_PATHS", "").split(os.pathsep):
        if p and Path(p).is_dir():
            return Path(p)
    cands = [
        Path(os.environ.get("MOATGATE_MODELS_DIR", "/data/models/hf")) / "MiniMaxAI/MiniMax-H3-Image@main",
    ]
    for env_key in ("MOATGATE_WEIGHTS_DIR", "H3IMG_MODEL_DIR"):
        val = os.environ.get(env_key, "").strip()
        if val:
            cands.append(Path(val))
    for cand in cands:
        if cand.is_dir():
            return cand
    return None


def _run_h3img(prompt: str, size: str, steps: int, seed: int, refs: list[bytes]) -> bytes:
    fast_sh = H3IMG_ROOT / "scripts" / "h3img_fast.sh"
    model_dir = _resolve_model_dir()
    if model_dir is None:
        raise RuntimeError("MiniMax-H3-Image weights not found in MOATGATE_MODEL_PATHS; download & quantize first")
    if not fast_sh.is_file():
        raise RuntimeError(f"MiniMax-H3-Image harness not mounted at {fast_sh}")
    with tempfile.TemporaryDirectory(prefix="mg_h3img_") as td:
        td_p = Path(td)
        out_png = td_p / "out.png"
        bundle = td_p / "bundle.pt"
        prep_py = H3IMG_ROOT / "pylib" / "h3img_prep.py"
        if not prep_py.is_file():
            raise RuntimeError(f"MiniMax-H3-Image prep script not mounted at {prep_py}")
        w, h = 1024, 1024
        if "x" in size.lower():
            try:
                ws, hs = size.lower().split("x", 1)
                w, h = int(ws), int(hs)
            except ValueError:
                pass
        prep_cmd = [sys.executable, str(prep_py), "--prompt", prompt, "--width", str(w), "--height", str(h),
                    "--seed", str(seed), "--out", str(bundle)]
        for idx, raw in enumerate(refs[:8]):
            rp = td_p / f"ref_{idx}.png"
            rp.write_bytes(raw)
            prep_cmd.extend(["--ref", str(rp)])
        env = _clean_env()
        subprocess.run(prep_cmd, env=env, check=True)
        if IN_CONTAINER:
            native_py = H3IMG_ROOT / "pylib" / "h3img_run_native.py"
            if not native_py.is_file():
                raise RuntimeError(f"In-container MiniMax-H3-Image runner not mounted at {native_py}")
            subprocess.run([sys.executable, str(native_py), "--cards", CARDS, "--bundle", str(bundle),
                            "--steps", str(steps), "--out", str(out_png)], env=env, check=True)
        else:
            subprocess.run(["bash", str(fast_sh), "--cards", CARDS, "--bundle", str(bundle),
                            "--steps", str(steps), "--out", str(out_png)], env=env, check=True)
        if not out_png.is_file():
            raise RuntimeError("MiniMax-H3-Image produced no output PNG")
        return out_png.read_bytes()


class Handler(BaseHTTPRequestHandler):
    def _json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] in ("/health", "/ready"):
            self._json(200, {"ready": True, "cards": CARDS, "model_dir": str(_resolve_model_dir() or "")})
            return
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except ValueError:
            self._json(400, {"error": {"message": "invalid JSON body"}})
            return
        extra = body.get("extra") if isinstance(body.get("extra"), dict) else {}
        prompt = str(body.get("prompt") or "")
        size = str(body.get("size") or "1024x1024")
        steps = int(extra.get("steps") or body.get("steps") or 6)
        seed = int(extra.get("seed") if extra.get("seed") is not None else (body.get("seed") or 0))
        refs: list[bytes] = []
        for item in body.get("refs") or []:
            if isinstance(item, str) and item:
                refs.append(base64.b64decode(item))
        try:
            png = _run_h3img(prompt, size, steps, seed, refs)
        except Exception as exc:  # noqa: BLE001
            self._json(500, {"error": {"message": str(exc), "type": "server_error"}})
            return
        self._json(200, {
            "created": int(time.time()),
            "data": [{"b64_json": base64.b64encode(png).decode("ascii"), "revised_prompt": prompt}],
        })

    def log_message(self, fmt: str, *args) -> None:
        pass


def main() -> None:
    srv = ThreadingHTTPServer((HOST, PORT), Handler)

    def _stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(f"[h3img_http] listening on {HOST}:{PORT} cards={CARDS}", flush=True)
    try:
        srv.serve_forever()
    except SystemExit:
        pass
    finally:
        srv.server_close()
        print("minimax-h3-image: mesh closed", flush=True)


if __name__ == "__main__":
    main()
