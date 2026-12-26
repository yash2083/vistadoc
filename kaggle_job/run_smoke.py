import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

INPUT_DIR = Path("/kaggle/input/vistadoc-code")
WORK_DIR = Path("/kaggle/working/vistadoc")
CACHE_DIR = Path("/kaggle/working/cache")
REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"


def sh(cmd, cwd=None):
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    sh(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"])
    if not os.environ.get("HF_TOKEN"):
        try:
            from kaggle_secrets import UserSecretsClient
            os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
            print("Loaded HF_TOKEN from Kaggle Secrets.", flush=True)
        except Exception as e:
            raise RuntimeError(
                "Missing HF_TOKEN secret. In Kaggle Notebook: Add-ons -> Secrets -> add 'HF_TOKEN' "
                "and toggle it ON, then Save & Run All."
            ) from e

    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    # Kaggle may mount --dir-mode zip entries either auto-extracted or as *.zip files.
    import zipfile
    for item in INPUT_DIR.iterdir():
        if item.is_dir():
            shutil.copytree(item, WORK_DIR / item.name)
        elif item.suffix == ".zip":
            target = WORK_DIR / item.stem
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(item) as zf:
                zf.extractall(target)
        else:
            shutil.copy2(item, WORK_DIR / item.name)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Keep Kaggle's preinstalled CUDA-matched torch to avoid breaking drivers.
    sh([
        sys.executable, "-m", "pip", "install", "-q",
        "transformers==4.57.6", "accelerate", "einops", "huggingface_hub",
        "python-stdnum", "pyjwt", "cryptography", "zxing-cpp", "qrcode[pil]",
        "num2words", "pymupdf", "pytest",
    ])
    sh([sys.executable, "-c", "import torch, transformers; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gpus:', torch.cuda.device_count(), 'transformers:', transformers.__version__)"])
    sh([sys.executable, "-m", "pytest", "-q"], cwd=WORK_DIR)

    # Load Patram once for both smoke-test invoices (dev_0003: words+QR, dev_0002: neither).
    sys.path.insert(0, str(WORK_DIR))
    import torch
    from scripts.run_patram import make_live_reader
    from vista.pipeline import process, resized_copy
    from vista.prompts import R1, R2, R3
    from vista.reader import CachedReader, parse_json

    t_load = time.time()
    live_fn = make_live_reader(revision=REVISION, dtype="auto", device_map="auto", max_new_tokens=2048)
    print(f"Model load time: {time.time() - t_load:.1f}s", flush=True)
    reader = CachedReader(CACHE_DIR, REVISION, live=live_fn)
    pub = (WORK_DIR / "data/dev/qr_public_key.pem").read_bytes()

    audits = {}
    timings = {}
    for rel in ("data/dev/dev_0003.png", "data/dev/dev_0002.png"):
        img = WORK_DIR / rel
        inv_t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            r3_path = resized_copy(img, tmp, 0.85)
            for label, path, prompt in (("R1", img, R1), ("R2", img, R2), ("R3", r3_path, R3)):
                t0 = time.time()
                ans = reader.ask(path, prompt)
                dt = time.time() - t0
                timings[f"{img.stem}.{label}"] = round(dt, 2)
                parsed = parse_json(ans) if label != "R2" else None
                print(f"\n===== {img.stem} {label} ({dt:.1f}s, {len(ans)} chars, parsed={bool(parsed) if parsed is not None else 'n/a'}) =====", flush=True)
                print(ans[:1500], flush=True)
        audit = process(img, CachedReader(CACHE_DIR, REVISION), pub_key=pub, strict=True)
        audits[img.stem] = audit
        print(f"\nAUDIT {img.stem} ({time.time() - inv_t0:.1f}s total):", json.dumps(audit, indent=2), flush=True)

    vram = {}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            gb = round(torch.cuda.max_memory_allocated(i) / (1024 ** 3), 2)
            vram[f"cuda:{i}_gb"] = gb
            print(f"Peak VRAM cuda:{i}: {gb:.2f} GB", flush=True)

    summary = {
        "status": "ok",
        "revision": REVISION,
        "cache_files": len(list(CACHE_DIR.glob("*.json"))),
        "timings_sec": timings,
        "peak_vram": vram,
    }
    Path("/kaggle/working/smoke_summary.json").write_text(json.dumps(summary, indent=2))
    Path("/kaggle/working/smoke_audits.json").write_text(json.dumps(audits, indent=2))
    print("\nDONE:", summary, flush=True)


if __name__ == "__main__":
    main()
