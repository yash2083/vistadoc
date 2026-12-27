"""Run the 500-page stratified Divya52/indian-gst-invoices external check
across 8 parallel Modal A10 GPUs (~62-63 pages / ~188 calls per shard).

Total compute: 1,500 calls (~5.0-6.7 A10 GPU-hrs, ~$5.35-$7.15 est. at ~$1.06/hr).
Sharding adds < $0.05 total vs 1 GPU (7 extra ~12s warm model loads).
Each container downloads only its shard's ~63 images directly from Hugging Face.

Usage:
  modal run scripts/run_modal_divya.py --num-shards 8
"""
import json
import os
from pathlib import Path
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get("MODAL_GPU", "A10")
APP_NAME = "vistadoc-divya52"
HF_SECRET_NAME = "huggingface-secret"
MODEL_REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"

app = modal.App(APP_NAME)
hf_volume = modal.Volume.from_name("patram-hf-cache", create_if_missing=True)
cache_volume = modal.Volume.from_name("vistadoc-divya52-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.10.0",
        "torchvision",
        "transformers==4.57.6",
        "accelerate",
        "einops",
        "huggingface_hub",
        "pyarrow",
        "python-stdnum",
        "pyjwt",
        "cryptography",
        "zxing-cpp",
        "pillow",
        "qrcode[pil]",
        "num2words",
        "pymupdf",
        "pytest",
    )
    .env({"HF_HOME": "/hf-cache", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(ROOT / "vista", remote_path="/app/vista")
    .add_local_dir(ROOT / "eval", remote_path="/app/eval")
    .add_local_dir(ROOT / "scripts", remote_path="/app/scripts")
    .add_local_dir(ROOT / "data" / "divya52", remote_path="/app/data/divya52")
)


def _wrap_log(live_fn, tag: str, total_calls: int):
    state = {"calls": 0, "sum_sec": 0.0}

    def wrapped(image_path, prompt):
        t0 = time.time()
        ans = live_fn(image_path, prompt)
        dt = time.time() - t0
        state["calls"] += 1
        state["sum_sec"] += dt
        avg = state["sum_sec"] / state["calls"]
        rem = (total_calls - state["calls"]) * avg / 60.0
        print(
            f"[{tag}] [{state['calls']:3d}/{total_calls}] {Path(image_path).name} | "
            f"{dt:5.1f}s | {len(ans):4d}c | avg={avg:.1f}s | eta={rem:.1f}m",
            flush=True,
        )
        return ans

    return wrapped


@app.function(
    image=image,
    gpu=GPU,
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
    volumes={"/hf-cache": hf_volume, "/divya-cache": cache_volume},
    timeout=7200,
)
def run_divya_shard(shard_idx: int, num_shards: int, max_new_tokens: int = 2048):
    from concurrent.futures import ThreadPoolExecutor
    import shutil
    import sys
    import tempfile

    sys.path.insert(0, "/app")
    os.chdir("/app")

    import torch
    from huggingface_hub import hf_hub_download
    from scripts.run_patram import make_live_reader
    from vista.pipeline import resized_copy
    from vista.prompts import R1, R2, R3
    from vista.reader import CachedReader

    tag = f"divya_{shard_idx}"
    truths = json.loads(Path("/app/data/divya52/truth.json").read_text(encoding="utf-8"))
    mine = [t for i, t in enumerate(truths) if i % num_shards == shard_idx]
    img_dir = Path("/tmp/divya52_imgs")
    img_dir.mkdir(parents=True, exist_ok=True)
    cache_volume.reload()
    work = Path("/divya-cache") / f"shard_{shard_idx}"
    work.mkdir(parents=True, exist_ok=True)

    # Download only this shard's images from Hugging Face.
    t_dl = time.time()

    def _dl(rec):
        dst = img_dir / rec["image_file"]
        if not dst.exists():
            src = hf_hub_download("Divya52/indian-gst-invoices", rec["hf_filename"], repo_type="dataset")
            shutil.copy2(src, dst)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_dl, mine))
    print(f"[{tag}] Downloaded {len(mine)} imgs in {time.time() - t_dl:.1f}s | GPU: {torch.cuda.get_device_name(0)}", flush=True)

    t_load = time.time()
    live = make_live_reader(revision=MODEL_REVISION, dtype="auto", device_map="auto", max_new_tokens=max_new_tokens)
    load_sec = time.time() - t_load
    print(f"[{tag}] Model loaded in {load_sec:.1f}s | running {3 * len(mine)} calls", flush=True)

    t0 = time.time()
    reader = CachedReader(work, MODEL_REVISION, live=_wrap_log(live, tag, 3 * len(mine)))
    for i, rec in enumerate(mine, 1):
        img_path = img_dir / rec["image_file"]
        reader.ask(img_path, R1)
        reader.ask(img_path, R2)
        with tempfile.TemporaryDirectory() as tmp:
            reader.ask(resized_copy(img_path, tmp, 0.85), R3, key_path=img_path, key_tag="scale=0.85")
        if i % 10 == 0:
            cache_volume.commit()

    cache_volume.commit()
    job_sec = time.time() - t0
    # Return only keys belonging to this shard's images (avoid cross-shard duplicate payloads).
    shard_files = {}
    for rec in mine:
        img_path = img_dir / rec["image_file"]
        for p_txt, kt in ((R1, ""), (R2, ""), (R3, "scale=0.85")):
            k = reader.cache_key(img_path, p_txt, key_tag=kt)
            fp = work / f"{k}.json"
            if fp.exists():
                shard_files[fp.name] = fp.read_text(encoding="utf-8")
    new_cache = shard_files
    summary = {
        "shard": tag,
        "gpu": GPU,
        "pages": len(mine),
        "calls": reader.calls,
        "load_sec": round(load_sec, 2),
        "job_sec": round(job_sec, 2),
        "avg_sec_per_call": round(job_sec / reader.calls, 2) if reader.calls else 0.0,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
    }
    print(f"[{tag}] DONE:", json.dumps(summary), flush=True)
    return {"summary": summary, "new_cache_files": new_cache}


@app.local_entrypoint()
def main(num_shards: int = 8, max_new_tokens: int = 2048):
    local_cache = ROOT / "outputs" / "cache"
    local_cache.mkdir(parents=True, exist_ok=True)
    print(f"Spawning {num_shards} parallel {GPU} shards for 500 Divya52 pages (1,500 calls total)...", flush=True)

    t0 = time.time()
    handles = [(f"divya_{i}", run_divya_shard.spawn(i, num_shards, max_new_tokens=max_new_tokens)) for i in range(num_shards)]
    summaries = []
    merged = 0
    for tag, h in handles:
        payload = h.get()
        summaries.append(payload["summary"])
        saved = 0
        for name, content in payload["new_cache_files"].items():
            dst = local_cache / name
            if not dst.exists():
                dst.write_text(content, encoding="utf-8")
                saved += 1
        merged += saved
        print(f"[{tag}] Merged {saved} new cache files | {payload['summary']}", flush=True)

    total_gpu_sec = sum(s["load_sec"] + s["job_sec"] for s in summaries)
    wall_sec = time.time() - t0
    est_usd = total_gpu_sec * 1.06 / 3600.0
    report = {
        "num_shards": num_shards,
        "wall_sec": round(wall_sec, 1),
        "total_gpu_sec": round(total_gpu_sec, 1),
        "total_gpu_hrs": round(total_gpu_sec / 3600.0, 3),
        "est_usd_at_1_06": round(est_usd, 2),
        "merged_cache_files": merged,
        "shards": summaries,
    }
    Path(ROOT / "results" / "divya52_modal_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nALL SHARDS DONE:", json.dumps(report, indent=2), flush=True)
