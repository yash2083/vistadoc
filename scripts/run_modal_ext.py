"""Run the 30-page extended adversarial slice (#4) on 2 parallel Modal A10 workers.

- Worker 1: `data/qr_forged` (15 pages, 45 calls) -> `results/qr_forged_eval.json`
- Worker 2: `data/subtle_tamper` (15 pages, 45 calls) -> `results/subtle_tamper_eval.json`

Wall-clock: ~10-12 min. Cost: ~$0.35-$0.45 total.

Usage:
  modal run scripts/run_modal_ext.py
"""
import json
import os
from pathlib import Path
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get("MODAL_GPU", "A10")
HF_SECRET_NAME = "huggingface-secret"
MODEL_REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"

app = modal.App("vistadoc-ext-adv")
hf_volume = modal.Volume.from_name("patram-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.10.0",
        "torchvision",
        "transformers==4.57.6",
        "accelerate",
        "einops",
        "huggingface_hub",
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
    .add_local_dir(ROOT / "data" / "qr_forged", remote_path="/app/data/qr_forged")
    .add_local_dir(ROOT / "data" / "subtle_tamper", remote_path="/app/data/subtle_tamper")
)


@app.function(
    image=image,
    gpu=GPU,
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
    volumes={"/hf-cache": hf_volume},
    timeout=2400,
)
def run_slice(dname: str, max_new_tokens: int = 2048):
    import sys
    import tempfile

    sys.path.insert(0, "/app")
    os.chdir("/app")

    import torch
    from eval.evaluate import evaluate_dir, _print_table
    from scripts.run_patram import make_live_reader
    from vista.checks import run as run_checks
    from vista.decide import decide
    from vista.pipeline import resized_copy
    from vista.prompts import R1, R2, R3
    from vista.qr import read_qr
    from vista.reader import CachedReader, parse_json

    work = Path("/tmp/vistadoc-cache")
    work.mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    raw_live = make_live_reader(revision=MODEL_REVISION, dtype="auto", device_map="auto", max_new_tokens=max_new_tokens)
    print(f"[{dname}] Model loaded in {time.time() - t_load:.1f}s", flush=True)

    state = {"calls": 0}
    def live_logged(image_path, prompt):
        t0 = time.time()
        ans = raw_live(image_path, prompt)
        state["calls"] += 1
        print(f"[{dname}] [live #{state['calls']}] {Path(image_path).name} | {time.time()-t0:.1f}s | {len(ans)} chars", flush=True)
        return ans

    t0 = time.time()
    reader = CachedReader(work, MODEL_REVISION, live=live_logged)
    dpath = Path("data") / dname
    pub = (dpath / "qr_public_key.pem").read_bytes()
    rep = evaluate_dir(dpath, reader, pub_key=pub, n_boot=2000)
    _print_table(f"{dname}", rep["overall"])

    # Security audit counts: QR state & grand_total refusal rate.
    qr_states = {}
    gt_refused = 0
    docs = 0
    for img in sorted(dpath.glob("*.png")):
        docs += 1
        r1 = parse_json(reader.ask(img, R1))
        w = reader.ask(img, R2)
        with tempfile.TemporaryDirectory() as tmp:
            r3 = parse_json(reader.ask(resized_copy(img, tmp, 0.85), R3, key_path=img, key_tag="scale=0.85"))
        st, qr = read_qr(img, pub)
        qr_states[st] = qr_states.get(st, 0) + 1
        dec = decide(r1, r3, run_checks(r1, w), qr=qr, strict=True)
        if not dec.get("grand_total", {}).get("accept", False):
            gt_refused += 1

    rep["security_audit"] = {
        "docs": docs,
        "qr_states": qr_states,
        "grand_total_refused_by_v_strict": gt_refused,
        "grand_total_refused_pct": round(100 * gt_refused / docs, 1) if docs else 0,
    }
    rep["label"] = f"POST-FREEZE EXTENDED ADVERSARIAL SLICE ({dname})"
    summary = {"slice": dname, "calls": reader.calls, "job_sec": round(time.time() - t0, 2), "security_audit": rep["security_audit"]}
    print(f"[{dname}] SUMMARY:", json.dumps(summary, indent=2), flush=True)
    new_cache = {p.name: p.read_text(encoding="utf-8") for p in sorted(work.glob("*.json"))}
    return {"summary": summary, "result": rep, "new_cache_files": new_cache}


@app.local_entrypoint()
def main():
    local_cache = ROOT / "outputs" / "cache"
    local_cache.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(parents=True, exist_ok=True)
    print("Spawning 2 parallel A10 jobs: qr_forged (45 calls) + subtle_tamper (45 calls)...", flush=True)
    handles = [(d, run_slice.spawn(d)) for d in ("qr_forged", "subtle_tamper")]
    total = 0
    for d, h in handles:
        payload = h.get()
        saved = 0
        for name, content in payload["new_cache_files"].items():
            dst = local_cache / name
            if not dst.exists():
                dst.write_text(content, encoding="utf-8")
                saved += 1
        total += saved
        out_p = Path("results") / f"{d}_eval.json"
        out_p.write_text(json.dumps(payload["result"], indent=2), encoding="utf-8")
        print(f"[{d}] Saved {out_p} | merged {saved} cache file(s) | {payload['summary']['security_audit']}", flush=True)
    print(f"\nALL EXT DONE: {total} new cache file(s) merged -> {local_cache}")
