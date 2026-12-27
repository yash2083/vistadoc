"""Run CORD-v2 external check (4 parallel A10 shards of 25 receipts each)
and targeted R4/R5 re-reads (5th A10) simultaneously on Modal.

Whole batch finishes in ~8-10 min wall-clock at the exact same cost as 1 A10
(only ~10s model reload per extra shard ≈ $0.003 each).

Usage:
  modal run scripts/run_modal_extra.py
"""
import json
import os
from pathlib import Path
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get("MODAL_GPU", "A10")
APP_NAME = "vistadoc-extra"
HF_SECRET_NAME = "huggingface-secret"
MODEL_REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"

app = modal.App(APP_NAME)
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
    .add_local_dir(ROOT / "data", remote_path="/app/data")
    .add_local_dir(ROOT / "outputs" / "cache", remote_path="/app/outputs/cache")
)


def _seed_tmp_cache() -> Path:
    work = Path("/tmp/vistadoc-cache")
    work.mkdir(parents=True, exist_ok=True)
    for src in Path("/app/outputs/cache").glob("*.json"):
        dst = work / src.name
        if not dst.exists():
            dst.write_bytes(src.read_bytes())
    return work


def _collect_new_cache(work: Path, known_names: set[str]) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(work.glob("*.json")) if p.name not in known_names}


def _wrap_log(live_fn, tag: str):
    state = {"calls": 0}

    def wrapped(image_path, prompt):
        t0 = time.time()
        ans = live_fn(image_path, prompt)
        dt = time.time() - t0
        state["calls"] += 1
        print(f"[{tag}] [live #{state['calls']}] {Path(image_path).name} | {dt:.1f}s | {len(ans)} chars", flush=True)
        return ans

    return wrapped


@app.function(
    image=image,
    gpu=GPU,
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
    volumes={"/hf-cache": hf_volume},
    timeout=3600,
)
def run_cord_shard(shard_idx: int, num_shards: int, known_cache_names: list[str], max_new_tokens: int = 1024):
    import sys
    import tempfile

    sys.path.insert(0, "/app")
    os.chdir("/app")

    import torch
    from data.prepare_cord import prepare
    from eval.evaluate_cord import R1_CORD, R3_CORD
    from scripts.run_patram import make_live_reader
    from vista.pipeline import resized_copy
    from vista.reader import CachedReader

    tag = f"cord_{shard_idx}"
    work = _seed_tmp_cache()
    img_dir = "/tmp/cord_v2_imgs"
    meta_dir = "/tmp/cord_v2_meta"
    truths = prepare(img_dir=img_dir, meta_dir=meta_dir)
    mine = [t for i, t in enumerate(truths) if i % num_shards == shard_idx]
    print(f"[{tag}] GPU: {torch.cuda.get_device_name(0)} | {len(mine)} receipts ({2 * len(mine)} calls)", flush=True)

    t_load = time.time()
    live = make_live_reader(revision=MODEL_REVISION, dtype="auto", device_map="auto", max_new_tokens=max_new_tokens)
    print(f"[{tag}] Model loaded in {time.time() - t_load:.1f}s", flush=True)

    t0 = time.time()
    reader = CachedReader(work, MODEL_REVISION, live=_wrap_log(live, tag))
    for t in mine:
        img_path = Path(img_dir) / t["image_file"]
        reader.ask(img_path, R1_CORD)
        with tempfile.TemporaryDirectory() as tmp:
            reader.ask(resized_copy(img_path, tmp, 0.85), R3_CORD, key_path=img_path, key_tag="scale=0.85")

    job_sec = time.time() - t0
    summary = {
        "job": tag,
        "gpu": GPU,
        "receipts": len(mine),
        "new_live_calls": reader.calls,
        "job_sec": round(job_sec, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2) if torch.cuda.is_available() else 0,
    }
    print(f"[{tag}] SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return {"summary": summary, "new_cache_files": _collect_new_cache(work, set(known_cache_names))}


@app.function(
    image=image,
    gpu=GPU,
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
    volumes={"/hf-cache": hf_volume},
    timeout=1800,
)
def run_rereads(known_cache_names: list[str], max_new_tokens: int = 512):
    import copy
    import sys

    sys.path.insert(0, "/app")
    os.chdir("/app")

    import torch
    from eval.evaluate import _truth_fields, _val
    from scripts.run_patram import make_live_reader
    from vista.checks import run
    from vista.localise import ARITH_CHECKS, suspects
    from vista.pipeline import _apply_reread
    from vista.prompts import R1, R2, TARGETED
    from vista.reader import CachedReader, parse_json

    work = _seed_tmp_cache()
    print(f"[rereads] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    t_load = time.time()
    live = make_live_reader(revision=MODEL_REVISION, dtype="auto", device_map="auto", max_new_tokens=max_new_tokens)
    print(f"[rereads] Model loaded in {time.time() - t_load:.1f}s", flush=True)

    t0 = time.time()
    reader = CachedReader(work, MODEL_REVISION, live=_wrap_log(live, "rereads"))

    details = []
    attempted = accepted = fixed = worsened = 0
    for dname in ("dev", "test_clean", "test_degraded", "hard"):
        for img in sorted((Path("data") / dname).glob("*.png")):
            truth = json.loads(img.with_suffix(".json").read_text(encoding="utf-8"))
            r1 = parse_json(reader.ask(img, R1))
            w = reader.ask(img, R2)
            sus = suspects(r1, w)
            if not sus or len(sus[0]) > 2:
                continue
            attempted += 1
            fields_to_ask = sorted(sus[0])
            cand = copy.deepcopy(r1)
            changes = []
            for f in fields_to_ask:
                raw_txt = reader.ask(img, TARGETED.format(field=f))
                parsed = parse_json(raw_txt)
                val = parsed.get(f)
                # Handle line_items.i where model may return {"amount": ...} or full dict or scalar
                if f.startswith("line_items.") and isinstance(val, (int, float, str)):
                    i = int(f.split(".")[1])
                    if 0 <= i < len(cand.get("line_items") or []):
                        cand["line_items"][i]["amount"] = str(val)
                        changes.append({"field": f, "old": r1["line_items"][i], "new": val})
                elif f in parsed:
                    changes.append({"field": f, "old": r1.get(f), "new": val})
                    cand = _apply_reread(cand, f, val)

            cand_arith_ok = all(
                c.status != "FAIL" for c in run(cand, w) if c.id.split(".")[0] in ARITH_CHECKS
            )
            before_err = sum(_val(r1, f) != _val(truth, f) for f in _truth_fields(truth))
            after_err = sum(_val(cand, f) != _val(truth, f) for f in _truth_fields(truth))
            if cand_arith_ok and changes:
                accepted += 1
                if after_err < before_err:
                    fixed += 1
                elif after_err > before_err:
                    worsened += 1

            details.append({
                "split": dname,
                "doc": img.stem,
                "suspects": fields_to_ask,
                "changes": changes,
                "accepted": bool(cand_arith_ok and changes),
                "before_errors": before_err,
                "after_errors": after_err,
            })

    job_sec = time.time() - t0
    report = {
        "revision": MODEL_REVISION,
        "summary": {
            "pages_attempted": attempted,
            "accepted_by_constraints": accepted,
            "strictly_improved": fixed,
            "worsened": worsened,
            "new_live_calls": reader.calls,
            "job_sec": round(job_sec, 2),
        },
        "details": details,
    }
    print("[rereads] REPORT:", json.dumps(report["summary"], indent=2), flush=True)
    return {"summary": report["summary"], "result": report, "new_cache_files": _collect_new_cache(work, set(known_cache_names))}


@app.local_entrypoint()
def main(cord_shards: int = 4):
    local_cache = ROOT / "outputs" / "cache"
    local_cache.mkdir(parents=True, exist_ok=True)
    known = sorted(p.name for p in local_cache.glob("*.json"))
    print(
        f"Spawning {cord_shards + 1} parallel {GPU} jobs: "
        f"{cord_shards} cord_v2 shards (200 calls total) + 1 rereads job (~28 calls)...",
        flush=True,
    )

    cord_handles = [(f"cord_{i}", run_cord_shard.spawn(i, cord_shards, known_cache_names=known)) for i in range(cord_shards)]
    h_reread = run_rereads.spawn(known_cache_names=known)

    Path("results").mkdir(parents=True, exist_ok=True)
    total_saved = 0
    for tag, handle in cord_handles:
        payload = handle.get()
        saved = 0
        for name, content in payload["new_cache_files"].items():
            dst = local_cache / name
            if not dst.exists():
                dst.write_text(content, encoding="utf-8")
                saved += 1
        total_saved += saved
        print(f"[{tag}] Merged {saved} cache file(s) | summary={payload['summary']}", flush=True)

    rpayload = h_reread.get()
    rsaved = 0
    for name, content in rpayload["new_cache_files"].items():
        dst = local_cache / name
        if not dst.exists():
            dst.write_text(content, encoding="utf-8")
            rsaved += 1
    total_saved += rsaved
    Path("results/reread_eval.json").write_text(json.dumps(rpayload["result"], indent=2), encoding="utf-8")
    print(f"[rereads] Saved results/reread_eval.json | merged {rsaved} cache file(s) | summary={rpayload['summary']}", flush=True)

    print(f"\nALL EXTRA DONE: merged {total_saved} new cache file(s) -> {local_cache}")
    print("Run offline scoring: python eval/evaluate_cord.py --cached --revision " + MODEL_REVISION)
