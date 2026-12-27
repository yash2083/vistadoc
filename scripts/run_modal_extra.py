"""Run CORD-v2 external check (100 receipts) and targeted R4/R5 re-reads in parallel on Modal.

Both jobs run on separate NVIDIA A10 containers with zero Volume write collisions:
- `cord_v2`: downloads the single test parquet shard inside Modal (fast datacenter
  network, exact raw bytes -> identical SHA256 cache keys locally), runs 200 calls
  (R1_CORD + R3_CORD), returns `results/cord_v2_eval.json` + new cache JSONs.
- `rereads`: runs only the uncached targeted R4/R5 re-read calls on the real
  Patram arithmetic-fail pages where `suspects()` returned <= 2 fields, evaluates
  recovery rate (before vs after re-read), returns `results/reread_eval.json` +
  new cache JSONs.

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
    timeout=5400,
)
def run_cord_v2(known_cache_names: list[str], max_new_tokens: int = 1024, n_boot: int = 2000):
    import sys

    sys.path.insert(0, "/app")
    os.chdir("/app")

    import torch
    from data.prepare_cord import prepare
    from eval.evaluate_cord import evaluate_cord, print_table
    from scripts.run_patram import make_live_reader
    from vista.reader import CachedReader

    work = _seed_tmp_cache()
    img_dir = "/tmp/cord_v2_imgs"
    meta_dir = "/tmp/cord_v2_meta"
    prepare(img_dir=img_dir, meta_dir=meta_dir)
    print(f"[cord_v2] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    t_load = time.time()
    live = make_live_reader(revision=MODEL_REVISION, dtype="auto", device_map="auto", max_new_tokens=max_new_tokens)
    print(f"[cord_v2] Model loaded in {time.time() - t_load:.1f}s", flush=True)

    t0 = time.time()
    reader = CachedReader(work, MODEL_REVISION, live=_wrap_log(live, "cord_v2"))
    report = evaluate_cord(img_dir, meta_dir, reader, n_boot=n_boot)
    print_table(report)
    job_sec = time.time() - t0
    summary = {
        "job": "cord_v2",
        "gpu": GPU,
        "new_live_calls": reader.calls,
        "job_sec": round(job_sec, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2) if torch.cuda.is_available() else 0,
    }
    print("[cord_v2] SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return {"summary": summary, "result": report, "new_cache_files": _collect_new_cache(work, set(known_cache_names))}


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
def main():
    local_cache = ROOT / "outputs" / "cache"
    local_cache.mkdir(parents=True, exist_ok=True)
    known = sorted(p.name for p in local_cache.glob("*.json"))
    print(f"Spawning 2 parallel {GPU} jobs: cord_v2 (200 calls) + rereads (~28 calls)...", flush=True)

    h_cord = run_cord_v2.spawn(known_cache_names=known)
    h_reread = run_rereads.spawn(known_cache_names=known)

    Path("results").mkdir(parents=True, exist_ok=True)
    total_saved = 0
    for tag, handle, out_file in (
        ("cord_v2", h_cord, "results/cord_v2_eval.json"),
        ("rereads", h_reread, "results/reread_eval.json"),
    ):
        payload = handle.get()
        saved = 0
        for name, content in payload["new_cache_files"].items():
            dst = local_cache / name
            if not dst.exists():
                dst.write_text(content, encoding="utf-8")
                saved += 1
        total_saved += saved
        Path(out_file).write_text(json.dumps(payload["result"], indent=2), encoding="utf-8")
        print(f"[{tag}] Saved {out_file} | merged {saved} cache file(s) | summary={payload['summary']}", flush=True)

    print(f"\nALL EXTRA DONE: merged {total_saved} new cache file(s) -> {local_cache}")
    print("Next: check your Modal usage page and push results + cache to GitHub.")
