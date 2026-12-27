"""Run Patram 1.5 inference for VISTA-Doc on Modal.

Features:
- Loads bharatgenai/Patram1.5-7B once per container invocation.
- Persists Hugging Face weights in a Modal Volume (`patram-hf-cache`).
- Persists raw response cache in a Modal Volume (`vistadoc-eval-cache`),
  seeds it from local `outputs/cache/`, commits incrementally, and downloads
  newly created cache files back to local `outputs/cache/` so you never pay
  for the same call twice.

Usage:
  # Step 1: 3-page smoke test (default GPU: A10; override with MODAL_GPU=L4 or L40S)
  modal run scripts/run_modal.py --mode smoke

  # Step 2: full dev eval (reuses cached smoke-test answers)
  modal run scripts/run_modal.py --mode eval --data-dir data/dev --out results/dev_eval.json

  # Optional: contamination audit on words_mismatch pages
  modal run scripts/run_modal.py --mode contamination --data-dir data/words_mismatch --out results/contamination.json
"""
import json
import os
from pathlib import Path
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get("MODAL_GPU", "A10")
APP_NAME = "vistadoc-patram"
HF_SECRET_NAME = "huggingface-secret"
MODEL_REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"
SMOKE_PAGES = ("data/dev/dev_0003.png", "data/dev/dev_0002.png", "data/dev/dev_0006.png")

# Approximate Modal rates (GPU base + ~$0.07/hr CPU/RAM) for post-smoke estimates only.
EST_HOURLY_USD = {
    "T4": 0.61,
    "L4": 0.81,
    "A10": 1.06,
    "L40S": 2.06,
    "A100": 2.26,
    "A100-40GB": 2.26,
    "A100-80GB": 2.76,
}

app = modal.App(APP_NAME)
hf_volume = modal.Volume.from_name("patram-hf-cache", create_if_missing=True)
cache_volume = modal.Volume.from_name("vistadoc-eval-cache", create_if_missing=True)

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
    .add_local_dir(ROOT / "data", remote_path="/app/data")
    .add_local_dir(ROOT / "outputs" / "cache", remote_path="/app/outputs/cache")
)


def _seed_cache_volume(local_dir: Path, vol_dir: Path) -> int:
    """Copy any locally committed cache JSON files not yet present on the Volume."""
    vol_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in local_dir.glob("*.json"):
        dst = vol_dir / src.name
        if not dst.exists():
            dst.write_bytes(src.read_bytes())
            copied += 1
    if copied:
        cache_volume.commit()
    return copied


def _collect_new_cache_files(vol_dir: Path, known_names: set[str]) -> dict[str, str]:
    out = {}
    for p in sorted(vol_dir.glob("*.json")):
        if p.name not in known_names:
            out[p.name] = p.read_text(encoding="utf-8")
    return out


def _make_committing_live(live_fn, commit_every: int = 10):
    state = {"calls": 0}

    def wrapped(image_path, prompt):
        t0 = time.time()
        ans = live_fn(image_path, prompt)
        dt = time.time() - t0
        state["calls"] += 1
        print(
            f"[live #{state['calls']}] {Path(image_path).name} | {dt:.1f}s | {len(ans)} chars",
            flush=True,
        )
        if state["calls"] % commit_every == 0:
            cache_volume.commit()
            print(f"[cache] committed volume at {state['calls']} live calls", flush=True)
        return ans

    return wrapped


@app.function(
    image=image,
    gpu=GPU,
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
    volumes={"/hf-cache": hf_volume, "/vistadoc-cache": cache_volume},
    timeout=3600,
)
def run_job(
    mode: str,
    data_dir: str,
    pages: list[str],
    known_cache_names: list[str],
    revision: str = MODEL_REVISION,
    max_new_tokens: int = 2048,
    n_boot: int = 2000,
):
    import sys
    import tempfile

    sys.path.insert(0, "/app")
    os.chdir("/app")

    import torch
    from eval.evaluate import evaluate_contamination, evaluate_dir, _print_table
    from scripts.run_patram import make_live_reader
    from vista.pipeline import process, resized_copy
    from vista.prompts import R1, R2, R3
    from vista.reader import CachedReader, parse_json

    vol_cache = Path("/vistadoc-cache")
    seeded = _seed_cache_volume(Path("/app/outputs/cache"), vol_cache)
    print(
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} "
        f"(requested {GPU}) | Seeded {seeded} cache file(s) from local outputs/cache",
        flush=True,
    )

    t_load = time.time()
    raw_live = make_live_reader(revision=revision, dtype="auto", device_map="auto", max_new_tokens=max_new_tokens)
    # Persist newly downloaded HF weights so future runs skip the download.
    hf_volume.commit()
    load_sec = time.time() - t_load
    print(f"Model loaded in {load_sec:.1f}s", flush=True)

    commit_every = 1 if mode == "smoke" else 10
    reader = CachedReader(vol_cache, revision, live=_make_committing_live(raw_live, commit_every=commit_every))

    t_job = time.time()
    summary = {"mode": mode, "gpu": GPU, "revision": revision, "model_load_sec": round(load_sec, 2)}
    result_payload = None

    if mode == "smoke":
        timings = {}
        call_secs = []
        audits = {}
        pub_path = Path("data/dev/qr_public_key.pem")
        pub = pub_path.read_bytes() if pub_path.exists() else None
        for rel in pages:
            img = Path(rel)
            with tempfile.TemporaryDirectory() as tmp:
                r3_path = resized_copy(img, tmp, 0.85)
                for label, path, prompt in (("R1", img, R1), ("R2", img, R2), ("R3", r3_path, R3)):
                    prev_calls = reader.calls
                    t0 = time.time()
                    if label == "R3":
                        ans = reader.ask(path, prompt, key_path=img, key_tag="scale=0.85")
                    else:
                        ans = reader.ask(path, prompt)
                    dt = time.time() - t0
                    was_live = reader.calls > prev_calls
                    timings[f"{img.stem}.{label}"] = {"sec": round(dt, 2), "live": was_live, "chars": len(ans)}
                    if was_live:
                        call_secs.append(dt)
                    parsed = parse_json(ans) if label != "R2" else None
                    flag = bool(parsed) if parsed is not None else "n/a"
                    print(
                        f"\n===== {img.stem} {label} ({dt:.1f}s, live={was_live}, {len(ans)} chars, parsed={flag}) =====",
                        flush=True,
                    )
                    print(ans[:1000], flush=True)
            audits[img.stem] = process(img, CachedReader(vol_cache, revision), pub_key=pub, strict=True)
            print(f"\nAUDIT {img.stem}: status={audits[img.stem]['document_status']} qr={audits[img.stem]['qr']}", flush=True)

        avg_call = sum(call_secs) / len(call_secs) if call_secs else 0.0
        rate = EST_HOURLY_USD.get(GPU, 1.06)
        summary.update({
            "pages": pages,
            "new_live_calls": reader.calls,
            "timings": timings,
            "avg_live_sec_per_call": round(avg_call, 2),
            "est_hourly_usd_assumed": rate,
            "est_cost_usd": {
                "dev_120_calls": round(avg_call * 120 / 3600 * rate, 2),
                "test_600_calls": round(avg_call * 600 / 3600 * rate, 2),
                "full_1050_calls": round(avg_call * 1050 / 3600 * rate, 2),
            },
        })
        result_payload = {"summary": summary, "audits": audits}

    elif mode == "eval":
        dpath = Path(data_dir)
        pub_path = dpath / "qr_public_key.pem"
        pub = pub_path.read_bytes() if pub_path.exists() else None
        report = evaluate_dir(dpath, reader, pub_key=pub, n_boot=n_boot)
        print(
            f"\nDocs: {report['docs']} | R1 parse rate: {100 * report['r1_parse_rate']:.1f}% | New live calls: {reader.calls}",
            flush=True,
        )
        _print_table(f"Overall ({dpath})", report["overall"])
        for name, s in report["slices"].items():
            if s["B0"]["docs"] > 0:
                _print_table(f"Slice: {name} ({s['B0']['docs']} docs)", s)
        summary["new_live_calls"] = reader.calls
        result_payload = report

    elif mode == "contamination":
        report = evaluate_contamination(Path(data_dir), reader)
        print("\nContamination summary:", json.dumps(report["summary"], indent=2), flush=True)
        summary["new_live_calls"] = reader.calls
        result_payload = report

    else:
        raise ValueError(f"Unknown mode: {mode}")

    cache_volume.commit()
    job_sec = time.time() - t_job
    summary["job_sec"] = round(job_sec, 2)
    summary["peak_vram_gb"] = (
        {f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / (1024 ** 3), 2) for i in range(torch.cuda.device_count())}
        if torch.cuda.is_available()
        else {}
    )
    print("\nSUMMARY:", json.dumps(summary, indent=2), flush=True)

    new_cache = _collect_new_cache_files(vol_cache, set(known_cache_names))
    return {"summary": summary, "result": result_payload, "new_cache_files": new_cache}


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    data_dir: str = "data/dev",
    out: str = "",
    pages: str = "",
    max_new_tokens: int = 2048,
    n_boot: int = 2000,
):
    local_cache = ROOT / "outputs" / "cache"
    local_cache.mkdir(parents=True, exist_ok=True)
    known = sorted(p.name for p in local_cache.glob("*.json"))

    if mode == "smoke":
        page_list = [p.strip() for p in pages.split(",") if p.strip()] if pages else list(SMOKE_PAGES)
        out_path = Path(out or "results/modal_smoke.json")
    elif mode == "eval":
        page_list = []
        out_path = Path(out or f"results/{Path(data_dir).name}_eval.json")
    elif mode == "contamination":
        page_list = []
        out_path = Path(out or "results/contamination.json")
    else:
        raise ValueError(f"Unknown --mode '{mode}' (expected smoke | eval | contamination)")

    payload = run_job.remote(
        mode=mode,
        data_dir=data_dir,
        pages=page_list,
        known_cache_names=known,
        max_new_tokens=max_new_tokens,
        n_boot=n_boot,
    )

    saved = 0
    for name, content in payload["new_cache_files"].items():
        (local_cache / name).write_text(content, encoding="utf-8")
        saved += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload["result"], indent=2), encoding="utf-8")
    print(f"\nDownloaded {saved} new cache file(s) -> {local_cache}")
    print(f"Saved result -> {out_path}")
    print("Next: check your Modal usage page before starting a larger run.")
