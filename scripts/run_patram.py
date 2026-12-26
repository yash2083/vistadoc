"""Hugging Face adapter for bharatgenai/Patram1.5-7B.

Chat template, processor call, and generation match examples/inference_hf.py
at pinned revision 02bef1fe7f87ee19288aacca852a7314567e3d96 (do_sample=False).
Needs a 20 GB+ GPU (or 2x16 GB T4 with device_map="auto") and HF_TOKEN.
"""
import argparse
import os
from pathlib import Path
import sys
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_ID = "bharatgenai/Patram1.5-7B"
MODEL_REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"


def _pick_dtype(torch, dtype):
    if dtype != "auto":
        return getattr(torch, dtype)
    # T4 (SM 7.5) lacks native BF16 hardware; use FP16 on pre-Ampere GPUs.
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
        return torch.float16
    return torch.bfloat16


def _input_device(model):
    if hasattr(model, "hf_device_map") and model.hf_device_map:
        first = next(iter(model.hf_device_map.values()))
        if isinstance(first, int):
            return f"cuda:{first}"
        return first
    return model.device


def make_live_reader(
    model_id=MODEL_ID,
    revision=MODEL_REVISION,
    dtype="auto",
    device_map="auto",
    max_new_tokens=2048,
):
    """Load Patram 1.5 once and return live(image_path, prompt) -> str for CachedReader."""
    token = os.environ.get("HF_TOKEN")
    if not token and not Path(model_id).is_dir():
        raise RuntimeError("HF_TOKEN is not set. Export it or load it from Kaggle Secrets.")

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch_dtype = _pick_dtype(torch, dtype)
    kw = {"trust_remote_code": True}
    if not Path(model_id).is_dir():
        kw["revision"] = revision
        kw["token"] = token

    processor = AutoProcessor.from_pretrained(model_id, **kw)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch_dtype, device_map=device_map, **kw
    ).eval()
    in_dev = _input_device(model)
    print(f"Loaded {model_id}@{revision[:10]} dtype={torch_dtype} device_map={device_map} input_device={in_dev}")

    @torch.inference_mode()
    def live(image_path, prompt):
        with Image.open(image_path) as raw:
            im = raw.convert("RGB")
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        text = processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = processor(text=text, images=[im], return_tensors="pt").to(in_dev)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return processor.post_process_image_text_to_text(out[:, inputs["input_ids"].shape[1]:])[0].strip()

    return live


def smoke(image_path, cache_dir="outputs/cache", revision=MODEL_REVISION, dtype="auto", max_new_tokens=2048):
    import torch
    from vista.pipeline import resized_copy
    from vista.prompts import R1, R2, R3
    from vista.reader import CachedReader, parse_json
    import tempfile

    reader = CachedReader(cache_dir, revision, live=make_live_reader(revision=revision, dtype=dtype, max_new_tokens=max_new_tokens))
    with tempfile.TemporaryDirectory() as tmp:
        r3_path = resized_copy(image_path, tmp, 0.85)
        for label, path, prompt in (("R1", image_path, R1), ("R2", image_path, R2), ("R3", r3_path, R3)):
            t0 = time.time()
            ans = reader.ask(path, prompt)
            dt = time.time() - t0
            parsed = parse_json(ans) if label != "R2" else None
            print(f"\n===== {label} ({dt:.1f}s, {len(ans)} chars, parsed={bool(parsed) if parsed is not None else 'n/a'}) =====")
            print(ans[:1500])
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            gb = torch.cuda.max_memory_allocated(i) / (1024 ** 3)
            print(f"Peak VRAM cuda:{i}: {gb:.2f} GB")


def main():
    ap = argparse.ArgumentParser(description="Smoke-test Patram 1.5 with R1/R2/R3 and cache answers")
    ap.add_argument("--smoke", required=True, help="Invoice PNG path for smoke test")
    ap.add_argument("--cache-dir", default="outputs/cache")
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--dtype", default="auto", choices=("auto", "float16", "bfloat16"))
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    args = ap.parse_args()
    smoke(args.smoke, cache_dir=args.cache_dir, revision=args.revision, dtype=args.dtype, max_new_tokens=args.max_new_tokens)


if __name__ == "__main__":
    main()
