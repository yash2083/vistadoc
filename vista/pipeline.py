import argparse
import copy
import json
import tempfile
from pathlib import Path

from PIL import Image

from .checks import run
from .decide import NON_CRITICAL, decide
from .localise import suspects
from .prompts import PROMPT_VERSION, R1, R2, R3, TARGETED
from .qr import read_qr
from .reader import CachedReader, parse_json


def _to_png(input_path, tmp_dir):
    p = Path(input_path)
    if p.suffix.lower() != ".pdf":
        return p
    import fitz
    out = Path(tmp_dir) / f"{p.stem}.png"
    with fitz.open(p) as doc:
        if doc.page_count != 1:
            raise ValueError(f"Expected single-page PDF, got {doc.page_count} pages")
        pix = doc[0].get_pixmap(dpi=150, alpha=False)
        pix.save(out)
    return out


def resized_copy(image_path, tmp_dir, scale=0.85):
    out = Path(tmp_dir) / f"{Path(image_path).stem}_s{int(scale * 100)}.png"
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))
        rgb.resize((w, h), Image.Resampling.LANCZOS).save(out, format="PNG")
    return out


def _apply_reread(doc, field, val):
    d = copy.deepcopy(doc)
    if field.startswith("line_items.") and isinstance(val, dict):
        i = int(field.split(".")[1])
        if 0 <= i < len(d.get("line_items") or []):
            d["line_items"][i] = val
    elif not field.startswith("line_items."):
        d[field] = val
    return d


def process(image_path, reader, pub_key=None, strict=True, as_of=None, rereads=False):
    """Run VISTA-Doc on one PNG/JPG/single-page PDF and return an audit dict."""
    src = Path(image_path)
    with tempfile.TemporaryDirectory() as tmp:
        page = _to_png(src, tmp)
        r1 = parse_json(reader.ask(page, R1))
        words = reader.ask(page, R2)
        r3 = parse_json(reader.ask(resized_copy(page, tmp, 0.85), R3, key_path=page, key_tag="scale=0.85"))
        state, qr = read_qr(page, pub_key) if pub_key else read_qr(page, None)
        calls = 3

        results = run(r1, words, as_of=as_of)
        sus = suspects(r1, words)
        reread_log = []
        if rereads and sus and len(sus[0]) <= 2:
            # Cap at 2 targeted re-reads (5 calls total max); never hint the expected value.
            candidate = r1
            for field in sorted(sus[0])[:2]:
                raw = parse_json(reader.ask(page, TARGETED.format(field=field)))
                calls += 1
                if field in raw:
                    reread_log.append({"field": field, "old": r1.get(field), "new": raw[field]})
                    candidate = _apply_reread(candidate, field, raw[field])
            cand_res = run(candidate, words, as_of=as_of)
            if reread_log and all(c.status != "FAIL" for c in cand_res):
                r1, results = candidate, cand_res

    fields = decide(r1, r3, results, qr=qr, strict=strict)
    crit = [v for k, v in fields.items() if k not in NON_CRITICAL]
    status = "STRAIGHT_THROUGH" if crit and all(v["accept"] for v in crit) else "NEEDS_REVIEW"
    out = {
        "document_id": src.stem,
        "mode": "strict" if strict else "balanced",
        "document_status": status,
        "fields": fields,
        "constraints": {c.id: c.status for c in results},
        "suspects": [sorted(s) for s in sus],
        "qr": state,
        "model_revision": getattr(reader, "rev", "unknown"),
        "prompt_version": PROMPT_VERSION,
        "calls": calls,
    }
    if reread_log:
        out["rereads"] = reread_log
    return out


def main():
    import sys

    ap = argparse.ArgumentParser(description="Run VISTA-Doc on one invoice image or single-page PDF")
    ap.add_argument("input", help="Path to PNG, JPG, or single-page PDF")
    ap.add_argument("--cache-dir", default="outputs/cache")
    ap.add_argument("--revision", default="02bef1fe7f87ee19288aacca852a7314567e3d96", help="Model revision hash matching cache")
    ap.add_argument("--live", action="store_true", help="Run Patram 1.5 live via scripts/run_patram.py on cache misses (requires GPU + HF_TOKEN)")
    ap.add_argument("--dtype", default="auto", choices=("auto", "float16", "bfloat16"), help="Model dtype when using --live")
    ap.add_argument("--device-map", default="auto", help="Transformers device_map when using --live")
    ap.add_argument("--max-new-tokens", type=int, default=2048, help="Max new tokens per call when using --live")
    ap.add_argument("--pub-key", default=None, help="Optional PEM public key for QR verification")
    ap.add_argument("--mode", choices=("strict", "balanced"), default="strict")
    ap.add_argument("--rereads", action="store_true", help="Enable up to 2 targeted suspect re-reads")
    args = ap.parse_args()
    pub = Path(args.pub_key).read_bytes() if args.pub_key else None
    live_fn = None
    if args.live:
        root = str(Path(__file__).resolve().parents[1])
        if root not in sys.path:
            sys.path.insert(0, root)
        from scripts.run_patram import make_live_reader
        live_fn = make_live_reader(
            revision=args.revision,
            dtype=args.dtype,
            device_map=args.device_map,
            max_new_tokens=args.max_new_tokens,
        )
    reader = CachedReader(args.cache_dir, args.revision, live=live_fn)
    try:
        out = process(args.input, reader, pub_key=pub, strict=args.mode == "strict", rereads=args.rereads)
    except KeyError as exc:
        print(
            f"Error: {exc}. Pass --live (requires 20 GB+ GPU and HF_TOKEN) to run Patram 1.5 on a new or altered document.",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
