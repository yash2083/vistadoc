"""Prepare a deterministic 500-page stratified benchmark from Divya52/indian-gst-invoices (CC BY 4.0).

Selection (seed=42, total=500 pages, zero cherry-picking):
  - All 197 official `synthetic` test rows (classic, minimal, handwritten, thermal x clean/scan/photo)
  - All 190 official `synthetic` val rows
  - All 40 `regional` rows (Hindi Devanagari + Kannada)
  - All 24 `injection` rows (8 attack types x 3 visibility styles)
  - 49 stratified `synthetic` train rows (proportional across layout x level)

Raw images are saved under gitignored `outputs/tmp/divya52/` (never committed to git).
Tracked metadata is saved to `data/divya52/manifest.json` and `data/divya52/truth.json`.

Usage:
  python data/prepare_divya52.py                # metadata + download 500 images locally
  python data/prepare_divya52.py --meta-only    # metadata JSON only (Modal downloads shard images)
"""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import shutil

from huggingface_hub import hf_hub_download

REPO_ID = "Divya52/indian-gst-invoices"
SEED = 42
TARGET_TOTAL = 500
ROOT = Path(__file__).resolve().parents[1]
_POS_PAREN = re.compile(r"^(.+?)\s*\((\d{2})\)\s*$")


def _norm_pos(pos):
    if not pos:
        return None
    s = str(pos).strip()
    m = _POS_PAREN.match(s)
    if m:
        return f"{m.group(2)}-{m.group(1).strip()}"
    return s


def _map_label(raw_label: dict) -> dict:
    sup = raw_label.get("supplier") or {}
    buy = raw_label.get("buyer") or {}
    tots = raw_label.get("totals") or {}
    items = []
    for it in raw_label.get("line_items") or []:
        items.append({
            "description": it.get("description"),
            "qty": it.get("quantity"),
            "unit_price": it.get("rate"),
            "tax_rate": it.get("gst_rate"),
            "amount": it.get("taxable_value"),
        })
    return {
        "seller_name": sup.get("name"),
        "seller_gstin": sup.get("gstin"),
        "buyer_gstin": buy.get("gstin"),
        "invoice_number": raw_label.get("invoice_number"),
        "invoice_date": raw_label.get("invoice_date"),
        "place_of_supply": _norm_pos(raw_label.get("place_of_supply")),
        "line_items": items,
        "discount": tots.get("discount"),
        "taxable_value": tots.get("taxable_value"),
        "cgst": tots.get("cgst"),
        "sgst": tots.get("sgst"),
        "igst": tots.get("igst"),
        "cess": tots.get("cess"),
        "other_charges": tots.get("other_charges"),
        "round_off": tots.get("round_off"),
        "grand_total": tots.get("grand_total"),
        "supply_type": raw_label.get("supply_type"),
        "reverse_charge": raw_label.get("reverse_charge"),
        "has_qr": False,
        "words_line": None,
    }


def _load_meta(config: str) -> list[dict]:
    p = hf_hub_download(REPO_ID, f"{config}/metadata.jsonl", repo_type="dataset")
    return [json.loads(line) for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()]


def _stratified_sample(rows: list[dict], k: int, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    buckets = collections.defaultdict(list)
    for r in rows:
        buckets[(r.get("layout", "?"), r.get("level", "?"))].append(r)
    for b in buckets.values():
        rng.shuffle(b)
    n = len(rows)
    # Largest-remainder proportional allocation.
    quotas = {key: (len(vals) * k) / n for key, vals in buckets.items()}
    take = {key: int(q) for key, q in quotas.items()}
    rem = k - sum(take.values())
    order = sorted(buckets.keys(), key=lambda key: (-(quotas[key] - take[key]), key))
    for key in order[:rem]:
        take[key] += 1
    out = []
    for key in sorted(buckets.keys()):
        out.extend(buckets[key][: take[key]])
    return out


def build_selection(meta_dir: Path | None = None) -> list[dict]:
    syn = _load_meta("synthetic")
    reg = _load_meta("regional")
    inj = _load_meta("injection")

    syn_test = [r for r in syn if r.get("split") == "test"]
    syn_val = [r for r in syn if r.get("split") == "val"]
    syn_train = [r for r in syn if r.get("split") == "train"]

    need_train = TARGET_TOTAL - (len(syn_test) + len(syn_val) + len(reg) + len(inj))
    assert need_train >= 0, f"Fixed subsets exceed {TARGET_TOTAL}: {need_train}"
    syn_train_pick = _stratified_sample(syn_train, need_train, seed=SEED)

    selected = []
    for cfg, rows in (
        ("synthetic", syn_test + syn_val + syn_train_pick),
        ("regional", reg),
        ("injection", inj),
    ):
        for r in rows:
            fn = r["file_name"]  # e.g. images/syn_0_00000.png
            ext = Path(fn).suffix.lower() or ".png"
            rec_id = r["id"]
            mapped = _map_label(json.loads(r["label"]) if isinstance(r["label"], str) else r["label"])
            rec = {
                "id": f"{cfg}_{rec_id}",
                "config": cfg,
                "orig_id": rec_id,
                "split": r.get("split"),
                "level": r.get("level"),
                "layout": r.get("layout"),
                "script": r.get("script"),
                "attack": r.get("attack"),
                "attack_style": r.get("attack_style"),
                "attack_target": r.get("attack_target"),
                "hf_filename": f"{cfg}/{fn}",
                "image_file": f"{cfg}_{rec_id}{ext}",
                **mapped,
            }
            selected.append(rec)

    selected.sort(key=lambda x: x["id"])
    assert len(selected) == TARGET_TOTAL, f"Expected {TARGET_TOTAL}, got {len(selected)}"

    if meta_dir is not None:
        meta_dir.mkdir(parents=True, exist_ok=True)
        (meta_dir / "truth.json").write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
        by_cfg = collections.Counter(r["config"] for r in selected)
        by_split = collections.Counter(f"{r['config']}:{r['split']}" for r in selected)
        by_layout = collections.Counter(r["layout"] for r in selected)
        by_level = collections.Counter(r["level"] for r in selected)
        manifest = {
            "dataset": REPO_ID,
            "license": "CC BY 4.0",
            "seed": SEED,
            "count": len(selected),
            "by_config": dict(sorted(by_cfg.items())),
            "by_config_split": dict(sorted(by_split.items())),
            "by_layout": dict(sorted(by_layout.items())),
            "by_level": dict(sorted(by_level.items())),
            "truth_sha256": hashlib.sha256((meta_dir / "truth.json").read_bytes()).hexdigest(),
            "ids": [r["id"] for r in selected],
        }
        (meta_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Saved {len(selected)} entries -> {meta_dir / 'truth.json'}")
        print(json.dumps({k: v for k, v in manifest.items() if k != "ids"}, indent=2))
    return selected


def download_images(records: list[dict], img_dir: Path, max_workers: int = 12) -> Path:
    img_dir.mkdir(parents=True, exist_ok=True)

    def _one(rec: dict):
        dst = img_dir / rec["image_file"]
        if dst.exists() and dst.stat().st_size > 0:
            return
        src = hf_hub_download(REPO_ID, rec["hf_filename"], repo_type="dataset")
        shutil.copy2(src, dst)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(_one, records))
    print(f"Downloaded/verified {len(records)} images -> {img_dir}")
    return img_dir


def main():
    ap = argparse.ArgumentParser(description="Prepare 500-page stratified Divya52 GST invoice benchmark")
    ap.add_argument("--meta-dir", default=str(ROOT / "data" / "divya52"))
    ap.add_argument("--img-dir", default=str(ROOT / "outputs" / "tmp" / "divya52"))
    ap.add_argument("--meta-only", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    records = build_selection(Path(args.meta_dir))
    if not args.meta_only:
        download_images(records, Path(args.img_dir), max_workers=args.workers)


if __name__ == "__main__":
    main()
