"""Prepare the 100-receipt CORD-v2 test split (CC BY 4.0) deterministically.

Attribution:
  CORD: Consolidated Receipt Dataset for Post-OCR Parsing
  Dataset: naver-clova-ix/cord-v2 (CC BY 4.0)

Downloads ONLY the single test parquet shard (~234 MB) from Hugging Face,
writes raw image bytes to `outputs/tmp/cord_v2/` (gitignored so the repo stays
small), and writes normalised truth JSONs + SHA256 manifest to `data/cord_v2/`.

Usage:
  uv run --no-project --with huggingface_hub --with pyarrow --with pillow python data/prepare_cord.py
"""
import hashlib
import json
from pathlib import Path
import re

TEST_PARQUET = "data/test-00000-of-00001-9c204eb3f4e11791.parquet"
REPO_ID = "naver-clova-ix/cord-v2"


def parse_idr(val):
    """Parse Indonesian Rupiah strings to integer IDR (or None if unreadable).

    Handles both '.' and ',' thousands separators:
      '60.000' -> 60000, '24,000' -> 24000, '-60.000' -> -60000, '174600.00' -> 174600
    """
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    s = re.sub(r"(?i)rp\.?|idr|@|\s", "", s)
    neg = s.startswith("-")
    if neg or s.startswith("+"):
        s = s[1:]
    # Remove trailing parentheses/junk only if purely numeric inside
    s = s.strip("()")
    if not s:
        return None
    if re.fullmatch(r"\d+", s):
        n = int(s)
        return -n if neg else n
    # Mixed separators: whichever appears last with 1-2 digits after it is decimal
    if "." in s and "," in s:
        last_sep = "." if s.rfind(".") > s.rfind(",") else ","
        head, tail = s.rsplit(last_sep, 1)
        if len(tail) in (1, 2) and tail.isdigit():
            s = re.sub(r"[.,]", "", head)
            if s.isdigit():
                n = int(s)
                return -n if neg else n
        return None
    # Single separator type: 3 digits at end => thousands separator; 1-2 digits => decimal
    sep = "." if "." in s else ","
    parts = s.split(sep)
    if not all(p.isdigit() for p in parts) or not parts[0]:
        return None
    if len(parts) > 2 or len(parts[-1]) == 3:
        if all(len(p) == 3 for p in parts[1:]):
            n = int("".join(parts))
            return -n if neg else n
        return None
    if len(parts[-1]) in (1, 2):
        n = int(parts[0])
        return -n if neg else n
    return None


def _extract_menu(menu):
    if menu is None:
        return []
    rows = [menu] if isinstance(menu, dict) else (menu if isinstance(menu, list) else [])
    out = []
    for it in rows:
        if not isinstance(it, dict):
            continue
        amt = parse_idr(it.get("price"))
        if amt is None:
            continue
        out.append({"name": it.get("nm"), "qty": it.get("cnt"), "amount": amt})
    return out


def prepare(img_dir="outputs/tmp/cord_v2", meta_dir="data/cord_v2"):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    parquet_path = hf_hub_download(REPO_ID, filename=TEST_PARQUET, repo_type="dataset")
    table = pq.read_table(parquet_path)

    idir = Path(img_dir)
    mdir = Path(meta_dir)
    idir.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "dataset": REPO_ID,
        "license": "CC BY 4.0",
        "split": "test",
        "parquet": TEST_PARQUET,
        "count": table.num_rows,
        "files": {},
    }
    records = []

    for i in range(table.num_rows):
        raw_bytes = table["image"][i].as_py()["bytes"]
        stem = f"cord_{i:04d}"
        img_path = idir / f"{stem}.png"
        img_path.write_bytes(raw_bytes)

        gt = json.loads(table["ground_truth"][i].as_py()).get("gt_parse", {})
        st = gt.get("sub_total") if isinstance(gt.get("sub_total"), dict) else {}
        tot = gt.get("total") if isinstance(gt.get("total"), dict) else {}

        rec = {
            "id": stem,
            "image_file": f"{stem}.png",
            "image_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "subtotal": parse_idr(st.get("subtotal_price")),
            "discount": parse_idr(st.get("discount_price")),
            "service_charge": parse_idr(st.get("service_price")),
            "tax": parse_idr(st.get("tax_price")),
            "grand_total": parse_idr(tot.get("total_price")),
            "items": _extract_menu(gt.get("menu")),
        }
        records.append(rec)
        manifest["files"][stem] = {"image_sha256": rec["image_sha256"]}

    (mdir / "truth.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    (mdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(records)} CORD-v2 test receipts -> {idir} (images) & {mdir} (truth/manifest)")
    return records


if __name__ == "__main__":
    prepare()
