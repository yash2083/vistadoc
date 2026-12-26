import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import random
import sys

import jwt
import qrcode
from cryptography.hazmat.primitives import serialization as S
from cryptography.hazmat.primitives.asymmetric import rsa
from num2words import num2words
from PIL import Image, ImageDraw, ImageFont
from stdnum.in_ import gstin

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vista.checks import run  # noqa: E402
from vista.normalise import money  # noqa: E402

ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LETTERS = ALNUM[10:]
W, H = 1240, 1754
STATES = sorted(gstin._STATE_CODES.items())
ITEMS = [
    "Industrial Valve Assembly", "Copper Cable 2.5mm (Coil)", "Hydraulic Pump Seal",
    "LED High-Bay Luminaire", "PVC Conduit Pipe 25mm", "Steel Flange DN50",
    "Control Relay 24VDC", "Thermal Paste Tube 50g", "Circuit Breaker MCB 32A",
    "SS Fastener Kit M8", "Pressure Gauge 0-10 bar", "Ethernet Cat6 Patch 5m",
    "Annual Support Retainer", "Freight & Packing Service", "CNC Bearing Block",
]
SELLERS = [
    "Kaveri Components Pvt Ltd", "Deccan Precision Tools LLP",
    "Sahyadri Electricals", "Narmada Industrial Supply", "Vindhya Tech Traders",
]
BUYERS = [
    "Malabar Engineering Works", "Aravalli Fabrication Co", "Satpura Logistics Pvt Ltd",
    "Konkan Automation Systems", "Nilgiri Packaging LLP",
]
TEMPLATES = {
    "dev": ("A", "B"),
    "test": ("C", "D", "E"),
    "hard": ("C", "D", "E"),
}
TAX_RATES = (0, 5, 12, 18, 28)


def _font(size, bold=False):
    candidates = (
        ("C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        if bold else
        ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def rs(paise):
    return f"{paise // 100}.{paise % 100:02d}"


def fmt_inr(paise):
    neg = paise < 0
    r, p = divmod(abs(paise), 100)
    s = str(r)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.append(head[-2:])
            head = head[:-2]
        if head:
            groups.append(head)
        s = ",".join(reversed(groups)) + "," + tail
    return f"{'-' if neg else ''}{s}.{p:02d}"


def fake_gstin(rng, state="29"):
    pan = (
        "".join(rng.choice(LETTERS) for _ in range(3)) + "C" + rng.choice(LETTERS)
        + f"{rng.randrange(1, 10000):04d}" + rng.choice(LETTERS)
    )
    stem = f"{state}{pan}1Z"
    return next(stem + c for c in ALNUM if gstin.is_valid(stem + c))


def paise_to_words(paise):
    rupees, rem = divmod(paise, 100)
    r_words = num2words(rupees, lang="en_IN").replace(",", "").title()
    if rem:
        p_words = num2words(rem, lang="en_IN").title()
        return f"Rupees {r_words} And {p_words} Paise Only"
    return f"Rupees {r_words} Only"


def generate_keys(priv_path=None):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv = key.private_bytes(S.Encoding.PEM, S.PrivateFormat.PKCS8, S.NoEncryption())
    pub = key.public_key().public_bytes(S.Encoding.PEM, S.PublicFormat.SubjectPublicKeyInfo)
    if priv_path:
        Path(priv_path).parent.mkdir(parents=True, exist_ok=True)
        Path(priv_path).write_bytes(priv)
    return priv, pub


def sign_qr_token(doc, priv_pem):
    dt = doc["invoice_date"]
    data = {
        "SellerGstin": doc["seller_gstin"],
        "BuyerGstin": doc["buyer_gstin"],
        "DocNo": doc["invoice_number"],
        "DocTyp": "INV",
        "DocDt": dt,
        "TotInvVal": float(doc["grand_total"]),
        "ItemCnt": len(doc["line_items"]),
        "MainHsnCode": "8471",
        "Irn": hashlib.sha256(f"{doc['seller_gstin']}|{doc['invoice_number']}".encode()).hexdigest(),
    }
    return jwt.encode({"data": json.dumps(data), "iss": "VISTA_TEST_IRP"}, priv_pem, algorithm="RS256")


def build_invoice(rng, idx, template, split="dev", include_words=None, include_qr=None, hard=False):
    s_code, s_name = rng.choice(STATES)
    if rng.random() < 0.55:
        b_code, b_name = s_code, s_name
        intra = True
    else:
        b_code, b_name = rng.choice([st for st in STATES if st[0] != s_code])
        intra = False

    n_items = rng.randint(1, 12)
    lines = []
    taxable_p = 0
    tax_p = 0
    for i in range(n_items):
        qty = rng.randint(1, 20)
        unit_p = rng.randrange(5000, 150000, 50)  # ₹50.00 to ₹1,500.00
        amt_p = qty * unit_p
        rate = rng.choice(TAX_RATES)
        taxable_p += amt_p
        tax_p += (amt_p * rate + 50) // 100
        lines.append({
            "description": f"{rng.choice(ITEMS)} #{i + 1}",
            "qty": str(qty),
            "unit_price": rs(unit_p),
            "tax_rate": str(rate),
            "amount": rs(amt_p),
        })

    if intra:
        # Keep cgst == sgst exact to satisfy K5; leftover 1 paisa goes into round_off.
        half = tax_p // 2
        cgst_p, sgst_p, igst_p = half, half, 0
        rem = tax_p - 2 * half
    else:
        cgst_p, sgst_p, igst_p = 0, 0, tax_p
        rem = 0

    grand_p = taxable_p + cgst_p + sgst_p + igst_p + rem
    inv_date = date(2026, 12, 1) - timedelta(days=rng.randint(0, 120))
    date_fmt = {"A": "%Y-%m-%d", "B": "%d/%m/%Y", "C": "%d-%m-%Y", "D": "%d %b %Y", "E": "%d/%m/%Y"}[template]

    use_words = rng.random() < 0.5 if include_words is None else include_words
    use_qr = rng.random() < 0.33 if include_qr is None else include_qr
    words = paise_to_words(grand_p) if use_words else None

    doc = {
        "seller_name": rng.choice(SELLERS),
        "seller_gstin": fake_gstin(rng, s_code),
        "buyer_gstin": fake_gstin(rng, b_code),
        "invoice_number": f"VD-{template}-{2026}-{idx:04d}",
        "invoice_date": inv_date.strftime(date_fmt),
        "place_of_supply": f"{b_code}-{b_name}",
        "line_items": lines,
        "discount": None,
        "taxable_value": rs(taxable_p),
        "cgst": rs(cgst_p) if intra else None,
        "sgst": rs(sgst_p) if intra else None,
        "igst": rs(igst_p) if not intra else None,
        "cess": None,
        "other_charges": None,
        "round_off": rs(rem) if rem else None,
        "grand_total": rs(grand_p),
        "words_line": words,
        "has_qr": use_qr,
        "template": template,
        "split": split,
        "seed": idx,
    }
    if hard and rng.random() < 0.35:
        # Hard slice: drop buyer_gstin so pipeline must ABSTAIN on it.
        doc["buyer_gstin"] = None
    doc["_buyer_name"] = rng.choice(BUYERS)
    return doc


def render_invoice(doc, qr_token=None, footer_note=None, override_total_text=None):
    """Render synthetic invoice image (1240x1754) stamped SYNTHETIC SPECIMEN."""
    tpl = doc["template"]
    im = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(im)

    f_title = _font(32, bold=True)
    f_h = _font(21, bold=True)
    f_b = _font(18)
    f_s = _font(15)
    f_stamp = _font(18, bold=True)

    accent = {"A": "#1d3557", "B": "#2d6a4f", "C": "#4a235a", "D": "#34495e", "E": "#7b241c"}[tpl]

    # Mandatory specimen banner
    dr.rectangle((0, 0, W, 42), fill="#fbeee6")
    dr.text((W // 2 - 140, 11), "SYNTHETIC SPECIMEN", fill="#922b21", font=f_stamp)

    # Header block varies by template
    dr.rectangle((48, 60, W - 48, 64), fill=accent)
    title_map = {"A": "TAX INVOICE", "B": "GST INVOICE", "C": "COMMERCIAL TAX INVOICE", "D": "INVOICE", "E": "BILL OF SUPPLY / TAX INVOICE"}
    dr.text((56, 80), title_map[tpl], fill=accent, font=f_title)
    dr.text((56, 128), doc["seller_name"], fill="#111111", font=f_h)
    dr.text((56, 158), f"Seller GSTIN: {doc['seller_gstin']}", fill="#333333", font=f_b)

    if qr_token:
        q = qrcode.QRCode(box_size=3, border=2)
        q.add_data(qr_token)
        q.make(fit=True)
        q_img = q.make_image(fill_color="black", back_color="white").convert("RGB")
        q_img = q_img.resize((200, 200), Image.Resampling.NEAREST)
        im.paste(q_img, (W - 252, 76))
        dr.text((W - 240, 280), "Test Signed e-Invoice QR", fill="#555555", font=f_s)

    meta_x = 56 if tpl in ("B", "D") else 560
    meta_y = 205 if tpl in ("B", "D") else 128
    dr.text((meta_x, meta_y), f"Invoice No: {doc['invoice_number']}", fill="#111111", font=f_b)
    dr.text((meta_x, meta_y + 28), f"Invoice Date: {doc['invoice_date']}", fill="#111111", font=f_b)
    dr.text((meta_x, meta_y + 56), f"Place of Supply: {doc['place_of_supply']}", fill="#111111", font=f_b)

    buyer_y = 310
    dr.rectangle((48, buyer_y - 8, W - 48, buyer_y + 72), outline="#cccccc", width=2)
    dr.text((64, buyer_y), "Bill To:", fill=accent, font=f_h)
    dr.text((64, buyer_y + 28), doc.get("_buyer_name", "Specimen Buyer"), fill="#111111", font=f_b)
    if doc.get("buyer_gstin"):
        dr.text((540, buyer_y + 28), f"Buyer GSTIN: {doc['buyer_gstin']}", fill="#333333", font=f_b)
    else:
        dr.text((540, buyer_y + 28), "Buyer GSTIN: —", fill="#888888", font=f_b)

    # Line item table (vary column ordering across templates!)
    y = 416
    if tpl in ("C", "E"):
        cols = [
            ("Description", 56, 460), ("Tax%", 530, 80), ("Qty", 620, 80),
            ("Rate", 720, 150), ("Amount (INR)", 960, 210),
        ]
    else:
        cols = [
            ("Item Description", 56, 460), ("Qty", 530, 80), ("Unit Price", 630, 150),
            ("GST%", 810, 90), ("Line Amount", 960, 210),
        ]

    dr.rectangle((48, y, W - 48, y + 40), fill=accent)
    for label, x, _ in cols:
        dr.text((x, y + 10), label, fill="white", font=f_h)
    y += 48

    row_h = 48 if len(doc["line_items"]) <= 9 else 40
    for idx, it in enumerate(doc["line_items"]):
        if idx % 2 == 1:
            dr.rectangle((48, y - 4, W - 48, y + row_h - 6), fill="#f6f7f9")
        if tpl in ("C", "E"):
            vals = [it["description"], f"{it['tax_rate']}%", it["qty"], fmt_inr(money(it["unit_price"])), fmt_inr(money(it["amount"]))]
        else:
            vals = [it["description"], it["qty"], fmt_inr(money(it["unit_price"])), f"{it['tax_rate']}%", fmt_inr(money(it["amount"]))]
        for (_, x, _), val in zip(cols, vals):
            dr.text((x, y + 6), val, fill="#111111", font=f_b)
        y += row_h
    dr.line((48, y, W - 48, y), fill="#bbbbbb", width=2)

    # Totals block (labels vary by template so hard/unseen templates test generalisation)
    taxable_lbl = {"A": "Taxable Value", "B": "Sub Total", "C": "Total Taxable", "D": "Sub Total (Excl. Tax)", "E": "Assessable Value"}[tpl]
    total_lbl = {"A": "Grand Total", "B": "Amount Payable", "C": "Net Payable", "D": "Total Due", "E": "Invoice Total"}[tpl]

    ty = max(y + 34, 960)
    tx_lbl = 64 if tpl == "D" else 690
    tx_val = 400 if tpl == "D" else 1010
    rows = [(taxable_lbl, fmt_inr(money(doc["taxable_value"])))]
    if doc.get("cgst") is not None:
        rows.append(("CGST", fmt_inr(money(doc["cgst"]))))
    if doc.get("sgst") is not None:
        rows.append(("SGST", fmt_inr(money(doc["sgst"]))))
    if doc.get("igst") is not None:
        rows.append(("IGST", fmt_inr(money(doc["igst"]))))
    if doc.get("round_off") is not None:
        rows.append(("Round Off", fmt_inr(money(doc["round_off"]))))

    for lbl, val in rows:
        dr.text((tx_lbl, ty), lbl, fill="#333333", font=f_b)
        dr.text((tx_val, ty), f"Rs. {val}", fill="#111111", font=f_b)
        ty += 34

    dr.line((tx_lbl, ty + 4, tx_val + 170, ty + 4), fill=accent, width=3)
    ty += 16
    shown_total = override_total_text or fmt_inr(money(doc["grand_total"]))
    dr.text((tx_lbl, ty), total_lbl, fill=accent, font=f_h)
    dr.text((tx_val, ty), f"Rs. {shown_total}", fill=accent, font=f_h)

    if doc.get("words_line"):
        wy = max(ty + 80, 1280)
        dr.rectangle((48, wy, W - 48, wy + 78), outline="#cccccc", width=2)
        dr.text((64, wy + 12), "Amount in Words:", fill=accent, font=f_s)
        dr.text((64, wy + 38), doc["words_line"], fill="#111111", font=f_b)

    if footer_note:
        dr.text((56, H - 150), footer_note, fill="#555555", font=f_s)

    dr.text((56, H - 62), "SYNTHETIC SPECIMEN — Generated for BharatGen Track 3 testing. Not a real tax document.", fill="#888888", font=f_s)
    return im


def _strip_private(doc):
    return {k: v for k, v in doc.items() if not k.startswith("_")}


def generate_split(out_dir, split="dev", count=40, seed=42, priv_pem=None, pub_pem=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if priv_pem is None or pub_pem is None:
        priv_pem, pub_pem = generate_keys()
    (out / "qr_public_key.pem").write_bytes(pub_pem)

    rng = random.Random(seed)
    tpls = TEMPLATES[split]
    manifest = {"split": split, "seed": seed, "count": count, "files": {}}

    for i in range(1, count + 1):
        tpl = tpls[(i - 1) % len(tpls)]
        doc = build_invoice(rng, i, tpl, split=split, hard=(split == "hard"))
        truth = _strip_private(doc)
        # Sanity check: generator truth must never fail constraints.
        bad = [c for c in run(truth, truth.get("words_line"), as_of=date(2026, 12, 27)) if c.status == "FAIL"]
        if bad:
            raise AssertionError(f"Generated truth {i} failed constraints: {bad}")

        tok = sign_qr_token(truth, priv_pem) if truth["has_qr"] else None
        im = render_invoice(doc, qr_token=tok)
        stem = f"{split}_{i:04d}"
        img_path, truth_path = out / f"{stem}.png", out / f"{stem}.json"
        im.save(img_path, format="PNG")
        truth_path.write_text(json.dumps(truth, indent=2), encoding="utf-8")
        manifest["files"][stem] = {
            "image_sha256": hashlib.sha256(img_path.read_bytes()).hexdigest(),
            "truth_sha256": hashlib.sha256(truth_path.read_bytes()).hexdigest(),
            "template": tpl,
            "has_words": truth["words_line"] is not None,
            "has_qr": truth["has_qr"],
        }

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic GST invoices for VISTA-Doc")
    ap.add_argument("--split", choices=("dev", "test", "hard"), default="dev")
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_dir = args.out or f"data/{args.split}"
    m = generate_split(out_dir, split=args.split, count=args.count, seed=args.seed)
    n_words = sum(1 for v in m["files"].values() if v["has_words"])
    n_qr = sum(1 for v in m["files"].values() if v["has_qr"])
    print(f"Generated {m['count']} {args.split} invoices -> {out_dir} (words: {n_words}, qr: {n_qr})")


if __name__ == "__main__":
    main()
