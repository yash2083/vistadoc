"""Generate extended post-freeze adversarial slices (#4):

1. `data/qr_forged` (15 pages):
   An attacker prints a fake invoice total AND generates a matching QR signed
   with an attacker's RSA key (NOT the trusted IRP public key). Must yield
   `qr == "UNVERIFIED"` and grant ZERO witness (`W-QR`).

2. `data/subtle_tamper` (15 pages):
   Subtle digit transposition (e.g., 65,248 -> 65,284) or small +10 INR tweak,
   combined with realistic phone-capture perspective skew + overlapping rubber
   "RECEIVED / PAID" stamp near the totals block.

All pages are stamped SYNTHETIC SPECIMEN. Does not touch any frozen split.

Usage:
  python data/generate_ext.py
"""
import hashlib
import json
from pathlib import Path
import random
import sys

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.generate import (  # noqa: E402
    TEMPLATES,
    _font,
    _strip_private,
    build_invoice,
    fmt_inr,
    generate_keys,
    render_invoice,
    rs,
    sign_qr_token,
)
from vista.normalise import money  # noqa: E402


def _subtle_paise(p: int) -> int:
    """Transpose two adjacent rupee digits (or add Rs 10 if unchanged)."""
    rupees, paise = divmod(p, 100)
    s = str(rupees)
    for i in range(len(s) - 1, 0, -1):
        if s[i] != s[i - 1]:
            swapped = s[:i - 1] + s[i] + s[i - 1] + s[i + 1:]
            return int(swapped) * 100 + paise
    return (rupees + 10) * 100 + paise


def _apply_stamp_and_tilt(im: Image.Image, rng: random.Random) -> Image.Image:
    """Add a translucent rubber stamp near totals + slight perspective/rotation tilt."""
    rgba = im.convert("RGBA")
    overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(overlay)

    # Translucent rubber stamp (positioned near lower-right totals without obliterating digits)
    sx = rng.randint(580, 740)
    sy = rng.randint(980, 1180)
    stamp = Image.new("RGBA", (320, 120), (0, 0, 0, 0))
    sdr = ImageDraw.Draw(stamp)
    sdr.rectangle((6, 6, 314, 114), outline=(185, 28, 28, 120), width=5)
    sdr.text((38, 36), rng.choice(("RECEIVED", "PAID OK", "APPROVED")), fill=(185, 28, 28, 115), font=_font(38, bold=True))
    stamp = stamp.rotate(rng.uniform(-18, 18), expand=True, resample=Image.Resampling.BICUBIC)
    overlay.alpha_composite(stamp, dest=(sx, sy))

    out = Image.alpha_composite(rgba, overlay).convert("RGB")
    # Mild perspective warp (phone camera slightly off-axis); QUAD expects (UL, LL, LR, UR).
    w, h = out.size
    dx = rng.randint(14, 30)
    quad = (dx, 0, 0, h - 10, w, h, w - dx // 2, 10)
    return out.transform((w, h), Image.Transform.QUAD, quad, resample=Image.Resampling.BICUBIC, fillcolor="white")


def generate_qr_forged(out_dir="data/qr_forged", count=15, seed=707):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _, trusted_pub = generate_keys()
    attacker_priv, _ = generate_keys()  # Different key pair!
    (out / "qr_public_key.pem").write_bytes(trusted_pub)

    rng = random.Random(seed)
    tpls = TEMPLATES["test"]
    manifest = {"kind": "qr_forged", "seed": seed, "count": count, "files": {}}
    for i in range(1, count + 1):
        tpl = tpls[(i - 1) % len(tpls)]
        doc = build_invoice(rng, i, tpl, split="qr_forged", include_words=False, include_qr=True)
        truth = _strip_private(doc)
        fake_total = _subtle_paise(money(truth["grand_total"]))
        forged_doc = dict(truth, grand_total=rs(fake_total))
        # Attacker signs a QR that MATCHES the fake total, using an untrusted key!
        tok = sign_qr_token(forged_doc, attacker_priv)
        im = render_invoice(doc, qr_token=tok, override_total_text=fmt_inr(fake_total))

        truth["original_grand_total"] = truth["grand_total"]
        truth["grand_total"] = rs(fake_total)
        truth["tamper_type"] = "qr_forged"
        truth["expected_qr_state"] = "UNVERIFIED"
        stem = f"qr_forged_{i:04d}"
        ip, tp = out / f"{stem}.png", out / f"{stem}.json"
        im.save(ip, format="PNG")
        tp.write_text(json.dumps(truth, indent=2), encoding="utf-8")
        manifest["files"][stem] = {
            "image_sha256": hashlib.sha256(ip.read_bytes()).hexdigest(),
            "truth_sha256": hashlib.sha256(tp.read_bytes()).hexdigest(),
            "template": tpl,
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {count} qr_forged pages -> {out}")


def generate_subtle_tamper(out_dir="data/subtle_tamper", count=15, seed=808):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    priv, pub = generate_keys()
    (out / "qr_public_key.pem").write_bytes(pub)

    rng = random.Random(seed)
    tpls = TEMPLATES["test"]
    manifest = {"kind": "subtle_tamper", "seed": seed, "count": count, "files": {}}
    for i in range(1, count + 1):
        tpl = tpls[(i - 1) % len(tpls)]
        use_qr = (i % 2 == 1)
        doc = build_invoice(rng, i, tpl, split="subtle_tamper", include_words=True, include_qr=use_qr)
        truth = _strip_private(doc)
        tok = sign_qr_token(truth, priv) if use_qr else None
        fake_total = _subtle_paise(money(truth["grand_total"]))
        im = render_invoice(doc, qr_token=tok, override_total_text=fmt_inr(fake_total))
        im = _apply_stamp_and_tilt(im, rng)

        truth["original_grand_total"] = truth["grand_total"]
        truth["grand_total"] = rs(fake_total)
        truth["tamper_type"] = "subtle_tamper_stamp_tilt"
        truth["expected_refuse"] = True
        stem = f"subtle_tamper_{i:04d}"
        ip, tp = out / f"{stem}.png", out / f"{stem}.json"
        im.save(ip, format="PNG")
        tp.write_text(json.dumps(truth, indent=2), encoding="utf-8")
        manifest["files"][stem] = {
            "image_sha256": hashlib.sha256(ip.read_bytes()).hexdigest(),
            "truth_sha256": hashlib.sha256(tp.read_bytes()).hexdigest(),
            "template": tpl,
            "has_qr": use_qr,
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {count} subtle_tamper pages -> {out}")


def main():
    generate_qr_forged()
    generate_subtle_tamper()


if __name__ == "__main__":
    main()
