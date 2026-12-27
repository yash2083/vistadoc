"""Post-freeze analysis: minimal-anchor unlock analysis (#3).

For every invoice across dev/test_clean/test_degraded/hard (190 pages), computes
which critical fields are currently stuck in `AGREED` (accurate & matching across
R1/R3, zero failed checks, simply lacking an independent witness) and measures
how straight-through processing (STP%) unlocks under:
  1. Current (no extra anchors added)
  2. + Amount-in-words line (W-WORDS)
  3. + Signed e-invoice QR (W-QR)
  4. + Both (W-WORDS + W-QR)

Usage:
  python eval/unlock_analysis.py
"""
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vista.checks import run  # noqa: E402
from vista.decide import NON_CRITICAL, decide  # noqa: E402
from vista.pipeline import resized_copy  # noqa: E402
from vista.prompts import R1, R2, R3  # noqa: E402
from vista.qr import read_qr  # noqa: E402
from vista.reader import CachedReader, parse_json  # noqa: E402

REV = "02bef1fe7f87ee19288aacca852a7314567e3d96"
QR_FIELDS = {"seller_gstin", "buyer_gstin", "invoice_number", "invoice_date", "grand_total"}
WORDS_FIELDS = {"grand_total"}
SPLITS = ("dev", "test_clean", "test_degraded", "hard")


def _can_stp(decisions, extra_witnessed: set[str]) -> bool:
    crit = [(k, v) for k, v in decisions.items() if k not in NON_CRITICAL]
    if not crit:
        return False
    for k, v in crit:
        if v["accept"]:
            continue
        if v["status"] == "AGREED" and k in extra_witnessed:
            continue
        return False
    return True


def main():
    reader = CachedReader(ROOT / "outputs" / "cache", REV)
    out = {"label": "POST-FREEZE ANALYSIS (minimal witness to unlock strict STP)", "splits": {}}
    print(f"  {'Split':14s} {'Docs':>5s} {'Now STP%':>9s} {'+Words%':>8s} {'+QR%':>7s} {'+Both%':>8s} {'1-anchor away':>14s}")

    for sp in SPLITS:
        dpath = ROOT / "data" / sp
        pub = (dpath / "qr_public_key.pem").read_bytes() if (dpath / "qr_public_key.pem").exists() else None
        docs = now = w_only = q_only = both = one_away = 0
        blocker_counts = {}
        for img in sorted(dpath.glob("*.png")):
            docs += 1
            r1 = parse_json(reader.ask(img, R1))
            w = reader.ask(img, R2)
            with tempfile.TemporaryDirectory() as tmp:
                r3 = parse_json(reader.ask(resized_copy(img, tmp, 0.85), R3, key_path=img, key_tag="scale=0.85"))
            _, qr = read_qr(img, pub) if pub else ("NONE", {})
            dec = decide(r1, r3, run(r1, w), qr=qr, strict=True)

            s_now = _can_stp(dec, set())
            s_w = _can_stp(dec, WORDS_FIELDS)
            s_q = _can_stp(dec, QR_FIELDS)
            s_b = _can_stp(dec, WORDS_FIELDS | QR_FIELDS)
            now += s_now
            w_only += s_w
            q_only += s_q
            both += s_b
            if not s_now and (s_w or s_q):
                one_away += 1

            for k, v in dec.items():
                if k not in NON_CRITICAL and v["status"] == "AGREED":
                    blocker_counts[k] = blocker_counts.get(k, 0) + 1

        out["splits"][sp] = {
            "docs": docs,
            "current_stp": now, "current_stp_pct": round(100 * now / docs, 1),
            "with_words_stp": w_only, "with_words_stp_pct": round(100 * w_only / docs, 1),
            "with_qr_stp": q_only, "with_qr_stp_pct": round(100 * q_only / docs, 1),
            "with_both_stp": both, "with_both_stp_pct": round(100 * both / docs, 1),
            "one_anchor_away_docs": one_away,
            "agreed_blocker_fields": dict(sorted(blocker_counts.items(), key=lambda x: -x[1])),
        }
        s = out["splits"][sp]
        print(
            f"  {sp:14s} {docs:5d} {s['current_stp_pct']:8.1f}% {s['with_words_stp_pct']:7.1f}% "
            f"{s['with_qr_stp_pct']:6.1f}% {s['with_both_stp_pct']:7.1f}% {one_away:14d}"
        )

    dst = ROOT / "results" / "unlock_analysis.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {dst}")


if __name__ == "__main__":
    main()
