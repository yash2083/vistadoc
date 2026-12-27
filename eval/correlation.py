"""Post-freeze analysis: failure-correlation matrix across signals (#5).

Measures quantitatively on real cached Patram 1.5 outputs (180 frozen test pages; dev excluded):
  1. P(R3 wrong | R1 wrong) by field type — why self-agreement fails on systematic errors.
  2. P(caught by check | R1 == R3 both wrong) — which independent anchor saves the day.
  3. Pairwise failure-correlation heatmap (R1, R3, K1-K4, K6, K8, QR) over error fields.

Usage:
  python eval/correlation.py
"""
from collections import defaultdict
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.evaluate import _truth_fields, _val  # noqa: E402
from vista.checks import run  # noqa: E402
from vista.pipeline import resized_copy  # noqa: E402
from vista.prompts import R1, R2, R3  # noqa: E402
from vista.qr import read_qr  # noqa: E402
from vista.reader import CachedReader, parse_json  # noqa: E402

REV = "02bef1fe7f87ee19288aacca852a7314567e3d96"
# Strictly the 180 frozen test pages (dev excluded so prompt-tuning data never mixes with test).
SPLITS = ("test_clean", "test_degraded", "hard", "qr_edited", "injection")


def _group(f: str) -> str:
    if f.startswith("line_items."):
        return "line_items"
    if f in ("seller_gstin", "buyer_gstin"):
        return "gstin"
    if f in ("cgst", "sgst", "igst"):
        return "tax"
    return f


def main():
    reader = CachedReader(ROOT / "outputs" / "cache", REV)
    by_type = defaultdict(lambda: {"n": 0, "r1_wrong": 0, "both_wrong_same": 0, "both_wrong_any": 0, "r3_caught": 0, "rule_caught_when_agree_wrong": 0})
    signals_failed = defaultdict(int)
    pair_fail = defaultdict(int)
    n_r1_wrong_total = 0
    n_agree_wrong_total = 0
    SIGS = ("R1", "R3_agree", "K1_K4_arith", "K6_gstin", "K8_words", "QR")

    for sp in SPLITS:
        dpath = ROOT / "data" / sp
        pub = (dpath / "qr_public_key.pem").read_bytes() if (dpath / "qr_public_key.pem").exists() else None
        for img in sorted(dpath.glob("*.png")):
            truth = json.loads(img.with_suffix(".json").read_text(encoding="utf-8"))
            r1 = parse_json(reader.ask(img, R1))
            w = reader.ask(img, R2)
            with tempfile.TemporaryDirectory() as tmp:
                r3 = parse_json(reader.ask(resized_copy(img, tmp, 0.85), R3, key_path=img, key_tag="scale=0.85"))
            _, qr = read_qr(img, pub) if pub else ("NONE", {})
            checks = run(r1, w)

            for f in _truth_fields(truth):
                tv, v1, v3 = _truth_val_pair = (_val(truth, f), _val(r1, f), _val(r3, f))
                g = _group(f)
                st = by_type[g]
                st["n"] += 1
                if v1 == tv:
                    continue
                n_r1_wrong_total += 1
                st["r1_wrong"] += 1

                agree = (v1 is not None and v1 == v3)
                r3_wrong = (v3 != tv)
                if r3_wrong:
                    st["both_wrong_any"] += 1
                if agree:
                    n_agree_wrong_total += 1
                    st["both_wrong_same"] += 1
                else:
                    st["r3_caught"] += 1

                mine = [c for c in checks if f in c.fields and c.status == "FAIL"]
                c_arith = any(c.id.split(".")[0] in ("K1", "K2", "K3", "K4") for c in mine)
                c_gstin = any(c.id.split(".")[0] == "K6" for c in mine)
                c_words = any(c.id.split(".")[0] == "K8" for c in mine)
                c_qr = (f in qr and _val(r1, f) != _val({f: qr[f]}, f))
                caught_by_rule = c_arith or c_gstin or c_words or c_qr
                if agree and caught_by_rule:
                    st["rule_caught_when_agree_wrong"] += 1

                # A signal "missed" (failed to catch this R1 error) when:
                missed = {
                    "R1": True,
                    "R3_agree": agree,
                    "K1_K4_arith": not c_arith,
                    "K6_gstin": not c_gstin,
                    "K8_words": not c_words,
                    "QR": not c_qr,
                }
                for s in SIGS:
                    if missed[s]:
                        signals_failed[s] += 1
                for a in SIGS:
                    for b in SIGS:
                        if missed[a] and missed[b]:
                            pair_fail[(a, b)] += 1

    # Conditional miss matrix: P(col misses R1 error | row misses R1 error)
    cond = {}
    for a in SIGS:
        denom = signals_failed[a] or 1
        cond[a] = {b: round(pair_fail[(a, b)] / denom, 4) for b in SIGS}

    summary_rows = {}
    for g, st in sorted(by_type.items()):
        if st["r1_wrong"] == 0:
            continue
        summary_rows[g] = {
            **st,
            "p_r3_agrees_on_wrong": round(st["both_wrong_same"] / st["r1_wrong"], 4),
            "p_r3_also_wrong": round(st["both_wrong_any"] / st["r1_wrong"], 4),
            "p_rule_saves_when_agree_wrong": (
                round(st["rule_caught_when_agree_wrong"] / st["both_wrong_same"], 4)
                if st["both_wrong_same"] else None
            ),
        }

    out = {
        "label": "POST-FREEZE ANALYSIS (180 frozen test pages; dev excluded)",
        "dev_excluded": True,
        "splits": list(SPLITS),
        "total_r1_wrong_fields": n_r1_wrong_total,
        "total_r1_r3_agreed_wrong_fields": n_agree_wrong_total,
        "overall_p_r3_agrees_on_wrong": round(n_agree_wrong_total / n_r1_wrong_total, 4) if n_r1_wrong_total else 0,
        "by_field_group": summary_rows,
        "signals": list(SIGS),
        "signal_miss_counts": dict(signals_failed),
        "p_col_misses_given_row_misses": cond,
    }
    dst = ROOT / "results" / "failure_correlation.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Total R1 errors: {n_r1_wrong_total} | R1==R3 agreed on WRONG value: {n_agree_wrong_total} ({100*out['overall_p_r3_agrees_on_wrong']:.1f}%)")
    print(f"  {'Group':16s} {'R1 wrong':>8s} {'R1==R3 wrong':>13s} {'P(agree|err)':>13s} {'Saved by rule':>14s}")
    for g, st in summary_rows.items():
        sv = f"{st['rule_caught_when_agree_wrong']}/{st['both_wrong_same']}" if st["both_wrong_same"] else "—"
        print(f"  {g:16s} {st['r1_wrong']:8d} {st['both_wrong_same']:13d} {100*st['p_r3_agrees_on_wrong']:12.1f}% {sv:>14s}")
    print(f"\nSaved -> {dst}")


if __name__ == "__main__":
    main()
