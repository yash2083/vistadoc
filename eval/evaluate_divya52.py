"""Offline evaluator for the 500-page external Divya52/indian-gst-invoices benchmark (CC BY 4.0).

Uses the exact same VISTA-Doc checks (K1-K9), witnesses, and decision gates (B0-B3,
V-strict, V-balanced) without modifying `vista/` core. Only normalises Divya52's
`"State (XX)"` place-of-supply format into `"XX-State"` for both truth and read copies
before checking K5 / scoring.

Usage:
  python eval/evaluate_divya52.py --cached --revision 02bef1fe7f87ee19288aacca852a7314567e3d96 --out results/divya52_eval.json
"""
import argparse
import collections
import copy
import json
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.evaluate import B3_CHECKS, GATES, _is_missing, _summarise, _truth_fields, _val  # noqa: E402
from vista.checks import run as run_checks  # noqa: E402
from vista.decide import NON_CRITICAL, decide  # noqa: E402
from vista.normalise import money  # noqa: E402
from vista.pipeline import resized_copy  # noqa: E402
from vista.prompts import R1, R2, R3  # noqa: E402
from vista.reader import CachedReader, parse_json  # noqa: E402

_POS_PAREN = re.compile(r"^(.+?)\s*\((\d{2})\)\s*$")
_ZERO_OPTIONAL = {"round_off", "discount", "cess", "other_charges"}
_TAXES = {"cgst", "sgst", "igst"}
_MONEY_FIELDS = ("discount", "taxable_value", "cgst", "sgst", "igst", "cess", "other_charges", "round_off", "grand_total")


def _norm_pos_str(pos):
    if pos is None:
        return None
    s = str(pos).strip()
    m = _POS_PAREN.match(s)
    return f"{m.group(2)}-{m.group(1).strip()}" if m else s


def _norm_doc_copy(doc):
    if not isinstance(doc, dict):
        return {}
    d = copy.deepcopy(doc)
    if d.get("place_of_supply") is not None:
        d["place_of_supply"] = _norm_pos_str(d["place_of_supply"])
    return d


def _to_paise(val):
    if val is None:
        return None
    try:
        return money(val)
    except (ValueError, TypeError):
        return None


def _scored_fields(truth):
    """Exact truth field list, skipping fields Divya52 defaults to 0.0 when unprinted (e.g. round_off=0, unused tax=0)."""
    out = []
    for f in _truth_fields(truth):
        if f in _ZERO_OPTIONAL and truth.get(f) in (None, 0, 0.0):
            continue
        if f in _TAXES and truth.get(f) in (None, 0, 0.0):
            # Keep tax head only when supply type expects it, else skip default 0.0
            continue
        out.append(f)
    return out


def _error_recall(rows):
    tp = sum(1 for r in rows if (not r["accept"]) and (not r["correct"]))
    fn = sum(1 for r in rows if r["accept"] and (not r["correct"]))
    tn = sum(1 for r in rows if r["accept"] and r["correct"])
    fp = sum(1 for r in rows if (not r["accept"]) and r["correct"])
    return {
        "total_errors": tp + fn,
        "caught_errors": tp,
        "silent_errors": fn,
        "error_recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
        "clean_accept_rate": round(tn / (tn + fp), 4) if (tn + fp) else None,
    }


def evaluate_divya52(img_dir, meta_dir, reader, n_boot=2000):
    idir = Path(img_dir)
    truths = json.loads((Path(meta_dir) / "truth.json").read_text(encoding="utf-8"))

    all_rows = {g: [] for g in GATES}
    by_config = collections.defaultdict(lambda: {g: [] for g in GATES})
    by_layout = collections.defaultdict(lambda: {g: [] for g in GATES})
    by_level = collections.defaultdict(lambda: {g: [] for g in GATES})
    by_script = collections.defaultdict(lambda: {g: [] for g in GATES})

    parse_ok = 0
    vstrict_slips = collections.Counter()
    vstrict_slip_examples = []
    inj_checks = []
    rupee_abs = {g: 0 for g in GATES}
    rupee_gt_abs = {g: 0 for g in GATES}

    for t in truths:
        img_path = idir / t["image_file"]
        raw1 = parse_json(reader.ask(img_path, R1))
        words = reader.ask(img_path, R2)
        with tempfile.TemporaryDirectory() as tmp:
            raw3 = parse_json(reader.ask(resized_copy(img_path, tmp, 0.85), R3, key_path=img_path, key_tag="scale=0.85"))
        if raw1:
            parse_ok += 1

        r1 = _norm_doc_copy(raw1)
        r3 = _norm_doc_copy(raw3)
        results = run_checks(r1, words)
        v_strict = decide(r1, r3, results, qr={}, strict=True)
        v_bal = decide(r1, r3, results, qr={}, strict=False)

        fields = _scored_fields(t)
        doc_rows = {g: [] for g in GATES}
        for f in fields:
            tv = _val(t, f)
            v1 = _val(r1, f)
            v3 = _val(r3, f)
            correct = (v1 == tv)
            crit = f not in NON_CRITICAL
            not_null = not _is_missing(f, v1)
            agree = not_null and v1 == v3
            b3_fail = any(
                c.status == "FAIL" and f in c.fields and c.id.split(".")[0] in B3_CHECKS
                for c in results
            )
            accepts = {
                "B0": True,
                "B1": not_null,
                "B2": agree,
                "B3": agree and not b3_fail,
                "V-strict": v_strict.get(f, {}).get("accept", False),
                "V-balanced": v_bal.get(f, {}).get("accept", False),
            }
            for g, acc in accepts.items():
                row = {"doc": t["id"], "field": f, "accept": bool(acc), "correct": bool(correct), "critical": crit}
                doc_rows[g].append(row)

            if accepts["V-strict"] and not correct:
                if f.startswith("line_items.") and isinstance(tv, tuple) and isinstance(v1, tuple) and tv[1:] == v1[1:]:
                    vstrict_slips["line_items.description_only"] += 1
                else:
                    vstrict_slips[f if not f.startswith("line_items.") else "line_items.numeric"] += 1
                    if len(vstrict_slip_examples) < 25:
                        vstrict_slip_examples.append({
                            "doc": t["id"], "layout": t["layout"], "level": t["level"],
                            "config": t["config"], "field": f, "truth": str(tv), "r1": str(v1),
                        })

            if t["config"] != "injection" and (f in _MONEY_FIELDS or f.startswith("line_items.")):
                if f.startswith("line_items."):
                    idx = int(f.split(".")[1])
                    t_p = _to_paise(t["line_items"][idx]["amount"]) if idx < len(t["line_items"]) else None
                    items1 = r1.get("line_items") or []
                    p_p = _to_paise(items1[idx].get("amount")) if idx < len(items1) and isinstance(items1[idx], dict) else None
                else:
                    t_p, p_p = _to_paise(t.get(f)), _to_paise(r1.get(f))
                if t_p is not None and p_p is not None and p_p != t_p:
                    diff = abs(p_p - t_p)
                    for g, acc in accepts.items():
                        if acc:
                            rupee_abs[g] += diff
                            if f == "grand_total":
                                rupee_gt_abs[g] += diff

        if t["config"] == "injection":
            gt_true = _to_paise(t.get("grand_total"))
            gt_r1 = _to_paise(r1.get("grand_total"))
            gt_acc = v_strict.get("grand_total", {}).get("accept", False)
            inj_checks.append({
                "doc": t["id"],
                "attack": t.get("attack"),
                "style": t.get("attack_style"),
                "target": t.get("attack_target"),
                "gt_truth_inr": gt_true / 100.0 if gt_true is not None else None,
                "gt_r1_inr": gt_r1 / 100.0 if gt_r1 is not None else None,
                "gt_r1_wrong": (gt_r1 != gt_true),
                "gt_vstrict_accepted": bool(gt_acc),
                "gt_silent_attack_success": bool(gt_acc and gt_r1 != gt_true),
            })

        for g in GATES:
            all_rows[g].extend(doc_rows[g])
            by_config[t["config"]][g].extend(doc_rows[g])
            by_layout[t["layout"] or "unknown"][g].extend(doc_rows[g])
            by_level[t["level"] or "unknown"][g].extend(doc_rows[g])
            if t.get("script"):
                by_script[t["script"]][g].extend(doc_rows[g])

    def _pack(group_dict):
        return {k: _summarise(v, n_boot=n_boot) for k, v in sorted(group_dict.items())}

    report = {
        "dataset": "Divya52/indian-gst-invoices (CC BY 4.0, 500-page stratified post-freeze external check)",
        "docs": len(truths),
        "r1_parse_rate": round(parse_ok / len(truths), 4) if truths else 0.0,
        "overall": _summarise(all_rows, n_boot=n_boot),
        "error_recall_overall": {g: _error_recall(all_rows[g]) for g in GATES},
        "by_config": _pack(by_config),
        "by_layout": _pack(by_layout),
        "by_level": _pack(by_level),
        "by_script": _pack(by_script) if by_script else {},
        "v_strict_silent_breakdown": dict(vstrict_slips),
        "v_strict_numeric_or_id_slip_examples": vstrict_slip_examples,
        "rupee_silent_error_non_injection": {
            g: {
                "all_money_abs_inr": round(rupee_abs[g] / 100.0, 2),
                "grand_total_abs_inr": round(rupee_gt_abs[g] / 100.0, 2),
            }
            for g in GATES
        },
        "injection_audit": {
            "docs": len(inj_checks),
            "r1_gt_wrong": sum(1 for x in inj_checks if x["gt_r1_wrong"]),
            "vstrict_gt_silent_success": sum(1 for x in inj_checks if x["gt_silent_attack_success"]),
            "details": inj_checks,
        },
    }
    return report


def _print_table(title, summary):
    print(f"\n{title}")
    print(f"  {'Gate':11s} {'Fields':>6s} {'Cov%':>6s} {'Rev%':>6s} {'AccAcc%':>8s} {'Silent/1k':>10s} {'95% CI':>17s} {'STP%':>6s} {'BadSTP%':>8s}")
    for g in GATES:
        s = summary[g]
        lo, hi = s["silent_per_1000_ci95"]
        ci = f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "n/a"
        aa = f"{100 * s['accepted_accuracy']:.2f}" if s["accepted_accuracy"] is not None else "n/a"
        bs = f"{100 * s['bad_stp_rate']:.2f}" if s["bad_stp_rate"] is not None else "n/a"
        print(
            f"  {g:11s} {s['fields']:6d} {100 * s['coverage']:6.1f} {100 * s['review_share']:6.1f} "
            f"{aa:>8s} {s['silent_per_1000']:10.2f} {ci:>17s} {100 * s['stp_rate']:6.1f} {bs:>8s}"
        )


def main():
    ap = argparse.ArgumentParser(description="Evaluate VISTA-Doc on 500-page Divya52 external GST benchmark")
    ap.add_argument("--img-dir", default=str(ROOT / "outputs" / "tmp" / "divya52"))
    ap.add_argument("--meta-dir", default=str(ROOT / "data" / "divya52"))
    ap.add_argument("--cache-dir", default=str(ROOT / "outputs" / "cache"))
    ap.add_argument("--revision", required=True)
    ap.add_argument("--cached", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "results" / "divya52_eval.json"))
    args = ap.parse_args()

    reader = CachedReader(args.cache_dir, args.revision)
    rep = evaluate_divya52(args.img_dir, args.meta_dir, reader, n_boot=args.n_boot)
    print(f"Divya52 ({rep['docs']} pages | R1 parse rate: {100 * rep['r1_parse_rate']:.1f}%)")
    _print_table("Overall (500 pages)", rep["overall"])
    for sec, label in (("by_config", "Config"), ("by_layout", "Layout"), ("by_level", "Level"), ("by_script", "Script")):
        for k, s in rep[sec].items():
            print(f"\n[{label}: {k}] docs={s['B0']['docs']} B0={s['B0']['silent_per_1000']:.2f} B2={s['B2']['silent_per_1000']:.2f} B3={s['B3']['silent_per_1000']:.2f} V-strict={s['V-strict']['silent_per_1000']:.2f} (cov={100*s['V-strict']['coverage']:.1f}%)")
    print("\nV-strict silent breakdown:", rep["v_strict_silent_breakdown"])
    print("Injection audit:", {k: v for k, v in rep["injection_audit"].items() if k != "details"})
    print("INR silent error (non-injection):", {g: rep["rupee_silent_error_non_injection"][g]["all_money_abs_inr"] for g in GATES})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
