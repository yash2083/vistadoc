"""Post-freeze zero-GPU extra validation metrics (reproducible offline from cache).

Computes three complementary validation signals without rerunning any LLM inference:
  1. Error recall, clean-field auto-accept rate, and review precision (all 8 invoice splits + CORD-v2).
  2. Rupee-weighted silent error (|pred - truth| in INR) on natural invoice extraction splits
     (dev, test_clean, test_degraded, hard, injection), plus largest blocked rupee errors.
  3. Verifier CPU latency benchmark (n=60 test_clean pages, separated into QR decode/verify,
     rules+localise+decide, and R3 0.85x resize) paired honestly with real A10 GPU timings
     from results/modal_smoke.json (n=3 pages) and aggregate throughput estimate.

Usage:
  python eval/extra_metrics.py
  # Saves -> results/extra_metrics.json
"""
import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.evaluate import B3_CHECKS, GATES, _is_missing, _truth_fields, _val  # noqa: E402
from vista.checks import run as run_checks  # noqa: E402
from vista.decide import NON_CRITICAL, decide  # noqa: E402
from vista.localise import suspects  # noqa: E402
from vista.normalise import money  # noqa: E402
from vista.pipeline import resized_copy  # noqa: E402
from vista.prompts import R1, R2, R3  # noqa: E402
from vista.qr import read_qr  # noqa: E402
from vista.reader import CachedReader, parse_json  # noqa: E402

REV = "02bef1fe7f87ee19288aacca852a7314567e3d96"
INVOICE_SPLITS = (
    "dev",
    "test_clean",
    "test_degraded",
    "hard",
    "qr_edited",
    "injection",
    "qr_forged",
    "subtle_tamper",
)
# Natural extraction splits where truth holds the unedited invoice amounts.
RUPEE_SPLITS = ("dev", "test_clean", "test_degraded", "hard", "injection")
MONEY_FIELDS = (
    "discount",
    "taxable_value",
    "cgst",
    "sgst",
    "igst",
    "cess",
    "other_charges",
    "round_off",
    "grand_total",
)
EST_A10_USD_PER_HR = 1.06


def _to_paise(val):
    if val is None:
        return None
    try:
        return money(val)
    except (ValueError, TypeError):
        return None


def _field_paise(doc, field):
    if not isinstance(doc, dict):
        return None
    if field.startswith("line_items."):
        idx = int(field.split(".")[1])
        items = doc.get("line_items") or []
        if idx < len(items) and isinstance(items[idx], dict):
            return _to_paise(items[idx].get("amount"))
        return None
    if field in MONEY_FIELDS:
        return _to_paise(doc.get(field))
    return None


def _error_metrics(rows):
    n = len(rows)
    tp = sum(1 for r in rows if (not r["accept"]) and (not r["correct"]))  # caught errors
    fn = sum(1 for r in rows if r["accept"] and (not r["correct"]))        # silent errors
    tn = sum(1 for r in rows if r["accept"] and r["correct"])              # clean auto-accepted
    fp = sum(1 for r in rows if (not r["accept"]) and r["correct"])        # false reviews
    total_err = tp + fn
    total_clean = tn + fp
    return {
        "fields": n,
        "total_errors": total_err,
        "caught_errors": tp,
        "silent_errors": fn,
        "clean_fields": total_clean,
        "clean_auto_accepted": tn,
        "false_reviews": fp,
        "error_recall": round(tp / total_err, 4) if total_err else None,
        "clean_accept_rate": round(tn / total_clean, 4) if total_clean else None,
        "review_precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "coverage": round((tn + fn) / n, 4) if n else None,
    }


def _cord_from_saved():
    path = ROOT / "results" / "cord_v2_eval.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for g in ("B0", "B1", "B2", "B3", "V-strict"):
        s = data["overall"][g]
        n = s["fields"]
        accepted = round(s["coverage"] * n)
        fn = round(s["silent_per_1000"] * n / 1000)
        tn = accepted - fn
        reviewed = n - accepted
        tp = round(s["review_precision"] * reviewed) if s["review_precision"] is not None else 0
        fp = reviewed - tp
        total_err = tp + fn
        total_clean = tn + fp
        out[g] = {
            "fields": n,
            "total_errors": total_err,
            "caught_errors": tp,
            "silent_errors": fn,
            "clean_fields": total_clean,
            "clean_auto_accepted": tn,
            "false_reviews": fp,
            "error_recall": round(tp / total_err, 4) if total_err else None,
            "clean_accept_rate": round(tn / total_clean, 4) if total_clean else None,
            "review_precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
            "coverage": round(accepted / n, 4) if n else None,
        }
    return out


def _score_split(split_name, reader):
    data_dir = ROOT / "data" / split_name
    pub_path = data_dir / "qr_public_key.pem"
    pub_key = pub_path.read_bytes() if pub_path.exists() else None
    gate_rows = {g: [] for g in GATES}
    rupee_events = []  # numeric money field discrepancies on natural splits
    numeric_or_id_silent_vstrict = 0

    for img_path in sorted(data_dir.glob("*.png")):
        truth_path = img_path.with_suffix(".json")
        if not truth_path.exists():
            continue
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            r1 = parse_json(reader.ask(img_path, R1))
            words = reader.ask(img_path, R2)
            r3 = parse_json(reader.ask(resized_copy(img_path, tmp, 0.85), R3, key_path=img_path, key_tag="scale=0.85"))
        _, qr = read_qr(img_path, pub_key) if pub_key else ("NONE", {})
        results = run_checks(r1, words)
        v_strict = decide(r1, r3, results, qr=qr, strict=True)
        v_bal = decide(r1, r3, results, qr=qr, strict=False)

        for f in _truth_fields(truth):
            tv = _val(truth, f)
            v1 = _val(r1, f)
            v3 = _val(r3, f)
            correct = (v1 == tv)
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
                gate_rows[g].append({"doc": img_path.stem, "field": f, "accept": bool(acc), "correct": bool(correct)})

            if accepts["V-strict"] and not correct:
                # Track whether any non-description numeric/ID field slipped through.
                if f.startswith("line_items.") and isinstance(tv, tuple) and isinstance(v1, tuple):
                    if tv[1:] != v1[1:]:
                        numeric_or_id_silent_vstrict += 1
                else:
                    numeric_or_id_silent_vstrict += 1

            if split_name in RUPEE_SPLITS and (f in MONEY_FIELDS or f.startswith("line_items.")):
                t_p = _field_paise(truth, f)
                p_p = _field_paise(r1, f)
                if t_p is not None and p_p != t_p:
                    diff_inr = abs(p_p - t_p) / 100.0 if p_p is not None else None
                    rupee_events.append({
                        "split": split_name,
                        "doc": img_path.stem,
                        "field": f,
                        "truth_inr": round(t_p / 100.0, 2),
                        "pred_inr": round(p_p / 100.0, 2) if p_p is not None else None,
                        "abs_diff_inr": round(diff_inr, 2) if diff_inr is not None else None,
                        "missing_pred": p_p is None,
                        "accepted": {g: bool(accepts[g]) for g in GATES},
                    })

    summary = {g: _error_metrics(gate_rows[g]) for g in GATES}
    rupee_summary = None
    if split_name in RUPEE_SPLITS:
        rupee_summary = {}
        for g in GATES:
            gt_diff_paise = 0
            all_diff_paise = 0
            gt_missing_cnt = 0
            all_missing_cnt = 0
            for ev in rupee_events:
                if not ev["accepted"][g]:
                    continue
                if ev["missing_pred"]:
                    all_missing_cnt += 1
                    if ev["field"] == "grand_total":
                        gt_missing_cnt += 1
                else:
                    paise = round(ev["abs_diff_inr"] * 100)
                    all_diff_paise += paise
                    if ev["field"] == "grand_total":
                        gt_diff_paise += paise
            rupee_summary[g] = {
                "grand_total_silent_abs_inr": round(gt_diff_paise / 100.0, 2),
                "all_money_silent_abs_inr": round(all_diff_paise / 100.0, 2),
                "grand_total_missing_accepted": gt_missing_cnt,
                "all_money_missing_accepted": all_missing_cnt,
            }

    return summary, rupee_summary, rupee_events, numeric_or_id_silent_vstrict


def _benchmark_cpu_latency(reader, split_name="test_clean"):
    data_dir = ROOT / "data" / split_name
    pub_key = (data_dir / "qr_public_key.pem").read_bytes()
    pages = sorted(data_dir.glob("*.png"))

    # Pre-load cached LLM answers so we time strictly the deterministic verifier CPU work.
    loaded = []
    for img_path in pages:
        with tempfile.TemporaryDirectory() as tmp:
            r1 = parse_json(reader.ask(img_path, R1))
            words = reader.ask(img_path, R2)
            r3 = parse_json(reader.ask(resized_copy(img_path, tmp, 0.85), R3, key_path=img_path, key_tag="scale=0.85"))
        loaded.append((img_path, r1, words, r3))

    # Warm-up 1 page
    w_img, w_r1, w_words, w_r3 = loaded[0]
    read_qr(w_img, pub_key)
    decide(w_r1, w_r3, run_checks(w_r1, w_words), qr={}, strict=True)
    suspects(w_r1, w_words)

    qr_ms, rules_ms, total_ms, resize_ms = [], [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for img_path, r1, words, r3 in loaded:
            t0 = time.perf_counter()
            _, qr = read_qr(img_path, pub_key)
            t1 = time.perf_counter()
            results = run_checks(r1, words)
            _ = suspects(r1, words)
            _ = decide(r1, r3, results, qr=qr, strict=True)
            t2 = time.perf_counter()
            resized_copy(img_path, tmp, 0.85)
            t3 = time.perf_counter()
            qr_ms.append((t1 - t0) * 1000.0)
            rules_ms.append((t2 - t1) * 1000.0)
            total_ms.append((t2 - t0) * 1000.0)
            resize_ms.append((t3 - t2) * 1000.0)

    def _stats(vals):
        s = sorted(vals)
        p95_idx = min(len(s) - 1, round(0.95 * (len(s) - 1)))
        return {
            "mean_ms": round(statistics.mean(s), 2),
            "p50_ms": round(statistics.median(s), 2),
            "p95_ms": round(s[p95_idx], 2),
            "min_ms": round(s[0], 2),
            "max_ms": round(s[-1], 2),
        }

    return {
        "split": split_name,
        "pages": len(pages),
        "host": f"{platform.system()} {platform.machine()} / Python {platform.python_version()}",
        "qr_decode_verify": _stats(qr_ms),
        "rules_localise_decide": _stats(rules_ms),
        "total_verifier_excl_resize": _stats(total_ms),
        "r3_resize_085": _stats(resize_ms),
    }


def _gpu_timing_summary():
    smoke = json.loads((ROOT / "results" / "modal_smoke.json").read_text(encoding="utf-8"))["summary"]
    timings = smoke["timings"]
    pages = {}
    for k, v in timings.items():
        doc, tag = k.split(".")
        pages.setdefault(doc, {})[tag] = v["sec"]
    page_rows = []
    for doc, ts in sorted(pages.items()):
        r1, r2, r3 = ts["R1"], ts["R2"], ts["R3"]
        tot = r1 + r2 + r3
        page_rows.append({
            "doc": doc,
            "r1_sec": round(r1, 2),
            "r2_sec": round(r2, 2),
            "r3_sec": round(r3, 2),
            "total_3call_sec": round(tot, 2),
            "overhead_vs_r1_x": round(tot / r1, 2),
            "b0_est_usd": round(r1 * EST_A10_USD_PER_HR / 3600.0, 5),
            "vistadoc_est_usd": round(tot * EST_A10_USD_PER_HR / 3600.0, 5),
        })
    mean_r1 = statistics.mean(p["r1_sec"] for p in page_rows)
    mean_tot = statistics.mean(p["total_3call_sec"] for p in page_rows)
    return {
        "source": "results/modal_smoke.json (n=3 pages, 9 live calls on Modal NVIDIA A10; v1 prompts)",
        "est_hourly_usd_assumed": smoke.get("est_hourly_usd_assumed", EST_A10_USD_PER_HR),
        "model_load_sec_cold": smoke["model_load_sec"],
        "peak_vram_gb_smoke": smoke["peak_vram_gb"]["cuda:0"],
        "avg_sec_per_call_smoke": smoke["avg_live_sec_per_call"],
        "mean_r1_sec": round(mean_r1, 2),
        "mean_3call_sec": round(mean_tot, 2),
        "mean_overhead_vs_r1_x": round(mean_tot / mean_r1, 2),
        "pages": page_rows,
        "aggregate_note": "~4.0 A10 GPU-hrs / 1,014 cached calls (~14.2 s/call avg, ~$4.28 est. total; per-call timestamps not stored in outputs/cache/*.json)",
    }


def main():
    reader = CachedReader(str(ROOT / "outputs" / "cache"), REV)
    error_recall = {}
    rupee_risk = {}
    all_rupee_events = []
    num_id_slips = {}

    for sp in INVOICE_SPLITS:
        em, rm, evs, slips = _score_split(sp, reader)
        error_recall[sp] = em
        num_id_slips[sp] = slips
        if rm is not None:
            rupee_risk[sp] = rm
            all_rupee_events.extend(evs)

    error_recall["cord_v2"] = _cord_from_saved()

    # Aggregate rupee totals across the 5 natural extraction splits (205 pages).
    agg_rupee = {}
    for g in GATES:
        agg_rupee[g] = {
            "grand_total_silent_abs_inr": round(sum(rupee_risk[s][g]["grand_total_silent_abs_inr"] for s in RUPEE_SPLITS), 2),
            "all_money_silent_abs_inr": round(sum(rupee_risk[s][g]["all_money_silent_abs_inr"] for s in RUPEE_SPLITS), 2),
            "grand_total_missing_accepted": sum(rupee_risk[s][g]["grand_total_missing_accepted"] for s in RUPEE_SPLITS),
            "all_money_missing_accepted": sum(rupee_risk[s][g]["all_money_missing_accepted"] for s in RUPEE_SPLITS),
        }

    # Top numeric errors caught by V-strict (parseable wrong amounts where B0 accepted and V-strict refused).
    caught_money = [e for e in all_rupee_events if e["abs_diff_inr"] is not None and not e["accepted"]["V-strict"]]
    caught_money.sort(key=lambda x: -x["abs_diff_inr"])
    top_caught = [
        {
            "split": e["split"],
            "doc": e["doc"],
            "field": e["field"],
            "truth_inr": e["truth_inr"],
            "pred_inr": e["pred_inr"],
            "abs_diff_inr": e["abs_diff_inr"],
            "b2_accepted": e["accepted"]["B2"],
        }
        for e in caught_money[:8]
    ]

    cpu_lat = _benchmark_cpu_latency(reader, "test_clean")
    gpu_lat = _gpu_timing_summary()

    out = {
        "label": "POST-FREEZE ZERO-GPU VALIDATION METRICS (replayed from outputs/cache; frozen tag untouched)",
        "error_recall_and_workload": error_recall,
        "v_strict_numeric_or_id_silent_errors": num_id_slips,
        "rupee_weighted_silent_error": {
            "note": "Sum of |pred - truth| in INR for accepted parseable money fields on natural extraction splits (dev, test_clean, test_degraded, hard, injection; 205 pages). Missing/null numeric predictions accepted are counted separately. Tampered splits (qr_edited, qr_forged, subtle_tamper) are excluded from INR error sums and evaluated on tamper refusal rate.",
            "by_split": rupee_risk,
            "aggregate_natural_splits": agg_rupee,
            "top_caught_errors": top_caught,
        },
        "latency_and_cost": {
            "verifier_cpu": cpu_lat,
            "gpu_a10_smoke": gpu_lat,
        },
    }
    dst = ROOT / "results" / "extra_metrics.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== ERROR RECALL & WORKLOAD (V-strict vs B2) ===")
    print(f"  {'Split':14s} {'Errs':>5s} {'B2 Rec%':>8s} {'Vs Rec%':>8s} {'Vs ClnAcc%':>11s} {'Vs RevPr%':>10s} {'Num/ID slip':>12s}")
    for sp in (*INVOICE_SPLITS, "cord_v2"):
        b2 = error_recall[sp]["B2"]
        vs = error_recall[sp]["V-strict"]
        b2r = f"{100*b2['error_recall']:.1f}%" if b2["error_recall"] is not None else "n/a"
        vsr = f"{100*vs['error_recall']:.1f}%" if vs["error_recall"] is not None else "n/a"
        vsc = f"{100*vs['clean_accept_rate']:.1f}%" if vs["clean_accept_rate"] is not None else "n/a"
        vsp = f"{100*vs['review_precision']:.1f}%" if vs["review_precision"] is not None else "n/a"
        slp = str(num_id_slips[sp]) if sp in num_id_slips else "1 (CORD)"
        print(f"  {sp:14s} {vs['total_errors']:5d} {b2r:>8s} {vsr:>8s} {vsc:>11s} {vsp:>10s} {slp:>12s}")

    print("\n=== AGGREGATE INR SILENT ERROR (205 natural invoice pages) ===")
    for g in GATES:
        r = agg_rupee[g]
        print(f"  {g:11s} grand_total=INR {r['grand_total_silent_abs_inr']:>12,.2f} (miss={r['grand_total_missing_accepted']}) | all_money=INR {r['all_money_silent_abs_inr']:>14,.2f} (miss={r['all_money_missing_accepted']})")

    print("\n=== TOP CAUGHT RUPEE ERRORS (V-strict blocked) ===")
    for e in top_caught[:5]:
        print(f"  {e['split']}/{e['doc']} {e['field']}: truth={e['truth_inr']:,.2f} pred={e['pred_inr']:,.2f} diff=INR {e['abs_diff_inr']:,.2f} (B2 accepted={e['b2_accepted']})")

    print("\n=== VERIFIER CPU LATENCY (test_clean, n=60) ===")
    for k in ("qr_decode_verify", "rules_localise_decide", "total_verifier_excl_resize", "r3_resize_085"):
        st = cpu_lat[k]
        print(f"  {k:28s} p50={st['p50_ms']:6.2f} ms  p95={st['p95_ms']:6.2f} ms  mean={st['mean_ms']:6.2f} ms")

    print("\n=== A10 GPU LATENCY & COST (modal_smoke.json, n=3) ===")
    for p in gpu_lat["pages"]:
        print(f"  {p['doc']}: R1={p['r1_sec']:.1f}s R2={p['r2_sec']:.1f}s R3={p['r3_sec']:.1f}s total={p['total_3call_sec']:.1f}s ({p['overhead_vs_r1_x']:.2f}x vs R1) | B0=${p['b0_est_usd']:.4f} vs VISTA=${p['vistadoc_est_usd']:.4f}")
    print(f"  mean: R1={gpu_lat['mean_r1_sec']:.1f}s -> 3-call={gpu_lat['mean_3call_sec']:.1f}s ({gpu_lat['mean_overhead_vs_r1_x']:.2f}x)")
    print(f"\nSaved -> {dst}")


if __name__ == "__main__":
    main()
