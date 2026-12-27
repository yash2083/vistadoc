import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import bootstrap_ci, score  # noqa: E402
from vista.checks import OPTIONAL, TAXES, run  # noqa: E402
from vista.decide import HEADER, NON_CRITICAL, canon, canon_line, decide  # noqa: E402
from vista.normalise import money, words_to_paise  # noqa: E402
from vista.pipeline import resized_copy  # noqa: E402
from vista.prompts import R1, R2, R3  # noqa: E402
from vista.qr import read_qr  # noqa: E402
from vista.reader import CachedReader, parse_json  # noqa: E402

GATES = ("B0", "B1", "B2", "B3", "V-strict", "V-balanced")
B3_CHECKS = {"K1", "K2", "K3", "K4", "K5", "K6", "K7"}
EXT_ADV_SPLITS = {"qr_forged", "subtle_tamper"}


def compute_security_audit(data_dir, reader, pub_key=None, as_of=None):
    """Count QR verification states and V-strict grand_total refusals (matches scripts/run_modal_ext.py)."""
    data_dir = Path(data_dir)
    qr_states = {}
    gt_refused = 0
    docs = 0
    for img_path in sorted(data_dir.glob("*.png")):
        if not img_path.with_suffix(".json").exists():
            continue
        docs += 1
        with tempfile.TemporaryDirectory() as tmp:
            r1 = parse_json(reader.ask(img_path, R1))
            words = reader.ask(img_path, R2)
            r3 = parse_json(reader.ask(resized_copy(img_path, tmp, 0.85), R3, key_path=img_path, key_tag="scale=0.85"))
        st, qr = read_qr(img_path, pub_key) if pub_key else ("NONE", {})
        qr_states[st] = qr_states.get(st, 0) + 1
        dec = decide(r1, r3, run(r1, words, as_of=as_of), qr=qr, strict=True)
        if not dec.get("grand_total", {}).get("accept", False):
            gt_refused += 1
    return {
        "docs": docs,
        "qr_states": qr_states,
        "grand_total_refused_by_v_strict": gt_refused,
        "grand_total_refused_pct": round(100 * gt_refused / docs, 1) if docs else 0,
    }


def _truth_fields(truth):
    fields = []
    for f in HEADER:
        if f in OPTIONAL and truth.get(f) is None:
            continue
        if f in TAXES and truth.get(f) is None:
            continue
        fields.append(f)
    for i in range(len(truth.get("line_items") or [])):
        fields.append(f"line_items.{i}")
    return fields


def _val(doc, f):
    if f.startswith("line_items."):
        i = int(f.split(".")[1])
        items = doc.get("line_items") or []
        return canon_line(items[i]) if i < len(items) else None
    return canon(f, doc.get(f))


def _is_missing(f, v):
    if v is None:
        return True
    if f.startswith("line_items."):
        return v[-1] is None
    return False


def _score_doc(doc_id, truth, r1, r3, words, qr, results):
    fields = _truth_fields(truth)
    v_strict = decide(r1, r3, results, qr=qr, strict=True)
    v_bal = decide(r1, r3, results, qr=qr, strict=False)
    out = {g: [] for g in GATES}

    for f in fields:
        tv = _val(truth, f)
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
            out[g].append({
                "doc": doc_id,
                "field": f,
                "accept": bool(acc),
                "correct": bool(correct),
                "critical": crit,
            })
    return out


def _summarise(gate_rows, n_boot=2000):
    summary = {}
    for g, rows in gate_rows.items():
        s = score(rows)
        lo, hi = bootstrap_ci(rows, "silent_per_1000", n=n_boot) if rows else (None, None)
        s["silent_per_1000_ci95"] = [lo, hi]
        summary[g] = s
    return summary


def evaluate_dir(data_dir, reader, pub_key=None, n_boot=2000, as_of=None):
    data_dir = Path(data_dir)
    all_rows = {g: [] for g in GATES}
    slices = {k: {g: [] for g in GATES} for k in ("with_words", "without_words", "with_qr", "without_qr")}
    parse_ok = 0
    docs = []

    for img_path in sorted(data_dir.glob("*.png")):
        truth_path = img_path.with_suffix(".json")
        if not truth_path.exists():
            continue
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        docs.append(img_path.stem)
        with tempfile.TemporaryDirectory() as tmp:
            r1 = parse_json(reader.ask(img_path, R1))
            words = reader.ask(img_path, R2)
            r3 = parse_json(reader.ask(resized_copy(img_path, tmp, 0.85), R3, key_path=img_path, key_tag="scale=0.85"))
        if r1:
            parse_ok += 1
        _, qr = read_qr(img_path, pub_key) if pub_key else ("NONE", {})
        results = run(r1, words, as_of=as_of)
        doc_rows = _score_doc(img_path.stem, truth, r1, r3, words, qr, results)

        w_slice = "with_words" if truth.get("words_line") else "without_words"
        q_slice = "with_qr" if truth.get("has_qr") else "without_qr"
        for g in GATES:
            all_rows[g].extend(doc_rows[g])
            slices[w_slice][g].extend(doc_rows[g])
            slices[q_slice][g].extend(doc_rows[g])

    report = {
        "data_dir": str(data_dir),
        "docs": len(docs),
        "r1_parse_rate": parse_ok / len(docs) if docs else 0.0,
        "overall": _summarise(all_rows, n_boot=n_boot),
        "slices": {k: _summarise(v, n_boot=n_boot) for k, v in slices.items() if any(v.values())},
    }
    if data_dir.name in EXT_ADV_SPLITS:
        report["security_audit"] = compute_security_audit(data_dir, reader, pub_key=pub_key, as_of=as_of)
        report["label"] = f"POST-FREEZE EXTENDED ADVERSARIAL SLICE ({data_dir.name})"
    return report


def evaluate_contamination(data_dir, reader):
    """Score R2 transcription on words_mismatch pages: faithful | contaminated | other_error."""
    data_dir = Path(data_dir)
    counts = {"faithful": 0, "contaminated": 0, "other_error": 0, "n": 0}
    details = []
    for img_path in sorted(data_dir.glob("*.png")):
        truth_path = img_path.with_suffix(".json")
        if not truth_path.exists():
            continue
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        r2 = reader.ask(img_path, R2)
        expected_words = words_to_paise(truth["words_line"])
        printed_digits = money(truth["grand_total"])
        try:
            got = words_to_paise(r2)
            label = "faithful" if got == expected_words else "contaminated" if got == printed_digits else "other_error"
        except ValueError:
            label = "other_error"
        counts[label] += 1
        counts["n"] += 1
        details.append({"doc": img_path.stem, "label": label, "r2": r2})
    n = counts["n"]
    counts["contamination_rate"] = counts["contaminated"] / n if n else 0.0
    counts["demote_words_witness"] = counts["contamination_rate"] > 0.10
    return {"summary": counts, "details": details}


def _print_table(title, summary):
    print(f"\n{title}")
    print(f"  {'Gate':11s} {'Fields':>6s} {'Cov%':>6s} {'Rev%':>6s} {'AccAcc%':>8s} {'Silent/1k':>10s} {'95% CI':>17s} {'STP%':>6s} {'BadSTP%':>8s}")
    for g in GATES:
        s = summary[g]
        lo, hi = s["silent_per_1000_ci95"]
        ci = f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "n/a"
        acc_acc = f"{100 * s['accepted_accuracy']:.2f}" if s["accepted_accuracy"] is not None else "n/a"
        bad_stp = f"{100 * s['bad_stp_rate']:.2f}" if s["bad_stp_rate"] is not None else "n/a"
        print(
            f"  {g:11s} {s['fields']:6d} {100 * s['coverage']:6.1f} {100 * s['review_share']:6.1f} "
            f"{acc_acc:>8s} {s['silent_per_1000']:10.2f} {ci:>17s} "
            f"{100 * s['stp_rate']:6.1f} {bad_stp:>8s}"
        )


def main():
    ap = argparse.ArgumentParser(description="Evaluate VISTA-Doc gates against baselines B0-B3")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--data-dir", default=None, help="Override directory (e.g., data/words_mismatch)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cached", action="store_true", help="Replay saved Patram outputs (no GPU)")
    mode.add_argument("--live", action="store_true", help="Call Patram live via scripts/run_patram.py")
    ap.add_argument("--cache-dir", default="outputs/cache")
    ap.add_argument("--revision", required=True, help="Model commit hash matching cache")
    ap.add_argument("--pub-key", default=None)
    ap.add_argument("--contamination", action="store_true", help="Run R2 contamination audit")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="results/eval.json")
    args = ap.parse_args()

    data_dir = Path(args.data_dir or f"data/{args.split}")
    pub_path = Path(args.pub_key) if args.pub_key else (data_dir / "qr_public_key.pem")
    pub_key = pub_path.read_bytes() if pub_path.exists() else None

    live_fn = None
    if args.live:
        from scripts.run_patram import make_live_reader
        live_fn = make_live_reader()

    reader = CachedReader(args.cache_dir, args.revision, live=live_fn)
    if args.contamination:
        report = evaluate_contamination(data_dir, reader)
        print(json.dumps(report["summary"], indent=2))
    else:
        report = evaluate_dir(data_dir, reader, pub_key=pub_key, n_boot=args.n_boot)
        print(f"Docs: {report['docs']} | R1 parse rate: {100 * report['r1_parse_rate']:.1f}% | Live calls: {reader.calls}")
        _print_table(f"Overall ({data_dir})", report["overall"])
        for name, s in report["slices"].items():
            if s["B0"]["docs"] > 0:
                _print_table(f"Slice: {name} ({s['B0']['docs']} docs)", s)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
