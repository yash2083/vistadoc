"""Single reproducible offline evaluation entrypoint for VISTA-Doc.

Replays all saved Patram 1.5 outputs from `outputs/cache/` (zero GPU), checks
results against committed `results/*.json`, preserves `security_audit` on
`qr_forged` and `subtle_tamper`, and prints one unified summary table.

Usage:
  python run_eval.py                # verify all reproducible splits and print one table
  python run_eval.py --write        # also rewrite results/*.json from cache
  python run_eval.py --n-boot 200   # faster CIs for quick local checks
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.evaluate import evaluate_contamination, evaluate_dir  # noqa: E402
from eval.evaluate_cord import evaluate_cord  # noqa: E402
from eval.evaluate_divya52 import evaluate_divya52  # noqa: E402
from eval.faults import run_faults  # noqa: E402
from vista.reader import CachedReader  # noqa: E402

REV = "02bef1fe7f87ee19288aacca852a7314567e3d96"
DEV_SPLIT = ("dev", "dev (tuning)", "dev_eval.json")
FROZEN_TEST_SPLITS = (
    ("test_clean", "frozen test", "test_clean_eval.json"),
    ("test_degraded", "frozen test", "test_degraded_eval.json"),
    ("hard", "frozen test", "hard_eval.json"),
    ("qr_edited", "frozen test", "qr_edited_eval.json"),
    ("injection", "frozen test", "injection_eval.json"),
)
POST_FREEZE_SPLITS = (
    ("qr_forged", "post-freeze adv", "qr_forged_eval.json"),
    ("subtle_tamper", "post-freeze adv", "subtle_tamper_eval.json"),
)


def _matches_saved(rep: dict, saved: dict) -> bool:
    if rep.get("docs") != saved.get("docs"):
        return False
    for g in ("B0", "B2", "B3", "V-strict", "V-balanced"):
        if g not in rep["overall"] or g not in saved["overall"]:
            continue
        r, s = rep["overall"][g], saved["overall"][g]
        if r["fields"] != s["fields"]:
            return False
        if abs(r["silent_per_1000"] - s["silent_per_1000"]) > 1e-6:
            return False
        if abs(r["coverage"] - s["coverage"]) > 1e-6:
            return False
    if "security_audit" in saved and rep.get("security_audit") != saved.get("security_audit"):
        return False
    return True


def _row(name: str, group: str, rep: dict, status: str) -> str:
    o = rep["overall"]
    vs = o["V-strict"]
    b0 = o["B0"]
    b2 = o["B2"]
    b3 = o["B3"]
    acc = f"{100 * vs['accepted_accuracy']:.2f}%" if vs["accepted_accuracy"] is not None else "n/a"
    bs = f"{100 * vs['bad_stp_rate']:.1f}%" if vs["bad_stp_rate"] is not None else "n/a"
    return (
        f"  {name:14s} {group:15s} {rep['docs']:4d} {vs['fields']:6d} "
        f"{b0['silent_per_1000']:7.2f} {b2['silent_per_1000']:7.2f} {b3['silent_per_1000']:7.2f} "
        f"{vs['silent_per_1000']:8.2f} {100 * vs['coverage']:5.1f}% {acc:>7s} {bs:>6s}  {status}"
    )


def _load_truths(data_dir: Path):
    pairs = []
    for p in sorted(data_dir.glob("*.json")):
        if p.name == "manifest.json":
            continue
        t = json.loads(p.read_text(encoding="utf-8"))
        pairs.append((t, t.get("words_line")))
    return pairs


def main():
    ap = argparse.ArgumentParser(description="Run all offline VISTA-Doc evaluations and print one unified table")
    ap.add_argument("--cache-dir", default=str(ROOT / "outputs" / "cache"))
    ap.add_argument("--revision", default=REV)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--write", action="store_true", help="Write recomputed JSON outputs into results/")
    args = ap.parse_args()

    reader = CachedReader(args.cache_dir, args.revision)
    results_dir = ROOT / "results"
    drift = False
    lines = []
    frozen_docs = 0
    frozen_fields = 0

    for name, group, fname in (DEV_SPLIT, *FROZEN_TEST_SPLITS, *POST_FREEZE_SPLITS):
        dpath = ROOT / "data" / name
        pub_path = dpath / "qr_public_key.pem"
        pub = pub_path.read_bytes() if pub_path.exists() else None
        rep = evaluate_dir(dpath, reader, pub_key=pub, n_boot=args.n_boot)
        saved_p = results_dir / fname
        if args.write:
            saved_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            status = "WROTE"
        elif saved_p.exists():
            ok = _matches_saved(rep, json.loads(saved_p.read_text(encoding="utf-8")))
            status = "MATCH" if ok else "DIFF"
            drift = drift or (not ok)
        else:
            status = "NEW"
        if "security_audit" in rep:
            sa = rep["security_audit"]
            status += f" (refused {sa['grand_total_refused_by_v_strict']}/{sa['docs']})"
        lines.append(_row(name, group, rep, status))
        if group == "frozen test":
            frozen_docs += rep["docs"]
            frozen_fields += rep["overall"]["V-strict"]["fields"]

    # External benchmarks: re-score from cache when raw public images exist locally, else show saved summary.
    for name, group, img_rel, meta_rel, fname, fn, prep_cmd in (
        ("cord_v2", "real receipts", "outputs/tmp/cord_v2", "data/cord_v2", "cord_v2_eval.json", evaluate_cord, "data/prepare_cord.py"),
        ("divya52", "3rd-party GST", "outputs/tmp/divya52", "data/divya52", "divya52_eval.json", evaluate_divya52, "data/prepare_divya52.py"),
    ):
        img_dir = ROOT / img_rel
        saved_p = results_dir / fname
        if img_dir.exists() and any(img_dir.iterdir()):
            rep = fn(img_dir, ROOT / meta_rel, reader, n_boot=args.n_boot)
            if args.write:
                saved_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
                status = "WROTE"
            elif saved_p.exists():
                ok = _matches_saved(rep, json.loads(saved_p.read_text(encoding="utf-8")))
                status = "MATCH" if ok else "DIFF"
                drift = drift or (not ok)
            else:
                status = "NEW"
            lines.append(_row(name, group, rep, status))
        elif saved_p.exists():
            rep = json.loads(saved_p.read_text(encoding="utf-8"))
            lines.append(_row(name, group, rep, f"SAVED (run {prep_cmd} to re-score)"))

    print(f"VISTA-Doc unified offline evaluation | revision={args.revision[:10]} | cache={args.cache_dir}")
    print(
        f"\n  {'Split':14s} {'Group':15s} {'Docs':>4s} {'Fields':>6s} "
        f"{'B0':>7s} {'B2':>7s} {'B3':>7s} {'V-strict':>8s} {'Cov%':>6s} {'AccAcc':>7s} {'BadSTP':>6s}  Status"
    )
    print("  " + "-" * 118)
    for ln in lines:
        print(ln)
    print(f"\n  Frozen test subtotal (excluding dev): {frozen_docs} docs / {frozen_fields:,} fields (+ 30 words_mismatch R2-only = {frozen_docs + 30} frozen pages)")

    # Audits: words contamination + deterministic fault matrix.
    cont = evaluate_contamination(ROOT / "data" / "words_mismatch", reader)
    cs = cont["summary"]
    cont_saved_p = results_dir / "contamination.json"
    cont_ok = cont_saved_p.exists() and cs == json.loads(cont_saved_p.read_text(encoding="utf-8"))["summary"]
    if args.write:
        cont_saved_p.write_text(json.dumps(cont, indent=2), encoding="utf-8")
        cont_st = "WROTE"
    else:
        cont_st = "MATCH" if cont_ok else "DIFF"
        drift = drift or (not cont_ok)
    print(
        f"  words_mismatch audit: faithful={cs['faithful']}/{cs['n']} contaminated={cs['contaminated']}/{cs['n']} "
        f"other_error={cs['other_error']}/{cs['n']}  [{cont_st}]"
    )

    faults = run_faults(_load_truths(ROOT / "data" / "test_clean"))
    fault_saved_p = results_dir / "faults_test.json"
    fault_ok = fault_saved_p.exists() and faults == json.loads(fault_saved_p.read_text(encoding="utf-8"))
    if args.write:
        fault_saved_p.write_text(json.dumps(faults, indent=2), encoding="utf-8")
        fault_st = "WROTE"
    else:
        fault_st = "MATCH" if fault_ok else "DIFF"
        drift = drift or (not fault_ok)
    summary_faults = ", ".join(f"{k}={v['caught']}/{v['n']}" for k, v in faults.items())
    print(f"  faults_test (test_clean truth, 0 GPU): {summary_faults}  [{fault_st}]")

    fc_p = results_dir / "failure_correlation.json"
    if fc_p.exists():
        fc = json.loads(fc_p.read_text(encoding="utf-8"))
        print(
            f"  failure_correlation (saved, dev_excluded={fc.get('dev_excluded', False)}): "
            f"{fc['total_r1_r3_agreed_wrong_fields']}/{fc['total_r1_wrong_fields']} "
            f"({100 * fc['overall_p_r3_agrees_on_wrong']:.1f}%)"
        )

    print("\nNote: Run on any new or altered page with: python -m vista.pipeline <image_or_pdf> --live")
    if drift:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
