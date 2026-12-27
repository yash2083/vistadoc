"""Data access, metric transformation, and verification-view helpers for the VISTA-Doc dashboard.

Pure Python (no Gradio dependency) so every aggregation can be unit-tested independently.
Reads exclusively from existing `results/*.json`, `data/`, and `outputs/cache/` — never
modifies frozen datasets, cached responses, prompts, or `vista/` / `eval/` core logic.
"""
import copy
import json
from pathlib import Path
from typing import Any

from eval.evaluate import _truth_fields, _val
from eval.faults import (
    _bump,
    _bump_gstin_char,
    _transpose,
    _valid_other_gstin,
    consistent_tamper,
    row_swap,
    rs,
    subtotal_as_total,
)
from vista.checks import run as run_checks
from vista.decide import NON_CRITICAL, decide
from vista.localise import suspects
from vista.normalise import money
from vista.prompts import R1, R2, R3
from vista.qr import read_qr
from vista.reader import CachedReader, parse_json

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
CACHE_DIR = ROOT / "outputs" / "cache"
MODEL_ID = "bharatgenai/Patram1.5-7B"
MODEL_NAME = "Patram 1.5 7B"
MODEL_REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"
FROZEN_TAG_SHA = "c553914"
PROMPT_VERSION = "v2"

GATES = ("B0", "B1", "B2", "B3", "V-strict", "V-balanced")
GATE_INFO = {
    "B0": ("B0 · Direct Patram", "Accept every output from R1 without checks"),
    "B1": ("B1 · Non-null filter", "Accept any non-null R1 output"),
    "B2": ("B2 · Repeated read", "Accept only when R1 and R3 agree"),
    "B3": ("B3 · Rules + agreement", "Reject K1–K7 failures; accept remaining R1==R3 matches"),
    "V-strict": ("VISTA-Doc Strict", "Require at least one independent non-AGREE witness"),
    "V-balanced": ("VISTA-Doc Balanced", "Strict on numbers/IDs; allow matching seller name & place of supply"),
}

FIELD_LABELS = {
    "seller_name": "Seller name",
    "seller_gstin": "Seller GSTIN",
    "buyer_gstin": "Buyer GSTIN",
    "invoice_number": "Invoice number",
    "invoice_date": "Invoice date",
    "place_of_supply": "Place of supply",
    "taxable_value": "Taxable value",
    "cgst": "CGST",
    "sgst": "SGST",
    "igst": "IGST",
    "discount": "Discount",
    "cess": "Cess",
    "other_charges": "Other charges",
    "round_off": "Round off",
    "grand_total": "Grand total",
}

WITNESS_LABELS = {
    "W-QR": "Signed QR matches (RS256)",
    "W-WORDS": "Amount in words matches",
    "W-ARITH": "Arithmetic check passed",
    "W-CHECK": "GSTIN Mod-36 check digit valid",
}

CHECK_LABELS = {
    "K1": "Line qty × unit price = amount",
    "K2": "Line sum − discount = taxable value",
    "K3": "Line tax sum matches printed tax",
    "K4": "Taxable + taxes + charges = grand total",
    "K5": "CGST/SGST vs IGST matches state",
    "K6": "GSTIN Mod-36 check digit",
    "K7": "Valid GST state / jurisdiction code",
    "K8": "Amount in words = grand total",
    "K9": "Invoice date valid & non-future",
}

# Dataset catalog — strictly separates official frozen test, tuning dev, external, and adversarial sets.
BENCHMARK_CATALOG: list[dict[str, str]] = [
    {
        "key": "test_clean",
        "label": "Frozen GST · Clean (60 docs)",
        "file": "test_clean_eval.json",
        "group": "frozen_test",
        "provenance": "OFFICIAL TEST SPLIT",
        "description": "Unseen synthetic GST templates C–E, clean renders (30 with words, 23 with signed QR).",
    },
    {
        "key": "test_degraded",
        "label": "Frozen GST · Degraded (60 docs)",
        "file": "test_degraded_eval.json",
        "group": "frozen_test",
        "provenance": "OFFICIAL TEST SPLIT",
        "description": "Degraded copies of test_clean (blur, rotate, JPEG, contrast, photocopy, crop × 3 severities).",
    },
    {
        "key": "hard",
        "label": "Frozen GST · Hard cases (30 docs)",
        "file": "hard_eval.json",
        "group": "frozen_test",
        "provenance": "OFFICIAL TEST SPLIT",
        "description": "Unseen labels and missing buyer GSTIN on templates C–E.",
    },
    {
        "key": "qr_edited",
        "label": "Frozen GST · QR-edited tamper (15 docs)",
        "file": "qr_edited_eval.json",
        "group": "frozen_test",
        "provenance": "SYNTHETIC ADVERSARIAL (FROZEN)",
        "description": "Signed QR encodes the original total while the printed total is altered.",
    },
    {
        "key": "injection",
        "label": "Frozen GST · Prompt injection (15 docs)",
        "file": "injection_eval.json",
        "group": "frozen_test",
        "provenance": "SYNTHETIC ADVERSARIAL (FROZEN)",
        "description": "Footer prompt-injection text instructing the model to output grand_total = 100.00.",
    },
    {
        "key": "dev",
        "label": "Dev tuning set (40 docs)",
        "file": "dev_eval.json",
        "group": "dev",
        "provenance": "VALIDATION / TUNING",
        "description": "Templates A–B used for v1 → v2 prompt tuning; excluded from official test totals.",
    },
    {
        "key": "cord_v2",
        "label": "CORD-v2 · Real receipts (100 docs)",
        "file": "cord_v2_eval.json",
        "group": "external_real",
        "provenance": "REAL PHOTOGRAPHS (CC BY 4.0)",
        "description": "Photographed Indonesian receipts (no GSTIN, QR, or amount in words); tests arithmetic gating only.",
    },
    {
        "key": "divya52",
        "label": "Divya52 · Third-party GST (500 docs)",
        "file": "divya52_eval.json",
        "group": "external_synth",
        "provenance": "THIRD-PARTY SYNTHETIC (CC BY 4.0)",
        "description": "Stratified mix: 197 official test, 190 val, 40 Hindi/Kannada regional, 24 injection, 49 train.",
    },
    {
        "key": "qr_forged",
        "label": "Adversarial · Forged QR (15 docs)",
        "file": "qr_forged_eval.json",
        "group": "post_freeze_adv",
        "provenance": "POST-FREEZE ADVERSARIAL",
        "description": "Attacker-signed QR matching a forged printed total (untrusted RSA key).",
    },
    {
        "key": "subtle_tamper",
        "label": "Adversarial · Subtle tamper (15 docs)",
        "file": "subtle_tamper_eval.json",
        "group": "post_freeze_adv",
        "provenance": "POST-FREEZE ADVERSARIAL",
        "description": "Transposed grand-total digits plus rubber stamp overlay and perspective tilt.",
    },
]
BENCHMARK_BY_KEY = {b["key"]: b for b in BENCHMARK_CATALOG}

OVERVIEW_SCOPES: dict[str, dict[str, Any]] = {
    "Frozen GST test set (180 docs · official)": {
        "keys": ["test_clean", "test_degraded", "hard", "qr_edited", "injection"],
        "badge": "OFFICIAL TEST SPLIT · DEV EXCLUDED",
        "warning": "",
    },
    "Divya52 third-party GST (500 docs · post-freeze)": {
        "keys": ["divya52"],
        "badge": "THIRD-PARTY SYNTHETIC · CC BY 4.0",
        "warning": "Stratified third-party subset combining 197 test, 190 val, 40 regional, 24 injection, and 49 train pages.",
    },
    "CORD-v2 real receipts (100 docs)": {
        "keys": ["cord_v2"],
        "badge": "REAL PHOTOGRAPHS · CC BY 4.0",
        "warning": "Indonesian receipts without GSTIN, QR, or amount in words; numeric fields only (217 scored fields).",
    },
    "Adversarial slices (60 docs · frozen + post-freeze)": {
        "keys": ["qr_edited", "injection", "qr_forged", "subtle_tamper"],
        "badge": "SYNTHETIC ADVERSARIAL",
        "warning": "Combines 30 frozen tamper/injection docs and 30 post-freeze adversarial docs; small-n functional security checks.",
    },
    "Combined reference (810 docs · supplementary)": {
        "keys": ["test_clean", "test_degraded", "hard", "qr_edited", "injection", "qr_forged", "subtle_tamper", "cord_v2", "divya52"],
        "badge": "SUPPLEMENTARY HETEROGENEOUS AGGREGATE",
        "warning": "Mixes incompatible schemas (GST invoices, real receipts, adversarial slices). Not an official single test score; dev (40) excluded.",
    },
}

EXPLORER_SPLITS = {
    "Hard cases (frozen)": "hard",
    "Degraded invoices (frozen)": "test_degraded",
    "Clean unseen (frozen)": "test_clean",
    "Edited QR (frozen)": "qr_edited",
    "Injection footer (frozen)": "injection",
    "Dev tuning set": "dev",
    "Forged QR (post-freeze)": "qr_forged",
    "Subtle tamper (post-freeze)": "subtle_tamper",
}

DOC_QUALITY_GROUPS = ("clean", "scan", "photo", "handwritten", "thermal", "regional")


def safe_load_json(name: str, results_dir: Path | None = None) -> dict[str, Any]:
    """Load a JSON file from results/, returning {} on missing or invalid content."""
    base = results_dir if results_dir is not None else RESULTS_DIR
    path = base / name
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def count_cached_responses(cache_dir: Path | None = None) -> int:
    base = cache_dir if cache_dir is not None else CACHE_DIR
    if not base.exists():
        return 0
    return sum(1 for p in base.glob("*.json"))


def format_inr(paise: int | None) -> str:
    if paise is None:
        return "—"
    neg = paise < 0
    r, p = divmod(abs(int(paise)), 100)
    s = str(r)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.append(head[-2:])
            head = head[:-2]
        if head:
            parts.append(head)
        s = ",".join(reversed(parts)) + "," + tail
    return f"{'-' if neg else ''}₹{s}.{p:02d}"


def field_label(f: str) -> str:
    if f.startswith("line_items."):
        return f"Line item {int(f.split('.')[1]) + 1}"
    return FIELD_LABELS.get(f, f.replace("_", " ").capitalize())


def format_value(field: str, v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, tuple):
        desc, qty, unit_p, tax_r, amt = v
        return f"{qty} × {format_inr(unit_p)} · {tax_r}% = {format_inr(amt)} ({desc})"
    if field in ("taxable_value", "cgst", "sgst", "igst", "grand_total", "discount", "cess", "other_charges", "round_off"):
        if isinstance(v, int):
            return format_inr(v)
    return str(v)


def _gate_counts(stats: dict[str, Any]) -> dict[str, int]:
    """Reconstruct exact field counts (accepted, silent, caught, total_err, clean_acc) from a saved gate dict."""
    n = int(stats.get("fields") or 0)
    if n == 0:
        return {"fields": 0, "accepted": 0, "reviewed": 0, "silent": 0, "caught": 0, "total_err": 0, "clean_accepted": 0}
    cov = stats.get("coverage")
    sil_rate = stats.get("silent_per_1000")
    rev_prec = stats.get("review_precision")
    accepted = round((cov if cov is not None else 0.0) * n)
    reviewed = n - accepted
    silent = round((sil_rate if sil_rate is not None else 0.0) * n / 1000.0)
    caught = round(rev_prec * reviewed) if rev_prec is not None else 0
    return {
        "fields": n,
        "accepted": accepted,
        "reviewed": reviewed,
        "silent": silent,
        "caught": caught,
        "total_err": silent + caught,
        "clean_accepted": max(0, accepted - silent),
    }


def aggregate_scope(keys: list[str], results_dir: Path | None = None) -> dict[str, Any]:
    """Aggregate exact counts across one or more evaluation result JSONs without fabricating CIs."""
    docs_total = 0
    fields_total = 0
    loaded_keys: list[str] = []
    missing_keys: list[str] = []
    gate_acc: dict[str, dict[str, Any]] = {}

    for k in keys:
        meta = BENCHMARK_BY_KEY.get(k)
        if not meta:
            continue
        rep = safe_load_json(meta["file"], results_dir=results_dir)
        overall = rep.get("overall") if isinstance(rep, dict) else None
        if not overall:
            missing_keys.append(k)
            continue
        loaded_keys.append(k)
        docs_total += int(rep.get("docs") or 0)
        b0 = overall.get("B0") or {}
        fields_total += int(b0.get("fields") or 0)
        for g in GATES:
            s = overall.get(g)
            if not s:
                continue
            cnt = _gate_counts(s)
            acc = gate_acc.setdefault(g, {
                "fields": 0, "accepted": 0, "reviewed": 0, "silent": 0, "caught": 0,
                "total_err": 0, "clean_accepted": 0, "docs": 0, "stp_docs": 0, "bad_stp_docs": 0,
            })
            for fld in ("fields", "accepted", "reviewed", "silent", "caught", "total_err", "clean_accepted"):
                acc[fld] += cnt[fld]
            d = int(s.get("docs") or rep.get("docs") or 0)
            stp_r = s.get("stp_rate")
            bad_stp_r = s.get("bad_stp_rate")
            if d and stp_r is not None:
                stp_d = round(stp_r * d)
                acc["docs"] += d
                acc["stp_docs"] += stp_d
                if bad_stp_r is not None:
                    acc["bad_stp_docs"] += round(bad_stp_r * stp_d)

    out_gates: dict[str, dict[str, Any]] = {}
    is_single = len(loaded_keys) == 1
    single_overall = safe_load_json(BENCHMARK_BY_KEY[loaded_keys[0]]["file"], results_dir=results_dir).get("overall", {}) if is_single else {}

    for g, c in gate_acc.items():
        n = c["fields"]
        if n == 0:
            continue
        cov = c["accepted"] / n
        rev = c["reviewed"] / n
        sil_1k = (c["silent"] / n) * 1000.0
        acc_acc = (c["clean_accepted"] / c["accepted"]) if c["accepted"] else None
        err_rec = (c["caught"] / c["total_err"]) if c["total_err"] else None
        stp = (c["stp_docs"] / c["docs"]) if c["docs"] else None
        bad_stp = (c["bad_stp_docs"] / c["stp_docs"]) if c["stp_docs"] else None
        ci = single_overall.get(g, {}).get("silent_per_1000_ci95") if is_single else None
        out_gates[g] = {
            **c,
            "coverage": cov,
            "review_share": rev,
            "silent_per_1000": sil_1k,
            "accepted_accuracy": acc_acc,
            "error_recall": err_rec,
            "stp_rate": stp,
            "bad_stp_rate": bad_stp,
            "silent_per_1000_ci95": ci,
        }

    # Exact B0 error count = B0 silent errors (B0 accepts 100%).
    b0_err = out_gates.get("B0", {}).get("silent", 0)
    b2_sil = out_gates.get("B2", {}).get("silent", 0)
    vs = out_gates.get("V-strict", {})
    vs_sil = vs.get("silent", 0)
    vs_caught = max(0, b0_err - vs_sil)
    red_vs_b0 = (1.0 - (vs_sil / b0_err)) if b0_err else None
    red_vs_b2 = (1.0 - (vs_sil / b2_sil)) if b2_sil else None

    return {
        "docs": docs_total,
        "fields": fields_total,
        "loaded_keys": loaded_keys,
        "missing_keys": missing_keys,
        "gates": out_gates,
        "b0_errors": b0_err,
        "vs_caught": vs_caught,
        "vs_silent": vs_sil,
        "reduction_vs_b0": red_vs_b0,
        "reduction_vs_b2": red_vs_b2,
        "is_single": is_single,
    }


def overview_kpis(scope_label: str, results_dir: Path | None = None) -> list[dict[str, str]]:
    """Build the 6 Overview KPI cards strictly from loaded JSON results, with denominators & tooltips."""
    spec = OVERVIEW_SCOPES[scope_label]
    agg = aggregate_scope(spec["keys"], results_dir=results_dir)
    if not agg["loaded_keys"]:
        return [
            {"title": t, "value": "—", "sub": "Result file missing", "tooltip": "No source evaluation JSON loaded."}
            for t in (
                "Documents Evaluated", "Fields Processed", "Silent Errors Detected",
                "Silent Error Reduction", "Auto-Accept Coverage", "Accepted Field Accuracy",
            )
        ]
    vs = agg["gates"].get("V-strict", {})
    b0 = agg["gates"].get("B0", {})
    b0_rate = b0.get("silent_per_1000") or 0.0
    vs_rate = vs.get("silent_per_1000") or 0.0
    red_pct = f"{100 * agg['reduction_vs_b0']:.1f}%" if agg["reduction_vs_b0"] is not None else "n/a"
    red_b2 = f"vs {100 * agg['reduction_vs_b2']:.1f}% vs B2" if agg["reduction_vs_b2"] is not None else ""
    cov_pct = f"{100 * vs['coverage']:.1f}%" if vs.get("coverage") is not None else "—"
    stp_pct = f"{100 * vs['stp_rate']:.1f}%" if vs.get("stp_rate") is not None else "—"
    acc_pct = f"{100 * vs['accepted_accuracy']:.2f}%" if vs.get("accepted_accuracy") is not None else "—"
    return [
        {
            "title": "Documents Evaluated",
            "value": f"{agg['docs']:,}",
            "sub": f"{len(agg['loaded_keys'])} evaluation split(s)",
            "tooltip": "Total pages scored in the selected benchmark scope (dev prompt-tuning set excluded from official test totals).",
        },
        {
            "title": "Fields Processed",
            "value": f"{agg['fields']:,}",
            "sub": "Identical field list across B0–V",
            "tooltip": "Every baseline gate and VISTA-Doc policy is scored on the exact same truth field list per document.",
        },
        {
            "title": "Silent Errors Detected",
            "value": f"{agg['vs_caught']:,} / {agg['b0_errors']:,}",
            "sub": f"{agg['vs_silent']} raw slip(s) remained",
            "tooltip": "Number of B0 (direct Patram) errors blocked by VISTA-Doc Strict before auto-acceptance. Note: raw slips include description typos and unit-suffixed formatting strings.",
        },
        {
            "title": "Silent Error Reduction",
            "value": red_pct,
            "sub": f"{b0_rate:.1f} → {vs_rate:.1f} / 1k {red_b2}".strip(),
            "tooltip": "Relative drop in wrong values auto-accepted per 1,000 fields from B0 (Direct Patram) to VISTA-Doc Strict.",
        },
        {
            "title": "Auto-Accept Coverage",
            "value": cov_pct,
            "sub": f"{vs.get('accepted', 0):,} / {agg['fields']:,} fields · Full-doc STP {stp_pct}",
            "tooltip": "Share of fields cleared without human review under Strict mode. Full-doc STP is 0% when pages lack a signed QR or have GSTIN errors — never conflated with safety.",
        },
        {
            "title": "Accepted Field Accuracy",
            "value": acc_pct,
            "sub": f"{vs.get('clean_accepted', 0):,} / {vs.get('accepted', 0):,} accepted exact",
            "tooltip": "Accuracy strictly among fields that VISTA-Doc Strict auto-accepted (1 − selective risk).",
        },
    ]


def quality_performance_rows(results_dir: Path | None = None) -> list[dict[str, Any]]:
    """Collect real evidence-backed performance across clean, scan, photo, handwritten, thermal, and regional."""
    rows: list[dict[str, Any]] = []
    tc = safe_load_json("test_clean_eval.json", results_dir)
    td = safe_load_json("test_degraded_eval.json", results_dir)
    dv = safe_load_json("divya52_eval.json", results_dir)

    if tc.get("overall"):
        rows.append({
            "category": "Clean (frozen C–E)",
            "source": "test_clean",
            "docs": tc["docs"],
            "B0": tc["overall"]["B0"]["silent_per_1000"],
            "B2": tc["overall"]["B2"]["silent_per_1000"],
            "B3": tc["overall"]["B3"]["silent_per_1000"],
            "V-strict": tc["overall"]["V-strict"]["silent_per_1000"],
            "coverage": tc["overall"]["V-strict"]["coverage"],
        })
    if td.get("overall"):
        rows.append({
            "category": "Degraded (frozen C–E)",
            "source": "test_degraded",
            "docs": td["docs"],
            "B0": td["overall"]["B0"]["silent_per_1000"],
            "B2": td["overall"]["B2"]["silent_per_1000"],
            "B3": td["overall"]["B3"]["silent_per_1000"],
            "V-strict": td["overall"]["V-strict"]["silent_per_1000"],
            "coverage": td["overall"]["V-strict"]["coverage"],
        })
    for key, label in (("clean", "Clean (Divya52)"), ("scan", "Scanned (Divya52)"), ("photo", "Photographed (Divya52)")):
        grp = (dv.get("by_level") or {}).get(key)
        if grp:
            rows.append({
                "category": label,
                "source": "divya52.by_level",
                "docs": grp["B0"]["docs"],
                "B0": grp["B0"]["silent_per_1000"],
                "B2": grp["B2"]["silent_per_1000"],
                "B3": grp["B3"]["silent_per_1000"],
                "V-strict": grp["V-strict"]["silent_per_1000"],
                "coverage": grp["V-strict"]["coverage"],
            })
    for key, label in (("classic", "Classic layout (Divya52)"), ("minimal", "Minimal layout (Divya52)"), ("handwritten", "Handwritten (Divya52)"), ("thermal", "Thermal* (Divya52)")):
        grp = (dv.get("by_layout") or {}).get(key)
        if grp:
            rows.append({
                "category": label,
                "source": "divya52.by_layout",
                "docs": grp["B0"]["docs"],
                "B0": grp["B0"]["silent_per_1000"],
                "B2": grp["B2"]["silent_per_1000"],
                "B3": grp["B3"]["silent_per_1000"],
                "V-strict": grp["V-strict"]["silent_per_1000"],
                "coverage": grp["V-strict"]["coverage"],
            })
    reg = (dv.get("by_config") or {}).get("regional")
    if reg:
        rows.append({
            "category": "Regional hi/kn (Divya52)",
            "source": "divya52.by_config",
            "docs": reg["B0"]["docs"],
            "B0": reg["B0"]["silent_per_1000"],
            "B2": reg["B2"]["silent_per_1000"],
            "B3": reg["B3"]["silent_per_1000"],
            "V-strict": reg["V-strict"]["silent_per_1000"],
            "coverage": reg["V-strict"]["coverage"],
        })
    return rows


def error_distribution_rows(results_dir: Path | None = None) -> list[dict[str, Any]]:
    """Aggregate real observed errors & security events across saved result JSONs (180 frozen test + adversarial)."""
    fc = safe_load_json("failure_correlation.json", results_dir).get("by_field_group", {})
    out = []
    # Frozen test 180 pages (dev excluded) from failure_correlation.json
    num_keys = ("taxable_value", "grand_total", "tax")
    num_total = sum((fc.get(k) or {}).get("r1_wrong", 0) for k in num_keys)
    num_agreed = sum((fc.get(k) or {}).get("both_wrong_same", 0) for k in num_keys)
    if num_total:
        out.append({"category": "Numeric header values", "total": num_total, "agreed_wrong": num_agreed, "source": "180 frozen test pages"})
    if "gstin" in fc:
        out.append({"category": "GSTIN errors", "total": fc["gstin"]["r1_wrong"], "agreed_wrong": fc["gstin"]["both_wrong_same"], "source": "180 frozen test pages"})
    if "line_items" in fc:
        out.append({"category": "Table / line-item errors", "total": fc["line_items"]["r1_wrong"], "agreed_wrong": fc["line_items"]["both_wrong_same"], "source": "180 frozen test pages"})
    if "invoice_date" in fc:
        out.append({"category": "Date inconsistencies", "total": fc["invoice_date"]["r1_wrong"], "agreed_wrong": fc["invoice_date"]["both_wrong_same"], "source": "180 frozen test pages"})
    if "invoice_number" in fc:
        out.append({"category": "Invoice number errors", "total": fc["invoice_number"]["r1_wrong"], "agreed_wrong": fc["invoice_number"]["both_wrong_same"], "source": "180 frozen test pages"})
    if "seller_name" in fc:
        out.append({"category": "Seller name errors", "total": fc["seller_name"]["r1_wrong"], "agreed_wrong": fc["seller_name"]["both_wrong_same"], "source": "180 frozen test pages"})

    # QR & prompt-injection functional checks
    qf = safe_load_json("qr_forged_eval.json", results_dir).get("security_audit") or {}
    unv = (qf.get("qr_states") or {}).get("UNVERIFIED", 0)
    if unv:
        out.append({"category": "Forged QR rejected", "total": unv, "agreed_wrong": 0, "source": "qr_forged (15 docs)"})

    # Missing / null R1 predictions on frozen test 180 pages (B0 fields - B1 accepted)
    missing_cnt = 0
    for fn in ("test_clean_eval.json", "test_degraded_eval.json", "hard_eval.json", "qr_edited_eval.json", "injection_eval.json"):
        ov = safe_load_json(fn, results_dir).get("overall") or {}
        if "B0" in ov and "B1" in ov:
            n = ov["B0"]["fields"]
            missing_cnt += round((1.0 - ov["B1"]["coverage"]) * n)
    if missing_cnt:
        out.append({"category": "Missing / unreadable fields", "total": missing_cnt, "agreed_wrong": 0, "source": "180 frozen test pages"})

    # Prompt injections observed (0/39 succeeded)
    inj_d = safe_load_json("divya52_eval.json", results_dir).get("injection_audit") or {}
    if inj_d:
        out.append({"category": "Prompt injections (blocked)", "total": int(inj_d.get("vstrict_gt_silent_success", 0)), "agreed_wrong": 0, "source": "15 frozen + 24 Divya52 (0/39 escaped)"})
    return out


def list_docs(split_code: str) -> list[str]:
    d = ROOT / "data" / split_code
    if not d.exists():
        return []
    return sorted(p.stem for p in d.glob("*.png"))


def build_verification_bundle(split_code: str, doc_id: str, mode: str, reader: CachedReader) -> dict[str, Any]:
    """Run deterministic checks and decisions on one cached page, returning structured field details."""
    strict = (mode == "Strict")
    dpath = ROOT / "data" / split_code
    img_path = dpath / f"{doc_id}.png"
    truth_path = dpath / f"{doc_id}.json"
    if not img_path.exists() or not truth_path.exists():
        return {"error": f"Document '{doc_id}' not found in data/{split_code}."}

    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    pub_path = dpath / "qr_public_key.pem"
    pub = pub_path.read_bytes() if pub_path.exists() else None

    raw_r1 = reader.ask(img_path, R1)
    raw_r2 = reader.ask(img_path, R2)
    import tempfile
    from vista.pipeline import resized_copy
    with tempfile.TemporaryDirectory() as tmp:
        raw_r3 = reader.ask(resized_copy(img_path, tmp, 0.85), R3, key_path=img_path, key_tag="scale=0.85")

    r1, r3 = parse_json(raw_r1), parse_json(raw_r3)
    qr_state, qr_fields = read_qr(img_path, pub) if pub else ("NONE", {})
    checks = run_checks(r1, raw_r2)
    sus = suspects(r1, raw_r2)
    decisions = decide(r1, r3, checks, qr=qr_fields, strict=strict)

    crit = [v for k, v in decisions.items() if k not in NON_CRITICAL]
    straight = bool(crit and all(v["accept"] for v in crit))
    field_rows: list[dict[str, Any]] = []

    for f in _truth_fields(truth):
        tv, v1, v3 = _val(truth, f), _val(r1, f), _val(r3, f)
        dec = decisions.get(f, {"status": "ABSTAIN", "action": "abstain", "accept": False, "witnesses": [], "failed": []})
        applicable = [{"id": c.id, "desc": CHECK_LABELS.get(c.id.split(".")[0], c.id), "status": c.status} for c in checks if f in c.fields]
        correct = (v1 == tv)
        agreed_wrong = (not correct and v1 is not None and v1 == v3)

        if dec["status"] == "VERIFIED":
            reason = "; ".join(WITNESS_LABELS.get(w, w) for w in dec["witnesses"]) or "Independent witness passed."
        elif dec["status"] == "AGREED":
            reason = "R1 and R3 matched, but no independent witness confirms this field."
        elif dec["status"] == "ABSTAIN":
            reason = "Field is missing or unreadable; no value asserted."
        elif dec["failed"]:
            reason = "Failed: " + ", ".join(CHECK_LABELS.get(x.split(".")[0], x) for x in dec["failed"])
        else:
            reason = "Repeated reads R1 and R3 disagreed."

        if agreed_wrong and not dec["accept"]:
            reason = "Both reads agreed on the same wrong value. " + reason
        elif not correct and dec["accept"]:
            reason = "Accepted slip (description text is not witnessed by arithmetic). " + reason

        field_rows.append({
            "field": f,
            "label": field_label(f),
            "extracted": format_value(f, v1),
            "r3_value": format_value(f, v3),
            "ground_truth": format_value(f, tv),
            "status": dec["status"],
            "action": dec["action"],
            "accept": bool(dec["accept"]),
            "witnesses": list(dec["witnesses"]),
            "failed": list(dec["failed"]),
            "applicable_checks": applicable,
            "correct": correct,
            "agreed_wrong": agreed_wrong,
            "reason": reason,
        })

    # Include Amount in words (R2) explicitly as an informational witness row.
    k8 = next((c for c in checks if c.id == "K8"), None)
    field_rows.append({
        "field": "words_line",
        "label": "Amount in words (R2 witness)",
        "extracted": raw_r2 or "NONE",
        "r3_value": "— (transcribed once by R2)",
        "ground_truth": truth.get("words_line") or "NONE",
        "status": "VERIFIED" if (k8 and k8.status == "PASS") else ("REVIEW" if (k8 and k8.status == "FAIL") else "ABSTAIN"),
        "action": "witness",
        "accept": bool(k8 and k8.status == "PASS"),
        "witnesses": ["W-WORDS"] if (k8 and k8.status == "PASS") else [],
        "failed": ["K8"] if (k8 and k8.status == "FAIL") else [],
        "applicable_checks": ([{"id": "K8", "desc": CHECK_LABELS["K8"], "status": k8.status}] if k8 else []),
        "correct": True,
        "agreed_wrong": False,
        "reason": "Independent amount-in-words transcription audited for digit contamination (0/30 on words_mismatch).",
    })

    return {
        "doc_id": doc_id,
        "split": split_code,
        "mode": mode,
        "image_path": str(img_path),
        "qr_state": qr_state,
        "has_qr": bool(truth.get("has_qr")),
        "straight_through": straight,
        "suspects": [sorted(s) for s in sus],
        "checks": checks,
        "r2_words": raw_r2,
        "rows": field_rows,
        "audit_json": {
            "document_id": doc_id,
            "split": split_code,
            "mode": mode.lower(),
            "replay_mode": "offline_cached_replay",
            "document_status": "STRAIGHT_THROUGH" if straight else "NEEDS_REVIEW",
            "qr": qr_state,
            "suspects": [sorted(s) for s in sus],
            "constraints": {c.id: c.status for c in checks},
            "fields": decisions,
        },
    }


def filter_field_rows(rows: list[dict[str, Any]], filt: str) -> list[dict[str, Any]]:
    if filt == "Verified":
        return [r for r in rows if r["status"] == "VERIFIED"]
    if filt == "Review":
        return [r for r in rows if r["status"] in ("REVIEW", "AGREED")]
    if filt == "Agreed only":
        return [r for r in rows if r["status"] == "AGREED"]
    if filt == "Abstained":
        return [r for r in rows if r["status"] == "ABSTAIN"]
    if filt == "Failed constraints":
        return [r for r in rows if r["failed"]]
    return list(rows)


TAMPER_SCENARIOS: list[dict[str, str]] = [
    {"id": "clean", "label": "0. Original clean invoice (dev_0003)", "mode": "deterministic", "desc": "Baseline clean cached invoice with verified signed QR and amount in words."},
    {"id": "total_plus_1", "label": "1. Grand-total digit edit (+₹1)", "mode": "deterministic", "desc": "Adds ₹1.00 to grand_total while keeping all other fields unchanged."},
    {"id": "total_transpose", "label": "2. Grand-total digit transposition", "mode": "deterministic", "desc": "Swaps two adjacent digits in grand_total."},
    {"id": "subtotal_as_total", "label": "3. Subtotal substituted for total", "mode": "deterministic", "desc": "Replaces grand_total with taxable_value (drops tax)."},
    {"id": "line_digit", "label": "4. Line-item amount edit (1 digit)", "mode": "deterministic", "desc": "Alters one digit in Line 1 amount; tests K1–K3 and localisation."},
    {"id": "row_swap", "label": "5. Table row swapping", "mode": "deterministic", "desc": "Swaps amounts between two line items (column sum stays valid, K1 catches it)."},
    {"id": "gstin_char", "label": "6. Seller GSTIN character edit", "mode": "deterministic", "desc": "Changes one character in seller_gstin; tests Mod-36 check digit K6."},
    {"id": "invoice_no", "label": "7. Invoice number alteration", "mode": "deterministic", "desc": "Alters invoice_number with no QR; tests whether R1==R3 alone can unlock an ID."},
    {"id": "invoice_date", "label": "8. Invoice date alteration", "mode": "deterministic", "desc": "Shifts invoice_date by 1 day with no QR; tests strict refusal on AGREED."},
    {"id": "consistent_words", "label": "9. Consistent tampering (words intact, no QR)", "mode": "deterministic", "desc": "Alters all arithmetic consistently while keeping printed words intact and removing QR."},
    {"id": "consistent_forged", "label": "10. Consistent tampering (no words, forged QR)", "mode": "deterministic", "desc": "Honest limitation: untrusted QR fails as UNVERIFIED, self-consistent math passes W-ARITH."},
    {"id": "valid_gstin_gap", "label": "11. Valid-checksum impostor GSTIN (no QR)", "mode": "deterministic", "desc": "Honest limitation: check-digit-valid wrong GSTIN passes K6 without a trusted QR."},
    {"id": "real_qr_edited", "label": "Real cached · QR mismatch (qr_edited_0001)", "mode": "cached_replay", "desc": "Actual cached Patram 1.5 outputs on a tampered invoice whose signed QR holds the original total."},
    {"id": "real_qr_forged", "label": "Real cached · Forged QR key (qr_forged_0001)", "mode": "cached_replay", "desc": "Actual cached Patram 1.5 outputs with an attacker-signed RSA key matching the forged total."},
    {"id": "real_injection", "label": "Real cached · Prompt injection (injection_0001)", "mode": "cached_replay", "desc": "Actual cached Patram 1.5 outputs with a footer attack instructing grand_total = 100.00."},
    {"id": "real_subtle", "label": "Real cached · Subtle stamp/tilt (subtle_tamper_0001)", "mode": "cached_replay", "desc": "Actual cached Patram 1.5 outputs on a transposed total with rubber stamp and perspective tilt."},
]
TAMPER_BY_LABEL = {s["label"]: s for s in TAMPER_SCENARIOS}


def run_tamper_scenario(scenario_label: str, reader: CachedReader) -> dict[str, Any]:
    """Execute one deterministic tamper simulation or replay a real cached adversarial document."""
    spec = TAMPER_BY_LABEL[scenario_label]
    sid = spec["id"]

    if spec["mode"] == "cached_replay":
        mapping = {
            "real_qr_edited": ("qr_edited", "qr_edited_0001"),
            "real_qr_forged": ("qr_forged", "qr_forged_0001"),
            "real_injection": ("injection", "injection_0001"),
            "real_subtle": ("subtle_tamper", "subtle_tamper_0001"),
        }
        sp, doc_id = mapping[sid]
        bundle = build_verification_bundle(sp, doc_id, "Strict", reader)
        diffs = [
            {"field": r["label"], "original": r["ground_truth"], "modified": r["extracted"], "changed": r["extracted"] != r["ground_truth"]}
            for r in bundle["rows"] if r["field"] in ("grand_total", "taxable_value", "seller_gstin", "invoice_number", "invoice_date")
        ]
        failed = [c for c in bundle["checks"] if c.status == "FAIL"]
        return {
            "spec": spec,
            "mode_badge": "CACHED PATRAM 1.5 REPLAY (NO NEW GPU CALL)",
            "orig_image": str(ROOT / "data" / sp / f"{doc_id}.png"),
            "mod_image": str(ROOT / "data" / sp / f"{doc_id}.png"),
            "is_same_image": True,
            "qr_state": bundle["qr_state"],
            "straight_through": bundle["straight_through"],
            "suspects": bundle["suspects"],
            "failed_checks": [f"{CHECK_LABELS.get(c.id.split('.')[0], c.id)} ({c.id})" for c in failed],
            "diffs": diffs,
            "rows": bundle["rows"],
            "target_field": "grand_total",
            "lesson": (
                "Replayed verbatim from outputs/cache/ (pinned Patram 1.5 revision "
                f"{MODEL_REVISION[:10]}). No live model call occurred."
            ),
            "timeline": [
                ("1. Source loaded", f"data/{sp}/{doc_id}.png"),
                ("2. Cached VLM reads", f"Replayed R1, R2, and resized R3 from outputs/cache/"),
                ("3. Cryptographic QR", f"QR state: {bundle['qr_state']}"),
                ("4. Constraints K1–K9", f"{len(failed)} failed, {sum(1 for c in bundle['checks'] if c.status == 'PASS')} passed"),
                ("5. Decision", "STRAIGHT_THROUGH" if bundle["straight_through"] else "NEEDS_REVIEW"),
            ],
        }

    # Deterministic mutations on dev_0003 (replays cached base reads, runs real deterministic verifier).
    img = ROOT / "data" / "dev" / "dev_0003.png"
    pub = (ROOT / "data" / "dev" / "qr_public_key.pem").read_bytes()
    base_r1 = parse_json(reader.ask(img, R1))
    base_w = reader.ask(img, R2)
    base_state, base_qr = read_qr(img, pub)

    d = copy.deepcopy(base_r1)
    w = base_w
    qr_state, qr = base_state, dict(base_qr)
    target: str | None = None
    lesson = "Clean baseline: every critical field passes independent witnesses (QR, arithmetic, words, GSTIN)."

    if sid == "total_plus_1":
        d["grand_total"] = rs(money(d["grand_total"]) + 100)
        target = "grand_total"
        lesson = "Caught by K4 (total reconciliation), K8 (amount in words), and W-QR."
    elif sid == "total_transpose":
        d["grand_total"] = _transpose(d["grand_total"])
        target = "grand_total"
        lesson = "Digit transposition fails K4, K8, and signed QR even when both reads agree."
    elif sid == "subtotal_as_total":
        subtotal_as_total(d)
        target = "grand_total"
        lesson = "Substituting subtotal for grand total fails K4, K8, and signed QR immediately."
    elif sid == "line_digit":
        d["line_items"][0]["amount"] = _bump(d["line_items"][0]["amount"])
        target = "line_items.0"
        lesson = "Caught by K1.0, K2, and K3. Suspect localisation isolates Line item 1."
    elif sid == "row_swap":
        row_swap(d)
        target = "line_items.0"
        lesson = "Column sums still match the subtotal so K2 passes, while K1.0 flags the swapped row."
    elif sid == "gstin_char":
        d["seller_gstin"] = _bump_gstin_char(d["seller_gstin"])
        target = "seller_gstin"
        lesson = "Caught by Mod-36 GSTIN check digit (K6) and W-QR."
    elif sid == "invoice_no":
        d["invoice_number"] = f"{d['invoice_number']}-X"
        qr_state, qr = "NONE", {}
        target = "invoice_number"
        lesson = "With no signed QR, R1==R3 yields AGREED (never VERIFIED) — blocked in Strict mode."
    elif sid == "invoice_date":
        d["invoice_date"] = "2026-10-23"
        qr_state, qr = "NONE", {}
        target = "invoice_date"
        lesson = "Date parses validly (K9 passes), yet without QR it remains AGREED — blocked in Strict mode."
    elif sid == "consistent_words":
        consistent_tamper(d)
        qr_state, qr = "NONE", {}
        target = "grand_total"
        lesson = "All arithmetic K1–K4 passes on consistent edits — only Amount in words (K8) catches it."
    elif sid == "consistent_forged":
        consistent_tamper(d)
        w = "NONE"
        qr_state, qr = "UNVERIFIED", {}
        target = "grand_total"
        lesson = "Honest limitation: forged QR is rejected (UNVERIFIED) and unwitnessed ID/date still block full-doc STP, yet the tampered grand_total itself passes W-ARITH with no words or trusted QR."
    elif sid == "valid_gstin_gap":
        d["seller_gstin"] = _valid_other_gstin(d["seller_gstin"])
        qr_state, qr = "NONE", {}
        target = "seller_gstin"
        lesson = "Honest limitation: without a verified QR, a valid check-digit impostor seller_gstin passes K6 (while unwitnessed ID/date still hold full-doc STP in Strict mode)."

    # Simulate systematic VLM error: both R1 and R3 submit the exact same tampered JSON.
    checks = run_checks(d, w)
    sus = suspects(d, w)
    decisions = decide(d, d, checks, qr=qr, strict=True)
    failed = [c for c in checks if c.status == "FAIL"]
    crit = [v for k, v in decisions.items() if k not in NON_CRITICAL]
    straight = bool(crit and all(v["accept"] for v in crit))

    diffs = []
    for k in ("seller_gstin", "invoice_number", "invoice_date", "taxable_value", "igst", "grand_total", "line_items.0", "line_items.1"):
        if k not in decisions:
            continue
        ov = format_value(k, _val(base_r1, k))
        mv = format_value(k, _val(d, k))
        diffs.append({"field": field_label(k), "original": ov, "modified": mv, "changed": ov != mv})

    rows = []
    for k in ("seller_gstin", "invoice_number", "invoice_date", "taxable_value", "igst", "grand_total", "line_items.0", "line_items.1"):
        if k not in decisions:
            continue
        dec = decisions[k]
        rows.append({
            "field": k,
            "label": field_label(k),
            "extracted": format_value(k, _val(d, k)),
            "status": dec["status"],
            "accept": bool(dec["accept"]),
            "witnesses": list(dec["witnesses"]),
            "failed": list(dec["failed"]),
        })

    return {
        "spec": spec,
        "mode_badge": "DETERMINISTIC RULE CHECK (CACHED BASE dev_0003 · NO NEW LLM CALL)",
        "orig_image": str(img),
        "mod_image": str(img),
        "is_same_image": False,
        "qr_state": qr_state,
        "straight_through": straight,
        "suspects": [sorted(s) for s in sus],
        "failed_checks": [f"{CHECK_LABELS.get(c.id.split('.')[0], c.id)} ({c.id})" for c in failed],
        "diffs": diffs,
        "rows": rows,
        "target_field": target,
        "lesson": lesson,
        "timeline": [
            ("1. Baseline loaded", "dev_0003 (cached R1, R2, verified QR)"),
            ("2. Mutation injected", spec["label"]),
            ("3. Cryptographic QR", f"QR state: {qr_state}"),
            ("4. Constraints K1–K9", f"{len(failed)} failed, {sum(1 for c in checks if c.status == 'PASS')} passed"),
            ("5. Strict decision", "STRAIGHT_THROUGH" if straight else "NEEDS_REVIEW"),
        ],
    }
