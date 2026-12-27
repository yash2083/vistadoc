"""Unit tests for ui_data.py metric parity, split separation, resilience, and Tamper Lab."""
import json
from pathlib import Path

import ui_data as ud
from vista.reader import CachedReader

ROOT = Path(__file__).resolve().parents[1]


def test_overview_frozen_excludes_dev():
    spec = ud.OVERVIEW_SCOPES["Frozen GST test set (180 docs · official)"]
    assert "dev" not in spec["keys"]
    agg = ud.aggregate_scope(spec["keys"])
    assert agg["docs"] == 180
    assert agg["fields"] == 3014
    assert not agg["missing_keys"]


def test_kpi_parity_with_source_json():
    td = json.loads((ROOT / "results" / "test_degraded_eval.json").read_text(encoding="utf-8"))
    agg = ud.aggregate_scope(["test_degraded"])
    assert agg["docs"] == td["docs"]
    assert agg["fields"] == td["overall"]["B0"]["fields"]
    assert abs(agg["gates"]["V-strict"]["silent_per_1000"] - td["overall"]["V-strict"]["silent_per_1000"]) < 0.05
    assert abs(agg["gates"]["V-strict"]["coverage"] - td["overall"]["V-strict"]["coverage"]) < 0.002

    dv = json.loads((ROOT / "results" / "divya52_eval.json").read_text(encoding="utf-8"))
    agg_dv = ud.aggregate_scope(["divya52"])
    assert agg_dv["docs"] == 500
    assert agg_dv["fields"] == dv["overall"]["B0"]["fields"]
    assert agg_dv["gates"]["V-strict"]["silent_per_1000_ci95"] == dv["overall"]["V-strict"]["silent_per_1000_ci95"]

    kpis = ud.overview_kpis("Frozen GST test set (180 docs · official)")
    assert len(kpis) == 6
    assert kpis[0]["value"] == "180"
    assert kpis[1]["value"] == "3,014"


def test_missing_results_dir_graceful(tmp_path):
    assert ud.safe_load_json("nonexistent.json", results_dir=tmp_path) == {}
    bad = tmp_path / "broken.json"
    bad.write_text("{not-json", encoding="utf-8")
    assert ud.safe_load_json("broken.json", results_dir=tmp_path) == {}
    kpis = ud.overview_kpis("Frozen GST test set (180 docs · official)", results_dir=tmp_path)
    assert len(kpis) == 6 and kpis[0]["value"] == "—"
    assert ud.quality_performance_rows(results_dir=tmp_path) == []
    assert ud.error_distribution_rows(results_dir=tmp_path) == []


def test_quality_and_error_rows_real_evidence():
    q = ud.quality_performance_rows()
    cats = {r["category"] for r in q}
    assert "Clean (frozen C–E)" in cats
    assert "Degraded (frozen C–E)" in cats
    assert "Handwritten (Divya52)" in cats
    assert "Thermal* (Divya52)" in cats
    assert "Regional hi/kn (Divya52)" in cats

    e = ud.error_distribution_rows()
    ecats = {r["category"] for r in e}
    assert "GSTIN errors" in ecats
    assert "Table / line-item errors" in ecats
    assert "Forged QR rejected" in ecats
    gstin = next(r for r in e if r["category"] == "GSTIN errors")
    fc = json.loads((ROOT / "results" / "failure_correlation.json").read_text(encoding="utf-8"))
    assert fc["dev_excluded"] is True
    assert gstin["total"] == fc["by_field_group"]["gstin"]["r1_wrong"]


def test_verification_bundle_and_filters():
    reader = CachedReader(ud.CACHE_DIR, ud.MODEL_REVISION)
    b = ud.build_verification_bundle("hard", "hard_0020", "Strict", reader)
    assert "error" not in b
    assert not b["straight_through"]
    tv_row = next(r for r in b["rows"] if r["field"] == "taxable_value")
    assert tv_row["status"] == "REVIEW" and tv_row["agreed_wrong"] is True
    assert len(ud.filter_field_rows(b["rows"], "All fields")) == len(b["rows"])
    assert all(r["status"] == "VERIFIED" for r in ud.filter_field_rows(b["rows"], "Verified"))
    assert all(r["failed"] for r in ud.filter_field_rows(b["rows"], "Failed constraints"))
    assert all(r["status"] == "AGREED" for r in ud.filter_field_rows(b["rows"], "Agreed only"))


def test_all_tamper_scenarios():
    reader = CachedReader(ud.CACHE_DIR, ud.MODEL_REVISION)
    assert len(ud.TAMPER_SCENARIOS) == 16
    for spec in ud.TAMPER_SCENARIOS:
        res = ud.run_tamper_scenario(spec["label"], reader)
        assert res["mode_badge"]
        assert len(res["timeline"]) == 5
        if spec["id"] == "clean":
            assert res["straight_through"] is True
        elif spec["id"] in ("total_plus_1", "total_transpose", "subtotal_as_total", "line_digit", "row_swap", "gstin_char", "consistent_words"):
            assert res["straight_through"] is False
            assert res["failed_checks"]
        elif spec["id"] in ("invoice_no", "invoice_date"):
            assert res["straight_through"] is False
        elif spec["id"] == "consistent_forged":
            assert res["qr_state"] == "UNVERIFIED"
            gt = next(r for r in res["rows"] if r["field"] == "grand_total")
            assert gt["accept"] is True  # documented field-level limitation (W-ARITH passes)
        elif spec["id"] == "valid_gstin_gap":
            sg = next(r for r in res["rows"] if r["field"] == "seller_gstin")
            assert sg["accept"] is True  # documented field-level limitation (K6 passes)
        elif spec["id"] == "real_qr_forged":
            assert res["qr_state"] == "UNVERIFIED"
