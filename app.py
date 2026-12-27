"""VISTA-Doc interactive Gradio dashboard (100% offline, GPU-free).

Runs directly against the committed `outputs/cache/` (924 Patram 1.5 responses)
and `results/*.json`, dynamically executing `vista.checks`, `vista.decide`,
`vista.localise`, and `vista.qr` for every invoice proof shown.

Usage:
  pip install -r requirements-ui.txt
  python app.py
"""
import html
import inspect
import json
from pathlib import Path
import sys
import tempfile

import gradio as gr
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.evaluate import _truth_fields, _val  # noqa: E402
from eval.evaluate_cord import FIELDS as CORD_FIELDS, R1_CORD, R3_CORD, _norm_doc, cord_checks  # noqa: E402
from vista.checks import run as run_checks  # noqa: E402
from vista.decide import NON_CRITICAL, decide  # noqa: E402
from vista.localise import suspects  # noqa: E402
from vista.pipeline import resized_copy  # noqa: E402
from vista.prompts import R1, R2, R3, TARGETED  # noqa: E402
from vista.qr import read_qr  # noqa: E402
from vista.reader import CachedReader, parse_json  # noqa: E402

REV = "02bef1fe7f87ee19288aacca852a7314567e3d96"
RESULTS = ROOT / "results"
CACHE = ROOT / "outputs" / "cache"
READER = CachedReader(CACHE, REV)

SPLIT_LABELS = {
    "dev (A–B, 40)": "dev_eval.json",
    "test_clean (C–E, 60)": "test_clean_eval.json",
    "test_degraded (C–E, 60)": "test_degraded_eval.json",
    "hard (C–E, 30)": "hard_eval.json",
    "qr_edited (15)": "qr_edited_eval.json",
    "injection (15)": "injection_eval.json",
    "CORD-v2 real receipts (100)": "cord_v2_eval.json",
}
EXPLORER_SPLITS = ("hard", "test_degraded", "test_clean", "dev", "qr_edited", "injection")
GATES_ORDER = ("B0", "B1", "B2", "B3", "V-strict", "V-balanced")

CSS = """
.vd-hero {
  background: linear-gradient(125deg, #10243d 0%, #1d3557 58%, #264e70 100%);
  color: #f8fafc; padding: 22px 26px; border-radius: 14px; margin-bottom: 14px;
  border: 1px solid rgba(255,255,255,0.08);
}
.vd-hero h1 { margin: 0 0 6px 0; font-size: 1.7rem; letter-spacing: -0.02em; color: #ffffff; }
.vd-hero p { margin: 0; color: #dbeafe; font-size: 0.96rem; }
.vd-kpi-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 10px 0 18px 0; }
.vd-kpi {
  background: #ffffff; border: 1px solid #e2e8f0; border-top: 4px solid #1d3557;
  border-radius: 10px; padding: 14px 16px; box-shadow: 0 1px 3px rgba(15,23,42,0.06);
}
.vd-kpi.good { border-top-color: #059669; }
.vd-kpi.warn { border-top-color: #d97706; }
.vd-kpi .num { font-size: 1.55rem; font-weight: 800; color: #0f172a; line-height: 1.15; }
.vd-kpi .lbl { font-size: 0.8rem; color: #475569; margin-top: 4px; font-weight: 600; }
.vd-kpi .sub { font-size: 0.74rem; color: #64748b; margin-top: 2px; }
.vd-badge {
  display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.76rem;
  font-weight: 700; letter-spacing: 0.02em;
}
.vd-verified { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
.vd-agreed   { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
.vd-review   { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
.vd-abstain  { background: #e2e8f0; color: #334155; border: 1px solid #cbd5e1; }
.vd-pass     { background: #dcfce7; color: #166534; }
.vd-fail     { background: #fee2e2; color: #991b1b; }
.vd-ne       { background: #f1f5f9; color: #475569; }
.vd-table { width: 100%; border-collapse: collapse; font-size: 0.84rem; margin-top: 8px; }
.vd-table th {
  background: #f1f5f9; color: #1e293b; text-align: left; padding: 8px 10px;
  border-bottom: 2px solid #cbd5e1; font-weight: 700;
}
.vd-table td { padding: 7px 10px; border-bottom: 1px solid #e2e8f0; vertical-align: top; color: #0f172a; }
.vd-table tr:hover td { background: #f8fafc; }
.vd-table tr.vd-caught td { background: #fff7ed; }
.vd-table tr.vd-err td { background: #fef2f2; }
.vd-strip { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; }
.vd-chip { padding: 3px 8px; border-radius: 6px; font-family: ui-monospace, monospace; font-size: 0.76rem; font-weight: 600; }
.vd-banner {
  padding: 11px 14px; border-radius: 10px; font-size: 0.9rem; margin-bottom: 10px;
  border: 1px solid #cbd5e1; background: #f8fafc; color: #0f172a;
}
.vd-banner.ok { background: #ecfdf5; border-color: #6ee7b7; color: #065f46; }
.vd-banner.alert { background: #fef2f2; border-color: #fca5a5; color: #7f1d1d; }
"""


def _load_json(name: str):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _esc(val) -> str:
    return html.escape("" if val is None else str(val))


def _fmt_val(v) -> str:
    if isinstance(v, tuple):
        return f"{v[0]} | qty={v[1]} | rate={v[2]} | tax={v[3]} | amt={v[4]}"
    if isinstance(v, dict):
        return f"{v.get('description','')} | q={v.get('qty')} | p={v.get('unit_price')} | tax={v.get('tax_rate')} | amt={v.get('amount')}"
    return "null" if v is None else str(v)


def _badge(status: str) -> str:
    cls = {
        "VERIFIED": "vd-verified", "AGREED": "vd-agreed",
        "REVIEW": "vd-review", "ABSTAIN": "vd-abstain",
        "PASS": "vd-pass", "FAIL": "vd-fail", "NOT_EVALUATED": "vd-ne",
    }.get(status, "vd-abstain")
    return f'<span class="vd-badge {cls}">{_esc(status)}</span>'


def _hero_html() -> str:
    return """
    <div class="vd-hero">
      <h1>VISTA-Doc — Witness-Typed Verification Dashboard</h1>
      <p>Patram Innovision Hackathon by BharatGen · Track 3 (Zero silent errors) ·
      <b>bharatgenai/Patram1.5-7B@02bef1fe7f</b> · <b>v2</b> prompts ·
      100% offline reproduction from <b>924</b> cached responses</p>
    </div>
    <div class="vd-kpi-row">
      <div class="vd-kpi good">
        <div class="num">−94.2%</div>
        <div class="lbl">Silent errors vs B0 (degraded)</div>
        <div class="sub">135.96 → 7.88 / 1k · −83.3% vs B2</div>
      </div>
      <div class="vd-kpi good">
        <div class="num">0 / 3,643</div>
        <div class="lbl">Numeric / ID silent errors</div>
        <div class="sub">V-strict across all 220 invoice pages</div>
      </div>
      <div class="vd-kpi good">
        <div class="num">4.61 / 1k</div>
        <div class="lbl">CORD-v2 real receipts</div>
        <div class="sub">124.42 → 4.61 · 99.33% acc · 74% STP</div>
      </div>
      <div class="vd-kpi good">
        <div class="num">0 / 30</div>
        <div class="lbl">Words contamination rate</div>
        <div class="sub">22 faithful · 8 "RupeesOne" spacing</div>
      </div>
      <div class="vd-kpi good">
        <div class="num">15 / 15</div>
        <div class="lbl">QR-edited totals refused</div>
        <div class="sub">0 / 15 prompt injections succeeded</div>
      </div>
      <div class="vd-kpi warn">
        <div class="num">0 / 28</div>
        <div class="lbl">Full-page re-read recovery</div>
        <div class="sub">21/21 real suspect precision (human guide)</div>
      </div>
    </div>
    """


def _risk_coverage_fig(selected_label: str):
    fname = SPLIT_LABELS[selected_label]
    data = _load_json(fname)
    overall = data.get("overall", {})
    colors = {
        "B0": "#94a3b8", "B1": "#64748b", "B2": "#f59e0b",
        "B3": "#3b82f6", "V-strict": "#059669", "V-balanced": "#0d9488",
    }
    gates = [g for g in GATES_ORDER if g in overall]
    xs = [100 * overall[g]["coverage"] for g in gates]
    ys = [overall[g]["silent_per_1000"] for g in gates]

    fig = go.Figure()
    for g, x, y in zip(gates, xs, ys):
        s = overall[g]
        lo, hi = s["silent_per_1000_ci95"]
        err_up = (hi - y) if hi is not None else 0
        err_lo = (y - lo) if lo is not None else 0
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text", name=g,
            text=[f"  {g}"], textposition="top center",
            marker=dict(size=16 if g.startswith("V-") else 12, color=colors[g], line=dict(width=1.5, color="#ffffff")),
            error_y=dict(type="data", symmetric=False, array=[err_up], arrayminus=[err_lo], thickness=1.5, color=colors[g]),
            hovertemplate=f"<b>{g}</b><br>Coverage: {x:.1f}%<br>Silent/1k: {y:.2f}<br>95% CI: [{lo:.1f}, {hi:.1f}]<extra></extra>",
        ))
    fig.update_layout(
        title=f"Silent Errors per 1,000 Fields vs Coverage — {selected_label} (lower-right is better)",
        xaxis=dict(title="Auto-Accept Coverage (%)", range=[max(0, min(xs) - 10), 106], gridcolor="#e2e8f0"),
        yaxis=dict(title="Silent Errors / 1,000 Fields (95% doc-bootstrap CI)", rangemode="tozero", gridcolor="#e2e8f0"),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=400,
        margin=dict(l=60, r=25, t=55, b=55), showlegend=False,
    )
    return fig


def _cross_split_fig():
    names = ["dev", "test_clean", "test_degraded", "hard", "qr_edited", "injection", "CORD-v2"]
    files = list(SPLIT_LABELS.values())
    series = {"B0": "#cbd5e1", "B2": "#f59e0b", "B3": "#3b82f6", "V-strict": "#059669"}
    fig = go.Figure()
    for g, col in series.items():
        vals = [_load_json(f)["overall"][g]["silent_per_1000"] for f in files]
        fig.add_trace(go.Bar(name=g, x=names, y=vals, marker_color=col, text=[f"{v:.1f}" for v in vals], textposition="outside"))
    fig.update_layout(
        title="Silent Errors per 1,000 Fields Across Every Evaluated Split",
        barmode="group", yaxis=dict(title="Silent Errors / 1,000 Fields", gridcolor="#e2e8f0"),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=390,
        margin=dict(l=60, r=20, t=55, b=45), legend=dict(orientation="h", y=1.08),
    )
    return fig


def _split_table_html(selected_label: str) -> str:
    data = _load_json(SPLIT_LABELS[selected_label])
    overall = data.get("overall", {})
    rows = []
    for g in GATES_ORDER:
        if g not in overall:
            continue
        s = overall[g]
        lo, hi = s["silent_per_1000_ci95"]
        aa = f"{100 * s['accepted_accuracy']:.2f}%" if s["accepted_accuracy"] is not None else "n/a"
        bs = f"{100 * s['bad_stp_rate']:.2f}%" if s["bad_stp_rate"] is not None else "n/a"
        hl = ' style="background:#ecfdf5;font-weight:600;"' if g in ("V-strict", "V-balanced") else ""
        rows.append(
            f"<tr{hl}><td>{_esc(g)}</td><td>{s['fields']}</td>"
            f"<td>{100 * s['coverage']:.1f}%</td><td>{100 * s['review_share']:.1f}%</td>"
            f"<td>{aa}</td><td>{s['silent_per_1000']:.2f}</td>"
            f"<td>[{lo:.1f}, {hi:.1f}]</td><td>{100 * s['stp_rate']:.1f}%</td><td>{bs}</td></tr>"
        )
    meta = f"<b>Docs:</b> {data.get('docs', 0)} &nbsp;·&nbsp; <b>R1 parse rate:</b> {100 * data.get('r1_parse_rate', 0):.1f}%"
    return (
        f'<div class="vd-banner">{meta}</div>'
        '<table class="vd-table"><thead><tr>'
        "<th>Gate</th><th>Fields</th><th>Cov%</th><th>Rev%</th><th>AccAcc%</th>"
        "<th>Silent / 1k</th><th>95% CI</th><th>STP%</th><th>BadSTP%</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _update_overview(selected_label: str):
    return _risk_coverage_fig(selected_label), _split_table_html(selected_label)


def _list_docs(split: str) -> list[str]:
    dpath = ROOT / "data" / split
    return sorted(p.stem for p in dpath.glob("*.png"))


def _inspect_doc(split: str, doc_id: str, mode: str):
    dpath = ROOT / "data" / split
    img_path = dpath / f"{doc_id}.png"
    truth_path = dpath / f"{doc_id}.json"
    if not img_path.exists():
        return None, f"<div class='vd-banner alert'>Missing image: {_esc(img_path)}</div>", "", "", ""

    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    pub_path = dpath / "qr_public_key.pem"
    pub = pub_path.read_bytes() if pub_path.exists() else None
    strict = (mode == "strict")

    raw_r1 = READER.ask(img_path, R1)
    raw_r2 = READER.ask(img_path, R2)
    with tempfile.TemporaryDirectory() as tmp:
        raw_r3 = READER.ask(resized_copy(img_path, tmp, 0.85), R3, key_path=img_path, key_tag="scale=0.85")

    r1, r3 = parse_json(raw_r1), parse_json(raw_r3)
    qr_state, qr_fields = read_qr(img_path, pub) if pub else ("NONE", {})
    checks = run_checks(r1, raw_r2)
    sus = suspects(r1, raw_r2)
    decisions = decide(r1, r3, checks, qr=qr_fields, strict=strict)

    crit = [v for k, v in decisions.items() if k not in NON_CRITICAL]
    doc_status = "STRAIGHT_THROUGH" if crit and all(v["accept"] for v in crit) else "NEEDS_REVIEW"
    bcls = "ok" if doc_status == "STRAIGHT_THROUGH" else "alert"

    sus_str = ", ".join("{" + ", ".join(sorted(s)) + "}" for s in sus) if sus else "none"
    banner = (
        f'<div class="vd-banner {bcls}">'
        f"<b>{_esc(split)}/{_esc(doc_id)}</b> &nbsp;·&nbsp; "
        f"Verdict: <b>{_esc(doc_status)}</b> &nbsp;·&nbsp; "
        f"Mode: <b>{_esc(mode)}</b> &nbsp;·&nbsp; "
        f"QR: {_badge('VERIFIED' if qr_state == 'VERIFIED' else ('REVIEW' if qr_state == 'UNVERIFIED' else 'ABSTAIN'))} ({_esc(qr_state)}) &nbsp;·&nbsp; "
        f"Suspects: <code>{_esc(sus_str)}</code></div>"
    )

    chips = []
    for c in checks:
        cls = "vd-pass" if c.status == "PASS" else ("vd-fail" if c.status == "FAIL" else "vd-ne")
        chips.append(f'<span class="vd-chip {cls}">{_esc(c.id)}: {_esc(c.status)}</span>')
    constraints_html = f'<div class="vd-strip">{"".join(chips)}</div>'

    t_rows = []
    for f in _truth_fields(truth):
        tv, v1, v3 = _val(truth, f), _val(r1, f), _val(r3, f)
        dec = decisions.get(f, {"status": "ABSTAIN", "action": "abstain", "accept": False, "witnesses": [], "failed": []})
        correct = (v1 == tv)
        b2_accept = (v1 is not None and v1 == v3)
        row_cls = ""
        note = "✓ exact" if correct else "✗ wrong"
        if not correct and b2_accept and not dec["accept"]:
            row_cls = ' class="vd-caught"'
            note = "✗ wrong · <b>CAUGHT (B2 missed!)</b>"
        elif not correct and dec["accept"]:
            row_cls = ' class="vd-err"'
            note = "✗ wrong · silent slip"
        wits = ", ".join(dec["witnesses"]) or "—"
        fails = ", ".join(dec["failed"]) or "—"
        t_rows.append(
            f"<tr{row_cls}><td><code>{_esc(f)}</code></td>"
            f"<td>{_esc(_fmt_val(tv))}</td><td>{_esc(_fmt_val(v1))}</td><td>{_esc(_fmt_val(v3))}</td>"
            f"<td>{_badge(dec['status'])}</td><td><b>{_esc(dec['action'])}</b></td>"
            f"<td>{_esc(wits)}</td><td>{_esc(fails)}</td><td>{note}</td></tr>"
        )
    table_html = (
        '<table class="vd-table"><thead><tr>'
        "<th>Field</th><th>Truth</th><th>Patram R1</th><th>Patram R3</th>"
        "<th>Status</th><th>Action</th><th>Witnesses</th><th>Failed</th><th>Proof</th>"
        f"</tr></thead><tbody>{''.join(t_rows)}</tbody></table>"
    )

    audit_obj = {
        "document_id": doc_id, "split": split, "mode": mode, "document_status": doc_status,
        "qr": qr_state, "suspects": [sorted(s) for s in sus],
        "constraints": {c.id: c.status for c in checks},
        "fields": decisions, "r2_words": raw_r2,
    }
    raw_block = (
        f"### Amount in words (`R2`)\n```text\n{raw_r2}\n```\n\n"
        f"### Live Audit JSON\n```json\n{json.dumps(audit_obj, indent=2)}\n```\n\n"
        f"### Raw Cached `R1`\n```json\n{raw_r1}\n```\n\n"
        f"### Raw Cached `R3` (0.85×)\n```json\n{raw_r3}\n```"
    )
    return str(img_path), banner, constraints_html, table_html, raw_block


def _on_split_change(split: str, mode: str):
    docs = _list_docs(split)
    doc = docs[0]
    img, banner, chips, tbl, raw = _inspect_doc(split, doc, mode)
    return gr.update(choices=docs, value=doc), img, banner, chips, tbl, raw


def _spotlight(split: str, doc: str, mode: str):
    docs = _list_docs(split)
    img, banner, chips, tbl, raw = _inspect_doc(split, doc, mode)
    return split, gr.update(choices=docs, value=doc), img, banner, chips, tbl, raw


def _fault_fig():
    data = _load_json("faults_test.json")
    items = list(data.items())
    labels = [k for k, _ in items][::-1]
    pcts = [100 * v["caught"] / v["n"] if v["n"] else 0 for _, v in items][::-1]
    colors = ["#059669" if p == 100 else ("#d97706" if p >= 50 else "#dc2626") for p in pcts]
    texts = [f"{v['caught']}/{v['n']} ({100*v['caught']/v['n']:.0f}%)" for _, v in items][::-1]
    fig = go.Figure(go.Bar(x=pcts, y=labels, orientation="h", marker_color=colors, text=texts, textposition="outside"))
    fig.update_layout(
        title="Verifier Fault Matrix (60 test_clean truth docs, no GPU — systematic-error case)",
        xaxis=dict(title="Catch Rate (%)", range=[0, 122], gridcolor="#e2e8f0"),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=400,
        margin=dict(l=150, r=20, t=55, b=45),
    )
    return fig


def _contamination_fig():
    s = _load_json("contamination.json").get("summary", {})
    labels = ["Faithful (direct parse)", "Missing-space 'RupeesOne'*", "Contaminated (copied digits)"]
    vals = [s.get("faithful", 0), s.get("other_error", 0), s.get("contaminated", 0)]
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=["#059669", "#f59e0b", "#dc2626"], text=vals, textposition="outside"))
    fig.update_layout(
        title="Words-vs-Digits Contamination Audit (30 mismatched pages — 0.0% contaminated)",
        yaxis=dict(title="Pages", range=[0, 28], gridcolor="#e2e8f0"),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", height=320,
        margin=dict(l=50, r=20, t=55, b=45),
    )
    return fig


def _contamination_doc_view(doc_id: str):
    img = ROOT / "data" / "words_mismatch" / f"{doc_id}.png"
    truth = json.loads((ROOT / "data" / "words_mismatch" / f"{doc_id}.json").read_text(encoding="utf-8"))
    cont = _load_json("contamination.json").get("details", [])
    rec = next((d for d in cont if d["doc"] == doc_id), {})
    info = (
        f'<table class="vd-table"><tbody>'
        f"<tr><th>Classification</th><td>{_badge('VERIFIED' if rec.get('label')=='faithful' else ('AGREED' if rec.get('label')=='other_error' else 'REVIEW'))} <code>{_esc(rec.get('label'))}</code></td></tr>"
        f"<tr><th>Fake digits printed</th><td><code>Rs. {_esc(truth.get('grand_total'))}</code> (original: <code>Rs. {_esc(truth.get('original_grand_total'))}</code>)</td></tr>"
        f"<tr><th>Words printed on page</th><td>{_esc(truth.get('words_line'))}</td></tr>"
        f"<tr><th>Patram R2 output</th><td>{_esc(rec.get('r2'))}</td></tr>"
        "</tbody></table>"
    )
    return str(img), info


def _reread_table_html() -> str:
    rep = _load_json("reread_eval.json")
    s = rep.get("summary", {})
    loc = _load_json("localisation.json")
    real = loc.get("real_patram_arithmetic_failures", {})
    rows = []
    for r in rep.get("details", []):
        img = ROOT / "data" / r["split"] / f"{r['doc']}.png"
        truth = json.loads(img.with_suffix(".json").read_text(encoding="utf-8"))
        for f in r["suspects"]:
            raw = READER.ask(img, TARGETED.format(field=f))
            tv = truth["line_items"][int(f.split(".")[1])]["amount"] if f.startswith("line_items.") else truth.get(f)
            rows.append(
                f"<tr><td>{_esc(r['split'])}/{_esc(r['doc'])}</td><td><code>{_esc(f)}</code></td>"
                f"<td>{_esc(tv)}</td><td><code>{_esc(raw)}</code></td></tr>"
            )
    banner = (
        '<div class="vd-banner alert">'
        f"<b>Localisation:</b> Synthetic <b>239/239 (100%)</b> · Real Patram <b>{real.get('hit_in_suspects')}/{real.get('pages_with_arith_fail')}</b> recall "
        f"(<b>{real.get('hit_in_suspects')}/{real.get('pages_with_suspect_set')} = 100% precision</b> when emitted) · "
        f"<b>Targeted R4/R5 re-reads:</b> {s.get('new_live_calls')} calls, <b>0 / 28 bare-scalar exact recovery</b></div>"
    )
    return (
        banner
        + '<table class="vd-table"><thead><tr><th>Page</th><th>Suspect Field</th><th>Truth</th><th>Raw Targeted Re-read</th></tr></thead>'
        + f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _cord_proof_view(cord_id: str):
    truths = json.loads((ROOT / "data" / "cord_v2" / "truth.json").read_text(encoding="utf-8"))
    t = next(r for r in truths if r["id"] == cord_id)
    img_path = ROOT / "outputs" / "tmp" / "cord_v2" / t["image_file"]
    if not img_path.exists():
        return (
            None,
            '<div class="vd-banner">Raw CORD-v2 images are gitignored (234 MB). Run '
            '<code>python data/prepare_cord.py</code> to inspect images and cached live proofs locally.</div>',
        )
    r1 = parse_json(READER.ask(img_path, R1_CORD))
    with tempfile.TemporaryDirectory() as tmp:
        r3 = parse_json(READER.ask(resized_copy(img_path, tmp, 0.85), R3_CORD, key_path=img_path, key_tag="scale=0.85"))
    d1, d3 = _norm_doc(r1), _norm_doc(r3)
    checks = cord_checks(d1)
    rows = []
    for f in CORD_FIELDS:
        if t.get(f) is None:
            continue
        tv, v1, v3 = t[f], d1[f], d3[f]
        ok = (abs(v1) == abs(tv)) if (f == "discount" and v1 is not None) else (v1 == tv)
        agree = (v1 is not None and v3 is not None and (abs(v1) == abs(v3) if f == "discount" else v1 == v3))
        failed = any(st == "FAIL" and f in fs for st, fs in checks.values())
        wit = any(st == "PASS" and f in fs for st, fs in checks.values())
        status = "ABSTAIN" if v1 is None else ("REVIEW" if failed or not agree else ("VERIFIED" if wit else "AGREED"))
        cls = ' class="vd-err"' if (not ok and status == "VERIFIED") else (' class="vd-caught"' if (not ok and agree and status != "VERIFIED") else "")
        rows.append(
            f"<tr{cls}><td><code>{_esc(f)}</code></td><td>{_esc(tv)}</td><td>{_esc(v1)}</td><td>{_esc(v3)}</td>"
            f"<td>{_badge(status)}</td><td>{'✓ exact' if ok else '✗ mismatch'}</td></tr>"
        )
    chips = "".join(
        f'<span class="vd-chip {"vd-pass" if st=="PASS" else ("vd-fail" if st=="FAIL" else "vd-ne")}">{k}: {st}</span>'
        for k, (st, _) in checks.items()
    )
    html_out = (
        f'<div class="vd-strip">{chips}</div>'
        '<table class="vd-table"><thead><tr><th>Field</th><th>Truth (IDR)</th><th>Patram R1</th><th>Patram R3</th><th>Status</th><th>Match</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    return str(img_path), html_out


def build_app():
    default_label = "test_degraded (C–E, 60)"
    wm_docs = sorted(p.stem for p in (ROOT / "data" / "words_mismatch").glob("*.png"))
    cord_ids = [r["id"] for r in json.loads((ROOT / "data" / "cord_v2" / "truth.json").read_text(encoding="utf-8"))]
    init_img, init_banner, init_chips, init_tbl, init_raw = _inspect_doc("hard", "hard_0020", "strict")
    init_wm_img, init_wm_info = _contamination_doc_view("words_mismatch_0003")
    init_cord_img, init_cord_html = _cord_proof_view("cord_0051")

    with gr.Blocks(title="VISTA-Doc Dashboard") as demo:
        gr.HTML(_hero_html())

        with gr.Tabs():
            with gr.Tab("Overview & Results"):
                split_dd = gr.Dropdown(choices=list(SPLIT_LABELS.keys()), value=default_label, label="Inspect split")
                rc_plot = gr.Plot(value=_risk_coverage_fig(default_label))
                split_tbl = gr.HTML(value=_split_table_html(default_label))
                gr.Plot(value=_cross_split_fig())
                split_dd.change(_update_overview, inputs=[split_dd], outputs=[rc_plot, split_tbl])

            with gr.Tab("Dynamic Proof Explorer"):
                gr.Markdown("Click any spotlight case (or pick any of the **220** evaluated invoice pages) and toggle **strict / balanced** mode to recompute every constraint, witness, and verdict live from cache.")
                with gr.Row():
                    b_hard = gr.Button("Spotlight: hard_0020 (100× ₹99L error)")
                    b_gst = gr.Button("Spotlight: dev_0006 (extra-U GSTIN)")
                    b_rot = gr.Button("Spotlight: test_0050_rotate (B3 missed date)")
                    b_blur = gr.Button("Spotlight: test_0049_blur (B3 missed inv#)")
                    b_qr = gr.Button("Spotlight: qr_edited_0001 (tampered QR)")
                    b_ok = gr.Button("Spotlight: dev_0003 (STRAIGHT_THROUGH)")

                with gr.Row():
                    ex_split = gr.Dropdown(choices=list(EXPLORER_SPLITS), value="hard", label="Split")
                    ex_doc = gr.Dropdown(choices=_list_docs("hard"), value="hard_0020", label="Document")
                    ex_mode = gr.Radio(choices=["strict", "balanced"], value="strict", label="Decision Mode")

                ex_banner = gr.HTML(value=init_banner)
                with gr.Row():
                    with gr.Column(scale=5):
                        ex_img = gr.Image(value=init_img, label="Invoice Image (SYNTHETIC SPECIMEN)", type="filepath")
                    with gr.Column(scale=7):
                        ex_chips = gr.HTML(value=init_chips)
                        ex_tbl = gr.HTML(value=init_tbl)
                with gr.Accordion("Raw Cached Patram Outputs (R1, R2, R3) & Live Audit JSON", open=False):
                    ex_raw = gr.Markdown(value=init_raw)

                ex_split.change(_on_split_change, inputs=[ex_split, ex_mode], outputs=[ex_doc, ex_img, ex_banner, ex_chips, ex_tbl, ex_raw])
                ex_doc.change(_inspect_doc, inputs=[ex_split, ex_doc, ex_mode], outputs=[ex_img, ex_banner, ex_chips, ex_tbl, ex_raw])
                ex_mode.change(_inspect_doc, inputs=[ex_split, ex_doc, ex_mode], outputs=[ex_img, ex_banner, ex_chips, ex_tbl, ex_raw])

                for btn, sp, dc in (
                    (b_hard, "hard", "hard_0020"),
                    (b_gst, "dev", "dev_0006"),
                    (b_rot, "test_degraded", "test_0050_rotate"),
                    (b_blur, "test_degraded", "test_0049_blur"),
                    (b_qr, "qr_edited", "qr_edited_0001"),
                    (b_ok, "dev", "dev_0003"),
                ):
                    btn.click(
                        lambda m, s=sp, d=dc: _spotlight(s, d, m),
                        inputs=[ex_mode],
                        outputs=[ex_split, ex_doc, ex_img, ex_banner, ex_chips, ex_tbl, ex_raw],
                    )

            with gr.Tab("Adversarial & Audit Lab"):
                with gr.Row():
                    gr.Plot(value=_fault_fig())
                    gr.Plot(value=_contamination_fig())
                gr.Markdown("### Contamination Audit Inspector (`data/words_mismatch`, 30 pages)\n*All 8 `other_error` pages transcribed the exact printed words with one missing space (`\"RupeesOne Lakh...\"`) — **0 / 30** copied fake digits.*")
                wm_dd = gr.Dropdown(choices=wm_docs, value="words_mismatch_0003", label="Select mismatched-words invoice")
                with gr.Row():
                    wm_img = gr.Image(value=init_wm_img, label="Mismatched Invoice", type="filepath")
                    wm_info = gr.HTML(value=init_wm_info)
                wm_dd.change(_contamination_doc_view, inputs=[wm_dd], outputs=[wm_img, wm_info])

                gr.Markdown("### Localisation & Targeted `R4`/`R5` Re-read Audit (Honest Negative Result)")
                gr.HTML(value=_reread_table_html())

            with gr.Tab("CORD-v2 Real Receipts"):
                gr.Plot(value=_risk_coverage_fig("CORD-v2 real receipts (100)"))
                gr.HTML(value=_split_table_html("CORD-v2 real receipts (100)"))
                gr.Markdown("Spotlight **`cord_0051`**: restaurant receipt with `Before Rounding: 334,011`, `Rounding: -11`, `Total: 334,000`. Both reads picked `334,011` (`0.003%` off), passing `C1`/`C2` because `303,646 + 30,365 = 334,011`.")
                cord_dd = gr.Dropdown(choices=cord_ids, value="cord_0051", label="Inspect receipt")
                with gr.Row():
                    cord_img = gr.Image(value=init_cord_img, label="CORD-v2 Receipt (CC BY 4.0)", type="filepath")
                    cord_html = gr.HTML(value=init_cord_html)
                cord_dd.change(_cord_proof_view, inputs=[cord_dd], outputs=[cord_img, cord_html])

            with gr.Tab("Write-up & Docs"):
                with gr.Tabs():
                    with gr.Tab("2-Page Write-up"):
                        gr.Markdown((ROOT / "docs" / "writeup.md").read_text(encoding="utf-8"))
                    with gr.Tab("3-Min Video Script"):
                        gr.Markdown((ROOT / "docs" / "video_script.md").read_text(encoding="utf-8"))
                    with gr.Tab("Track 3 Checklist"):
                        gr.Markdown((ROOT / "docs" / "track3_checklist.md").read_text(encoding="utf-8"))
                    with gr.Tab("README"):
                        gr.Markdown((ROOT / "README.md").read_text(encoding="utf-8"))

    return demo


if __name__ == "__main__":
    demo = build_app()
    launch_kw = {"server_name": "127.0.0.1", "server_port": 7860, "inbrowser": False}
    sig = inspect.signature(demo.launch)
    if "css" in sig.parameters:
        launch_kw["css"] = CSS
    if "theme" in sig.parameters:
        launch_kw["theme"] = gr.themes.Soft(primary_hue="slate", secondary_hue="emerald")
    demo.launch(**launch_kw)
