"""VISTA-Doc invoice verification viewer (offline, backed by outputs/cache/).

Run:
  pip install -r requirements-ui.txt
  python app.py
"""
import copy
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
from eval.faults import _bump, _bump_gstin_char, _transpose, _valid_other_gstin, consistent_tamper, row_swap, rs, subtotal_as_total  # noqa: E402
from vista.checks import run as run_checks  # noqa: E402
from vista.decide import NON_CRITICAL, decide  # noqa: E402
from vista.localise import suspects  # noqa: E402
from vista.normalise import money  # noqa: E402
from vista.pipeline import resized_copy  # noqa: E402
from vista.prompts import R1, R2, R3, TARGETED  # noqa: E402
from vista.qr import read_qr  # noqa: E402
from vista.reader import CachedReader, parse_json  # noqa: E402

REV = "02bef1fe7f87ee19288aacca852a7314567e3d96"
RESULTS = ROOT / "results"
CACHE = ROOT / "outputs" / "cache"
READER = CachedReader(CACHE, REV)

SPLIT_LABELS = {
    "Degraded invoices (60 pages)": "test_degraded_eval.json",
    "Clean unseen invoices (60 pages)": "test_clean_eval.json",
    "Hard cases (30 pages)": "hard_eval.json",
    "Edited totals with QR (15 pages)": "qr_edited_eval.json",
    "Prompt injection footer (15 pages)": "injection_eval.json",
    "Forged attacker QR — post-freeze (15 pages)": "qr_forged_eval.json",
    "Subtle transposition + stamp/tilt — post-freeze (15 pages)": "subtle_tamper_eval.json",
    "Divya52 third-party GST — post-freeze (500 pages)": "divya52_eval.json",
    "CORD-v2 store receipts (100 receipts)": "cord_v2_eval.json",
    "Dev set (40 pages)": "dev_eval.json",
}
EXPLORER_SPLITS = {
    "Hard cases": "hard",
    "Degraded invoices": "test_degraded",
    "Clean unseen": "test_clean",
    "Dev set": "dev",
    "Edited QR": "qr_edited",
    "Injection footer": "injection",
    "Forged QR (post-freeze)": "qr_forged",
    "Subtle tamper (post-freeze)": "subtle_tamper",
}
GATES = ("B0", "B2", "B3", "V-strict", "V-balanced")
GATE_META = {
    "B0": ("No checks", "Accept everything the model outputs"),
    "B2": ("Ask twice", "Accept only if both reads match"),
    "B3": ("Checks + ask twice", "Reject rule failures; accept remaining matches"),
    "V-strict": ("VISTA-Doc (strict)", "Require independent evidence for every field"),
    "V-balanced": ("VISTA-Doc (balanced)", "Strict on numbers and IDs; allow matching names"),
}
GATE_COLORS = {
    "B0": "#d6d3d1",
    "B2": "#a8a29e",
    "B3": "#57534e",
    "V-strict": "#166534",
    "V-balanced": "#3f6212",
}
FIELD_NAMES = {
    "seller_name": "Seller name",
    "seller_gstin": "Seller GSTIN",
    "buyer_gstin": "Buyer GSTIN",
    "invoice_number": "Invoice number",
    "invoice_date": "Invoice date",
    "place_of_supply": "Place of supply",
    "taxable_value": "Subtotal",
    "cgst": "CGST",
    "sgst": "SGST",
    "igst": "IGST",
    "discount": "Discount",
    "cess": "Cess",
    "other_charges": "Other charges",
    "round_off": "Round off",
    "grand_total": "Grand total",
}
WITNESS_NAMES = {
    "W-QR": "Signed QR matches",
    "W-WORDS": "Amount in words matches",
    "W-ARITH": "Arithmetic reconciles",
    "W-CHECK": "GSTIN check digit valid",
}
CHECK_NAMES = {
    "K1": "Line qty × rate = amount",
    "K2": "Line sum = subtotal",
    "K3": "Tax rate × base = tax",
    "K4": "Subtotal + tax = total",
    "K5": "Tax split matches state",
    "K6": "GSTIN check digit",
    "K7": "State code",
    "K8": "Words match total",
    "K9": "Date valid",
}

FONT_SANS = '"IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif'
FONT_MONO = '"IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace'

CSS = f"""
:root {{
  color-scheme: light !important;
  font-family: {FONT_SANS} !important;
  font-size: 15px !important;
  line-height: 1.55 !important;
}}
html, body, gradio-app {{
  background: #fafaf9 !important;
  min-height: 100vh !important;
  margin: 0 !important;
}}
.gradio-container main,
.gradio-container .main,
.gradio-container .app {{
  background: transparent !important;
}}
.gradio-container {{
  color-scheme: light !important;
  background: #fafaf9 !important;
  color: #1c1917 !important;
  font-family: {FONT_SANS} !important;
  font-size: 15px !important;
  line-height: 1.55 !important;
  max-width: 1120px !important;
  min-height: 100vh !important;
  margin: 0 auto !important;
  padding: 28px 24px 64px 24px !important;
  box-sizing: border-box !important;
}}
.gradio-container .block,
.gradio-container .form,
.gradio-container .wrap,
.gradio-container .panel {{
  background: transparent !important;
  border-color: #e7e5e4 !important;
  box-shadow: none !important;
}}
.gradio-container p,
.gradio-container li,
.gradio-container label,
.gradio-container span {{
  color: #292524;
}}
.gradio-container .tabs .tab-nav {{
  border-bottom: 1px solid #d6d3d1 !important;
  gap: 6px;
  margin-bottom: 20px;
}}
.gradio-container .tabs .tab-nav button {{
  background: transparent !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  padding: 10px 14px !important;
  font-size: 14.5px !important;
  font-weight: 500 !important;
  color: #57534e !important;
}}
.gradio-container .tabs .tab-nav button.selected {{
  color: #1c1917 !important;
  border-bottom: 2px solid #1c1917 !important;
  font-weight: 600 !important;
}}
.gradio-container select,
.gradio-container input,
.gradio-container textarea {{
  background: #ffffff !important;
  color: #1c1917 !important;
  border: 1px solid #d6d3d1 !important;
  border-radius: 4px !important;
  font-size: 14px !important;
  box-shadow: none !important;
}}
.gradio-container button.secondary {{
  background: #ffffff !important;
  color: #1c1917 !important;
  border: 1px solid #d6d3d1 !important;
  border-radius: 4px !important;
  font-size: 13.5px !important;
  font-weight: 500 !important;
  padding: 7px 12px !important;
  box-shadow: none !important;
}}
.gradio-container button.secondary:hover {{
  background: #f5f5f4 !important;
  border-color: #a8a29e !important;
}}
.gradio-container .prose,
.gradio-container .md,
.gradio-container .markdown-text {{
  background: #ffffff !important;
  color: #1c1917 !important;
  border: 1px solid #e7e5e4 !important;
  border-radius: 4px !important;
  padding: 24px 28px !important;
  font-size: 15px !important;
  line-height: 1.7 !important;
  max-width: 78ch;
}}
.gradio-container .prose h1,
.gradio-container .prose h2,
.gradio-container .prose h3 {{
  color: #1c1917 !important;
  font-weight: 600 !important;
  letter-spacing: -0.015em;
  margin-top: 1.4em;
}}
.gradio-container .prose pre,
.gradio-container .md pre,
.gradio-container .markdown-text pre,
.gradio-container pre {{
  background: #f5f5f4 !important;
  color: #1c1917 !important;
  border: 1px solid #e7e5e4 !important;
  border-radius: 4px !important;
  padding: 12px 14px !important;
  overflow-x: auto !important;
}}
.gradio-container pre code,
.gradio-container pre code span,
.gradio-container .prose code,
.gradio-container .md code,
.gradio-container .markdown-text code,
.vd-masthead code {{
  background: #f0efed !important;
  color: #1c1917 !important;
  font-family: {FONT_MONO} !important;
  font-size: 0.88em;
  padding: 1px 5px;
  border-radius: 3px;
}}
.gradio-container ul.options,
.gradio-container [role="listbox"],
.gradio-container .dropdown-options {{
  background: #ffffff !important;
  color: #1c1917 !important;
  border: 1px solid #d6d3d1 !important;
}}
.gradio-container ul.options li,
.gradio-container [role="option"] {{
  background: #ffffff !important;
  color: #1c1917 !important;
}}
.gradio-container ul.options li:hover,
.gradio-container ul.options li.selected,
.gradio-container [role="option"]:hover,
.gradio-container [role="option"][aria-selected="true"] {{
  background: #f5f5f4 !important;
  color: #1c1917 !important;
}}
.gradio-container .label-wrap,
.gradio-container .label-wrap span,
.gradio-container button.label-wrap,
.gradio-container [data-testid="block-label"],
.gradio-container [data-testid="block-info"],
.gradio-container fieldset legend,
.gradio-container fieldset label,
.gradio-container fieldset label span,
.gradio-container .prose a,
.gradio-container footer,
.gradio-container footer * {{
  color: #292524 !important;
  background-color: transparent !important;
}}
.gradio-container .prose a {{
  color: #166534 !important;
  text-decoration: underline;
}}
.gradio-container .prose table {{
  width: 100%;
  border-collapse: collapse;
  margin: 16px 0;
  font-size: 13.5px;
  font-variant-numeric: tabular-nums;
}}
.gradio-container .prose th,
.gradio-container .prose td {{
  border: none;
  border-bottom: 1px solid #e7e5e4;
  padding: 8px 10px;
  text-align: left;
  color: #1c1917 !important;
}}
.gradio-container .prose th {{
  border-bottom: 1px solid #a8a29e;
  font-weight: 600;
  color: #44403c !important;
}}
.vd-masthead {{
  border-bottom: 1px solid #d6d3d1;
  padding-bottom: 18px;
  margin-bottom: 18px;
}}
.vd-masthead h1 {{
  margin: 0 0 6px 0;
  font-size: 1.75rem;
  font-weight: 600;
  letter-spacing: -0.025em;
  color: #1c1917 !important;
}}
.vd-masthead .deck {{
  margin: 0;
  font-size: 0.98rem;
  color: #57534e !important;
  max-width: 72ch;
}}
.vd-stats {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  border-bottom: 1px solid #e7e5e4;
  padding-bottom: 18px;
  margin-bottom: 14px;
  gap: 20px;
}}
@media (max-width: 780px) {{
  .vd-stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
.vd-stat .val {{
  font-size: 1.6rem;
  font-weight: 600;
  color: #1c1917 !important;
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
}}
.vd-stat .key {{
  font-size: 0.85rem;
  color: #44403c !important;
  font-weight: 500;
  margin-top: 3px;
}}
.vd-stat .note {{
  font-size: 0.82rem;
  color: #57534e !important;
  margin-top: 2px;
  line-height: 1.4;
}}
.vd-note {{
  font-size: 0.94rem;
  color: #44403c !important;
  max-width: 76ch;
  margin: 4px 0 16px 0;
  line-height: 1.6;
}}
.vd-subhead {{
  font-size: 1.02rem;
  font-weight: 600;
  color: #1c1917 !important;
  margin: 22px 0 6px 0;
}}
.vd-status-line {{
  font-size: 0.95rem;
  color: #1c1917 !important;
  padding: 11px 0;
  border-top: 1px solid #d6d3d1;
  border-bottom: 1px solid #d6d3d1;
  margin: 12px 0 14px 0;
}}
.vd-status-line b.ok {{ color: #166534 !important; }}
.vd-status-line b.warn {{ color: #991b1b !important; }}
.vd-tbl {{
  width: 100%;
  border-collapse: collapse;
  background: #ffffff;
  border-top: 1px solid #1c1917;
  border-bottom: 1px solid #d6d3d1;
  font-size: 0.9rem;
  font-variant-numeric: tabular-nums;
}}
.vd-tbl th {{
  text-align: left;
  padding: 10px 12px;
  font-size: 0.8rem;
  font-weight: 600;
  letter-spacing: 0.02em;
  text-transform: uppercase;
  color: #57534e !important;
  border-bottom: 1px solid #d6d3d1;
  background: #fafaf9;
}}
.vd-tbl td {{
  padding: 10px 12px;
  border-bottom: 1px solid #f0efed;
  color: #1c1917 !important;
  vertical-align: top;
}}
.vd-tbl tr.em td {{ background: #f5f7f4 !important; font-weight: 500; }}
.vd-tbl tr.flagged td {{ background: #fdf6f3 !important; }}
.vd-tbl .sub {{
  display: block;
  font-size: 0.82rem;
  color: #57534e !important;
  font-weight: 400;
  margin-top: 2px;
}}
.vd-tbl .mono {{ font-family: {FONT_MONO}; font-size: 0.84rem; }}
.vd-tag {{ font-size: 0.82rem; font-weight: 600; white-space: nowrap; }}
.vd-tag.ok {{ color: #166534 !important; }}
.vd-tag.hold {{ color: #92400e !important; }}
.vd-tag.flag {{ color: #991b1b !important; }}
.vd-tag.na {{ color: #57534e !important; }}
.vd-summary-rules {{
  font-size: 0.84rem;
  color: #57534e !important;
  margin: 0 0 12px 0;
  line-height: 1.65;
}}
.vd-summary-rules .bad {{ color: #991b1b !important; font-weight: 600; }}
"""


def _load(name: str):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def _inr(paise) -> str:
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


def _field_label(f: str) -> str:
    if f.startswith("line_items."):
        return f"Line {int(f.split('.')[1]) + 1}"
    return FIELD_NAMES.get(f, f.replace("_", " ").capitalize())


def _val_text(field: str, v) -> str:
    if v is None:
        return "blank"
    if isinstance(v, tuple):
        desc, qty, unit_p, tax_r, amt = v
        return f"{qty} × {_inr(unit_p)}, {tax_r}% = {_inr(amt)} ({desc})"
    if field in ("taxable_value", "cgst", "sgst", "igst", "grand_total", "discount", "cess", "other_charges", "round_off"):
        if isinstance(v, int):
            return _inr(v)
    return str(v)


def _tag(status: str) -> str:
    if status == "VERIFIED":
        return '<span class="vd-tag ok">Accept (verified)</span>'
    if status == "AGREED":
        return '<span class="vd-tag hold">Review (no witness)</span>'
    if status == "REVIEW":
        return '<span class="vd-tag flag">Review (failed check)</span>'
    return '<span class="vd-tag na">Abstain (missing)</span>'


def _masthead() -> str:
    return """
    <div class="vd-masthead">
      <h1>VISTA-Doc</h1>
      <p class="deck">Field-level verification for Patram 1.5 invoice extraction.
      Auto-accepts a value only when arithmetic, GSTIN checksums, amount in words, or a signed e-invoice QR independently confirms it.
      Model revision <code>02bef1fe7f</code> · v2 prompts · offline replay of 2,514 cached responses.</p>
    </div>
    <div class="vd-stats">
      <div class="vd-stat">
        <div class="val">136 → 7.9</div>
        <div class="key">Silent errors / 1,000 fields</div>
        <div class="note">Degraded scans, strict mode (−94% vs no checks)</div>
      </div>
      <div class="vd-stat">
        <div class="val">0 / 3,014</div>
        <div class="key">Frozen test numeric / ID errors</div>
        <div class="note">180 frozen test pages (29 text typos in descriptions)</div>
      </div>
      <div class="vd-stat">
        <div class="val">4.6 / 1,000</div>
        <div class="key">CORD-v2 real receipts</div>
        <div class="note">99.3% accurate on accepted fields, 74% cleared</div>
      </div>
      <div class="vd-stat">
        <div class="val">0 / 30</div>
        <div class="key">Words contamination</div>
        <div class="note">22 parsed directly; 8 dropped one space</div>
      </div>
    </div>
    """


def _base_layout(title: str, y_title: str, height: int = 360):
    return dict(
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=15, color="#1c1917", family=FONT_SANS)),
        yaxis=dict(
            title=y_title, gridcolor="#e7e5e4", zerolinecolor="#d6d3d1",
            tickfont=dict(size=12, color="#57534e"), title_font=dict(size=12, color="#57534e"),
        ),
        xaxis=dict(tickfont=dict(size=12, color="#292524"), linecolor="#d6d3d1"),
        plot_bgcolor="#fafaf9",
        paper_bgcolor="#fafaf9",
        hoverlabel=dict(bgcolor="#ffffff", bordercolor="#d6d3d1", font=dict(color="#1c1917", size=12.5, family=FONT_SANS)),
        font=dict(family=FONT_SANS, color="#1c1917"),
        height=height,
        margin=dict(l=58, r=24, t=54, b=52),
    )


def _split_chart(label: str):
    data = _load(SPLIT_LABELS[label])
    overall = data.get("overall", {})
    gates = [g for g in GATES if g in overall]
    xs = [GATE_META[g][0] for g in gates]
    ys = [overall[g]["silent_per_1000"] for g in gates]
    cols = [GATE_COLORS[g] for g in gates]
    fig = go.Figure(go.Bar(
        x=xs, y=ys, marker_color=cols, width=0.58,
        text=[f"{v:.1f}" for v in ys], textposition="outside",
        textfont=dict(size=12, color="#1c1917"),
        hovertemplate="%{x}: %{y:.2f} wrong / 1,000<extra></extra>",
    ))
    lay = _base_layout(f"{label} — wrong answers accepted per 1,000 fields", "Per 1,000 fields", 350)
    lay["yaxis"]["range"] = [0, max(ys + [8]) * 1.24]
    fig.update_layout(**lay)
    return fig


def _all_splits_chart():
    names = ["Degraded", "Clean", "Hard", "Edited QR", "Injection", "Forged QR*", "Subtle*", "Divya52*", "CORD-v2"]
    files = [
        "test_degraded_eval.json", "test_clean_eval.json", "hard_eval.json",
        "qr_edited_eval.json", "injection_eval.json", "qr_forged_eval.json",
        "subtle_tamper_eval.json", "divya52_eval.json", "cord_v2_eval.json",
    ]
    fig = go.Figure()
    for g in ("B0", "B2", "V-strict"):
        vals = [_load(f)["overall"][g]["silent_per_1000"] for f in files]
        fig.add_trace(go.Bar(
            name=GATE_META[g][0], x=names, y=vals, marker_color=GATE_COLORS[g],
            text=[f"{v:.1f}" for v in vals], textposition="outside",
            textfont=dict(size=11, color="#44403c"),
        ))
    lay = _base_layout("Silent errors across all nine evaluation sets (*post-freeze)", "Per 1,000 fields", 350)
    lay.update(barmode="group", legend=dict(orientation="h", x=0.0, y=1.1, font=dict(size=12, color="#44403c")))
    fig.update_layout(**lay)
    return fig


def _divya_stats_html() -> str:
    d = _load("divya52_eval.json")
    dec = _load("divya52_decomposition.json")
    inr = d["rupee_silent_error_non_injection"]
    inj = d["injection_audit"]
    hw_vs = d["by_layout"]["handwritten"]["V-strict"]["silent_per_1000"]
    return f"""
    <div class="vd-stats">
      <div class="vd-stat">
        <div class="val">₹{inr['B0']['all_money_abs_inr'] / 1e5:.1f}L → ₹0</div>
        <div class="key">Silent money error (476 pages)</div>
        <div class="note">Ask twice (B2) still passed ₹{inr['B2']['all_money_abs_inr'] / 1e5:.1f}L</div>
      </div>
      <div class="vd-stat">
        <div class="val">{dec['wrong_rupee_amount_or_id_accepted']} / {dec['total_fields']:,}</div>
        <div class="key">Wrong amounts or IDs accepted</div>
        <div class="note">All {dec['raw_vstrict_mismatches']} raw flags were formatting / desc</div>
      </div>
      <div class="vd-stat">
        <div class="val">{hw_vs:.1f} / 1,000</div>
        <div class="key">Handwritten bill books (70 pages)</div>
        <div class="note">2× lower than checks + ask twice (B3)</div>
      </div>
      <div class="vd-stat">
        <div class="val">{inj['vstrict_gt_silent_success']} / {inj['docs']}</div>
        <div class="key">Prompt injections succeeded</div>
        <div class="note">8 attack types × 3 visibility styles</div>
      </div>
    </div>
    """


def _divya_layout_fig():
    d = _load("divya52_eval.json")["by_layout"]
    order = [("classic", "Classic (182)"), ("handwritten", "Handwritten (70)"), ("minimal", "Minimal (157)"), ("thermal", "Thermal* (91)")]
    xs = [lbl for _, lbl in order]
    fig = go.Figure()
    for g in ("B0", "B2", "B3", "V-strict"):
        ys = [d[k][g]["silent_per_1000"] for k, _ in order]
        fig.add_trace(go.Bar(
            name=GATE_META[g][0], x=xs, y=ys, marker_color=GATE_COLORS[g],
            text=[f"{v:.1f}" for v in ys], textposition="outside",
            textfont=dict(size=10.5, color="#44403c"),
        ))
    lay = _base_layout("By layout — raw wrong / 1,000 (*thermal: '3PCS' / 'GST18%' strings)", "Per 1,000 fields", 350)
    lay.update(barmode="group", legend=dict(orientation="h", x=0.0, y=1.12, font=dict(size=11.5, color="#44403c")))
    fig.update_layout(**lay)
    return fig


def _divya_quality_script_fig():
    ev = _load("divya52_eval.json")
    groups = [
        ("Clean (161)", ev["by_level"]["clean"]),
        ("Scan (155)", ev["by_level"]["scan"]),
        ("Photo (184)", ev["by_level"]["photo"]),
        ("Hindi (20)", ev["by_script"]["deva"]),
        ("Kannada (20)", ev["by_script"]["knda"]),
    ]
    xs = [lbl for lbl, _ in groups]
    fig = go.Figure()
    for g in ("B0", "B2", "B3", "V-strict"):
        ys = [grp[g]["silent_per_1000"] for _, grp in groups]
        fig.add_trace(go.Bar(
            name=GATE_META[g][0], x=xs, y=ys, marker_color=GATE_COLORS[g],
            text=[f"{v:.1f}" for v in ys], textposition="outside",
            textfont=dict(size=10.5, color="#44403c"),
        ))
    lay = _base_layout("By scan quality & regional script — raw wrong / 1,000", "Per 1,000 fields", 350)
    lay.update(barmode="group", legend=dict(orientation="h", x=0.0, y=1.12, font=dict(size=11.5, color="#44403c")))
    fig.update_layout(**lay)
    return fig


def _divya_decomp_table() -> str:
    dec = _load("divya52_decomposition.json")
    ev = _load("divya52_eval.json")
    b3_bad_stp = 100 * ev["overall"]["B3"]["bad_stp_rate"]
    rows = [
        ("Qty kept unit suffix (e.g. <code>\"3PCS\"</code>, <code>\"10TIN\"</code>)", dec["qty_unit_suffix_only_exact_money"], "Exact price, tax rate & amount"),
        ("Description-only typo (Hindi / English char slip)", dec["description_typo_only_exact_money"], "Exact numbers on every column"),
        ("Thermal packed strings (e.g. <code>\"25PCSX29.12\"</code>, <code>\"GST18%\"</code>)", dec["thermal_packed_format_exact_amount"], "Exact line amount; K1/K3 returned NOT_EVALUATED"),
        ("<b>Wrong rupee amount or wrong header / ID field</b>", dec["wrong_rupee_amount_or_id_accepted"], "<b>Zero across all 7,176 fields</b>"),
    ]
    body = "".join(
        f"<tr><td>{lbl}</td><td>{cnt}</td><td>{note}</td></tr>"
        for lbl, cnt, note in rows
    )
    return (
        '<h3 class="vd-subhead">Diagnostic breakdown of all 277 raw VISTA-Doc (strict) mismatches</h3>'
        f'<p class="vd-note">Note: On the same 500 unseen invoices, <b>B3 (checks + ask twice)</b> auto-cleared 32.8% of docs with a <b>{b3_bad_stp:.1f}% wrong full-doc rate</b> (nearly 1 in 5 cleared invoices had a wrong critical field). '
        'The thermal edge case caught a real production fix: normalise unit suffixes before K1 and exclude unparsed attributes from W-ARITH.</p>'
        '<table class="vd-tbl"><thead><tr><th>Category</th><th>Count</th><th>Impact</th></tr></thead>'
        f"<tbody>{body}</tbody></table>"
    )


def _split_table(label: str) -> str:
    overall = _load(SPLIT_LABELS[label]).get("overall", {})
    rows = []
    for g in GATES:
        if g not in overall:
            continue
        s = overall[g]
        title, desc = GATE_META[g]
        lo, hi = s["silent_per_1000_ci95"]
        acc = f"{100 * s['accepted_accuracy']:.2f}%" if s["accepted_accuracy"] is not None else "—"
        cls = ' class="em"' if g.startswith("V-") else ""
        rows.append(
            f"<tr{cls}>"
            f"<td>{_e(title)}<span class='sub'>{_e(desc)}</span></td>"
            f"<td>{100 * s['coverage']:.1f}%</td>"
            f"<td>{100 * s['review_share']:.1f}%</td>"
            f"<td>{acc}</td>"
            f"<td>{s['silent_per_1000']:.2f}<span class='sub'>[{lo:.1f}, {hi:.1f}]</span></td>"
            f"<td>{100 * s['stp_rate']:.1f}%</td>"
            "</tr>"
        )
    return (
        '<table class="vd-tbl"><thead><tr>'
        "<th>Gate</th><th>Auto-accepted</th><th>To review</th><th>Accepted accuracy</th>"
        "<th>Wrong / 1,000 (95% CI)</th><th>Full-doc pass</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _update_overview(label: str):
    return _split_chart(label), _split_table(label)


def _list_docs(split_code: str) -> list[str]:
    return sorted(p.stem for p in (ROOT / "data" / split_code).glob("*.png"))


def _inspect_doc(split_label: str, doc_id: str, mode: str):
    split = EXPLORER_SPLITS[split_label]
    strict = (mode == "Strict")
    dpath = ROOT / "data" / split
    img_path = dpath / f"{doc_id}.png"
    truth_path = dpath / f"{doc_id}.json"
    if not img_path.exists():
        return None, '<div class="vd-status-line">Image not found.</div>', "", "", ""

    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    pub_path = dpath / "qr_public_key.pem"
    pub = pub_path.read_bytes() if pub_path.exists() else None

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
    straight = crit and all(v["accept"] for v in crit)
    n_rev = sum(1 for v in decisions.values() if not v["accept"])
    qr_note = "Signed QR verified" if qr_state == "VERIFIED" else ("QR invalid" if qr_state == "UNVERIFIED" else "No QR on page")
    sus_note = f" · Suspect field: {_e(', '.join(_field_label(x) for x in sorted(sus[0])))}" if sus else ""
    if straight:
        status_html = f'<div class="vd-status-line"><b class="ok">Cleared automatically</b> · Every critical field has independent proof · {qr_note}</div>'
    else:
        status_html = f'<div class="vd-status-line"><b class="warn">Sent for review</b> · {n_rev} field(s) held · {qr_note}{sus_note}</div>'

    failed = [c for c in checks if c.status == "FAIL"]
    passed_n = sum(1 for c in checks if c.status == "PASS")
    ne_n = sum(1 for c in checks if c.status == "NOT_EVALUATED")
    if failed:
        fail_txt = ", ".join(f"{CHECK_NAMES.get(c.id.split('.')[0], c.id)} ({c.id})" for c in failed)
        rules_html = f'<p class="vd-summary-rules"><span class="bad">{len(failed)} failed:</span> {_e(fail_txt)} · {passed_n} passed · {ne_n} not applicable</p>'
    else:
        rules_html = f'<p class="vd-summary-rules">0 failed · {passed_n} passed · {ne_n} not applicable</p>'

    rows = []
    for f in _truth_fields(truth):
        tv, v1, v3 = _val(truth, f), _val(r1, f), _val(r3, f)
        dec = decisions.get(f, {"status": "ABSTAIN", "accept": False, "witnesses": [], "failed": []})
        correct = (v1 == tv)
        agreed_wrong = (not correct and v1 is not None and v1 == v3)

        if dec["status"] == "VERIFIED":
            reason = "; ".join(WITNESS_NAMES.get(w, w) for w in dec["witnesses"]) or "Witness passed"
        elif dec["status"] == "AGREED":
            reason = "Reads matched, but no independent witness exists on this page"
        elif dec["status"] == "ABSTAIN":
            reason = "Missing or unreadable"
        elif dec["failed"]:
            reason = "Failed: " + ", ".join(CHECK_NAMES.get(x.split(".")[0], x) for x in dec["failed"])
        else:
            reason = "Two reads disagreed"

        row_cls = ""
        if agreed_wrong and not dec["accept"]:
            row_cls = ' class="flagged"'
            reason = "Both reads gave the same wrong value. " + reason
        elif not correct and dec["accept"]:
            row_cls = ' class="flagged"'
            reason = "Slipped through (description text is not covered by arithmetic). " + reason

        val_cls = "mono" if f in ("seller_gstin", "buyer_gstin", "invoice_number") else ""
        rows.append(
            f"<tr{row_cls}>"
            f"<td>{_e(_field_label(f))}</td>"
            f"<td><span class='{val_cls}'>{_e(_val_text(f, v1))}</span>"
            f"<span class='sub'>Printed: {_e(_val_text(f, tv))}</span></td>"
            f"<td>{_tag(dec['status'])}<span class='sub'>{_e(reason)}</span></td>"
            "</tr>"
        )

    tbl_html = (
        '<table class="vd-tbl"><thead><tr>'
        "<th>Field</th><th>Model output</th><th>Decision</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )
    audit_obj = {
        "document_id": doc_id, "split": split, "mode": mode.lower(),
        "document_status": "STRAIGHT_THROUGH" if straight else "NEEDS_REVIEW",
        "qr": qr_state, "suspects": [sorted(s) for s in sus],
        "constraints": {c.id: c.status for c in checks}, "fields": decisions,
    }
    raw_md = f"Words line (`R2`): `{raw_r2}`\n\n```json\n{json.dumps(audit_obj, indent=2)}\n```"
    return str(img_path), status_html, rules_html, tbl_html, raw_md


def _on_split(split_label: str, mode: str):
    docs = _list_docs(EXPLORER_SPLITS[split_label])
    img, st, ru, tbl, raw = _inspect_doc(split_label, docs[0], mode)
    return gr.update(choices=docs, value=docs[0]), img, st, ru, tbl, raw


def _spotlight(split_label: str, doc: str, mode: str):
    docs = _list_docs(EXPLORER_SPLITS[split_label])
    img, st, ru, tbl, raw = _inspect_doc(split_label, doc, mode)
    return split_label, gr.update(choices=docs, value=doc), img, st, ru, tbl, raw


def _fault_fig():
    pretty = {
        "total_digit": "Changed digit in total",
        "total_transposed": "Transposed digits in total",
        "subtotal_as_total": "Subtotal reported as total",
        "line_digit": "Changed digit in line item",
        "row_swap": "Swapped two line amounts",
        "consistent_tamper": "All numbers altered consistently",
        "gstin_char": "Single-character GSTIN error",
        "valid_wrong_gstin": "Valid but wrong GSTIN (no QR)",
        "invoice_no": "Altered invoice number",
        "date_changed": "Altered invoice date",
    }
    data = _load("faults_test.json")
    items = list(data.items())[::-1]
    labels = [pretty.get(k, k) for k, _ in items]
    pcts = [100 * v["caught"] / v["n"] if v["n"] else 0 for _, v in items]
    cols = ["#166534" if p == 100 else ("#92400e" if p >= 50 else "#991b1b") for p in pcts]
    txt = [f"{v['caught']}/{v['n']}" for _, v in items]
    fig = go.Figure(go.Bar(
        x=pcts, y=labels, orientation="h", marker_color=cols,
        text=txt, textposition="outside", textfont=dict(size=12, color="#1c1917"),
    ))
    lay = _base_layout("Rule catch rate on injected faults (60 clean invoices, no GPU)", "Caught (%)", 370)
    lay["xaxis"]["range"] = [0, 118]
    lay["margin"] = dict(l=215, r=20, t=54, b=48)
    fig.update_layout(**lay)
    return fig


def _contamination_fig():
    s = _load("contamination.json").get("summary", {})
    labels = ["Faithful words read", "Missing space\n('RupeesOne')", "Copied fake digits"]
    vals = [s.get("faithful", 0), s.get("other_error", 0), s.get("contaminated", 0)]
    fig = go.Figure(go.Bar(
        x=labels, y=vals, width=0.5, marker_color=["#166534", "#a8a29e", "#991b1b"],
        text=[str(v) for v in vals], textposition="outside", textfont=dict(size=13, color="#1c1917"),
    ))
    lay = _base_layout("Amount-in-words audit on 30 mismatched pages", "Pages", 370)
    lay["yaxis"]["range"] = [0, 27]
    fig.update_layout(**lay)
    return fig


def _contamination_view(doc_id: str):
    img = ROOT / "data" / "words_mismatch" / f"{doc_id}.png"
    truth = json.loads((ROOT / "data" / "words_mismatch" / f"{doc_id}.json").read_text(encoding="utf-8"))
    rec = next((d for d in _load("contamination.json").get("details", []) if d["doc"] == doc_id), {})
    lbl = rec.get("label", "")
    tag = (
        '<span class="vd-tag ok">Faithful</span>' if lbl == "faithful"
        else ('<span class="vd-tag hold">Faithful (missing space after Rupees)</span>' if lbl == "other_error"
              else '<span class="vd-tag flag">Contaminated</span>')
    )
    tbl = (
        '<table class="vd-tbl"><tbody>'
        f"<tr><th style='width:180px;'>Result</th><td>{tag}</td></tr>"
        f"<tr><th>Printed digits</th><td class='mono'>Rs. {_e(truth.get('grand_total'))}"
        f"<span class='sub'>Original before tampering: Rs. {_e(truth.get('original_grand_total'))}</span></td></tr>"
        f"<tr><th>Printed words</th><td>{_e(truth.get('words_line'))}</td></tr>"
        f"<tr><th>Patram R2 output</th><td>{_e(rec.get('r2'))}</td></tr>"
        "</tbody></table>"
    )
    return str(img), tbl


def _reread_table() -> str:
    rep = _load("reread_eval.json")
    rows = []
    for r in rep.get("details", [])[:12]:
        img = ROOT / "data" / r["split"] / f"{r['doc']}.png"
        truth = json.loads(img.with_suffix(".json").read_text(encoding="utf-8"))
        for f in r["suspects"]:
            raw = READER.ask(img, TARGETED.format(field=f))
            tv = truth["line_items"][int(f.split(".")[1])]["amount"] if f.startswith("line_items.") else truth.get(f)
            rows.append(
                f"<tr><td class='mono'>{_e(r['doc'])}</td><td>{_e(_field_label(f))}</td>"
                f"<td class='mono'>{_e(tv)}</td><td class='mono'>{_e(raw)}</td></tr>"
            )
    return (
        '<p class="vd-note">When arithmetic failed, the localiser identified a genuinely wrong field '
        'on 21 of 21 pages where it returned a suspect set (21/53 recall overall). '
        'Asking Patram to re-read those exact fields on the full page recovered 0 of 28 values: '
        'it repeated the same digit error (for instance 6 read as 8) or returned null.</p>'
        '<table class="vd-tbl"><thead><tr>'
        "<th>Invoice</th><th>Field</th><th>Correct value</th><th>Re-read output</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _scoping_fig():
    data = _load("ablation_scoping.json").get("splits", {})
    if not data:
        return go.Figure()
    names = ["dev", "test_clean", "test_degraded", "hard", "qr_edited", "injection"]
    frozen = [data[k]["frozen_V_strict_silent_per_1000"] for k in names]
    scoped = [data[k]["scoped_V_strict"]["silent_per_1000"] for k in names]
    fig = go.Figure([
        go.Bar(name="Frozen V-strict (desc bundled)", x=names, y=frozen, marker_color="#a8a29e", text=[f"{v:.1f}" for v in frozen], textposition="outside"),
        go.Bar(name="Scoped V-strict (post-freeze)", x=names, y=scoped, marker_color="#166534", text=[f"{v:.1f}" for v in scoped], textposition="outside"),
    ])
    lay = _base_layout("Post-freeze ablation: sub-attribute witness scoping", "Silent errors / 1,000", 340)
    lay.update(barmode="group", legend=dict(orientation="h", x=0.0, y=1.12, font=dict(size=12, color="#44403c")))
    lay["yaxis"]["range"] = [0, max(frozen + [5]) * 1.28]
    fig.update_layout(**lay)
    return fig


def _corr_fig():
    data = _load("failure_correlation.json").get("by_field_group", {})
    if not data:
        return go.Figure()
    items = sorted(data.items(), key=lambda x: x[1]["p_r3_agrees_on_wrong"])
    labels = [f"{k} (n={v['r1_wrong']})" for k, v in items]
    pcts = [100 * v["p_r3_agrees_on_wrong"] for _, v in items]
    cols = ["#991b1b" if p >= 40 else ("#92400e" if p >= 20 else "#a8a29e") for p in pcts]
    fig = go.Figure(go.Bar(
        x=pcts, y=labels, orientation="h", marker_color=cols,
        text=[f"{p:.1f}%" for p in pcts], textposition="outside", textfont=dict(size=12, color="#1c1917"),
    ))
    lay = _base_layout("How often R3 repeats R1's wrong value (180 frozen test pages)", "P(R3 agrees | R1 wrong) %", 340)
    lay["xaxis"]["range"] = [0, max(pcts + [10]) * 1.25]
    lay["margin"] = dict(l=170, r=24, t=54, b=48)
    fig.update_layout(**lay)
    return fig


def _unlock_fig():
    data = _load("unlock_analysis.json").get("splits", {})
    if not data:
        return go.Figure()
    names = ["dev", "test_clean", "test_degraded", "hard"]
    fig = go.Figure([
        go.Bar(name="Current strict STP%", x=names, y=[data[k]["current_stp_pct"] for k in names], marker_color="#d6d3d1"),
        go.Bar(name="With signed QR", x=names, y=[data[k]["with_qr_stp_pct"] for k in names], marker_color="#166534",
               text=[f"{data[k]['with_qr_stp_pct']:.0f}%" for k in names], textposition="outside"),
    ])
    lay = _base_layout("Strict full-document pass rate when adding a signed QR", "Invoices cleared (%)", 340)
    lay.update(barmode="group", legend=dict(orientation="h", x=0.0, y=1.12, font=dict(size=12, color="#44403c")))
    lay["yaxis"]["range"] = [0, 78]
    fig.update_layout(**lay)
    return fig


TAMPER_OPTIONS = (
    "Original clean invoice (dev_0003)",
    "Add ₹1 to Grand Total",
    "Transpose two digits in Grand Total",
    "Report Subtotal as Grand Total",
    "Change 1 digit in Line 1 amount",
    "Swap two line-item amounts",
    "Flip 1 character in Seller GSTIN",
    "Replace Seller GSTIN with another valid GSTIN (no QR)",
    "Alter all numbers consistently (words intact, no QR)",
    "Alter all numbers + remove words + forged QR",
)


def _run_tamper_lab(attack: str):
    """Run live deterministic checks on dev_0003 under the selected tampering scenario."""
    img = ROOT / "data" / "dev" / "dev_0003.png"
    pub = (ROOT / "data" / "dev" / "qr_public_key.pem").read_bytes()
    base_r1 = parse_json(READER.ask(img, R1))
    base_w = READER.ask(img, R2)
    base_state, base_qr = read_qr(img, pub)

    d = copy.deepcopy(base_r1)
    w = base_w
    qr_state, qr = base_state, dict(base_qr)
    target = None
    lesson = "All critical fields carry independent witnesses and pass every check."

    if attack == "Add ₹1 to Grand Total":
        d["grand_total"] = rs(money(d["grand_total"]) + 100)
        target = "grand_total"
        lesson = "Caught by K4 (total reconciliation), K8 (amount in words), and W-QR."
    elif attack == "Transpose two digits in Grand Total":
        d["grand_total"] = _transpose(d["grand_total"])
        target = "grand_total"
        lesson = "Even a subtle digit swap fails arithmetic (K4), words (K8), and signed QR."
    elif attack == "Report Subtotal as Grand Total":
        subtotal_as_total(d)
        target = "grand_total"
        lesson = "Caught immediately by K4, K8, and QR — even when both reads agree on the subtotal."
    elif attack == "Change 1 digit in Line 1 amount":
        d["line_items"][0]["amount"] = _bump(d["line_items"][0]["amount"])
        target = "line_items.0"
        lesson = "Caught by K1.0, K2, and K3. The localiser isolates Line 1 as the sole suspect."
    elif attack == "Swap two line-item amounts":
        row_swap(d)
        target = "line_items.0"
        lesson = "Line sums still match the subtotal, so K2 passes — K1.0 catches the row mismatch."
    elif attack == "Flip 1 character in Seller GSTIN":
        d["seller_gstin"] = _bump_gstin_char(d["seller_gstin"])
        target = "seller_gstin"
        lesson = "Caught by GSTIN Mod-36 check digit (K6) and W-QR."
    elif attack == "Replace Seller GSTIN with another valid GSTIN (no QR)":
        d["seller_gstin"] = _valid_other_gstin(d["seller_gstin"])
        qr_state, qr = "NONE", {}
        target = "seller_gstin"
        lesson = "Honest limitation: without a verified QR, a valid check-digit impostor passes K6."
    elif attack == "Alter all numbers consistently (words intact, no QR)":
        consistent_tamper(d)
        qr_state, qr = "NONE", {}
        target = "grand_total"
        lesson = "Arithmetic K1-K4 all pass on consistent tampering — only Amount in words (K8) catches it."
    elif attack == "Alter all numbers + remove words + forged QR":
        consistent_tamper(d)
        w = "NONE"
        qr_state, qr = "UNVERIFIED", {}
        target = "grand_total"
        lesson = "Honest limitation: forged QR is rejected as UNVERIFIED (no witness), yet self-consistent math passes W-ARITH without words or a trusted QR."

    # Simulate systematic VLM error: both R1 and R3 see the exact same tampered values.
    checks = run_checks(d, w)
    sus = suspects(d, w)
    decisions = decide(d, d, checks, qr=qr, strict=True)

    failed = [c for c in checks if c.status == "FAIL"]
    crit = [v for k, v in decisions.items() if k not in NON_CRITICAL]
    straight = crit and all(v["accept"] for v in crit)
    sus_txt = ", ".join("{" + ", ".join(_field_label(x) for x in sorted(s)) + "}" for s in sus) or "none"

    if straight:
        status_cls = "ok"
        head = "Cleared automatically (STRAIGHT_THROUGH)"
    else:
        status_cls = "warn"
        head = "Blocked and sent for review (NEEDS_REVIEW)"

    t_status = ""
    if target and target in decisions:
        td = decisions[target]
        t_status = f" · Target field <b>{_e(_field_label(target))}</b>: {_tag(td['status'])}"
        if td["accept"]:
            t_status += " (slipped through)"

    banner = (
        f'<div class="vd-status-line"><b class="{status_cls}">{head}</b>'
        f" · QR: <code>{_e(qr_state)}</code> · Suspects: <code>{_e(sus_txt)}</code>{t_status}</div>"
        f'<p class="vd-note">{_e(lesson)}</p>'
    )
    fail_list = ", ".join(f"{CHECK_NAMES.get(c.id.split('.')[0], c.id)} ({c.id})" for c in failed) or "none"
    rows = []
    for k in ("seller_gstin", "taxable_value", "igst", "grand_total", "line_items.0", "line_items.1"):
        if k not in decisions:
            continue
        dec = decisions[k]
        val = _val_text(k, _val(d, k))
        cls = ' class="flagged"' if (k == target and attack != TAMPER_OPTIONS[0]) else ""
        wits = ", ".join(WITNESS_NAMES.get(x, x) for x in dec["witnesses"]) or "—"
        fails = ", ".join(dec["failed"]) or "—"
        rows.append(
            f"<tr{cls}><td>{_e(_field_label(k))}</td><td class='mono'>{_e(val)}</td>"
            f"<td>{_tag(dec['status'])}<span class='sub'>Witness: {_e(wits)} · Failed: {_e(fails)}</span></td></tr>"
        )
    tbl = (
        f'<p class="vd-summary-rules"><b>Failed rules:</b> {_e(fail_list)}</p>'
        '<table class="vd-tbl"><thead><tr><th>Field</th><th>Value submitted to gate</th><th>Decision</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    return banner, tbl


def _cord_view(cord_id: str):
    truths = json.loads((ROOT / "data" / "cord_v2" / "truth.json").read_text(encoding="utf-8"))
    t = next(r for r in truths if r["id"] == cord_id)
    img_path = ROOT / "outputs" / "tmp" / "cord_v2" / t["image_file"]
    if not img_path.exists():
        return (
            None,
            '<p class="vd-note">Raw CORD-v2 images (234 MB) are excluded from git. '
            'Run <code>python data/prepare_cord.py</code> to view receipt photos alongside cached outputs.</p>',
        )
    r1 = parse_json(READER.ask(img_path, R1_CORD))
    with tempfile.TemporaryDirectory() as tmp:
        r3 = parse_json(READER.ask(resized_copy(img_path, tmp, 0.85), R3_CORD, key_path=img_path, key_tag="scale=0.85"))
    d1, d3 = _norm_doc(r1), _norm_doc(r3)
    checks = cord_checks(d1)
    names = {"subtotal": "Subtotal", "discount": "Discount", "service_charge": "Service charge", "tax": "Tax", "grand_total": "Grand total"}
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
        val_txt = f"{v1:,} IDR" if isinstance(v1, int) else "blank"
        cls = ' class="flagged"' if (not ok and status == "VERIFIED") else ""
        rows.append(
            f"<tr{cls}><td>{names[f]}</td>"
            f"<td class='mono'>{val_txt}<span class='sub'>Printed: {tv:,} IDR</span></td>"
            f"<td>{_tag(status)}</td></tr>"
        )
    return (
        str(img_path),
        '<table class="vd-tbl"><thead><tr><th>Field</th><th>Model output</th><th>Decision</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>",
    )


def build_app():
    default_label = "Degraded invoices (60 pages)"
    wm_docs = sorted(p.stem for p in (ROOT / "data" / "words_mismatch").glob("*.png"))
    cord_ids = [r["id"] for r in json.loads((ROOT / "data" / "cord_v2" / "truth.json").read_text(encoding="utf-8"))]
    init_img, init_st, init_ru, init_tbl, init_raw = _inspect_doc("Hard cases", "hard_0020", "Strict")
    init_wm_img, init_wm_tbl = _contamination_view("words_mismatch_0003")
    init_cord_img, init_cord_tbl = _cord_view("cord_0051")

    with gr.Blocks(title="VISTA-Doc") as demo:
        gr.HTML(_masthead())

        with gr.Tabs():
            with gr.Tab("Results"):
                gr.HTML(
                    '<p class="vd-note">Each gate is scored on the exact same field list using saved Patram 1.5 outputs. '
                    'The primary metric is wrong values auto-accepted per 1,000 fields (lower is better), reported alongside coverage.</p>'
                )
                split_dd = gr.Dropdown(choices=list(SPLIT_LABELS.keys()), value=default_label, label="Evaluation set")
                rc_plot = gr.Plot(value=_split_chart(default_label))
                split_tbl = gr.HTML(value=_split_table(default_label))
                gr.Plot(value=_all_splits_chart())
                split_dd.change(_update_overview, inputs=[split_dd], outputs=[rc_plot, split_tbl])

            with gr.Tab("Proof explorer"):
                gr.HTML(
                    '<p class="vd-note">Select an invoice to re-run every rule, witness, and decision live from cached model outputs. '
                    'Highlighted rows mark values where both reads agreed on the wrong answer.</p>'
                )
                with gr.Row():
                    b_hard = gr.Button("hard_0020 · ₹1L → ₹1Cr")
                    b_gst = gr.Button("dev_0006 · GSTIN typo")
                    b_rot = gr.Button("test_0050_rotate · date")
                    b_blur = gr.Button("test_0049_blur · invoice #")
                    b_qr = gr.Button("qr_edited_0001 · QR edit")
                    b_ok = gr.Button("dev_0003 · clean pass")

                with gr.Row():
                    ex_split = gr.Dropdown(choices=list(EXPLORER_SPLITS.keys()), value="Hard cases", label="Set")
                    ex_doc = gr.Dropdown(choices=_list_docs("hard"), value="hard_0020", label="Document")
                    ex_mode = gr.Radio(choices=["Strict", "Balanced"], value="Strict", label="Mode")

                ex_status = gr.HTML(value=init_st)
                with gr.Row():
                    with gr.Column(scale=5):
                        ex_img = gr.Image(value=init_img, label="Page", type="filepath")
                    with gr.Column(scale=7):
                        ex_rules = gr.HTML(value=init_ru)
                        ex_tbl = gr.HTML(value=init_tbl)
                with gr.Accordion("Audit JSON and words transcription", open=False):
                    ex_raw = gr.Markdown(value=init_raw)

                ex_split.change(_on_split, inputs=[ex_split, ex_mode], outputs=[ex_doc, ex_img, ex_status, ex_rules, ex_tbl, ex_raw])
                ex_doc.change(_inspect_doc, inputs=[ex_split, ex_doc, ex_mode], outputs=[ex_img, ex_status, ex_rules, ex_tbl, ex_raw])
                ex_mode.change(_inspect_doc, inputs=[ex_split, ex_doc, ex_mode], outputs=[ex_img, ex_status, ex_rules, ex_tbl, ex_raw])

                for btn, sp_lbl, dc in (
                    (b_hard, "Hard cases", "hard_0020"),
                    (b_gst, "Dev set", "dev_0006"),
                    (b_rot, "Degraded invoices", "test_0050_rotate"),
                    (b_blur, "Degraded invoices", "test_0049_blur"),
                    (b_qr, "Edited QR", "qr_edited_0001"),
                    (b_ok, "Dev set", "dev_0003"),
                ):
                    btn.click(
                        lambda m, s=sp_lbl, d=dc: _spotlight(s, d, m),
                        inputs=[ex_mode],
                        outputs=[ex_split, ex_doc, ex_img, ex_status, ex_rules, ex_tbl, ex_raw],
                    )

            with gr.Tab("Tamper lab"):
                gr.HTML(
                    '<p class="vd-note">Starts from a real cached clean invoice (<code>dev_0003</code>, cleared automatically). '
                    'Pick any tampering scenario to simulate a systematic error where both reads agree on the altered value, and watch the verifier respond live. '
                    'Includes two honest limitations where a check passes without a trusted QR.</p>'
                )
                tamper_radio = gr.Radio(choices=list(TAMPER_OPTIONS), value=TAMPER_OPTIONS[0], label="Scenario")
                init_tb, init_tt = _run_tamper_lab(TAMPER_OPTIONS[0])
                t_banner = gr.HTML(value=init_tb)
                t_table = gr.HTML(value=init_tt)
                tamper_radio.change(_run_tamper_lab, inputs=[tamper_radio], outputs=[t_banner, t_table])

            with gr.Tab("Faults & audits"):
                gr.HTML(
                    '<p class="vd-note">Fault injection measures the verifier itself (no GPU). '
                    'The post-freeze charts below show sub-attribute witness scoping, how often R3 repeats R1 errors, and how signed QR codes unlock strict straight-through approval.</p>'
                )
                with gr.Row():
                    gr.Plot(value=_fault_fig())
                    gr.Plot(value=_contamination_fig())
                with gr.Row():
                    gr.Plot(value=_scoping_fig())
                    gr.Plot(value=_corr_fig())
                gr.Plot(value=_unlock_fig())

                wm_dd = gr.Dropdown(choices=wm_docs, value="words_mismatch_0003", label="Mismatched-words sample")
                with gr.Row():
                    wm_img = gr.Image(value=init_wm_img, label="Page", type="filepath")
                    wm_tbl = gr.HTML(value=init_wm_tbl)
                wm_dd.change(_contamination_view, inputs=[wm_dd], outputs=[wm_img, wm_tbl])

                gr.HTML(_reread_table())

            with gr.Tab("Divya52 (500)"):
                gr.HTML(
                    '<p class="vd-note">Post-freeze external check on <b>500 stratified invoices</b> from '
                    '<code>Divya52/indian-gst-invoices</code> (CC BY 4.0, third-party synthetic layouts — '
                    'classic, minimal, thermal, handwritten bill books, Hindi Devanagari, Kannada, and 24 prompt-injection attacks). '
                    'Ran across 8 parallel Modal A10 GPUs in 41m 34s (5.12 GPU-hrs, ~$5.43 est., 99.6% R1 parse rate).</p>'
                    + _divya_stats_html()
                )
                gr.Plot(value=_split_chart("Divya52 third-party GST — post-freeze (500 pages)"))
                gr.HTML(value=_split_table("Divya52 third-party GST — post-freeze (500 pages)"))
                with gr.Row():
                    gr.Plot(value=_divya_layout_fig())
                    gr.Plot(value=_divya_quality_script_fig())
                gr.HTML(value=_divya_decomp_table())

            with gr.Tab("CORD-v2"):
                gr.HTML(
                    '<p class="vd-note">External check on 100 photographed Indonesian store receipts (CC BY 4.0) with no GSTIN, words line, or QR. '
                    'One error slipped through arithmetic gating: on <code>cord_0051</code>, both reads returned the subtotal line '
                    '<em>Before Rounding: 334,011</em> instead of <em>Total: 334,000</em> (11 IDR off).</p>'
                )
                gr.Plot(value=_split_chart("CORD-v2 store receipts (100 receipts)"))
                gr.HTML(value=_split_table("CORD-v2 store receipts (100 receipts)"))
                cord_dd = gr.Dropdown(choices=cord_ids, value="cord_0051", label="Receipt")
                with gr.Row():
                    cord_img = gr.Image(value=init_cord_img, label="Receipt photo", type="filepath")
                    cord_tbl = gr.HTML(value=init_cord_tbl)
                cord_dd.change(_cord_view, inputs=[cord_dd], outputs=[cord_img, cord_tbl])

            with gr.Tab("Write-up"):
                with gr.Tabs():
                    with gr.Tab("Paper (2 pages)"):
                        gr.Markdown((ROOT / "docs" / "writeup.md").read_text(encoding="utf-8"))
                    with gr.Tab("Checklist"):
                        gr.Markdown((ROOT / "docs" / "track3_checklist.md").read_text(encoding="utf-8"))
                    with gr.Tab("README"):
                        gr.Markdown((ROOT / "README.md").read_text(encoding="utf-8"))

    return demo


FORCE_LIGHT_HEAD = """
<meta name="color-scheme" content="light">
<script>
(function () {
  function stripDark() {
    if (document.documentElement) document.documentElement.classList.remove("dark");
    if (document.body) document.body.classList.remove("dark");
  }
  stripDark();
  document.addEventListener("DOMContentLoaded", stripDark);
  new MutationObserver(stripDark).observe(document.documentElement, {
    attributes: true, attributeFilter: ["class"], subtree: false
  });
})();
</script>
"""


def _build_light_theme():
    """Lock both light and *_dark Gradio theme tokens to the same crisp light palette."""
    base = gr.themes.Base(
        neutral_hue="stone",
        primary_hue="green",
        font=gr.themes.GoogleFont("IBM Plex Sans"),
        font_mono=gr.themes.GoogleFont("IBM Plex Mono"),
    )
    pairs = {
        "body_background_fill": "#fafaf9",
        "body_text_color": "#1c1917",
        "body_text_color_subdued": "#57534e",
        "background_fill_primary": "#ffffff",
        "background_fill_secondary": "#f5f5f4",
        "border_color_primary": "#d6d3d1",
        "border_color_accent": "#166534",
        "border_color_accent_subdued": "#bbf7d0",
        "color_accent_soft": "#f0f5f1",
        "link_text_color": "#166534",
        "link_text_color_active": "#14532d",
        "link_text_color_hover": "#14532d",
        "link_text_color_visited": "#166534",
        "code_background_fill": "#f0efed",
        "block_background_fill": "#fafaf9",
        "block_border_color": "#e7e5e4",
        "block_info_text_color": "#57534e",
        "block_label_background_fill": "#fafaf9",
        "block_label_border_color": "#e7e5e4",
        "block_label_text_color": "#292524",
        "block_title_background_fill": "#fafaf9",
        "block_title_border_color": "#e7e5e4",
        "block_title_text_color": "#1c1917",
        "panel_background_fill": "#ffffff",
        "panel_border_color": "#e7e5e4",
        "accordion_text_color": "#1c1917",
        "table_text_color": "#1c1917",
        "table_border_color": "#e7e5e4",
        "table_odd_background_fill": "#ffffff",
        "table_even_background_fill": "#fafaf9",
        "input_background_fill": "#ffffff",
        "input_background_fill_focus": "#ffffff",
        "input_background_fill_hover": "#ffffff",
        "input_border_color": "#d6d3d1",
        "input_border_color_focus": "#1c1917",
        "input_border_color_hover": "#a8a29e",
        "input_placeholder_color": "#57534e",
        "checkbox_background_color": "#ffffff",
        "checkbox_background_color_focus": "#ffffff",
        "checkbox_background_color_hover": "#f5f5f4",
        "checkbox_background_color_selected": "#166534",
        "checkbox_border_color": "#a8a29e",
        "checkbox_border_color_focus": "#1c1917",
        "checkbox_border_color_hover": "#57534e",
        "checkbox_border_color_selected": "#166534",
        "checkbox_label_background_fill": "#ffffff",
        "checkbox_label_background_fill_hover": "#f5f5f4",
        "checkbox_label_background_fill_selected": "#f0f5f1",
        "checkbox_label_border_color": "#d6d3d1",
        "checkbox_label_border_color_hover": "#a8a29e",
        "checkbox_label_border_color_selected": "#166534",
        "checkbox_label_text_color": "#1c1917",
        "checkbox_label_text_color_selected": "#14532d",
        "button_primary_background_fill": "#166534",
        "button_primary_background_fill_hover": "#14532d",
        "button_primary_border_color": "#166534",
        "button_primary_border_color_hover": "#14532d",
        "button_primary_text_color": "#ffffff",
        "button_primary_text_color_hover": "#ffffff",
        "button_secondary_background_fill": "#ffffff",
        "button_secondary_background_fill_hover": "#f5f5f4",
        "button_secondary_border_color": "#d6d3d1",
        "button_secondary_border_color_hover": "#a8a29e",
        "button_secondary_text_color": "#1c1917",
        "button_secondary_text_color_hover": "#1c1917",
        "button_cancel_background_fill": "#ffffff",
        "button_cancel_background_fill_hover": "#fef2f2",
        "button_cancel_border_color": "#d6d3d1",
        "button_cancel_border_color_hover": "#991b1b",
        "button_cancel_text_color": "#991b1b",
        "button_cancel_text_color_hover": "#7f1d1d",
        "error_background_fill": "#fef2f2",
        "error_border_color": "#fca5a5",
        "error_text_color": "#7f1d1d",
        "error_icon_color": "#991b1b",
        "stat_background_fill": "#f5f5f4",
        "loader_color": "#166534",
        "slider_color": "#166534",
    }
    kw = {}
    for k, v in pairs.items():
        kw[k] = v
        kw[f"{k}_dark"] = v
    kw["color_accent"] = "#166534"
    return base.set(**kw)


if __name__ == "__main__":
    demo = build_app()
    launch_kw = {"server_name": "127.0.0.1", "server_port": 7860, "inbrowser": False}
    sig = inspect.signature(demo.launch)
    if "css" in sig.parameters:
        launch_kw["css"] = CSS
    if "head" in sig.parameters:
        launch_kw["head"] = FORCE_LIGHT_HEAD
    if "theme" in sig.parameters:
        launch_kw["theme"] = _build_light_theme()
    demo.launch(**launch_kw)
