"""VISTA-Doc — Clean, plain-English Gradio dashboard (100% offline, GPU-free).

Shows results, simple explanations, interactive charts, and live field-by-field
proofs computed directly from the 924 cached Patram 1.5 responses in `outputs/cache/`.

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
    "Blurry, tilted & worn invoices (60 pages)": "test_degraded_eval.json",
    "Clean unseen invoices (60 pages)": "test_clean_eval.json",
    "Hard invoices with missing fields (30 pages)": "hard_eval.json",
    "Edited totals with signed QR (15 pages)": "qr_edited_eval.json",
    "Invoices with fake footer instructions (15 pages)": "injection_eval.json",
    "Real Indonesian receipts — CORD-v2 (100 receipts)": "cord_v2_eval.json",
    "Tuning set — Dev (40 pages)": "dev_eval.json",
}
EXPLORER_SPLITS = {
    "Hard invoices (30)": "hard",
    "Blurry, tilted & worn (60)": "test_degraded",
    "Clean unseen (60)": "test_clean",
    "Tuning set / Dev (40)": "dev",
    "Tampered QR (15)": "qr_edited",
    "Fake instructions (15)": "injection",
}
GATES_ORDER = ("B0", "B2", "B3", "V-strict", "V-balanced")
GATE_PLAIN = {
    "B0": ("Trust AI blindly", "Accepts every answer with zero checks"),
    "B1": ("Accept non-empty answers", "Skips blanks only"),
    "B2": ("Ask AI twice", "Accepts whenever two reads agree"),
    "B3": ("Rules + Ask twice", "Blocks failed math/GST checks, accepts the rest"),
    "V-strict": ("VISTA-Doc (Strict)", "Accepts only when independent proof backs it up"),
    "V-balanced": ("VISTA-Doc (Balanced)", "Strict for numbers & IDs; allows matching company names"),
}
GATE_COLOR = {
    "B0": "#94a3b8",
    "B2": "#d97706",
    "B3": "#2563eb",
    "V-strict": "#059669",
    "V-balanced": "#0d9488",
}
FIELD_PLAIN = {
    "seller_name": "Seller Name",
    "seller_gstin": "Seller GSTIN",
    "buyer_gstin": "Buyer GSTIN",
    "invoice_number": "Invoice Number",
    "invoice_date": "Invoice Date",
    "place_of_supply": "Place of Supply",
    "taxable_value": "Subtotal (before tax)",
    "cgst": "CGST",
    "sgst": "SGST",
    "igst": "IGST",
    "discount": "Discount",
    "cess": "Cess",
    "other_charges": "Other Charges",
    "round_off": "Round Off",
    "grand_total": "Grand Total",
}
WITNESS_PLAIN = {
    "W-QR": "Signed QR matches",
    "W-WORDS": "Amount in words matches",
    "W-ARITH": "Math checks out",
    "W-CHECK": "GSTIN check digit valid",
}
CHECK_PLAIN = {
    "K1": "Qty × Price = Line total",
    "K2": "Line totals = Subtotal",
    "K3": "Tax rate × Amount = Tax",
    "K4": "Subtotal + Tax = Grand total",
    "K5": "Same-state vs inter-state tax split",
    "K6": "GSTIN checksum valid",
    "K7": "State code valid",
    "K8": "Words match Grand total",
    "K9": "Invoice date valid & not future",
}

CSS = """
:root, html, body, .gradio-container {
  color-scheme: light !important;
  background: #f4f6f9 !important;
  color: #111827 !important;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
  font-size: 16px !important;
  line-height: 1.6 !important;
}
.gradio-container {
  max-width: 1220px !important;
  margin: 0 auto !important;
  padding: 20px 24px 48px 24px !important;
}
.gradio-container p, .gradio-container li, .gradio-container label, .gradio-container span {
  color: #1f2937;
}
.gradio-container .prose, .gradio-container .md, .gradio-container .markdown-text {
  background: #ffffff;
  color: #111827 !important;
  padding: 20px 24px;
  border-radius: 12px;
  border: 1px solid #e5e7eb;
  font-size: 15.5px !important;
  line-height: 1.7 !important;
}
.gradio-container .prose h1, .gradio-container .prose h2, .gradio-container .prose h3 {
  color: #0f172a !important;
  margin-top: 1.2em;
}
.gradio-container .prose code {
  background: #f1f5f9 !important;
  color: #0f172a !important;
  padding: 2px 6px;
  border-radius: 5px;
  font-size: 0.9em;
}
.gradio-container .prose table {
  border-collapse: collapse;
  width: 100%;
  margin: 14px 0;
  font-size: 14.5px;
}
.gradio-container .prose th, .gradio-container .prose td {
  border: 1px solid #e5e7eb;
  padding: 8px 12px;
  color: #111827 !important;
}
.gradio-container .prose th {
  background: #f8fafc !important;
  font-weight: 700;
}
.gradio-container .tabs .tab-nav button {
  font-size: 15.5px !important;
  font-weight: 600 !important;
  padding: 10px 18px !important;
  color: #334155 !important;
}
.gradio-container .tabs .tab-nav button.selected {
  color: #0f172a !important;
  border-bottom: 3px solid #059669 !important;
}
.gradio-container .block, .gradio-container .form, .gradio-container .wrap {
  background: transparent;
}
.gradio-container select, .gradio-container input, .gradio-container textarea {
  background: #ffffff !important;
  color: #111827 !important;
  border: 1px solid #cbd5e1 !important;
  font-size: 15px !important;
}
.gradio-container button.secondary, .gradio-container button.primary {
  font-size: 14.5px !important;
  font-weight: 600 !important;
  border-radius: 8px !important;
  padding: 9px 14px !important;
}
.vd-hero {
  background: #ffffff;
  border: 1px solid #e5e7eb;
  border-left: 6px solid #059669;
  border-radius: 14px;
  padding: 24px 28px;
  margin-bottom: 18px;
}
.vd-hero h1 {
  margin: 0 0 8px 0;
  font-size: 1.95rem;
  font-weight: 800;
  color: #0f172a !important;
  letter-spacing: -0.02em;
}
.vd-hero p {
  margin: 0;
  font-size: 1.05rem;
  color: #374151 !important;
  line-height: 1.6;
}
.vd-kpis {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 14px;
  margin: 0 0 22px 0;
}
.vd-kpi {
  background: #ffffff;
  border: 1px solid #e5e7eb;
  border-radius: 12px;
  padding: 18px 20px;
}
.vd-kpi .num {
  font-size: 1.85rem;
  font-weight: 800;
  color: #047857 !important;
  line-height: 1.15;
}
.vd-kpi.neutral .num { color: #1e293b !important; }
.vd-kpi.note .num { color: #b45309 !important; }
.vd-kpi .lbl {
  font-size: 0.95rem;
  font-weight: 700;
  color: #111827 !important;
  margin-top: 6px;
}
.vd-kpi .sub {
  font-size: 0.87rem;
  color: #4b5563 !important;
  margin-top: 4px;
  line-height: 1.45;
}
.vd-guide {
  background: #eff6ff;
  border: 1px solid #bfdbfe;
  border-radius: 10px;
  padding: 14px 18px;
  margin: 6px 0 16px 0;
  color: #1e3a8a !important;
  font-size: 0.97rem;
  line-height: 1.6;
}
.vd-guide b { color: #172554 !important; }
.vd-card {
  background: #ffffff;
  border: 1px solid #e5e7eb;
  border-radius: 12px;
  padding: 18px 20px;
  margin: 12px 0;
}
.vd-verdict {
  padding: 16px 20px;
  border-radius: 12px;
  margin: 10px 0 14px 0;
  font-size: 1rem;
  line-height: 1.55;
}
.vd-verdict.ok { background: #ecfdf5; border: 1.5px solid #6ee7b7; color: #064e3b !important; }
.vd-verdict.warn { background: #fef2f2; border: 1.5px solid #fca5a5; color: #7f1d1d !important; }
.vd-verdict b { color: inherit !important; }
.vd-badge {
  display: inline-block;
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 0.84rem;
  font-weight: 700;
  white-space: nowrap;
}
.vd-green { background: #dcfce7; color: #14532d !important; border: 1px solid #86efac; }
.vd-amber { background: #fef3c7; color: #78350f !important; border: 1px solid #fcd34d; }
.vd-red   { background: #fee2e2; color: #7f1d1d !important; border: 1px solid #fca5a5; }
.vd-gray  { background: #e5e7eb; color: #1f2937 !important; border: 1px solid #cbd5e1; }
.vd-table-wrap { overflow-x: auto; background: #ffffff; border: 1px solid #e5e7eb; border-radius: 12px; margin-top: 8px; }
.vd-table { width: 100%; border-collapse: collapse; font-size: 0.94rem; background: #ffffff; }
.vd-table th {
  background: #f8fafc;
  color: #0f172a !important;
  text-align: left;
  padding: 12px 14px;
  border-bottom: 2px solid #cbd5e1;
  font-weight: 700;
}
.vd-table td {
  padding: 11px 14px;
  border-bottom: 1px solid #e5e7eb;
  color: #111827 !important;
  vertical-align: top;
  line-height: 1.5;
}
.vd-table tr.vd-highlight td { background: #ecfdf5 !important; font-weight: 600; }
.vd-table tr.vd-caught td { background: #fffbeb !important; }
.vd-table tr.vd-slip td { background: #fef2f2 !important; }
.vd-table .small-sub { display: block; font-size: 0.82rem; color: #4b5563 !important; font-weight: 400; margin-top: 2px; }
.vd-checks { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 14px 0; }
.vd-chip { padding: 5px 11px; border-radius: 8px; font-size: 0.86rem; font-weight: 600; }
.vd-chip.ok { background: #dcfce7; color: #14532d !important; }
.vd-chip.bad { background: #fee2e2; color: #7f1d1d !important; }
.vd-chip.skip { background: #f1f5f9; color: #475569 !important; }
"""


def _load_json(name: str):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _esc(val) -> str:
    return html.escape("" if val is None else str(val))


def _inr_paise(paise) -> str:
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


def _pretty_field(f: str) -> str:
    if f.startswith("line_items."):
        return f"Line Item {int(f.split('.')[1]) + 1}"
    return FIELD_PLAIN.get(f, f.replace("_", " ").title())


def _pretty_val(field: str, v) -> str:
    if v is None:
        return "Not shown / blank"
    if isinstance(v, tuple):
        desc, qty, unit_p, tax_r, amt = v
        return f"{qty} × {_inr_paise(unit_p)} ({tax_r}% GST) = {_inr_paise(amt)} · {desc}"
    if field in ("taxable_value", "cgst", "sgst", "igst", "grand_total", "discount", "cess", "other_charges", "round_off"):
        if isinstance(v, int):
            return _inr_paise(v)
    return str(v)


def _badge(status: str) -> str:
    if status == "VERIFIED":
        return '<span class="vd-badge vd-green">Verified — safe to accept</span>'
    if status == "AGREED":
        return '<span class="vd-badge vd-amber">No proof — please glance</span>'
    if status == "REVIEW":
        return '<span class="vd-badge vd-red">Flagged — check this</span>'
    return '<span class="vd-badge vd-gray">Missing — skipped</span>'


def _hero_html() -> str:
    return """
    <div class="vd-hero">
      <h1>VISTA-Doc: Trust Only Verified Invoice Answers</h1>
      <p>Built for the <b>Patram Innovision Hackathon by BharatGen</b> (Track 3: Zero silent errors).
      When an AI reads an invoice, asking it twice does <b>not</b> catch mistakes it repeats the same way.
      VISTA-Doc approves a field automatically <b>only when independent proof backs it up</b> — like arithmetic,
      GSTIN checksums, the amount written in words, or a signed QR code.</p>
    </div>
    <div class="vd-kpis">
      <div class="vd-kpi">
        <div class="num">94% fewer</div>
        <div class="lbl">Silent mistakes on tough invoices</div>
        <div class="sub">Dropped from 136 to 7.9 wrong auto-approved fields per 1,000 on blurry, tilted &amp; worn scans.</div>
      </div>
      <div class="vd-kpi">
        <div class="num">Zero</div>
        <div class="lbl">Wrong numbers or IDs approved</div>
        <div class="sub">Across all 220 invoice pages (3,643 fields). Every remaining slip was a tiny text typo in item descriptions.</div>
      </div>
      <div class="vd-kpi">
        <div class="num">99.3% accurate</div>
        <div class="lbl">On 100 real store receipts</div>
        <div class="sub">External CORD-v2 check: 74% cleared automatically with only 1 tiny 11-Rupiah rounding slip.</div>
      </div>
      <div class="vd-kpi neutral">
        <div class="num">0 of 30</div>
        <div class="lbl">Copied fake digits into words</div>
        <div class="sub">When totals were altered, Patram still read the words line honestly — making it real evidence.</div>
      </div>
    </div>
    """


def _compare_chart(selected_label: str):
    data = _load_json(SPLIT_LABELS[selected_label])
    overall = data.get("overall", {})
    gates = [g for g in GATES_ORDER if g in overall]
    names = [GATE_PLAIN[g][0] for g in gates]
    errs = [overall[g]["silent_per_1000"] for g in gates]
    colors = [GATE_COLOR[g] for g in gates]

    fig = go.Figure(go.Bar(
        x=names,
        y=errs,
        marker_color=colors,
        text=[f"<b>{v:.1f}</b>" for v in errs],
        textposition="outside",
        textfont=dict(size=14, color="#111827"),
        hovertemplate="<b>%{x}</b><br>Wrong auto-approved: %{y:.1f} per 1,000 fields<extra></extra>",
    ))
    fig.update_layout(
        title=dict(
            text=f"How many wrong answers slip through? (Lower is better)<br><sub>{selected_label}</sub>",
            font=dict(size=17, color="#0f172a"),
        ),
        yaxis=dict(
            title="Wrong auto-approved answers (per 1,000 fields)",
            range=[0, max(errs + [10]) * 1.22],
            gridcolor="#e5e7eb",
            tickfont=dict(size=13, color="#374151"),
            title_font=dict(size=13, color="#1f2937"),
        ),
        xaxis=dict(tickfont=dict(size=13, color="#111827")),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif", color="#111827"),
        height=400,
        margin=dict(l=70, r=30, t=80, b=65),
    )
    return fig


def _all_splits_chart():
    labels = [
        "Blurry & worn",
        "Clean unseen",
        "Hard cases",
        "Tampered QR",
        "Fake footer text",
        "Real receipts\n(CORD-v2)",
    ]
    files = [
        "test_degraded_eval.json",
        "test_clean_eval.json",
        "hard_eval.json",
        "qr_edited_eval.json",
        "injection_eval.json",
        "cord_v2_eval.json",
    ]
    fig = go.Figure()
    for g in ("B0", "B2", "V-strict"):
        vals = [_load_json(f)["overall"][g]["silent_per_1000"] for f in files]
        fig.add_trace(go.Bar(
            name=GATE_PLAIN[g][0],
            x=labels,
            y=vals,
            marker_color=GATE_COLOR[g],
            text=[f"{v:.1f}" for v in vals],
            textposition="outside",
            textfont=dict(size=12, color="#111827"),
        ))
    fig.update_layout(
        title=dict(text="Across Every Test: Wrong Answers Auto-Approved (per 1,000 fields)", font=dict(size=17, color="#0f172a")),
        barmode="group",
        yaxis=dict(title="Wrong auto-approved (per 1,000)", gridcolor="#e5e7eb", tickfont=dict(size=13, color="#374151")),
        xaxis=dict(tickfont=dict(size=13, color="#111827")),
        legend=dict(orientation="h", y=1.12, font=dict(size=13, color="#111827")),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif", color="#111827"),
        height=400,
        margin=dict(l=70, r=25, t=80, b=65),
    )
    return fig


def _plain_table_html(selected_label: str) -> str:
    data = _load_json(SPLIT_LABELS[selected_label])
    overall = data.get("overall", {})
    rows = []
    for g in GATES_ORDER:
        if g not in overall:
            continue
        s = overall[g]
        title, desc = GATE_PLAIN[g]
        acc = f"{100 * s['accepted_accuracy']:.2f}%" if s["accepted_accuracy"] is not None else "—"
        lo, hi = s["silent_per_1000_ci95"]
        hl = ' class="vd-highlight"' if g.startswith("V-") else ""
        rows.append(
            f"<tr{hl}>"
            f"<td><b>{_esc(title)}</b><span class='small-sub'>{_esc(desc)}</span></td>"
            f"<td>{100 * s['coverage']:.1f}%</td>"
            f"<td>{100 * s['review_share']:.1f}%</td>"
            f"<td>{acc}</td>"
            f"<td><b>{s['silent_per_1000']:.1f}</b><span class='small-sub'>range [{lo:.1f}–{hi:.1f}]</span></td>"
            f"<td>{100 * s['stp_rate']:.1f}%</td>"
            f"</tr>"
        )
    return (
        '<div class="vd-table-wrap"><table class="vd-table"><thead><tr>'
        "<th>Approach</th>"
        "<th>Auto-approved</th>"
        "<th>Sent to human</th>"
        "<th>Accuracy when approved</th>"
        "<th>Wrong approved / 1,000</th>"
        "<th>Invoices cleared automatically</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _update_overview(selected_label: str):
    return _compare_chart(selected_label), _plain_table_html(selected_label)


def _list_docs(split_code: str) -> list[str]:
    return sorted(p.stem for p in (ROOT / "data" / split_code).glob("*.png"))


def _inspect_doc(split_label: str, doc_id: str, mode_label: str):
    split = EXPLORER_SPLITS[split_label]
    strict = mode_label.startswith("Strict")
    dpath = ROOT / "data" / split
    img_path = dpath / f"{doc_id}.png"
    truth_path = dpath / f"{doc_id}.json"
    if not img_path.exists():
        return None, '<div class="vd-verdict warn">Could not find this invoice image.</div>', "", "", ""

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
    if straight:
        verdict = (
            '<div class="vd-verdict ok"><b>Ready to approve automatically.</b> '
            'Every important field on this invoice has independent proof and passed all checks.</div>'
        )
    else:
        n_rev = sum(1 for v in decisions.values() if not v["accept"])
        sus_txt = ""
        if sus:
            names = ", ".join(_pretty_field(x) for x in sorted(sus[0]))
            sus_txt = f" Most likely field(s) to look at first: <b>{_esc(names)}</b>."
        qr_txt = (
            " Signed QR code verified." if qr_state == "VERIFIED"
            else (" Signed QR code was INVALID." if qr_state == "UNVERIFIED" else " No QR code on this page.")
        )
        verdict = (
            f'<div class="vd-verdict warn"><b>Sent to a human reviewer</b> ({n_rev} field(s) need attention).{qr_txt}{sus_txt}</div>'
        )

    passed = [c for c in checks if c.status == "PASS"]
    failed = [c for c in checks if c.status == "FAIL"]
    chips = []
    for c in failed:
        lbl = CHECK_PLAIN.get(c.id.split(".")[0], c.id)
        chips.append(f'<span class="vd-chip bad">✗ {_esc(lbl)} ({_esc(c.id)})</span>')
    for c in passed[:8]:
        lbl = CHECK_PLAIN.get(c.id.split(".")[0], c.id)
        chips.append(f'<span class="vd-chip ok">✓ {_esc(lbl)}</span>')
    if len(passed) > 8:
        chips.append(f'<span class="vd-chip skip">+ {len(passed) - 8} more checks passed</span>')
    checks_html = f'<div class="vd-checks">{"".join(chips)}</div>'

    rows = []
    for f in _truth_fields(truth):
        tv, v1, v3 = _val(truth, f), _val(r1, f), _val(r3, f)
        dec = decisions.get(f, {"status": "ABSTAIN", "action": "abstain", "accept": False, "witnesses": [], "failed": []})
        correct = (v1 == tv)
        agreed_blindly = (not correct and v1 is not None and v1 == v3)

        if dec["status"] == "VERIFIED":
            why = " · ".join(WITNESS_PLAIN.get(w, w) for w in dec["witnesses"]) or "Independent check passed"
        elif dec["status"] == "AGREED":
            why = "Both AI reads agreed, but there is no independent proof on this page."
        elif dec["status"] == "ABSTAIN":
            why = "This value was missing or unreadable."
        elif dec["failed"]:
            why = "Failed check: " + ", ".join(CHECK_PLAIN.get(x.split(".")[0], x) for x in dec["failed"])
        else:
            why = "The two AI reads disagreed with each other."

        row_cls = ""
        if agreed_blindly and not dec["accept"]:
            row_cls = ' class="vd-caught"'
            why = f"<b>Caught! Both AI reads repeated the same mistake.</b> {why}"
        elif not correct and dec["accept"]:
            row_cls = ' class="vd-slip"'
            why = f"<b>Slipped through</b> (small text typo not covered by math). {why}"

        rows.append(
            f"<tr{row_cls}>"
            f"<td><b>{_esc(_pretty_field(f))}</b></td>"
            f"<td>{_esc(_pretty_val(f, v1))}<span class='small-sub'>Printed: {_esc(_pretty_val(f, tv))}</span></td>"
            f"<td>{_badge(dec['status'])}<span class='small-sub'>{why}</span></td>"
            f"</tr>"
        )

    table_html = (
        '<div class="vd-table-wrap"><table class="vd-table"><thead><tr>'
        "<th>Field</th><th>What Patram Read (vs. Printed)</th><th>VISTA-Doc Decision &amp; Why</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )

    audit_obj = {
        "document_id": doc_id, "split": split, "mode": "strict" if strict else "balanced",
        "document_status": "STRAIGHT_THROUGH" if straight else "NEEDS_REVIEW",
        "qr": qr_state, "suspects": [sorted(s) for s in sus],
        "constraints": {c.id: c.status for c in checks}, "fields": decisions,
    }
    raw_md = (
        f"**Amount in words line read by Patram (`R2`):** `{raw_r2}`\n\n"
        f"```json\n{json.dumps(audit_obj, indent=2)}\n```"
    )
    return str(img_path), verdict, checks_html, table_html, raw_md


def _on_split_change(split_label: str, mode_label: str):
    docs = _list_docs(EXPLORER_SPLITS[split_label])
    doc = docs[0]
    img, v, ch, tbl, raw = _inspect_doc(split_label, doc, mode_label)
    return gr.update(choices=docs, value=doc), img, v, ch, tbl, raw


def _spotlight(split_label: str, doc: str, mode_label: str):
    docs = _list_docs(EXPLORER_SPLITS[split_label])
    img, v, ch, tbl, raw = _inspect_doc(split_label, doc, mode_label)
    return split_label, gr.update(choices=docs, value=doc), img, v, ch, tbl, raw


def _fault_fig():
    pretty = {
        "total_digit": "Wrong digit in total",
        "total_transposed": "Swapped digits in total",
        "subtotal_as_total": "Subtotal read as total",
        "line_digit": "Wrong digit in a line item",
        "row_swap": "Two line amounts swapped",
        "consistent_tamper": "All numbers altered together",
        "gstin_char": "Typo in GSTIN",
        "valid_wrong_gstin": "Real-looking wrong GSTIN (no QR)",
        "invoice_no": "Changed invoice number",
        "date_changed": "Changed invoice date",
    }
    data = _load_json("faults_test.json")
    items = list(data.items())
    labels = [pretty.get(k, k) for k, _ in items][::-1]
    pcts = [100 * v["caught"] / v["n"] if v["n"] else 0 for _, v in items][::-1]
    colors = ["#059669" if p == 100 else ("#d97706" if p >= 50 else "#dc2626") for p in pcts]
    texts = [f"{v['caught']}/{v['n']} caught" for _, v in items][::-1]
    fig = go.Figure(go.Bar(
        x=pcts, y=labels, orientation="h", marker_color=colors,
        text=texts, textposition="outside", textfont=dict(size=12, color="#111827"),
    ))
    fig.update_layout(
        title=dict(text="Which kinds of mistakes do our checks catch?", font=dict(size=16, color="#0f172a")),
        xaxis=dict(title="Catch rate (%)", range=[0, 128], gridcolor="#e5e7eb", tickfont=dict(size=12, color="#374151")),
        yaxis=dict(tickfont=dict(size=12.5, color="#111827")),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
        font=dict(family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif", color="#111827"),
        height=400, margin=dict(l=220, r=20, t=55, b=48),
    )
    return fig


def _contamination_fig():
    s = _load_json("contamination.json").get("summary", {})
    labels = ["Read words correctly", "Dropped 1 space\n('RupeesOne')", "Copied fake digits\n(contaminated)"]
    vals = [s.get("faithful", 0), s.get("other_error", 0), s.get("contaminated", 0)]
    fig = go.Figure(go.Bar(
        x=labels, y=vals, marker_color=["#059669", "#d97706", "#dc2626"],
        text=[f"<b>{v}</b>" for v in vals], textposition="outside", textfont=dict(size=14, color="#111827"),
    ))
    fig.update_layout(
        title=dict(text="Did Patram copy fake numbers into the words line?", font=dict(size=16, color="#0f172a")),
        yaxis=dict(title="Invoices (out of 30)", range=[0, 28], gridcolor="#e5e7eb", tickfont=dict(size=12, color="#374151")),
        xaxis=dict(tickfont=dict(size=12.5, color="#111827")),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
        font=dict(family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif", color="#111827"),
        height=400, margin=dict(l=60, r=20, t=55, b=58),
    )
    return fig


def _contamination_view(doc_id: str):
    img = ROOT / "data" / "words_mismatch" / f"{doc_id}.png"
    truth = json.loads((ROOT / "data" / "words_mismatch" / f"{doc_id}.json").read_text(encoding="utf-8"))
    rec = next((d for d in _load_json("contamination.json").get("details", []) if d["doc"] == doc_id), {})
    lbl = rec.get("label", "")
    verdict = (
        '<span class="vd-badge vd-green">Honest read — did not copy fake digits</span>'
        if lbl == "faithful" else
        ('<span class="vd-badge vd-amber">Honest read — just missed 1 space after "Rupees"</span>' if lbl == "other_error"
         else '<span class="vd-badge vd-red">Contaminated</span>')
    )
    html_out = (
        '<div class="vd-table-wrap"><table class="vd-table"><tbody>'
        f"<tr><th>Result</th><td>{verdict}</td></tr>"
        f"<tr><th>Fake number printed on page</th><td><b>Rs. {_esc(truth.get('grand_total'))}</b><span class='small-sub'>Original number was Rs. {_esc(truth.get('original_grand_total'))}</span></td></tr>"
        f"<tr><th>Words actually printed</th><td>{_esc(truth.get('words_line'))}</td></tr>"
        f"<tr><th>What Patram read</th><td>{_esc(rec.get('r2'))}</td></tr>"
        "</tbody></table></div>"
    )
    return str(img), html_out


def _reread_summary_html() -> str:
    rep = _load_json("reread_eval.json")
    rows = []
    for r in rep.get("details", [])[:12]:
        img = ROOT / "data" / r["split"] / f"{r['doc']}.png"
        truth = json.loads(img.with_suffix(".json").read_text(encoding="utf-8"))
        for f in r["suspects"]:
            raw = READER.ask(img, TARGETED.format(field=f))
            tv = truth["line_items"][int(f.split(".")[1])]["amount"] if f.startswith("line_items.") else truth.get(f)
            rows.append(
                f"<tr><td>{_esc(r['doc'])}</td><td>{_esc(_pretty_field(f))}</td>"
                f"<td><b>{_esc(tv)}</b></td><td>{_esc(raw)}</td></tr>"
            )
    return (
        '<div class="vd-guide"><b>Why this matters:</b> When math failed, our localizer pointed to the right '
        'broken field <b>21 out of 21 times (100% precision)</b>. We then asked Patram to re-read those exact '
        'fields on the full page — and it fixed <b>0 out of 28</b>, repeating the same misreads (like reading 6 as 8) '
        'or returning blank. <b>Takeaway:</b> use error localization to guide a <i>human reviewer</i>, not to ask the same AI again.</div>'
        '<div class="vd-table-wrap"><table class="vd-table"><thead><tr>'
        "<th>Invoice</th><th>Flagged Field</th><th>Correct Value</th><th>Patram's Re-read (first 12 examples)</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _cord_proof_view(cord_id: str):
    truths = json.loads((ROOT / "data" / "cord_v2" / "truth.json").read_text(encoding="utf-8"))
    t = next(r for r in truths if r["id"] == cord_id)
    img_path = ROOT / "outputs" / "tmp" / "cord_v2" / t["image_file"]
    if not img_path.exists():
        return (
            None,
            '<div class="vd-guide">To keep the GitHub repo lightweight, the 100 raw receipt photos (234 MB) are not stored in git. '
            'Run <code>python data/prepare_cord.py</code> to download them and inspect every photo here.</div>',
        )
    r1 = parse_json(READER.ask(img_path, R1_CORD))
    with tempfile.TemporaryDirectory() as tmp:
        r3 = parse_json(READER.ask(resized_copy(img_path, tmp, 0.85), R3_CORD, key_path=img_path, key_tag="scale=0.85"))
    d1, d3 = _norm_doc(r1), _norm_doc(r3)
    checks = cord_checks(d1)
    labels = {"subtotal": "Subtotal", "discount": "Discount", "service_charge": "Service charge", "tax": "Tax", "grand_total": "Grand Total"}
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
        cls = ' class="vd-slip"' if (not ok and status == "VERIFIED") else ""
        val_txt = f"{v1:,} IDR" if isinstance(v1, int) else "Blank"
        rows.append(
            f"<tr{cls}><td><b>{labels[f]}</b></td>"
            f"<td>{val_txt}<span class='small-sub'>Printed: {tv:,} IDR</span></td><td>{_badge(status)}</td></tr>"
        )
    return (
        str(img_path),
        '<div class="vd-table-wrap"><table class="vd-table"><thead><tr>'
        "<th>Field</th><th>What Patram Read (vs. Printed)</th><th>VISTA-Doc Decision</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>",
    )


def build_app():
    default_label = "Blurry, tilted & worn invoices (60 pages)"
    wm_docs = sorted(p.stem for p in (ROOT / "data" / "words_mismatch").glob("*.png"))
    cord_ids = [r["id"] for r in json.loads((ROOT / "data" / "cord_v2" / "truth.json").read_text(encoding="utf-8"))]
    init_img, init_v, init_ch, init_tbl, init_raw = _inspect_doc("Hard invoices (30)", "hard_0020", "Strict (safest)")
    init_wm_img, init_wm_info = _contamination_view("words_mismatch_0003")
    init_cord_img, init_cord_html = _cord_proof_view("cord_0051")

    with gr.Blocks(title="VISTA-Doc — Invoice Verification Dashboard") as demo:
        gr.HTML(_hero_html())

        with gr.Tabs():
            with gr.Tab("1. Results Overview"):
                gr.HTML(
                    '<div class="vd-guide"><b>How to read this page:</b> Pick any test group below. '
                    'The big number to watch is <b>Wrong auto-approved answers per 1,000 fields</b> — you want that as close to '
                    '<b>0</b> as possible while still auto-approving a large share of fields so humans spend less time checking invoices.</div>'
                )
                split_dd = gr.Dropdown(choices=list(SPLIT_LABELS.keys()), value=default_label, label="Choose a test set")
                rc_plot = gr.Plot(value=_compare_chart(default_label))
                split_tbl = gr.HTML(value=_plain_table_html(default_label))
                gr.Plot(value=_all_splits_chart())
                split_dd.change(_update_overview, inputs=[split_dd], outputs=[rc_plot, split_tbl])

            with gr.Tab("2. Live Invoice Proofs"):
                gr.HTML(
                    '<div class="vd-guide"><b>Try the spotlight buttons below</b> to see real mistakes Patram 1.5 made — '
                    'and watch VISTA-Doc re-check every single rule live from the saved responses. '
                    'Rows highlighted in <b style="background:#fef3c7;padding:1px 5px;border-radius:4px;">soft yellow</b> '
                    'are mistakes where <b>asking the AI twice failed</b>, but VISTA-Doc caught them.</div>'
                )
                with gr.Row():
                    b_hard = gr.Button("₹1 Lakh read as ₹1 Crore!", variant="primary")
                    b_gst = gr.Button("Extra letter in GSTIN")
                    b_rot = gr.Button("Wrong date (tilted scan)")
                    b_blur = gr.Button("Wrong invoice # (blurry)")
                    b_qr = gr.Button("Edited total vs QR")
                    b_ok = gr.Button("Clean invoice approved")

                with gr.Row():
                    ex_split = gr.Dropdown(choices=list(EXPLORER_SPLITS.keys()), value="Hard invoices (30)", label="Invoice group")
                    ex_doc = gr.Dropdown(choices=_list_docs("hard"), value="hard_0020", label="Invoice")
                    ex_mode = gr.Radio(
                        choices=["Strict (safest)", "Balanced (allows matching names)"],
                        value="Strict (safest)",
                        label="Safety mode",
                    )

                ex_verdict = gr.HTML(value=init_v)
                with gr.Row():
                    with gr.Column(scale=5):
                        ex_img = gr.Image(value=init_img, label="Invoice image", type="filepath")
                    with gr.Column(scale=7):
                        ex_checks = gr.HTML(value=init_ch)
                        ex_tbl = gr.HTML(value=init_tbl)
                with gr.Accordion("For technical reviewers: view raw audit JSON & words line", open=False):
                    ex_raw = gr.Markdown(value=init_raw)

                ex_split.change(_on_split_change, inputs=[ex_split, ex_mode], outputs=[ex_doc, ex_img, ex_verdict, ex_checks, ex_tbl, ex_raw])
                ex_doc.change(_inspect_doc, inputs=[ex_split, ex_doc, ex_mode], outputs=[ex_img, ex_verdict, ex_checks, ex_tbl, ex_raw])
                ex_mode.change(_inspect_doc, inputs=[ex_split, ex_doc, ex_mode], outputs=[ex_img, ex_verdict, ex_checks, ex_tbl, ex_raw])

                for btn, sp_lbl, dc in (
                    (b_hard, "Hard invoices (30)", "hard_0020"),
                    (b_gst, "Tuning set / Dev (40)", "dev_0006"),
                    (b_rot, "Blurry, tilted & worn (60)", "test_0050_rotate"),
                    (b_blur, "Blurry, tilted & worn (60)", "test_0049_blur"),
                    (b_qr, "Tampered QR (15)", "qr_edited_0001"),
                    (b_ok, "Tuning set / Dev (40)", "dev_0003"),
                ):
                    btn.click(
                        lambda m, s=sp_lbl, d=dc: _spotlight(s, d, m),
                        inputs=[ex_mode],
                        outputs=[ex_split, ex_doc, ex_img, ex_verdict, ex_checks, ex_tbl, ex_raw],
                    )

            with gr.Tab("3. Stress Tests & Limits"):
                gr.HTML(
                    '<div class="vd-guide"><b>Honesty first:</b> No system catches 100% of every trick. '
                    'These charts test (left) which kinds of errors our rules catch — and where gaps remain without a QR code — '
                    'and (right) whether Patram reads the amount-in-words line honestly instead of copying the digits.</div>'
                )
                with gr.Row():
                    gr.Plot(value=_fault_fig())
                    gr.Plot(value=_contamination_fig())
                gr.Markdown("### Check a mismatched-words invoice yourself (30 tested, 0 copied fake digits)")
                wm_dd = gr.Dropdown(choices=wm_docs, value="words_mismatch_0003", label="Pick an invoice")
                with gr.Row():
                    wm_img = gr.Image(value=init_wm_img, label="Invoice with mismatched digits and words", type="filepath")
                    wm_info = gr.HTML(value=init_wm_info)
                wm_dd.change(_contamination_view, inputs=[wm_dd], outputs=[wm_img, wm_info])

                gr.Markdown("### What happened when we asked Patram to re-read flagged fields?")
                gr.HTML(value=_reread_summary_html())

            with gr.Tab("4. Real Receipts (CORD-v2)"):
                gr.HTML(
                    '<div class="vd-guide"><b>Does this work outside our own synthetic invoices?</b> '
                    'We tested 100 real photographed Indonesian store receipts (CORD-v2, CC BY 4.0) — crumpled, low-light, no GSTIN, no QR code. '
                    'Without checks, <b>124 out of 1,000</b> auto-approved numbers were wrong. With VISTA-Doc, that dropped to <b>4.6 out of 1,000</b> '
                    '(<b>99.3% accurate</b>), clearing <b>74%</b> of receipts automatically. Only <b>one</b> tiny rounding mistake slipped through '
                    '(<code>cord_0051</code>: read <i>Before Rounding 334,011</i> instead of <i>Total 334,000</i> — 11 Rupiah off).</div>'
                )
                gr.Plot(value=_compare_chart("Real Indonesian receipts — CORD-v2 (100 receipts)"))
                gr.HTML(value=_plain_table_html("Real Indonesian receipts — CORD-v2 (100 receipts)"))
                cord_dd = gr.Dropdown(choices=cord_ids, value="cord_0051", label="Inspect a real receipt (try cord_0051)")
                with gr.Row():
                    cord_img = gr.Image(value=init_cord_img, label="Real receipt photo (CORD-v2)", type="filepath")
                    cord_html = gr.HTML(value=init_cord_html)
                cord_dd.change(_cord_proof_view, inputs=[cord_dd], outputs=[cord_img, cord_html])

            with gr.Tab("5. Write-up & Script"):
                gr.HTML('<div class="vd-guide">Full submission documents — ready for judges and the 3-minute demo video.</div>')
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
        launch_kw["theme"] = gr.themes.Default(
            primary_hue="emerald",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Inter"),
        )
    demo.launch(**launch_kw)
