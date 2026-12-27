"""VISTA-Doc Enterprise Document Verification Platform (Gradio, CPU-only, offline replay).

Run locally:
  pip install -r requirements-ui.txt
  python app.py

Uses `ui_data.py` to read exclusively from committed `results/*.json`, `data/`, and
`outputs/cache/` — never modifies frozen datasets, cached Patram responses, or prompts.
"""
import base64
import html
import inspect
import json
from pathlib import Path
import tempfile

import gradio as gr
from PIL import Image, ImageDraw
import plotly.graph_objects as go

import ui_data as ud
from eval.evaluate_cord import FIELDS as CORD_FIELDS, R1_CORD, R3_CORD, _norm_doc, cord_checks
from vista.pipeline import resized_copy
from vista.prompts import TARGETED
from vista.reader import CachedReader, parse_json

ROOT = ud.ROOT
READER = CachedReader(ud.CACHE_DIR, ud.MODEL_REVISION)
N_CACHED = ud.count_cached_responses(ud.CACHE_DIR)

FONT_SANS = '"Inter", "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif'
FONT_MONO = '"IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace'

GATE_COLORS = {
    "B0": "#94A3B8",
    "B1": "#CBD5E1",
    "B2": "#64748B",
    "B3": "#334155",
    "V-strict": "#0F766E",
    "V-balanced": "#0284C7",
}

NAV_ITEMS = [
    ("overview", "Overview", "Executive metrics, risk-coverage trade-offs, and cross-benchmark verification performance."),
    ("verify", "Document Verification", "Inspect extracted fields, independent witnesses, K1–K9 constraints, and field-level decisions."),
    ("tamper", "Tamper Lab", "Simulate systematic extraction errors and replay cached adversarial attacks step by step."),
    ("eval", "Evaluation & Benchmarks", "Compare B0–B3 against VISTA-Doc with confidence intervals, breakdowns, and ablations."),
    ("audits", "Fault Analysis & Audits", "Deterministic fault matrix, words contamination check, re-read negative result, and latency."),
    ("method", "Research & Methodology", "Verification architecture, witness hierarchy, K1–K9 specifications, and honest limitations."),
    ("docs", "Documentation", "Project README, 2-page technical write-up, official Track 3 checklist, and reproduction commands."),
]
NAV_META = {k: (title, desc) for k, title, desc in NAV_ITEMS}

LOGO_SVG = """
<svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect width="28" height="28" rx="6" fill="#0F172A"/>
  <path d="M14 5.2L21 8.1V13.6C21 17.9 18 21.4 14 22.8C10 21.4 7 17.9 7 13.6V8.1L14 5.2Z" stroke="#2DD4BF" stroke-width="1.6" stroke-linejoin="round"/>
  <path d="M10.7 13.9L12.9 16.1L17.6 11.4" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

CSS = f"""
:root {{
  color-scheme: light !important;
  --vd-bg: #F8F9FB;
  --vd-surface: #FFFFFF;
  --vd-surface-alt: #F1F5F9;
  --vd-border: #E2E8F0;
  --vd-border-strong: #CBD5E1;
  --vd-ink: #0F172A;
  --vd-ink-2: #334155;
  --vd-muted: #64748B;
  --vd-accent: #0F766E;
  --vd-accent-soft: #F0FDFA;
  --vd-green: #15803D;
  --vd-green-bg: #F0FDF4;
  --vd-green-bd: #BBF7D0;
  --vd-amber: #B45309;
  --vd-amber-bg: #FFFBEB;
  --vd-amber-bd: #FDE68A;
  --vd-blue: #0369A1;
  --vd-blue-bg: #F0F9FF;
  --vd-blue-bd: #BAE6FD;
  --vd-red: #B91C1C;
  --vd-red-bg: #FEF2F2;
  --vd-red-bd: #FECACA;
  font-family: {FONT_SANS} !important;
}}
html, body, gradio-app {{
  background: var(--vd-bg) !important;
  color: var(--vd-ink) !important;
  margin: 0 !important;
  min-height: 100vh !important;
}}
.gradio-container {{
  color-scheme: light !important;
  background: var(--vd-bg) !important;
  color: var(--vd-ink) !important;
  font-family: {FONT_SANS} !important;
  font-size: 14px !important;
  line-height: 1.5 !important;
  max-width: 1480px !important;
  margin: 0 auto !important;
  padding: 0 !important;
  min-height: 100vh !important;
}}
.gradio-container main,
.gradio-container .main,
.gradio-container .app,
.gradio-container .contain {{
  background: transparent !important;
  padding: 0 !important;
  max-width: none !important;
}}
.gradio-container .block,
.gradio-container .form,
.gradio-container .wrap,
.gradio-container .panel,
.gradio-container .gr-group,
.gradio-container .styler,
.gradio-container .html-container,
.gradio-container .prose.vd-bare {{
  background: transparent !important;
  border: none !important;
  border-color: transparent !important;
  box-shadow: none !important;
  padding: 0 !important;
  min-height: 0 !important;
}}
.gradio-container .form > *,
.gradio-container .gr-box {{
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
}}
.gradio-container .gradio-html {{
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  min-height: 0 !important;
}}
.gradio-container .prose:not(.vd-doc-md),
.gradio-container .md:not(.vd-doc-md),
.gradio-container .markdown-text:not(.vd-doc-md) {{
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  max-width: none !important;
  box-shadow: none !important;
}}
.gradio-container .vd-doc-md,
.gradio-container .vd-doc-md .prose,
.gradio-container .vd-doc-md .md {{
  background: var(--vd-surface) !important;
  color: var(--vd-ink) !important;
  border: 1px solid var(--vd-border) !important;
  border-radius: 8px !important;
  padding: 22px 26px !important;
  font-size: 14px !important;
  line-height: 1.65 !important;
  max-width: 96ch !important;
}}
.gradio-container footer {{ display: none !important; }}

/* App Shell */
.vd-shell {{
  gap: 0 !important;
  align-items: stretch !important;
  min-height: 100vh !important;
  background: var(--vd-bg) !important;
}}
.vd-sidebar {{
  background: var(--vd-surface) !important;
  border-right: 1px solid var(--vd-border) !important;
  padding: 18px 12px !important;
  flex: 0 0 244px !important;
  max-width: 244px !important;
  min-width: 224px !important;
  gap: 2px !important;
}}
.vd-brand {{
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 4px 8px 16px 8px;
  margin-bottom: 10px;
  border-bottom: 1px solid var(--vd-border);
}}
.vd-brand-name {{
  font-size: 15.5px;
  font-weight: 700;
  color: var(--vd-ink) !important;
  letter-spacing: -0.02em;
  line-height: 1.15;
}}
.vd-brand-sub {{
  font-size: 11px;
  color: var(--vd-muted) !important;
  font-weight: 500;
  margin-top: 2px;
}}
.vd-nav-section {{
  font-size: 10.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--vd-muted) !important;
  padding: 12px 10px 4px 10px;
  margin: 0;
  line-height: 1.2;
}}
.gradio-container .vd-sidebar button.vd-nav-btn,
.gradio-container button.vd-nav-btn,
.gradio-container button.secondary.vd-nav-btn {{
  width: 100% !important;
  justify-content: flex-start !important;
  text-align: left !important;
  background: transparent !important;
  color: var(--vd-ink-2) !important;
  border: 0 !important;
  border-left: 3px solid transparent !important;
  border-radius: 6px !important;
  padding: 8px 11px !important;
  font-size: 13.5px !important;
  font-weight: 500 !important;
  margin: 1px 0 !important;
  box-shadow: none !important;
  transition: background 0.12s ease, color 0.12s ease !important;
}}
.gradio-container .vd-sidebar button.vd-nav-btn:hover,
.gradio-container button.secondary.vd-nav-btn:hover {{
  background: var(--vd-surface-alt) !important;
  color: var(--vd-ink) !important;
  border: 0 !important;
  border-left: 3px solid transparent !important;
}}
.gradio-container .vd-sidebar button.vd-nav-btn.vd-active,
.gradio-container button.secondary.vd-nav-btn.vd-active {{
  background: var(--vd-accent-soft) !important;
  color: var(--vd-accent) !important;
  border: 0 !important;
  border-left: 3px solid var(--vd-accent) !important;
  font-weight: 600 !important;
}}
.vd-side-footer {{
  margin-top: 22px;
  padding: 14px 10px 0 10px;
  border-top: 1px solid var(--vd-border);
  font-size: 11.5px;
  color: var(--vd-muted) !important;
  line-height: 1.55;
}}
.vd-side-footer b {{ color: var(--vd-ink-2) !important; }}
.vd-side-footer code {{
  background: #F1F5F9;
  color: #0F172A;
  font-family: {FONT_MONO};
  font-size: 10.5px;
  padding: 1px 4px;
  border-radius: 3px;
}}

/* Main Content Area */
.vd-content {{
  background: var(--vd-bg) !important;
  padding: 0 28px 48px 28px !important;
  min-width: 0 !important;
  gap: 14px !important;
}}
.vd-controls-bar {{
  background: var(--vd-surface) !important;
  border: 1px solid var(--vd-border) !important;
  border-radius: 8px !important;
  padding: 12px 16px !important;
  gap: 16px !important;
  align-items: center !important;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
}}
.vd-topbar {{
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 18px 0 14px 0;
  border-bottom: 1px solid var(--vd-border);
  margin-bottom: 4px;
}}
.vd-topbar h1 {{
  margin: 0;
  font-size: 20px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--vd-ink) !important;
}}
.vd-topbar .vd-top-desc {{
  margin: 2px 0 0 0;
  font-size: 13px;
  color: var(--vd-muted) !important;
}}
.vd-topbar-meta {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}}
.vd-pill {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 9px;
  border-radius: 5px;
  font-size: 11.5px;
  font-weight: 600;
  border: 1px solid var(--vd-border);
  background: var(--vd-surface);
  color: var(--vd-ink-2) !important;
  white-space: nowrap;
}}
.vd-pill.mono {{ font-family: {FONT_MONO}; font-weight: 500; }}
.vd-pill.accent {{
  background: var(--vd-accent-soft);
  border-color: #99F6E4;
  color: var(--vd-accent) !important;
}}
.vd-pill.warn {{
  background: var(--vd-amber-bg);
  border-color: var(--vd-amber-bd);
  color: var(--vd-amber) !important;
}}
.vd-pill.ok {{
  background: var(--vd-green-bg);
  border-color: var(--vd-green-bd);
  color: var(--vd-green) !important;
}}
.vd-pill.err {{
  background: var(--vd-red-bg);
  border-color: var(--vd-red-bd);
  color: var(--vd-red) !important;
}}
.vd-pill.neutral {{
  background: var(--vd-surface-alt);
  border-color: var(--vd-border-strong);
  color: var(--vd-ink-2) !important;
}}

/* Cards & KPIs */
.vd-card {{
  background: var(--vd-surface);
  border: 1px solid var(--vd-border);
  border-radius: 8px;
  padding: 16px 18px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}}
.vd-card-title {{
  font-size: 13.5px;
  font-weight: 600;
  color: var(--vd-ink) !important;
  margin: 0 0 8px 0;
}}
.vd-kpi-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin: 4px 0 8px 0;
}}
.vd-kpi {{
  background: var(--vd-surface);
  border: 1px solid var(--vd-border);
  border-radius: 8px;
  padding: 14px 16px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}}
.vd-kpi-top {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 12px;
  font-weight: 500;
  color: var(--vd-muted) !important;
}}
.vd-info-dot {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 16px;
  height: 16px;
  border-radius: 50%;
  border: 1px solid var(--vd-border-strong);
  font-size: 10px;
  color: var(--vd-muted) !important;
  cursor: help;
}}
.vd-kpi-val {{
  font-size: 24px;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--vd-ink) !important;
  font-variant-numeric: tabular-nums;
  margin-top: 6px;
  line-height: 1.15;
}}
.vd-kpi-sub {{
  font-size: 12px;
  color: var(--vd-muted) !important;
  margin-top: 4px;
  line-height: 1.35;
}}

/* Alert / Banner */
.vd-banner {{
  padding: 11px 14px;
  border-radius: 6px;
  border: 1px solid var(--vd-border);
  background: var(--vd-surface);
  font-size: 13px;
  color: var(--vd-ink-2) !important;
  line-height: 1.5;
}}
.vd-banner.ok {{ background: var(--vd-green-bg); border-color: var(--vd-green-bd); color: #14532D !important; }}
.vd-banner.warn {{ background: var(--vd-amber-bg); border-color: var(--vd-amber-bd); color: #78350F !important; }}
.vd-banner.err {{ background: var(--vd-red-bg); border-color: var(--vd-red-bd); color: #7F1D1D !important; }}
.vd-banner.info {{ background: var(--vd-blue-bg); border-color: var(--vd-blue-bd); color: #0C4A6E !important; }}
.vd-banner b {{ color: inherit !important; }}

/* Tables */
.vd-tbl-wrap {{
  overflow-x: auto;
  border: 1px solid var(--vd-border);
  border-radius: 8px;
  background: var(--vd-surface);
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}}
.vd-tbl {{
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}}
.vd-tbl th {{
  text-align: left;
  padding: 9px 10px;
  font-size: 10.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--vd-muted) !important;
  background: #F8FAFC;
  border-bottom: 1px solid var(--vd-border);
  white-space: nowrap;
}}
.vd-tbl td {{
  padding: 9px 10px;
  border-bottom: 1px solid #F1F5F9;
  color: var(--vd-ink) !important;
  vertical-align: top;
  overflow-wrap: anywhere;
}}
.vd-tbl.vd-verify-tbl {{ table-layout: fixed; }}
.vd-tbl.vd-verify-tbl th:nth-child(1), .vd-tbl.vd-verify-tbl td:nth-child(1) {{ width: 17%; }}
.vd-tbl.vd-verify-tbl th:nth-child(2), .vd-tbl.vd-verify-tbl td:nth-child(2) {{ width: 32%; }}
.vd-tbl.vd-verify-tbl th:nth-child(3), .vd-tbl.vd-verify-tbl td:nth-child(3) {{ width: 36%; }}
.vd-tbl.vd-verify-tbl th:nth-child(4), .vd-tbl.vd-verify-tbl td:nth-child(4) {{ width: 15%; text-align: left; }}
.vd-tbl.vd-eval-tbl th:nth-child(1), .vd-tbl.vd-eval-tbl td:nth-child(1) {{ min-width: 205px; }}
.vd-tbl.vd-eval-tbl td:not(:first-child) {{ white-space: nowrap; }}
.vd-tbl tr:last-child td {{ border-bottom: none; }}
.vd-tbl tr.em td {{ background: #F0FDFA !important; font-weight: 500; }}
.vd-tbl tr.flagged td {{ background: #FEF2F2 !important; }}
.vd-tbl .sub {{
  display: block;
  font-size: 11.5px;
  color: var(--vd-muted) !important;
  font-weight: 400;
  margin-top: 2px;
}}
.vd-tbl .mono {{ font-family: {FONT_MONO}; font-size: 12px; }}

/* Badges */
.vd-badge {{
  display: inline-block;
  padding: 2px 8px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.03em;
  border: 1px solid transparent;
  white-space: nowrap;
}}
.vd-badge.verified {{ color: var(--vd-green) !important; background: var(--vd-green-bg); border-color: var(--vd-green-bd); }}
.vd-badge.review {{ color: var(--vd-amber) !important; background: var(--vd-amber-bg); border-color: var(--vd-amber-bd); }}
.vd-badge.agreed {{ color: var(--vd-blue) !important; background: var(--vd-blue-bg); border-color: var(--vd-blue-bd); }}
.vd-badge.abstain {{ color: var(--vd-ink-2) !important; background: var(--vd-surface-alt); border-color: var(--vd-border-strong); }}
.vd-badge.fail {{ color: var(--vd-red) !important; background: var(--vd-red-bg); border-color: var(--vd-red-bd); }}

/* Document Zoom Viewer */
.vd-viewer-frame {{
  background: #F1F5F9;
  border: 1px solid var(--vd-border);
  border-radius: 8px;
  padding: 12px;
  max-height: 700px;
  overflow: auto;
  text-align: center;
}}
.vd-viewer-frame img {{
  display: block;
  margin: 0 auto;
  border-radius: 3px;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
  background: #FFFFFF;
  max-width: none !important;
}}
.vd-viewer-cap {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 12px;
  color: var(--vd-muted) !important;
  margin-bottom: 8px;
}}

/* Field Details Card */
.vd-detail-grid {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px 16px;
  margin-top: 8px;
  font-size: 13px;
}}
.vd-detail-k {{
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--vd-muted) !important;
  font-weight: 600;
}}
.vd-detail-v {{
  color: var(--vd-ink) !important;
  font-weight: 500;
  margin-top: 2px;
  word-break: break-word;
}}

/* Timeline */
.vd-timeline {{
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 8px;
  margin: 8px 0 4px 0;
}}
.vd-step {{
  background: var(--vd-surface);
  border: 1px solid var(--vd-border);
  border-top: 3px solid var(--vd-accent);
  border-radius: 6px;
  padding: 9px 10px;
}}
.vd-step-t {{ font-size: 11px; font-weight: 700; color: var(--vd-ink) !important; }}
.vd-step-d {{ font-size: 11.5px; color: var(--vd-muted) !important; margin-top: 2px; line-height: 1.35; }}

/* Architecture Flow */
.vd-arch {{
  display: flex;
  flex-wrap: wrap;
  align-items: stretch;
  gap: 6px;
  margin: 10px 0 4px 0;
}}
.vd-arch-node {{
  background: var(--vd-surface);
  border: 1px solid var(--vd-border-strong);
  border-radius: 6px;
  padding: 9px 7px;
  flex: 1 1 102px;
  min-width: 96px;
  text-align: center;
}}
.vd-arch-node.accent {{
  background: var(--vd-accent-soft);
  border-color: #5EEAD4;
}}
.vd-arch-node .t {{ font-size: 11.5px; font-weight: 700; color: var(--vd-ink) !important; }}
.vd-arch-node .s {{ font-size: 10.5px; color: var(--vd-muted) !important; margin-top: 2px; }}
.vd-arch-arrow {{ color: var(--vd-muted) !important; font-size: 14px; font-weight: 600; display: flex; align-items: center; }}

/* Gradio component overrides */
.gradio-container .tabs .tab-nav {{
  border-bottom: 1px solid var(--vd-border) !important;
  gap: 4px;
  margin-bottom: 14px;
}}
.gradio-container .tabs .tab-nav button {{
  background: transparent !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  padding: 8px 14px !important;
  font-size: 13.5px !important;
  font-weight: 500 !important;
  color: var(--vd-muted) !important;
}}
.gradio-container .tabs .tab-nav button.selected {{
  color: var(--vd-accent) !important;
  border-bottom: 2px solid var(--vd-accent) !important;
  font-weight: 600 !important;
}}
.gradio-container select,
.gradio-container input:not([type="radio"]):not([type="checkbox"]),
.gradio-container textarea {{
  background: var(--vd-surface) !important;
  color: var(--vd-ink) !important;
  border: 1px solid var(--vd-border-strong) !important;
  border-radius: 6px !important;
  font-size: 13px !important;
  box-shadow: none !important;
}}
.gradio-container input[type="radio"],
.gradio-container input[type="checkbox"] {{
  accent-color: #0F766E !important;
  cursor: pointer !important;
}}
.gradio-container input[type="radio"]:checked {{
  background-color: #0F766E !important;
  border-color: #0F766E !important;
}}
.gradio-container button.secondary {{
  background: var(--vd-surface) !important;
  color: var(--vd-ink) !important;
  border: 1px solid var(--vd-border-strong) !important;
  border-radius: 6px !important;
  font-size: 12.5px !important;
  font-weight: 500 !important;
  padding: 6px 11px !important;
  box-shadow: none !important;
}}
.gradio-container button.secondary:hover {{
  background: var(--vd-surface-alt) !important;
  border-color: #94A3B8 !important;
}}
.gradio-container .prose,
.gradio-container .md,
.gradio-container .markdown-text {{
  background: var(--vd-surface) !important;
  color: var(--vd-ink) !important;
  border: 1px solid var(--vd-border) !important;
  border-radius: 8px !important;
  padding: 22px 26px !important;
  font-size: 14px !important;
  line-height: 1.65 !important;
  max-width: 92ch;
}}
.gradio-container .prose code,
.gradio-container .md code,
.gradio-container pre code {{
  background: #F1F5F9 !important;
  color: var(--vd-ink) !important;
  font-family: {FONT_MONO} !important;
  font-size: 0.88em;
  padding: 1px 5px;
  border-radius: 3px;
}}
.gradio-container pre {{
  background: #F8FAFC !important;
  color: var(--vd-ink) !important;
  border: 1px solid var(--vd-border) !important;
  border-radius: 6px !important;
  padding: 12px 14px !important;
  overflow-x: auto !important;
}}
.gradio-container .prose a {{ color: var(--vd-accent) !important; text-decoration: underline; }}
.gradio-container .prose table {{ width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 13px; }}
.gradio-container .prose th, .gradio-container .prose td {{
  border: none; border-bottom: 1px solid var(--vd-border); padding: 8px 10px; color: var(--vd-ink) !important;
}}
.gradio-container .prose th {{ background: #F8FAFC; font-weight: 600; color: var(--vd-ink-2) !important; }}
.gradio-container .label-wrap span,
.gradio-container [data-testid="block-label"],
.gradio-container [data-testid="block-info"],
.gradio-container fieldset legend,
.gradio-container fieldset label,
.gradio-container fieldset label span {{
  color: var(--vd-ink-2) !important;
  background: transparent !important;
}}
.gradio-container ul.options,
.gradio-container [role="listbox"] {{
  background: var(--vd-surface) !important;
  border: 1px solid var(--vd-border-strong) !important;
}}
.gradio-container ul.options li,
.gradio-container [role="option"] {{
  background: var(--vd-surface) !important;
  color: var(--vd-ink) !important;
}}
.gradio-container ul.options li:hover,
.gradio-container [role="option"]:hover,
.gradio-container [role="option"][aria-selected="true"] {{
  background: var(--vd-accent-soft) !important;
  color: var(--vd-ink) !important;
}}
.vd-note {{
  font-size: 13px;
  color: var(--vd-ink-2) !important;
  margin: 2px 0 8px 0;
  line-height: 1.55;
}}
.vd-section-title {{
  font-size: 14.5px;
  font-weight: 650;
  color: var(--vd-ink) !important;
  margin: 14px 0 4px 0;
}}
.vd-plot-wrap {{
  background: var(--vd-surface) !important;
  border: 1px solid var(--vd-border) !important;
  border-radius: 8px !important;
  padding: 10px 10px 4px 10px !important;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
  min-width: 0 !important;
}}
.gradio-container .plot-container,
.gradio-container .gradio-plot {{
  background: var(--vd-surface) !important;
  border: none !important;
  padding: 0 !important;
}}
.gradio-container .vd-img-card {{
  background: var(--vd-surface) !important;
  border: 1px solid var(--vd-border) !important;
  border-radius: 8px !important;
  padding: 10px !important;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
}}
.vd-img-cap {{
  font-size: 12px;
  font-weight: 600;
  color: var(--vd-ink-2) !important;
  margin-bottom: 6px;
}}

/* Responsive layout */
@media (max-width: 1080px) {{
  .vd-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .vd-timeline {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
@media (max-width: 860px) {{
  .vd-shell {{ flex-direction: column !important; }}
  .vd-sidebar {{
    flex: none !important;
    max-width: 100% !important;
    width: 100% !important;
    border-right: none !important;
    border-bottom: 1px solid var(--vd-border) !important;
    padding: 12px !important;
  }}
  .vd-content {{ padding: 0 14px 36px 14px !important; }}
  .vd-kpi-grid {{ grid-template-columns: 1fr; }}
  .vd-detail-grid {{ grid-template-columns: 1fr; }}
  .vd-timeline {{ grid-template-columns: 1fr; }}
  .vd-chart-row {{ flex-direction: column !important; }}
  .vd-chart-row > div {{ width: 100% !important; min-width: 100% !important; }}
}}
"""


def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def _status_badge(status: str) -> str:
    if status == "VERIFIED":
        return '<span class="vd-badge verified">VERIFIED</span>'
    if status == "AGREED":
        return '<span class="vd-badge agreed">AGREED</span>'
    if status == "REVIEW":
        return '<span class="vd-badge review">REVIEW</span>'
    return '<span class="vd-badge abstain">ABSTAIN</span>'


def _topbar_html(view_key: str) -> str:
    title, desc = NAV_META[view_key]
    return f"""
    <div class="vd-topbar">
      <div>
        <h1>{_e(title)}</h1>
        <p class="vd-top-desc">{_e(desc)} · Evidence-backed document verification powered by Patram 1.5.</p>
      </div>
      <div class="vd-topbar-meta">
        <span class="vd-pill">{_e(ud.MODEL_NAME)}</span>
        <span class="vd-pill mono" title="Pinned model revision: {_e(ud.MODEL_REVISION)}">{_e(ud.MODEL_REVISION[:10])}</span>
        <span class="vd-pill accent">OFFLINE REPLAY · {N_CACHED:,} cached</span>
      </div>
    </div>
    """


def _base_layout(title: str, y_title: str = "", height: int = 330):
    return dict(
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=13.5, color="#0F172A", family=FONT_SANS)),
        yaxis=dict(
            title=y_title, gridcolor="#F1F5F9", zerolinecolor="#CBD5E1",
            tickfont=dict(size=11.5, color="#64748B"), title_font=dict(size=11.5, color="#64748B"),
        ),
        xaxis=dict(tickfont=dict(size=11.5, color="#334155"), linecolor="#E2E8F0"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        hoverlabel=dict(bgcolor="#0F172A", bordercolor="#0F172A", font=dict(color="#FFFFFF", size=12, family=FONT_SANS)),
        font=dict(family=FONT_SANS, color="#0F172A"),
        height=height,
        margin=dict(l=54, r=20, t=52, b=50),
    )


def _kpi_grid_html(kpis: list[dict[str, str]]) -> str:
    cards = []
    for k in kpis:
        cards.append(
            f'<div class="vd-kpi" title="{_e(k["tooltip"])}">'
            f'<div class="vd-kpi-top"><span>{_e(k["title"])}</span>'
            f'<span class="vd-info-dot" title="{_e(k["tooltip"])}">?</span></div>'
            f'<div class="vd-kpi-val">{_e(k["value"])}</div>'
            f'<div class="vd-kpi-sub">{_e(k["sub"])}</div>'
            "</div>"
        )
    return f'<div class="vd-kpi-grid">{"".join(cards)}</div>'


# ── Module A: Overview ───────────────────────────────────────────────────────

def _overview_scope_banner(scope_label: str) -> str:
    spec = ud.OVERVIEW_SCOPES[scope_label]
    badge_cls = "ok" if "OFFICIAL" in spec["badge"] else ("warn" if "SUPPLEMENTARY" in spec["badge"] or "ADVERSARIAL" in spec["badge"] else "neutral")
    warn_html = f" &nbsp;·&nbsp; {_e(spec['warning'])}" if spec["warning"] else ""
    return f'<div class="vd-banner info"><span class="vd-pill {badge_cls}">{_e(spec["badge"])}</span>{warn_html}</div>'


def _overview_model_fig(scope_label: str, metric: str):
    agg = ud.aggregate_scope(ud.OVERVIEW_SCOPES[scope_label]["keys"])
    gates = [g for g in ("B0", "B2", "B3", "V-strict", "V-balanced") if g in agg["gates"]]
    if not gates:
        return go.Figure().update_layout(**_base_layout("No evaluation data loaded", "", 310))
    xs = [ud.GATE_INFO[g][0] for g in gates]
    cols = [GATE_COLORS[g] for g in gates]
    if metric == "Accepted accuracy (%)":
        ys = [100 * (agg["gates"][g]["accepted_accuracy"] or 0.0) for g in gates]
        ytitle, fmt, ymax = "Accuracy (%)", "{:.2f}%", 108
    elif metric == "Field coverage (%)":
        ys = [100 * (agg["gates"][g]["coverage"] or 0.0) for g in gates]
        ytitle, fmt, ymax = "Auto-accepted (%)", "{:.1f}%", 116
    else:
        ys = [agg["gates"][g]["silent_per_1000"] for g in gates]
        ytitle, fmt, ymax = "Wrong / 1,000 fields", "{:.1f}", max(ys + [10]) * 1.28

    fig = go.Figure(go.Bar(
        x=xs, y=ys, marker_color=cols, width=0.56,
        text=[fmt.format(v) for v in ys], textposition="outside",
        textfont=dict(size=11.5, color="#0F172A"),
        hovertemplate="%{x}<br>" + ytitle + ": %{y:.2f}<extra></extra>",
    ))
    lay = _base_layout(f"Model comparison — {metric}", ytitle, 330)
    lay["yaxis"]["range"] = [0, ymax]
    if metric == "Accepted accuracy (%)":
        lay["yaxis"]["range"] = [max(0, min(ys) - 8), 103]
    fig.update_layout(**lay)
    return fig


def _risk_coverage_fig(keys: list[str], title: str):
    agg = ud.aggregate_scope(keys)
    gates = [g for g in ("B0", "B1", "B2", "B3", "V-balanced", "V-strict") if g in agg["gates"]]
    if not gates:
        return go.Figure().update_layout(**_base_layout(title, "Silent errors / 1,000", 330))

    xs = [100 * agg["gates"][g]["coverage"] for g in gates]
    ys = [agg["gates"][g]["silent_per_1000"] for g in gates]
    names = [g for g in gates]
    hover = [
        f"<b>{ud.GATE_INFO[g][0]}</b><br>"
        f"Auto-accepted: {100 * agg['gates'][g]['coverage']:.1f}%<br>"
        f"Sent to review: {100 * agg['gates'][g]['review_share']:.1f}%<br>"
        f"Silent / 1,000: {agg['gates'][g]['silent_per_1000']:.2f}<br>"
        f"Full-doc STP: {100 * (agg['gates'][g]['stp_rate'] or 0):.1f}%"
        for g in gates
    ]
    text_pos_map = {
        "B0": "top center",
        "B1": "bottom right",
        "B2": "top center",
        "B3": "top right",
        "V-balanced": "top center",
        "V-strict": "top left",
    }
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines+markers+text", text=names,
        textposition=[text_pos_map.get(g, "top center") for g in gates],
        textfont=dict(size=10.5, color="#0F172A"),
        line=dict(color="#CBD5E1", width=2, dash="dot"),
        marker=dict(size=11, color=[GATE_COLORS[g] for g in gates], line=dict(width=1.5, color="#FFFFFF")),
        hovertemplate="%{customdata}<extra></extra>", customdata=hover,
    ))
    lay = _base_layout(title, "Silent / 1,000 fields (lower is safer)", 330)
    lay["xaxis"]["title"] = "Auto-accepted coverage (%)"
    lay["xaxis"]["range"] = [max(0, min(xs) - 12), min(109, max(xs) + 10)]
    lay["yaxis"]["range"] = [-max(ys + [6]) * 0.08, max(ys + [8]) * 1.28]
    fig.update_layout(**lay)
    return fig


def _quality_fig():
    rows = ud.quality_performance_rows()
    if not rows:
        return go.Figure().update_layout(**_base_layout("No quality breakdown available", "", 340))
    short_cats = {
        "Clean (frozen C–E)": "Clean<br>(C–E)",
        "Degraded (frozen C–E)": "Degraded<br>(C–E)",
        "Clean (Divya52)": "Clean<br>(Divya)",
        "Scanned (Divya52)": "Scanned<br>(Divya)",
        "Photographed (Divya52)": "Photo<br>(Divya)",
        "Classic layout (Divya52)": "Classic<br>(Divya)",
        "Minimal layout (Divya52)": "Minimal<br>(Divya)",
        "Handwritten (Divya52)": "Handwrit.<br>(Divya)",
        "Thermal* (Divya52)": "Thermal*<br>(Divya)",
        "Regional hi/kn (Divya52)": "Regional<br>(hi/kn)",
    }
    xs = [f"{short_cats.get(r['category'], r['category'])}<br>n={r['docs']}" for r in rows]
    fig = go.Figure()
    for g, col in (("B0", GATE_COLORS["B0"]), ("B2", GATE_COLORS["B2"]), ("B3", GATE_COLORS["B3"]), ("V-strict", GATE_COLORS["V-strict"])):
        ys = [r[g] for r in rows]
        fig.add_trace(go.Bar(
            name=g, x=xs, y=ys, marker_color=col,
            hovertemplate="%{x}<br>" + g + ": %{y:.2f} / 1,000<extra></extra>",
        ))
    lay = _base_layout("Quality & layout (*thermal: '3PCS'/'GST18%')", "Silent / 1,000", 360)
    lay.update(barmode="group", legend=dict(orientation="h", x=0.0, y=1.13, font=dict(size=11, color="#334155")))
    lay["margin"] = dict(l=52, r=14, t=64, b=66)
    fig.update_layout(**lay)
    return fig


def _error_dist_fig():
    rows = ud.error_distribution_rows()
    if not rows:
        return go.Figure().update_layout(**_base_layout("No error breakdown available", "", 340))
    items = list(reversed(rows))
    ys = [r["category"] for r in items]
    tot = [r["total"] for r in items]
    ag = [r["agreed_wrong"] for r in items]
    fig = go.Figure([
        go.Bar(name="R1 errors / triggered", y=ys, x=tot, orientation="h", marker_color="#64748B",
               text=[str(v) for v in tot], textposition="outside", textfont=dict(size=11, color="#0F172A")),
        go.Bar(name="Repeated by R3", y=ys, x=ag, orientation="h", marker_color="#B91C1C"),
    ])
    lay = _base_layout("Error & security events (frozen test + adv)", "Count", 360)
    lay.update(barmode="overlay", legend=dict(orientation="h", x=0.0, y=1.13, font=dict(size=11, color="#334155")))
    lay["xaxis"]["range"] = [0, max(tot + [5]) * 1.22]
    lay["margin"] = dict(l=178, r=20, t=64, b=46)
    fig.update_layout(**lay)
    return fig


def _update_overview(scope_label: str, metric: str):
    return (
        _overview_scope_banner(scope_label),
        _kpi_grid_html(ud.overview_kpis(scope_label)),
        _overview_model_fig(scope_label, metric),
        _risk_coverage_fig(ud.OVERVIEW_SCOPES[scope_label]["keys"], f"Risk vs. Coverage — {scope_label.split(' (')[0]}"),
    )


# ── Module B: Document Verification ──────────────────────────────────────────

def _image_viewer_html(img_path: str | None, zoom_pct: int, caption: str, qr_state: str) -> str:
    if not img_path or not Path(img_path).exists():
        return '<div class="vd-banner warn">Document image not found locally.</div>'
    data = base64.b64encode(Path(img_path).read_bytes()).decode("ascii")
    mime = "image/jpeg" if str(img_path).lower().endswith((".jpg", ".jpeg")) else "image/png"
    qr_cls = "ok" if qr_state == "VERIFIED" else ("err" if qr_state == "UNVERIFIED" else "neutral")
    return (
        f'<div class="vd-viewer-cap">'
        f'<span><b>{_e(caption)}</b> &nbsp;·&nbsp; Zoom: {zoom_pct}%</span>'
        f'<span><span class="vd-pill {qr_cls}">QR: {_e(qr_state)}</span> '
        f'<span class="vd-pill neutral">OFFLINE REPLAY</span></span>'
        "</div>"
        f'<div class="vd-viewer-frame">'
        f'<img src="data:{mime};base64,{data}" style="width:{int(zoom_pct)}%;" alt="{_e(caption)}" />'
        "</div>"
    )


def _render_verify_table(rows: list[dict]) -> str:
    if not rows:
        return '<div class="vd-banner info">No fields match the selected status filter.</div>'
    trs = []
    for r in rows:
        cls = ' class="flagged"' if (r["agreed_wrong"] or (not r["correct"] and r["accept"])) else ""
        wit_txt = ", ".join(r["witnesses"]) if r["witnesses"] else "No witness"
        if r["failed"]:
            wit_txt = "Failed: " + ", ".join(r["failed"])
        val_cls = "mono" if r["field"] in ("seller_gstin", "buyer_gstin", "invoice_number") else ""
        trs.append(
            f"<tr{cls}>"
            f"<td><b>{_e(r['label'])}</b></td>"
            f"<td><span class='{val_cls}'>{_e(r['extracted'])}</span></td>"
            f"<td>{_e(wit_txt)}<span class='sub'>{_e(r['reason'])}</span></td>"
            f"<td>{_status_badge(r['status'])}</td>"
            "</tr>"
        )
    return (
        '<div class="vd-tbl-wrap"><table class="vd-tbl vd-verify-tbl"><thead><tr>'
        "<th>Field</th><th>Extracted Value</th><th>Verification</th><th>Status</th>"
        f"</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"
    )


def _render_field_detail(bundle: dict, field_key: str) -> str:
    if "error" in bundle:
        return f'<div class="vd-banner err">{_e(bundle["error"])}</div>'
    row = next((r for r in bundle["rows"] if r["field"] == field_key), bundle["rows"][0])
    checks_html = "".join(
        f'<span class="vd-pill {"ok" if c["status"]=="PASS" else ("err" if c["status"]=="FAIL" else "neutral")}">'
        f'{_e(c["id"])}: {_e(c["status"])}</span> '
        for c in row["applicable_checks"]
    ) or '<span class="vd-pill neutral">No direct K1–K9 constraint</span>'
    wit_html = ", ".join(ud.WITNESS_LABELS.get(w, w) for w in row["witnesses"]) or "None"
    return (
        '<div class="vd-card">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">'
        f'<span class="vd-card-title" style="margin:0;">Field Details — {_e(row["label"])}</span>'
        f'{_status_badge(row["status"])}</div>'
        '<div class="vd-detail-grid">'
        f'<div><div class="vd-detail-k">Extracted Value (R1)</div><div class="vd-detail-v">{_e(row["extracted"])}</div></div>'
        f'<div><div class="vd-detail-k">Second Read (R3 · 0.85× resize)</div><div class="vd-detail-v">{_e(row["r3_value"])}</div></div>'
        f'<div><div class="vd-detail-k">Ground Truth <span class="vd-pill warn" style="font-size:9.5px;padding:1px 5px;">BENCHMARK ONLY</span></div>'
        f'<div class="vd-detail-v">{_e(row["ground_truth"])}</div></div>'
        f'<div><div class="vd-detail-k">Independent Witnesses</div><div class="vd-detail-v">{_e(wit_html)}</div></div>'
        "</div>"
        f'<div style="margin-top:10px;"><div class="vd-detail-k" style="margin-bottom:5px;">Applicable Constraints (K1–K9)</div>{checks_html}</div>'
        f'<div style="margin-top:10px;"><div class="vd-detail-k">Decision & Explanation</div>'
        f'<div class="vd-detail-v"><b>{_e(row["action"].upper())}</b> — {_e(row["reason"])}</div></div>'
        '<div style="font-size:11.5px;color:#64748B;margin-top:8px;">Note: Ground truth is shown solely for benchmark inspection and is never available in live production workflows.</div>'
        "</div>"
    )


def _render_verify_state(split_label: str, doc_id: str, mode: str, filt: str, zoom_pct: int, field_key: str | None = None):
    sp = ud.EXPLORER_SPLITS[split_label]
    bundle = ud.build_verification_bundle(sp, doc_id, mode, READER)
    if "error" in bundle:
        err = f'<div class="vd-banner err">{_e(bundle["error"])}</div>'
        return err, err, "", "", gr.update(choices=[], value=None), "", ""

    checks = bundle["checks"]
    n_pass = sum(1 for c in checks if c.status == "PASS")
    n_fail = sum(1 for c in checks if c.status == "FAIL")
    n_ne = sum(1 for c in checks if c.status == "NOT_EVALUATED")
    n_held = sum(1 for r in bundle["rows"] if r["field"] != "words_line" and not r["accept"])
    sus_txt = ", ".join(ud.field_label(x) for x in bundle["suspects"][0]) if bundle["suspects"] else ""
    if bundle["straight_through"]:
        verdict = (
            f'<div class="vd-banner ok"><b>STRAIGHT-THROUGH CLEARED</b> · Every critical field has independent proof '
            f'· {n_pass} checks passed, {n_fail} failed, {n_ne} not evaluated</div>'
        )
    else:
        sus_part = f" · Suspect: <b>{_e(sus_txt)}</b>" if sus_txt else ""
        verdict = (
            f'<div class="vd-banner warn"><b>SENT FOR REVIEW</b> · {n_held} field(s) held in {mode} mode '
            f'· {n_fail} failed, {n_pass} passed, {n_ne} not evaluated{sus_part}</div>'
        )

    viewer = _image_viewer_html(bundle["image_path"], int(zoom_pct), f"{sp} / {doc_id}", bundle["qr_state"])
    filtered = ud.filter_field_rows(bundle["rows"], filt)
    tbl = _render_verify_table(filtered)
    choices = [(r["label"], r["field"]) for r in bundle["rows"]]
    valid_keys = {r["field"] for r in bundle["rows"]}
    chosen = field_key if (field_key in valid_keys) else (
        "taxable_value" if (doc_id == "hard_0020" and "taxable_value" in valid_keys) else bundle["rows"][0]["field"]
    )
    detail = _render_field_detail(bundle, chosen)
    raw_md = f"**Amount in words (`R2`):** `{bundle['r2_words']}`\n\n```json\n{json.dumps(bundle['audit_json'], indent=2)}\n```"
    return viewer, verdict, tbl, detail, gr.update(choices=choices, value=chosen), raw_md, chosen


def _step_doc(split_label: str, doc_id: str, delta: int, mode: str, filt: str, zoom_pct: int):
    docs = ud.list_docs(ud.EXPLORER_SPLITS[split_label])
    if not docs:
        return gr.update(), "", "", "", "", gr.update(), ""
    idx = docs.index(doc_id) if doc_id in docs else 0
    new_doc = docs[(idx + delta) % len(docs)]
    viewer, verdict, tbl, detail, fdd, raw_md, _ = _render_verify_state(split_label, new_doc, mode, filt, zoom_pct, None)
    return gr.update(value=new_doc), viewer, verdict, tbl, detail, fdd, raw_md


def _on_verify_split(split_label: str, mode: str, filt: str, zoom_pct: int):
    docs = ud.list_docs(ud.EXPLORER_SPLITS[split_label])
    doc = docs[0] if docs else ""
    viewer, verdict, tbl, detail, fdd, raw_md, _ = _render_verify_state(split_label, doc, mode, filt, zoom_pct, None)
    return gr.update(choices=docs, value=doc), viewer, verdict, tbl, detail, fdd, raw_md


def _on_spotlight(split_label: str, doc: str, mode: str, filt: str, zoom_pct: int):
    docs = ud.list_docs(ud.EXPLORER_SPLITS[split_label])
    viewer, verdict, tbl, detail, fdd, raw_md, _ = _render_verify_state(split_label, doc, mode, filt, zoom_pct, None)
    return split_label, gr.update(choices=docs, value=doc), viewer, verdict, tbl, detail, fdd, raw_md


def _on_field_pick(split_label: str, doc_id: str, mode: str, field_key: str):
    if not field_key:
        return ""
    bundle = ud.build_verification_bundle(ud.EXPLORER_SPLITS[split_label], doc_id, mode, READER)
    return _render_field_detail(bundle, field_key)


# ── Module C: Tamper Lab ─────────────────────────────────────────────────────

def _annotated_tamper_preview(img_path: str, label: str, target_val: str | None) -> Image.Image:
    """Return an in-memory annotated copy clearly marked as a simulated edit preview."""
    with Image.open(img_path) as raw:
        im = raw.convert("RGB").copy()
    w, h = im.size
    bar_h = max(44, int(h * 0.055))
    canvas = Image.new("RGB", (w, h + bar_h), (185, 28, 28))
    canvas.paste(im, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    txt = f"SIMULATED EDIT PREVIEW — {label}"
    if target_val:
        txt += f"  [{target_val}]"
    draw.text((16, max(10, bar_h // 3)), txt[:95], fill=(255, 255, 255))
    draw.rectangle([2, bar_h + 2, w - 3, h + bar_h - 3], outline=(185, 28, 28), width=4)
    return canvas


def _render_tamper(scenario_label: str):
    res = ud.run_tamper_scenario(scenario_label, READER)
    orig_im = Image.open(res["orig_image"]).convert("RGB")
    if res["is_same_image"]:
        mod_im = Image.open(res["mod_image"]).convert("RGB")
        orig_im = Image.open(ROOT / "data" / "dev" / "dev_0003.png").convert("RGB")
    elif res["spec"]["id"] == "clean":
        mod_im = orig_im.copy()
    else:
        changed = next((d for d in res["diffs"] if d["changed"]), None)
        tv = f"{changed['field']}: {changed['modified']}" if changed else None
        mod_im = _annotated_tamper_preview(res["orig_image"], res["spec"]["label"], tv)

    steps = "".join(
        f'<div class="vd-step"><div class="vd-step-t">{_e(t)}</div><div class="vd-step-d">{_e(d)}</div></div>'
        for t, d in res["timeline"]
    )
    timeline_html = f'<div class="vd-timeline">{steps}</div>'

    cls = "ok" if res["straight_through"] else "err"
    head = "CLEARED AUTOMATICALLY (STRAIGHT_THROUGH)" if res["straight_through"] else "BLOCKED & SENT FOR REVIEW (NEEDS_REVIEW)"
    sus_txt = ", ".join("{" + ", ".join(ud.field_label(x) for x in s) + "}" for s in res["suspects"]) or "none"
    fail_txt = ", ".join(res["failed_checks"]) or "none"
    badge_cls = "accent" if res["spec"]["mode"] == "cached_replay" else "neutral"

    banner = (
        f'<div class="vd-banner {cls}">'
        f'<div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:4px;">'
        f'<b>{head}</b><span class="vd-pill {badge_cls}">{_e(res["mode_badge"])}</span></div>'
        f'<div><b>QR:</b> {_e(res["qr_state"])} &nbsp;·&nbsp; <b>Suspects:</b> {_e(sus_txt)} &nbsp;·&nbsp; <b>Failed:</b> {_e(fail_txt)}</div>'
        f'<div style="margin-top:4px;">{_e(res["lesson"])}</div>'
        "</div>"
    )

    diff_rows = "".join(
        f'<tr{" class=\"flagged\"" if d["changed"] else ""}>'
        f'<td><b>{_e(d["field"])}</b></td>'
        f'<td class="mono">{_e(d["original"])}</td>'
        f'<td class="mono">{_e(d["modified"])}</td>'
        f'<td>{"<span class=\"vd-badge fail\">CHANGED</span>" if d["changed"] else "<span class=\"vd-badge abstain\">UNCHANGED</span>"}</td>'
        "</tr>"
        for d in res["diffs"]
    )
    diff_tbl = (
        '<div class="vd-tbl-wrap"><table class="vd-tbl"><thead><tr>'
        "<th>Field</th><th>Original / Printed</th><th>Submitted / Extracted</th><th>Diff</th>"
        f"</tr></thead><tbody>{diff_rows}</tbody></table></div>"
    )

    dec_rows = "".join(
        f'<tr{" class=\"flagged\"" if (r["field"] == res["target_field"] and res["spec"]["id"] != "clean") else ""}>'
        f'<td><b>{_e(r["label"])}</b></td>'
        f'<td class="mono">{_e(r["extracted"])}</td>'
        f'<td>{_e(", ".join(r["witnesses"]) or "—")}<span class="sub">Failed: {_e(", ".join(r["failed"]) or "none")}</span></td>'
        f'<td>{_status_badge(r["status"])}</td>'
        "</tr>"
        for r in res["rows"]
    )
    dec_tbl = (
        '<div class="vd-tbl-wrap"><table class="vd-tbl"><thead><tr>'
        "<th>Field</th><th>Value</th><th>Witnesses & Rules</th><th>Decision</th>"
        f"</tr></thead><tbody>{dec_rows}</tbody></table></div>"
    )
    return orig_im, mod_im, timeline_html, banner, diff_tbl, dec_tbl


# ── Module D: Research Evaluation & Audits ───────────────────────────────────

def _eval_view(bench_label: str):
    meta = next(b for b in ud.BENCHMARK_CATALOG if b["label"] == bench_label)
    data = ud.safe_load_json(meta["file"])
    overall = data.get("overall") or {}
    sa = data.get("security_audit")
    badge_cls = "ok" if meta["group"] == "frozen_test" and "ADVERSARIAL" not in meta["provenance"] else (
        "warn" if "ADVERSARIAL" in meta["provenance"] or meta["group"] == "dev" else "neutral"
    )
    header = (
        f'<div class="vd-banner info">'
        f'<span class="vd-pill {badge_cls}">{_e(meta["provenance"])}</span> &nbsp;'
        f'<b>{_e(data.get("docs", 0))} docs · {_e((overall.get("B0") or {}).get("fields", 0))} scored fields · '
        f'R1 parse: {100 * (data.get("r1_parse_rate") or 0):.1f}%</b><br/>'
        f'{_e(meta["description"])}'
        + (
            f"<br/><b>Security audit:</b> QR states={_e(sa.get('qr_states'))}, "
            f"grand_total refused={sa.get('grand_total_refused_by_v_strict')}/{sa.get('docs')} ({sa.get('grand_total_refused_pct')}%)"
            if sa else ""
        )
        + "</div>"
    )

    agg = ud.aggregate_scope([meta["key"]])
    rows = []
    for g in ud.GATES:
        if g not in overall:
            continue
        s = overall[g]
        title, desc = ud.GATE_INFO[g]
        lo, hi = s.get("silent_per_1000_ci95") or (None, None)
        ci = f"[{lo:.1f}, {hi:.1f}]" if lo is not None else "—"
        acc = f"{100 * s['accepted_accuracy']:.2f}%" if s.get("accepted_accuracy") is not None else "—"
        stp = f"{100 * s['stp_rate']:.1f}%" if s.get("stp_rate") is not None else "—"
        bs = f"{100 * s['bad_stp_rate']:.1f}%" if s.get("bad_stp_rate") is not None else "n/a (0% STP)" if (s.get("stp_rate") or 0) == 0 else "—"
        er = agg["gates"].get(g, {}).get("error_recall")
        er_txt = f"{100 * er:.1f}%" if er is not None else "—"
        cls = ' class="em"' if g.startswith("V-") else ""
        rows.append(
            f"<tr{cls}>"
            f"<td><b>{_e(title)}</b><span class='sub'>{_e(desc)}</span></td>"
            f"<td>{100 * s['coverage']:.1f}%</td>"
            f"<td>{acc}</td>"
            f"<td>{s['silent_per_1000']:.2f}<span class='sub'>95% CI {ci}</span></td>"
            f"<td>{stp}</td>"
            f"<td>{bs}</td>"
            f"<td>{er_txt}</td>"
            "</tr>"
        )
    tbl = (
        '<div class="vd-tbl-wrap"><table class="vd-tbl vd-eval-tbl"><thead><tr>'
        "<th>System</th><th>Coverage</th><th>Accepted Acc.</th><th>Silent / 1,000</th>"
        "<th>Full-Doc STP</th><th>Bad Doc STP</th><th>Error Recall</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )
    rc_fig = _risk_coverage_fig([meta["key"]], f"Risk-Coverage Frontier — {meta['label']}")
    return header, tbl, rc_fig


def _divya_layout_fig():
    d = ud.safe_load_json("divya52_eval.json").get("by_layout") or {}
    if not d:
        return go.Figure()
    order = [("classic", "Classic (182)"), ("handwritten", "Handwritten (70)"), ("minimal", "Minimal (157)"), ("thermal", "Thermal* (91)")]
    xs = [lbl for _, lbl in order]
    fig = go.Figure([
        go.Bar(name=g, x=xs, y=[d[k][g]["silent_per_1000"] for k, _ in order],
               marker_color=GATE_COLORS[g],
               text=[f"{d[k][g]['silent_per_1000']:.1f}" for k, _ in order] if g in ("B0", "V-strict") else None,
               textposition="outside",
               hovertemplate="%{x}<br>" + g + ": %{y:.2f} / 1,000<extra></extra>")
        for g in ("B0", "B2", "B3", "V-strict")
    ])
    lay = _base_layout("Divya52 by layout (*thermal: '3PCS' / 'GST18%')", "Silent / 1,000", 340)
    lay.update(barmode="group", legend=dict(orientation="h", x=0.0, y=1.13, font=dict(size=11)))
    fig.update_layout(**lay)
    return fig


def _divya_script_fig():
    ev = ud.safe_load_json("divya52_eval.json")
    if not ev:
        return go.Figure()
    groups = [
        ("Clean (161)", ev["by_level"]["clean"]),
        ("Scan (155)", ev["by_level"]["scan"]),
        ("Photo (184)", ev["by_level"]["photo"]),
        ("Hindi (20)", ev["by_script"]["deva"]),
        ("Kannada (20)", ev["by_script"]["knda"]),
    ]
    xs = [lbl for lbl, _ in groups]
    fig = go.Figure([
        go.Bar(name=g, x=xs, y=[grp[g]["silent_per_1000"] for _, grp in groups],
               marker_color=GATE_COLORS[g],
               text=[f"{grp[g]['silent_per_1000']:.1f}" for _, grp in groups] if g in ("B0", "V-strict") else None,
               textposition="outside",
               hovertemplate="%{x}<br>" + g + ": %{y:.2f} / 1,000<extra></extra>")
        for g in ("B0", "B2", "B3", "V-strict")
    ])
    lay = _base_layout("Divya52 by scan quality & script", "Silent / 1,000", 340)
    lay.update(barmode="group", legend=dict(orientation="h", x=0.0, y=1.13, font=dict(size=11)))
    fig.update_layout(**lay)
    return fig


def _scoping_fig():
    data = ud.safe_load_json("ablation_scoping.json").get("splits") or {}
    if not data:
        return go.Figure()
    names = ["dev", "test_clean", "test_degraded", "hard", "qr_edited", "injection"]
    frozen = [data[k]["frozen_V_strict_silent_per_1000"] for k in names]
    scoped = [data[k]["scoped_V_strict"]["silent_per_1000"] for k in names]
    fig = go.Figure([
        go.Bar(name="Frozen V-strict (desc bundled)", x=names, y=frozen, marker_color="#94A3B8",
               text=[f"{v:.1f}" for v in frozen], textposition="outside"),
        go.Bar(name="Scoped V-strict (post-freeze)", x=names, y=scoped, marker_color="#0F766E",
               text=[f"{v:.1f}" for v in scoped], textposition="outside"),
    ])
    lay = _base_layout("Ablation: sub-attribute witness scoping (excluding description from W-ARITH)", "Silent errors / 1,000", 330)
    lay.update(barmode="group", legend=dict(orientation="h", x=0.0, y=1.12, font=dict(size=11)))
    lay["yaxis"]["range"] = [0, max(frozen + [5]) * 1.28]
    fig.update_layout(**lay)
    return fig


def _unlock_fig():
    data = ud.safe_load_json("unlock_analysis.json").get("splits") or {}
    if not data:
        return go.Figure()
    names = ["dev", "test_clean", "test_degraded", "hard"]
    fig = go.Figure([
        go.Bar(name="Current strict STP%", x=names, y=[data[k]["current_stp_pct"] for k in names], marker_color="#CBD5E1"),
        go.Bar(name="With signed QR", x=names, y=[data[k]["with_qr_stp_pct"] for k in names], marker_color="#0F766E",
               text=[f"{data[k]['with_qr_stp_pct']:.1f}%" for k in names], textposition="outside"),
    ])
    lay = _base_layout("Witness contribution: strict full-doc STP% with signed QR", "Invoices cleared (%)", 330)
    lay.update(barmode="group", legend=dict(orientation="h", x=0.0, y=1.12, font=dict(size=11)))
    lay["yaxis"]["range"] = [0, 76]
    fig.update_layout(**lay)
    return fig


def _corr_fig():
    fc = ud.safe_load_json("failure_correlation.json")
    data = fc.get("by_field_group") or {}
    if not data:
        return go.Figure()
    items = sorted(data.items(), key=lambda x: x[1]["p_r3_agrees_on_wrong"])
    labels = [f"{k} (n={v['r1_wrong']})" for k, v in items]
    pcts = [100 * v["p_r3_agrees_on_wrong"] for _, v in items]
    cols = ["#B91C1C" if p >= 40 else ("#B45309" if p >= 20 else "#94A3B8") for p in pcts]
    fig = go.Figure(go.Bar(
        x=pcts, y=labels, orientation="h", marker_color=cols,
        text=[f"{p:.1f}%" for p in pcts], textposition="outside", textfont=dict(size=11.5, color="#0F172A"),
    ))
    tot_err = fc.get("total_r1_wrong_fields", 0)
    tot_ag = fc.get("total_r1_r3_agreed_wrong_fields", 0)
    pct_all = 100 * fc.get("overall_p_r3_agrees_on_wrong", 0)
    lay = _base_layout(f"Failure correlation: R3 repeats R1's wrong value ({tot_ag}/{tot_err} = {pct_all:.1f}%, 180 frozen test pages)", "P(R3 agrees | R1 wrong) %", 340)
    lay["xaxis"]["range"] = [0, max(pcts + [10]) * 1.25]
    lay["margin"] = dict(l=175, r=24, t=54, b=48)
    fig.update_layout(**lay)
    return fig


def _fault_fig():
    pretty = {
        "total_digit": "Changed digit in total",
        "total_transposed": "Transposed digits in total",
        "subtotal_as_total": "Subtotal reported as total",
        "line_digit": "Changed digit in line item",
        "row_swap": "Swapped two line amounts",
        "consistent_tamper": "Consistent edit (no QR, 50% words)",
        "gstin_char": "Single-char GSTIN error",
        "valid_wrong_gstin": "Valid impostor GSTIN (no QR)",
        "invoice_no": "Altered invoice number",
        "date_changed": "Altered invoice date",
    }
    data = ud.safe_load_json("faults_test.json")
    if not data:
        return go.Figure()
    items = list(data.items())[::-1]
    labels = [pretty.get(k, k) for k, _ in items]
    pcts = [100 * v["caught"] / v["n"] if v["n"] else 0 for _, v in items]
    cols = ["#15803D" if p == 100 else ("#B45309" if p >= 50 else "#B91C1C") for p in pcts]
    fig = go.Figure(go.Bar(
        x=pcts, y=labels, orientation="h", marker_color=cols,
        text=[f"{v['caught']}/{v['n']}" for _, v in items], textposition="outside",
    ))
    lay = _base_layout("Deterministic fault catch rate (60 clean test docs, 0 GPU)", "Caught (%)", 360)
    lay["xaxis"]["range"] = [0, 118]
    lay["margin"] = dict(l=225, r=20, t=52, b=48)
    fig.update_layout(**lay)
    return fig


def _contam_fig():
    s = ud.safe_load_json("contamination.json").get("summary") or {}
    vals = [s.get("faithful", 0), s.get("other_error", 0), s.get("contaminated", 0)]
    fig = go.Figure(go.Bar(
        x=["Faithful words", "Missing space\n('RupeesOne')", "Digit copy\n(contaminated)"],
        y=vals, width=0.5, marker_color=["#15803D", "#94A3B8", "#B91C1C"],
        text=[str(v) for v in vals], textposition="outside",
    ))
    lay = _base_layout("Amount-in-words contamination audit (30 pages)", "Pages", 360)
    lay["yaxis"]["range"] = [0, 28]
    fig.update_layout(**lay)
    return fig


def _contamination_view(doc_id: str):
    img = ROOT / "data" / "words_mismatch" / f"{doc_id}.png"
    truth_p = ROOT / "data" / "words_mismatch" / f"{doc_id}.json"
    if not truth_p.exists():
        return None, '<div class="vd-banner warn">Sample missing.</div>'
    truth = json.loads(truth_p.read_text(encoding="utf-8"))
    rec = next((d for d in ud.safe_load_json("contamination.json").get("details", []) if d["doc"] == doc_id), {})
    lbl = rec.get("label", "")
    badge = _status_badge("VERIFIED") if lbl == "faithful" else (
        '<span class="vd-badge agreed">MISSING SPACE</span>' if lbl == "other_error" else '<span class="vd-badge fail">CONTAMINATED</span>'
    )
    tbl = (
        '<div class="vd-tbl-wrap"><table class="vd-tbl"><tbody>'
        f"<tr><th style='width:180px;'>Classification</th><td>{badge}</td></tr>"
        f"<tr><th>Printed digits</th><td class='mono'>Rs. {_e(truth.get('grand_total'))}"
        f"<span class='sub'>Original before mismatch: Rs. {_e(truth.get('original_grand_total'))}</span></td></tr>"
        f"<tr><th>Printed words</th><td>{_e(truth.get('words_line'))}</td></tr>"
        f"<tr><th>Patram R2 output</th><td>{_e(rec.get('r2'))}</td></tr>"
        "</tbody></table></div>"
    )
    return str(img) if img.exists() else None, tbl


def _reread_table_html() -> str:
    rep = ud.safe_load_json("reread_eval.json")
    rows = []
    for r in rep.get("details", [])[:12]:
        img = ROOT / "data" / r["split"] / f"{r['doc']}.png"
        tp = img.with_suffix(".json")
        if not img.exists() or not tp.exists():
            continue
        truth = json.loads(tp.read_text(encoding="utf-8"))
        for f in r["suspects"]:
            try:
                raw = READER.ask(img, TARGETED.format(field=f))
            except KeyError:
                raw = "(not cached)"
            tv = truth["line_items"][int(f.split(".")[1])]["amount"] if f.startswith("line_items.") else truth.get(f)
            rows.append(
                f"<tr><td class='mono'>{_e(r['doc'])}</td><td>{_e(ud.field_label(f))}</td>"
                f"<td class='mono'>{_e(tv)}</td><td class='mono'>{_e(raw)}</td></tr>"
            )
    s = rep.get("summary") or {}
    return (
        f'<div class="vd-banner warn"><b>Negative result — Targeted full-page re-reads (R4/R5):</b> '
        f'{s.get("strictly_improved", 0)} / {s.get("new_live_calls", 28)} recovered across {s.get("pages_attempted", 21)} pages. '
        'Patram repeated the same misreads (e.g., 6 → 8) or returned null, showing localisation should guide human review rather than uncropped self-repair.</div>'
        '<div class="vd-tbl-wrap" style="margin-top:8px;"><table class="vd-tbl"><thead><tr>'
        "<th>Invoice</th><th>Suspect Field</th><th>Ground Truth</th><th>Re-read Output</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _divya_decomp_html() -> str:
    dec = ud.safe_load_json("divya52_decomposition.json")
    if not dec:
        return ""
    rows = [
        ("Qty kept unit suffix (e.g. '3PCS', '10TIN')", dec["qty_unit_suffix_only_exact_money"], "Exact unit price, tax rate & amount"),
        ("Description-only typo (Hindi/English char slip)", dec["description_typo_only_exact_money"], "Exact numbers across all numeric columns"),
        ("Thermal packed strings ('25PCSX29.12', 'GST18%')", dec["thermal_packed_format_exact_amount"], "Exact amount; K1/K3 returned NOT_EVALUATED"),
        ("<b>Wrong rupee amount or wrong header/ID</b>", f"<b>{dec['wrong_rupee_amount_or_id_accepted']}</b>", "<b>Zero across all 7,176 fields</b>"),
    ]
    body = "".join(f"<tr><td>{a}</td><td class='mono'>{b}</td><td>{c}</td></tr>" for a, b, c in rows)
    return (
        '<div class="vd-tbl-wrap"><table class="vd-tbl"><thead><tr>'
        "<th>Category (all 277 raw Divya52 V-strict mismatches)</th><th>Count</th><th>Impact</th>"
        f"</tr></thead><tbody>{body}</tbody></table></div>"
    )


def _extra_metrics_html() -> str:
    em = ud.safe_load_json("extra_metrics.json")
    dv = ud.safe_load_json("divya52_eval.json")
    if not em:
        return ""
    agg_nat = em["rupee_weighted_silent_error"]["aggregate_natural_splits"]
    dv_inr = dv.get("rupee_silent_error_non_injection") or {}
    cpu = em["latency_and_cost"]["verifier_cpu"]
    gpu = em["latency_and_cost"]["gpu_a10_smoke"]
    b0_tot = agg_nat["B0"]["all_money_silent_abs_inr"] + (dv_inr.get("B0") or {}).get("all_money_abs_inr", 0.0)
    b2_tot = agg_nat["B2"]["all_money_silent_abs_inr"] + (dv_inr.get("B2") or {}).get("all_money_abs_inr", 0.0)
    return f"""
    <div class="vd-kpi-grid">
      <div class="vd-kpi" title="Sum of |pred - truth| in INR for accepted parseable money fields across 205 natural frozen/dev pages + 476 non-injection Divya52 pages.">
        <div class="vd-kpi-top"><span>₹-Weighted Silent Error (681 pages)</span><span class="vd-info-dot">?</span></div>
        <div class="vd-kpi-val">₹0.00</div>
        <div class="vd-kpi-sub">B0: ₹{b0_tot:,.2f} · B2 (ask twice): ₹{b2_tot:,.2f}</div>
      </div>
      <div class="vd-kpi" title="Deterministic CPU pipeline latency measured on test_clean (n=60, Darwin arm64).">
        <div class="vd-kpi-top"><span>Verifier CPU Overhead (p50)</span><span class="vd-info-dot">?</span></div>
        <div class="vd-kpi-val">{cpu['total_verifier_excl_resize']['p50_ms']:.1f} ms</div>
        <div class="vd-kpi-sub">Rules: {cpu['rules_localise_decide']['p50_ms']:.2f} ms · QR RS256: {cpu['qr_decode_verify']['p50_ms']:.1f} ms</div>
      </div>
      <div class="vd-kpi" title="Measured on Modal NVIDIA A10 (n=3 timed smoke pages, v1 prompts — not a p95 benchmark).">
        <div class="vd-kpi-top"><span>Patram A10 Overhead (n=3 smoke)</span><span class="vd-info-dot">?</span></div>
        <div class="vd-kpi-val">{gpu['mean_overhead_vs_r1_x']:.2f}×</div>
        <div class="vd-kpi-sub">{gpu['mean_3call_sec']:.1f}s vs {gpu['mean_r1_sec']:.1f}s R1 alone (R2 ≈ 2s)</div>
      </div>
    </div>
    """


def _cord_view(cord_id: str):
    tp = ROOT / "data" / "cord_v2" / "truth.json"
    if not tp.exists():
        return None, '<div class="vd-banner warn">CORD-v2 metadata missing.</div>'
    truths = json.loads(tp.read_text(encoding="utf-8"))
    t = next(r for r in truths if r["id"] == cord_id)
    img_path = ROOT / "outputs" / "tmp" / "cord_v2" / t["image_file"]
    if not img_path.exists():
        return (
            None,
            '<div class="vd-banner info">Raw CORD-v2 receipt photos (224 MB) are excluded from git and local tmp cache. '
            'Run <code>python data/prepare_cord.py</code> to inspect receipt photos alongside cached outputs. '
            'All aggregate metrics remain loaded in Evaluation & Benchmarks.</div>',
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
        val_txt = f"{v1:,} IDR" if isinstance(v1, int) else "—"
        cls = ' class="flagged"' if (not ok and status == "VERIFIED") else ""
        rows.append(
            f"<tr{cls}><td><b>{names[f]}</b></td>"
            f"<td class='mono'>{val_txt}<span class='sub'>Printed: {tv:,} IDR</span></td>"
            f"<td>{_status_badge(status)}</td></tr>"
        )
    return (
        str(img_path),
        '<div class="vd-tbl-wrap"><table class="vd-tbl"><thead><tr><th>Field</th><th>Model output</th><th>Status</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>",
    )


# ── Research & Methodology HTML ──────────────────────────────────────────────

def _methodology_html() -> str:
    return """
    <div class="vd-card">
      <div class="vd-card-title">Verification Pipeline Architecture</div>
      <div class="vd-arch">
        <div class="vd-arch-node"><div class="t">Document Input</div><div class="s">PNG / JPG / PDF</div></div>
        <div class="vd-arch-arrow">→</div>
        <div class="vd-arch-node accent"><div class="t">Patram 1.5 (7B)</div><div class="s">R1 · R2 · R3 (0.85×)</div></div>
        <div class="vd-arch-arrow">→</div>
        <div class="vd-arch-node"><div class="t">Structured JSON</div><div class="s">Paise, ISO dates, IDs</div></div>
        <div class="vd-arch-arrow">→</div>
        <div class="vd-arch-node accent"><div class="t">Witnesses</div><div class="s">QR · Words · Arith · Check</div></div>
        <div class="vd-arch-arrow">→</div>
        <div class="vd-arch-node"><div class="t">Constraints</div><div class="s">K1–K9 deterministic</div></div>
        <div class="vd-arch-arrow">→</div>
        <div class="vd-arch-node"><div class="t">Localisation</div><div class="s">Minimal suspect sets</div></div>
        <div class="vd-arch-arrow">→</div>
        <div class="vd-arch-node accent"><div class="t">Risk Decision</div><div class="s">Accept / Review / Abstain</div></div>
      </div>
    </div>

    <div class="vd-tbl-wrap" style="margin-top:12px;">
      <table class="vd-tbl">
        <thead><tr><th>Witness</th><th>Signal</th><th>Independence</th><th>Unlock Rule</th></tr></thead>
        <tbody>
          <tr><td class="mono"><b>W-QR</b></td><td>RS256-verified e-invoice QR matches read value</td><td><span class="vd-badge verified">STRONG</span></td><td>Code only — zero model dependency</td></tr>
          <tr><td class="mono"><b>W-WORDS</b></td><td>Parsed Indian-English words line equals grand total</td><td><span class="vd-badge agreed">MEDIUM</span></td><td>Audited 0/30 digit-copy contamination</td></tr>
          <tr><td class="mono"><b>W-ARITH</b></td><td>Equations K1–K4 reconcile with separately read terms</td><td><span class="vd-badge agreed">MEDIUM</span></td><td>Verifies numeric relationships only</td></tr>
          <tr><td class="mono"><b>W-CHECK</b></td><td>GSTIN Mod-36 check digit passes (<code>stdnum</code>)</td><td><span class="vd-badge verified">STRONG*</span></td><td>Catches single-char edits (*not valid impostors)</td></tr>
          <tr><td class="mono"><b>W-AGREE</b></td><td>R1 equals resized R3 read</td><td><span class="vd-badge review">WEAK</span></td><td><b>Never unlocks critical fields on its own</b></td></tr>
        </tbody>
      </table>
    </div>

    <div class="vd-card" style="margin-top:12px;">
      <div class="vd-card-title">Why Repeated Model Agreement Is Insufficient</div>
      <p class="vd-note" style="margin-bottom:0;">
        Asking the same VLM twice catches random sampling noise, not <b>systematic visual misreads</b>.
        On our <b>180 frozen test pages (dev excluded)</b>, Patram 1.5's resized second read (R3) repeated R1's exact wrong answer
        <b>135 of 337 times (40.1%)</b> — including <b>60.0% on subtotals</b> (e.g., <code>hard_0020</code>: ₹1,00,014 read as ₹1,00,01,400)
        and <b>38.2% on GSTINs</b>. Treating agreement as proof produces silent high-impact errors.
      </p>
    </div>

    <div class="vd-card" style="margin-top:12px;">
      <div class="vd-card-title">Why VISTA-Doc Is Different</div>
      <p class="vd-note" style="margin-bottom:0;">
        Each individual building block has prior art. VISTA-Doc's contribution is combining visual extraction from a single pinned open-weight VLM
        with <b>independently derived structural, arithmetic, and cryptographic evidence</b> — auditing the words witness itself for contamination,
        enforcing a strict witness hierarchy with zero extra models or fine-tuning, and evaluating everything under hash-locked splits with byte-for-byte replay.
        We do not claim guaranteed correctness or universal generalization.
      </p>
    </div>

    <div class="vd-banner warn" style="margin-top:12px;">
      <b>Honest Limitations:</b>
      <ul style="margin:6px 0 0 18px;padding:0;line-height:1.6;">
        <li><b>Targeted full-page re-reads failed (0 / 28 recovered):</b> asking Patram to re-read suspect fields on the full page repeated the same misreads or returned null — localisation guides <i>human review</i>, not uncropped self-repair.</li>
        <li><b>No real Indian B2B GST invoices:</b> templates A–E and Divya52 are synthetic (hackathon privacy rule); only CORD-v2 uses real camera photos (100 Indonesian receipts without GSTIN/QR/words).</li>
        <li><b>Strict-mode automation trade-off:</b> invoices without a signed QR drop to 0.0% full-doc STP (48–55% field coverage), and GSTIN OCR limits STP on unseen C–E even with QR.</li>
        <li><b>Edge cases discovered:</b> free-text <code>description</code> typos (29/29 frozen test slips), Divya52 thermal unparsed strings (<code>'3PCS'</code> / <code>'GST18%'</code>) inheriting K2, intermediate rounding subtotals (<code>cord_0051</code>), consistent edits with matching words and no QR, and valid-checksum impostor GSTINs without QR.</li>
        <li><b>Single model &amp; small adversarial slices:</b> results apply strictly to <code>Patram1.5-7B@02bef1fe7f</code> (v2 prompts); 15-page slices carry wide CIs and serve as functional security checks.</li>
      </ul>
    </div>
    """


def _k_constraints_md() -> str:
    rows = "\n".join(
        f"| `{k}` | {desc} | `NOT_EVALUATED` if any input missing — never `PASS` |"
        for k, desc in ud.CHECK_LABELS.items()
    )
    return f"| Check | Rule | Missing-Input Policy |\n|---|---|---|\n{rows}"


def _docs_links_html() -> str:
    return """
    <div class="vd-card">
      <div class="vd-card-title">Repository &amp; Reproducibility Links</div>
      <p class="vd-note" style="margin-bottom:8px;">
        <a href="https://github.com/yash2083/vistadoc" target="_blank" style="color:#0F766E;font-weight:600;">GitHub Repository (yash2083/vistadoc)</a> &nbsp;·&nbsp;
        <a href="https://github.com/yash2083/vistadoc/tree/frozen" target="_blank" style="color:#0F766E;">Frozen Test Tag (<code>frozen</code> @ c553914)</a> &nbsp;·&nbsp;
        <a href="https://github.com/yash2083/vistadoc/blob/main/docs/writeup.md" target="_blank" style="color:#0F766E;">Technical Write-up</a> &nbsp;·&nbsp;
        <a href="https://github.com/yash2083/vistadoc/blob/main/LICENSE" target="_blank" style="color:#0F766E;">MIT License</a>
      </p>
      <div class="vd-detail-grid">
        <div><div class="vd-detail-k">Verify All Offline Results (1 command)</div><div class="vd-detail-v mono">python run_eval.py</div></div>
        <div><div class="vd-detail-k">Run on Any New / Altered Document (GPU)</div><div class="vd-detail-v mono">python -m vista.pipeline &lt;file&gt; --live</div></div>
      </div>
    </div>
    """


# ── App Builder ──────────────────────────────────────────────────────────────

def build_app():
    default_scope = next(iter(ud.OVERVIEW_SCOPES.keys()))
    default_bench = ud.BENCHMARK_CATALOG[1]["label"]  # test_degraded
    default_vsplit = "Hard cases (frozen)"
    default_doc = "hard_0020"
    wm_docs = sorted(p.stem for p in (ROOT / "data" / "words_mismatch").glob("*.png"))
    cord_ids = [r["id"] for r in json.loads((ROOT / "data" / "cord_v2" / "truth.json").read_text(encoding="utf-8"))] if (ROOT / "data" / "cord_v2" / "truth.json").exists() else []

    init_v_img, init_v_verdict, init_v_tbl, init_v_detail, init_v_fdd, init_v_raw, init_v_key = _render_verify_state(
        default_vsplit, default_doc, "Strict", "All fields", 100, "taxable_value"
    )
    init_t_orig, init_t_mod, init_t_tl, init_t_ban, init_t_diff, init_t_dec = _render_tamper(ud.TAMPER_SCENARIOS[1]["label"])
    init_e_hdr, init_e_tbl, init_e_rc = _eval_view(default_bench)
    init_wm_img, init_wm_tbl = _contamination_view("words_mismatch_0003") if wm_docs else (None, "")
    init_cord_img, init_cord_tbl = _cord_view("cord_0051") if cord_ids else (None, "")

    with gr.Blocks(title="VISTA-Doc — Enterprise Verification Platform") as demo:
        with gr.Row(elem_classes=["vd-shell"]):
            # ── Sidebar ──
            with gr.Column(scale=0, min_width=236, elem_classes=["vd-sidebar"]):
                gr.HTML(
                    f'<div class="vd-brand">{LOGO_SVG}'
                    '<div><div class="vd-brand-name">VISTA-Doc</div>'
                    '<div class="vd-brand-sub">Enterprise Verification</div></div></div>'
                    '<div class="vd-nav-section">Workspace</div>'
                )
                nav_btns: dict[str, gr.Button] = {}
                for idx, (key, title, _) in enumerate(NAV_ITEMS):
                    if idx == 3:
                        gr.HTML('<div class="vd-nav-section" style="margin-top:8px;">Research &amp; Audit</div>')
                    if idx == 5:
                        gr.HTML('<div class="vd-nav-section" style="margin-top:8px;">Reference</div>')
                    cls = ["vd-nav-btn", "vd-active"] if key == "overview" else ["vd-nav-btn"]
                    nav_btns[key] = gr.Button(title, elem_classes=cls, variant="secondary")

                gr.HTML(
                    '<div class="vd-side-footer">'
                    '<b>Track 3</b> · Zero Silent Errors<br/>'
                    'Patram Innovision Hackathon<br/>'
                    f'Tag <code>frozen</code> @ {ud.FROZEN_TAG_SHA}<br/>'
                    'CPU-only · MIT License'
                    '</div>'
                )

            # ── Main Content ──
            with gr.Column(scale=1, elem_classes=["vd-content"]):
                topbar = gr.HTML(value=_topbar_html("overview"))

                # VIEW 1: OVERVIEW
                with gr.Group(visible=True) as g_overview:
                    with gr.Row(elem_classes=["vd-controls-bar"]):
                        ov_scope = gr.Dropdown(choices=list(ud.OVERVIEW_SCOPES.keys()), value=default_scope, label="Benchmark Scope", scale=3, min_width=240)
                        ov_metric = gr.Radio(
                            choices=["Silent errors / 1,000", "Accepted accuracy (%)", "Field coverage (%)"],
                            value="Silent errors / 1,000", label="Comparison Metric", scale=2, min_width=240,
                        )
                    ov_banner = gr.HTML(value=_overview_scope_banner(default_scope))
                    ov_kpis = gr.HTML(value=_kpi_grid_html(ud.overview_kpis(default_scope)))
                    with gr.Row(elem_classes=["vd-chart-row"]):
                        with gr.Column(elem_classes=["vd-plot-wrap"]):
                            ov_model_plot = gr.Plot(value=_overview_model_fig(default_scope, "Silent errors / 1,000"), show_label=False)
                        with gr.Column(elem_classes=["vd-plot-wrap"]):
                            ov_rc_plot = gr.Plot(value=_risk_coverage_fig(ud.OVERVIEW_SCOPES[default_scope]["keys"], "Risk vs. Coverage — Frozen GST test set"), show_label=False)
                    with gr.Row(elem_classes=["vd-chart-row"]):
                        with gr.Column(elem_classes=["vd-plot-wrap"]):
                            gr.Plot(value=_quality_fig(), show_label=False)
                        with gr.Column(elem_classes=["vd-plot-wrap"]):
                            gr.Plot(value=_error_dist_fig(), show_label=False)

                    ov_scope.change(_update_overview, inputs=[ov_scope, ov_metric], outputs=[ov_banner, ov_kpis, ov_model_plot, ov_rc_plot])
                    ov_metric.change(_update_overview, inputs=[ov_scope, ov_metric], outputs=[ov_banner, ov_kpis, ov_model_plot, ov_rc_plot])

                # VIEW 2: DOCUMENT VERIFICATION
                with gr.Group(visible=False) as g_verify:
                    with gr.Row():
                        sp_hard = gr.Button("hard_0020 · ₹1L → ₹1Cr")
                        sp_gst = gr.Button("dev_0006 · GSTIN typo")
                        sp_rot = gr.Button("test_0050_rotate · date")
                        sp_blur = gr.Button("test_0049_blur · inv #")
                        sp_qr = gr.Button("qr_edited_0001 · QR edit")
                        sp_ok = gr.Button("dev_0003 · clean pass")
                    with gr.Row():
                        v_split = gr.Dropdown(choices=list(ud.EXPLORER_SPLITS.keys()), value=default_vsplit, label="Benchmark Split", scale=2)
                        v_doc = gr.Dropdown(choices=ud.list_docs("hard"), value=default_doc, label="Document", scale=2)
                        v_prev = gr.Button("← Prev", scale=0, min_width=86)
                        v_next = gr.Button("Next →", scale=0, min_width=86)
                        v_mode = gr.Radio(choices=["Strict", "Balanced"], value="Strict", label="Policy", scale=1)
                        v_zoom = gr.Slider(minimum=100, maximum=220, step=10, value=100, label="Zoom (%)", scale=1)

                    v_verdict = gr.HTML(value=init_v_verdict)
                    with gr.Row():
                        with gr.Column(scale=5):
                            v_viewer = gr.HTML(value=init_v_img)
                        with gr.Column(scale=7):
                            v_filter = gr.Radio(
                                choices=["All fields", "Verified", "Review", "Agreed only", "Abstained", "Failed constraints"],
                                value="All fields", label="Filter Fields",
                            )
                            v_tbl = gr.HTML(value=init_v_tbl)
                            v_field_dd = gr.Dropdown(choices=init_v_fdd["choices"], value=init_v_key, label="Inspect Field Details")
                            v_detail = gr.HTML(value=init_v_detail)
                    with gr.Accordion("Audit JSON & R2 Amount-in-Words Transcription", open=False):
                        v_raw = gr.Markdown(value=init_v_raw)

                    v_split.change(_on_verify_split, inputs=[v_split, v_mode, v_filter, v_zoom], outputs=[v_doc, v_viewer, v_verdict, v_tbl, v_detail, v_field_dd, v_raw])
                    for ctrl in (v_doc, v_mode, v_filter, v_zoom):
                        ctrl.change(
                            lambda sp, d, m, f, z: _render_verify_state(sp, d, m, f, z, None)[:6],
                            inputs=[v_split, v_doc, v_mode, v_filter, v_zoom],
                            outputs=[v_viewer, v_verdict, v_tbl, v_detail, v_field_dd, v_raw],
                        )
                    v_prev.click(lambda sp, d, m, f, z: _step_doc(sp, d, -1, m, f, z), inputs=[v_split, v_doc, v_mode, v_filter, v_zoom], outputs=[v_doc, v_viewer, v_verdict, v_tbl, v_detail, v_field_dd, v_raw])
                    v_next.click(lambda sp, d, m, f, z: _step_doc(sp, d, 1, m, f, z), inputs=[v_split, v_doc, v_mode, v_filter, v_zoom], outputs=[v_doc, v_viewer, v_verdict, v_tbl, v_detail, v_field_dd, v_raw])
                    v_field_dd.change(_on_field_pick, inputs=[v_split, v_doc, v_mode, v_field_dd], outputs=[v_detail])

                    for btn, sp_lbl, dc in (
                        (sp_hard, "Hard cases (frozen)", "hard_0020"),
                        (sp_gst, "Dev tuning set", "dev_0006"),
                        (sp_rot, "Degraded invoices (frozen)", "test_0050_rotate"),
                        (sp_blur, "Degraded invoices (frozen)", "test_0049_blur"),
                        (sp_qr, "Edited QR (frozen)", "qr_edited_0001"),
                        (sp_ok, "Dev tuning set", "dev_0003"),
                    ):
                        btn.click(
                            lambda m, f, z, s=sp_lbl, d=dc: _on_spotlight(s, d, m, f, z),
                            inputs=[v_mode, v_filter, v_zoom],
                            outputs=[v_split, v_doc, v_viewer, v_verdict, v_tbl, v_detail, v_field_dd, v_raw],
                        )

                # VIEW 3: TAMPER LAB
                with gr.Group(visible=False) as g_tamper:
                    with gr.Row(elem_classes=["vd-controls-bar"]):
                        t_dd = gr.Dropdown(
                            choices=[s["label"] for s in ud.TAMPER_SCENARIOS],
                            value=ud.TAMPER_SCENARIOS[1]["label"],
                            label="Tampering Scenario (deterministic simulations + real cached adversarial replays)",
                        )
                    t_banner = gr.HTML(value=init_t_ban)
                    t_timeline = gr.HTML(value=init_t_tl)
                    with gr.Row():
                        with gr.Column(elem_classes=["vd-img-card"]):
                            gr.HTML('<div class="vd-img-cap">Original Document (dev_0003 clean baseline)</div>')
                            t_orig = gr.Image(value=init_t_orig, show_label=False, type="pil", buttons=[])
                        with gr.Column(elem_classes=["vd-img-card"]):
                            gr.HTML('<div class="vd-img-cap">Modified / Adversarial Document</div>')
                            t_mod = gr.Image(value=init_t_mod, show_label=False, type="pil", buttons=[])
                    gr.HTML('<div class="vd-section-title">Detected Differences</div>')
                    t_diff = gr.HTML(value=init_t_diff)
                    gr.HTML('<div class="vd-section-title">Field-Level Verification Response (Strict Policy)</div>')
                    t_dec = gr.HTML(value=init_t_dec)
                    t_dd.change(_render_tamper, inputs=[t_dd], outputs=[t_orig, t_mod, t_timeline, t_banner, t_diff, t_dec])

                # VIEW 4: EVALUATION & BENCHMARKS
                with gr.Group(visible=False) as g_eval:
                    with gr.Row(elem_classes=["vd-controls-bar"]):
                        e_dd = gr.Dropdown(choices=[b["label"] for b in ud.BENCHMARK_CATALOG], value=default_bench, label="Select Dataset")
                    e_hdr = gr.HTML(value=init_e_hdr)
                    e_tbl = gr.HTML(value=init_e_tbl)
                    with gr.Column(elem_classes=["vd-plot-wrap"]):
                        e_rc = gr.Plot(value=init_e_rc, show_label=False)
                    with gr.Tabs():
                        with gr.Tab("Divya52 Breakdowns"):
                            with gr.Row():
                                with gr.Column(elem_classes=["vd-plot-wrap"]):
                                    gr.Plot(value=_divya_layout_fig(), show_label=False)
                                with gr.Column(elem_classes=["vd-plot-wrap"]):
                                    gr.Plot(value=_divya_script_fig(), show_label=False)
                            gr.HTML(_divya_decomp_html())
                        with gr.Tab("Ablations"):
                            with gr.Row():
                                with gr.Column(elem_classes=["vd-plot-wrap"]):
                                    gr.Plot(value=_scoping_fig(), show_label=False)
                                with gr.Column(elem_classes=["vd-plot-wrap"]):
                                    gr.Plot(value=_unlock_fig(), show_label=False)
                        with gr.Tab("Failure Correlation"):
                            with gr.Column(elem_classes=["vd-plot-wrap"]):
                                gr.Plot(value=_corr_fig(), show_label=False)
                            gr.HTML(
                                '<div class="vd-banner info">Strictly measured on the <b>180 frozen test pages (dev excluded)</b>. '
                                'Across 337 R1 errors, R3 agreed on the exact same wrong value <b>135 times (40.1%)</b>: '
                                '60.0% on subtotals (rules saved 9/9), 46.1% on line items (24/53), 38.2% on GSTINs (71/71).</div>'
                            )
                    e_dd.change(_eval_view, inputs=[e_dd], outputs=[e_hdr, e_tbl, e_rc])

                # VIEW 5: FAULT ANALYSIS & AUDITS
                with gr.Group(visible=False) as g_audits:
                    gr.HTML(_extra_metrics_html())
                    with gr.Row():
                        with gr.Column(elem_classes=["vd-plot-wrap"]):
                            gr.Plot(value=_fault_fig(), show_label=False)
                        with gr.Column(elem_classes=["vd-plot-wrap"]):
                            gr.Plot(value=_contam_fig(), show_label=False)
                    with gr.Tabs():
                        with gr.Tab("Amount-in-Words Samples"):
                            wm_dd = gr.Dropdown(choices=wm_docs, value="words_mismatch_0003" if wm_docs else None, label="Mismatched-words page (30 total)")
                            with gr.Row():
                                wm_img = gr.Image(value=init_wm_img, show_label=False, type="filepath", buttons=[])
                                wm_tbl = gr.HTML(value=init_wm_tbl)
                            wm_dd.change(_contamination_view, inputs=[wm_dd], outputs=[wm_img, wm_tbl])
                        with gr.Tab("Targeted Re-read Audit"):
                            gr.HTML(_reread_table_html())
                        with gr.Tab("CORD-v2 Real Receipts"):
                            cord_dd = gr.Dropdown(choices=cord_ids, value="cord_0051" if cord_ids else None, label="Receipt (100 test receipts)")
                            with gr.Row():
                                cord_img = gr.Image(value=init_cord_img, show_label=False, type="filepath", buttons=[])
                                cord_tbl = gr.HTML(value=init_cord_tbl)
                            cord_dd.change(_cord_view, inputs=[cord_dd], outputs=[cord_img, cord_tbl])

                # VIEW 6: RESEARCH & METHODOLOGY
                with gr.Group(visible=False) as g_method:
                    gr.HTML(_methodology_html())
                    with gr.Accordion("Deterministic Constraints Reference (K1–K9)", open=False):
                        gr.Markdown(_k_constraints_md(), elem_classes=["vd-doc-md"])

                # VIEW 7: DOCUMENTATION
                with gr.Group(visible=False) as g_docs:
                    gr.HTML(_docs_links_html())
                    with gr.Tabs():
                        with gr.Tab("README"):
                            gr.Markdown((ROOT / "README.md").read_text(encoding="utf-8"), elem_classes=["vd-doc-md"])
                        with gr.Tab("Paper (2 pages)"):
                            gr.Markdown((ROOT / "docs" / "writeup.md").read_text(encoding="utf-8"), elem_classes=["vd-doc-md"])
                        with gr.Tab("Track 3 Checklist"):
                            gr.Markdown((ROOT / "docs" / "track3_checklist.md").read_text(encoding="utf-8"), elem_classes=["vd-doc-md"])

                groups = {
                    "overview": g_overview,
                    "verify": g_verify,
                    "tamper": g_tamper,
                    "eval": g_eval,
                    "audits": g_audits,
                    "method": g_method,
                    "docs": g_docs,
                }
                nav_keys = [k for k, _, _ in NAV_ITEMS]
                all_outputs = [topbar] + [groups[k] for k in nav_keys] + [nav_btns[k] for k in nav_keys]

                def _make_switcher(active_key: str):
                    def _switch():
                        res = [_topbar_html(active_key)]
                        res.extend(gr.update(visible=(k == active_key)) for k in nav_keys)
                        res.extend(
                            gr.update(elem_classes=["vd-nav-btn", "vd-active"] if k == active_key else ["vd-nav-btn"])
                            for k in nav_keys
                        )
                        return tuple(res)
                    return _switch

                for key in nav_keys:
                    nav_btns[key].click(_make_switcher(key), inputs=[], outputs=all_outputs)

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
    """Lock both light and *_dark Gradio theme tokens to the enterprise light palette."""
    base = gr.themes.Base(
        neutral_hue="slate",
        primary_hue="teal",
        font=gr.themes.GoogleFont("Inter"),
        font_mono=gr.themes.GoogleFont("IBM Plex Mono"),
    )
    pairs = {
        "body_background_fill": "#F8F9FB",
        "body_text_color": "#0F172A",
        "body_text_color_subdued": "#64748B",
        "background_fill_primary": "#FFFFFF",
        "background_fill_secondary": "#F1F5F9",
        "border_color_primary": "#E2E8F0",
        "border_color_accent": "#0F766E",
        "border_color_accent_subdued": "#99F6E4",
        "color_accent_soft": "#F0FDFA",
        "link_text_color": "#0F766E",
        "link_text_color_active": "#115E59",
        "link_text_color_hover": "#115E59",
        "link_text_color_visited": "#0F766E",
        "code_background_fill": "#F1F5F9",
        "block_background_fill": "transparent",
        "block_border_color": "#E2E8F0",
        "block_info_text_color": "#64748B",
        "block_label_background_fill": "transparent",
        "block_label_border_color": "#E2E8F0",
        "block_label_text_color": "#334155",
        "block_title_background_fill": "transparent",
        "block_title_border_color": "#E2E8F0",
        "block_title_text_color": "#0F172A",
        "panel_background_fill": "#FFFFFF",
        "panel_border_color": "#E2E8F0",
        "accordion_text_color": "#0F172A",
        "table_text_color": "#0F172A",
        "table_border_color": "#E2E8F0",
        "table_odd_background_fill": "#FFFFFF",
        "table_even_background_fill": "#F8FAFC",
        "input_background_fill": "#FFFFFF",
        "input_background_fill_focus": "#FFFFFF",
        "input_background_fill_hover": "#FFFFFF",
        "input_border_color": "#CBD5E1",
        "input_border_color_focus": "#0F766E",
        "input_border_color_hover": "#94A3B8",
        "input_placeholder_color": "#64748B",
        "checkbox_background_color": "#FFFFFF",
        "checkbox_background_color_focus": "#FFFFFF",
        "checkbox_background_color_hover": "#F1F5F9",
        "checkbox_background_color_selected": "#0F766E",
        "checkbox_border_color": "#94A3B8",
        "checkbox_border_color_focus": "#0F766E",
        "checkbox_border_color_hover": "#64748B",
        "checkbox_border_color_selected": "#0F766E",
        "checkbox_label_background_fill": "#FFFFFF",
        "checkbox_label_background_fill_hover": "#F1F5F9",
        "checkbox_label_background_fill_selected": "#F0FDFA",
        "checkbox_label_border_color": "#CBD5E1",
        "checkbox_label_border_color_hover": "#94A3B8",
        "checkbox_label_border_color_selected": "#0F766E",
        "checkbox_label_text_color": "#0F172A",
        "checkbox_label_text_color_selected": "#0F766E",
        "button_primary_background_fill": "#0F766E",
        "button_primary_background_fill_hover": "#115E59",
        "button_primary_border_color": "#0F766E",
        "button_primary_border_color_hover": "#115E59",
        "button_primary_text_color": "#FFFFFF",
        "button_primary_text_color_hover": "#FFFFFF",
        "button_secondary_background_fill": "#FFFFFF",
        "button_secondary_background_fill_hover": "#F1F5F9",
        "button_secondary_border_color": "#CBD5E1",
        "button_secondary_border_color_hover": "#94A3B8",
        "button_secondary_text_color": "#0F172A",
        "button_secondary_text_color_hover": "#0F172A",
        "button_cancel_background_fill": "#FFFFFF",
        "button_cancel_background_fill_hover": "#FEF2F2",
        "button_cancel_border_color": "#CBD5E1",
        "button_cancel_border_color_hover": "#B91C1C",
        "button_cancel_text_color": "#B91C1C",
        "button_cancel_text_color_hover": "#7F1D1D",
        "error_background_fill": "#FEF2F2",
        "error_border_color": "#FECACA",
        "error_text_color": "#7F1D1D",
        "error_icon_color": "#B91C1C",
        "stat_background_fill": "#F1F5F9",
        "loader_color": "#0F766E",
        "slider_color": "#0F766E",
    }
    kw = {}
    for k, v in pairs.items():
        kw[k] = v
        kw[f"{k}_dark"] = v
    kw["color_accent"] = "#0F766E"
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
