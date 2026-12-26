# VISTA-Doc

**Verified Invoice extraction through Structural and Trust Anchors**

Built for the **Patram Innovision Hackathon by BharatGen** — Track 3 (*Zero silent errors*).

> **Status:** Planning & specification stage. This repository currently contains the v2 product requirements and build plan; the `vista/`, `data/`, `eval/`, and `tests/` implementation packages described below have not been committed yet.

- [VISTA_Doc_PRD.md](VISTA_Doc_PRD.md) — Product requirements, research basis, system design, and evaluation protocol
- [VISTA_Doc_Build_Plan.md](VISTA_Doc_Build_Plan.md) — Task breakdown, checkpoints, tested core module specs, and submission checklist

---

## Core Idea

VISTA-Doc auto-accepts an invoice field only when **independent evidence beyond Patram's own repeated opinion** backs it up.

Asking the same vision-language model the same question multiple times misses systematic errors—like reading a subtotal as the grand total the same way every time. Instead of relying on self-agreement alone, VISTA-Doc pairs [`bharatgenai/Patram1.5-7B`](https://huggingface.co/bharatgenai/Patram1.5-7B) with deterministic arithmetic checks, GSTIN validation, amount-in-words verification (with a copy-contamination audit), and RS256-signed e-invoice QR verification.

---

## Planned Architecture

```text
image / PDF
  ├── render (PyMuPDF)
  ├── QR decode & RS256 verify (zxing-cpp / PyJWT) ───────┐
  ├── R1: Patram, full JSON extraction                    │
  ├── R2: Patram, transcribe amount-in-words line         │
  └── R3: Patram, second read on a resized page           │
                          │                               │
              normalise (integer paise, dates, IDs) <─────┘
                          │
              witness engine → constraints (K1–K9)
                          │
              localiser → optional targeted re-read (R4/R5)
                          │
              decision: VERIFIED | AGREED | REVIEW | ABSTAIN
                          │
              audit JSON + evaluation report
```

- **No bounding boxes, no training, and no second model** at runtime.
- **3 model calls per page** (up to 5 with targeted suspect re-reads).
- **Content-addressed caching** (`outputs/cache/`) so evaluation metrics can be reproduced offline without a GPU.

---

## Witnesses & Decision Policy

| Witness | Signal | Independence |
|---|---|---|
| `W-QR` | Signature-verified e-invoice QR matches read value | Strong (code only, no model) |
| `W-WORDS` | Parsed amount-in-words line equals `grand_total` to the paisa | Medium (audited for digit-copy contamination) |
| `W-ARITH` | Field satisfies arithmetic equations with separately read terms | Medium |
| `W-CHECK` | GSTIN check digit passes (`stdnum.in_.gstin`) | Strong against single-char misreads |
| `W-AGREE` | R1 equals R3 | Weak — never unlocks critical fields on its own |

Constraints (`K1`–`K9`) cover line-item multiplication, subtotals, tax calculations, grand total reconciliation, intra/inter-state tax split (CGST/SGST vs. IGST), GSTIN check digits and state codes, amount in words, and invoice dates. Missing inputs evaluate to `NOT_EVALUATED`, never `PASS`.

| Tier | Condition | Strict Mode (default) | Balanced Mode |
|---|---|---|---|
| `ABSTAIN` | Value missing or unreadable | Review | Review |
| `REVIEW` | Any constraint fails, verified witness contradicts, or R1 ≠ R3 | Review | Review |
| `VERIFIED` | At least one non-`AGREE` witness passes with no contradictions | Auto-accept | Auto-accept |
| `AGREED` | R1 = R3, no contradictions, no independent witness | Review | Auto-accept non-critical only |

A verified QR or amount-in-words contradiction always overrides agreement. When a constraint fails, the localiser computes the smallest suspect field sets and triggers a targeted re-read without revealing the expected value—it never silently writes a solved value into the output.

---

## Contributions

1. **C1 — Witness-typed acceptance:** Every accepted field records the named independent evidence supporting it.
2. **C2 — Amount-in-words witness with contamination audit:** Tests whether Patram reads the words line faithfully or copies the digits on mismatched pages.
3. **C3 — Signed e-invoice QR witness (P1):** Code-decoded and RS256-verified; unverified QR codes grant no witness.
4. **C4 — Constraint-based error localisation (P1):** Pinpoints minimal suspect sets to target optional re-reads.
5. **C5 — Verifier fault testing (no GPU):** Injects faults into ground-truth JSON to measure catch rates per check/witness separately from model errors.

---

## Planned Evaluation

All gates are evaluated on the exact same field list and cached model responses, with document-level bootstrap confidence intervals and risk reported alongside coverage:

- **Baselines:** `B0` (accept all), `B1` (accept non-null), `B2` (B1 + R1/R3 agreement), `B3` (B2 + K1–K7 pass/fail), `V-strict`, and `V-balanced`.
- **Splits:** Dev (40 pages, templates A–B), frozen test clean/degraded (120 pages, unseen templates C–E), hard cases (30), tamper & prompt injection (30), words-vs-digits contamination audit (30), and CORD-v2 receipts (100, CC BY 4.0) for external generalisation of arithmetic and abstention.
- **Metrics:** Silent errors per 1,000 fields, selective risk, coverage, straight-through & bad straight-through rates, review precision, localisation hit rate, and call/latency/memory cost.

---

## Environment & Prerequisites

- **Model:** [`bharatgenai/Patram1.5-7B`](https://huggingface.co/bharatgenai/Patram1.5-7B) (gated repository; accept access on Hugging Face and export `HF_TOKEN`).
- **GPU (live inference):** 20 GB+ VRAM recommended for full BF16 weights. Evaluation with `--cached` and verifier fault testing require no GPU.
- **Core Python packages:** `python-stdnum`, `pyjwt`, `cryptography`, `zxing-cpp`, `pillow`, `qrcode[pil]`, `num2words`, `pytest`.
- **Model packages (GPU host):** `torch==2.10.0`, `torchvision`, `transformers==4.57.6`, `accelerate`, `einops`, `pillow`, `huggingface_hub`.

> Never commit `HF_TOKEN`, private signing keys, or model weights. Synthetic specimen invoices are stamped `SYNTHETIC SPECIMEN` and contain no real personal or financial data.

---

## Repository Layout

**Current files:**

```text
.
├── README.md
├── VISTA_Doc_PRD.md
└── VISTA_Doc_Build_Plan.md
```

**Planned layout (see [VISTA_Doc_PRD.md](VISTA_Doc_PRD.md#71-repository)):**

```text
vista/          # reader, prompts, schema, normalise, qr, checks, localise, decide, pipeline
data/           # synthetic generator, degradations, tamper cases, frozen dev/ & test/
eval/           # evaluate.py, faults.py, metrics.py
outputs/cache/  # committed raw Patram responses for GPU-free reproduction
results/        # metrics and fault-matrix JSON outputs
tests/          # unit tests for core logic, QR verification, caching, and metrics
```

---

## Scope & Limitations

We do **not** claim "zero errors", "first of its kind", or calibrated probabilities. Key limitations:

- A consistently altered invoice with matching words and no verified QR will pass.
- Fields without an independent witness can reach `AGREED` at best, never `VERIFIED`.
- Synthetic benchmark results do not establish real-world error rates.
- A verified QR proves registration integrity, not that the underlying transaction is genuine.
- Results apply only to the pinned model revision and prompt version.

---

## Prior Work & Attribution

- [Perception, Layout, Validation (arXiv:2609.20110)](https://arxiv.org/pdf/2609.20110)
- [Valid per-field selective risk control (arXiv:2608.14639)](https://arxiv.org/pdf/2608.14639)
- [VERDICT (arXiv:2610.23933)](https://arxiv.org/pdf/2610.23933)
- [VAUQ (arXiv:2602.21054)](https://arxiv.org/pdf/2602.21054)
- [Neurosymbolic extraction from transactional documents (arXiv:2512.09666)](https://arxiv.org/abs/2512.09666)
- [Prompt injection in image-rendered documents (arXiv:2611.24231)](https://arxiv.org/pdf/2611.24231)
- External evaluation dataset (planned): CORD-v2 (CC BY 4.0)
