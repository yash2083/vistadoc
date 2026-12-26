# VISTA-Doc

**Verified Invoice extraction through Structural and Trust Anchors**

Built for the **Patram Innovision Hackathon by BharatGen** — Track 3 (*Zero silent errors*).

- [VISTA_Doc_PRD.md](VISTA_Doc_PRD.md) — Product requirements, research basis, system design, and evaluation protocol
- [VISTA_Doc_Build_Plan.md](VISTA_Doc_Build_Plan.md) — Task breakdown, checkpoints, tested core module specs, and submission checklist
- [docs/track3_checklist.md](docs/track3_checklist.md) — Official Track 3 checklist and requirements

---

## Core Idea

VISTA-Doc auto-accepts an invoice field only when **independent evidence beyond Patram's own repeated opinion** backs it up.

Asking the same vision-language model the same question multiple times misses systematic errors—like reading a subtotal as the grand total the same way every time. Instead of relying on self-agreement alone, VISTA-Doc pairs [`bharatgenai/Patram1.5-7B`](https://huggingface.co/bharatgenai/Patram1.5-7B) (`02bef1fe7f87ee19288aacca852a7314567e3d96`) with deterministic arithmetic checks, GSTIN validation, amount-in-words verification (with a copy-contamination audit), and RS256-signed e-invoice QR verification.

---

## Architecture

```text
image / PDF
  ├── render (PyMuPDF)
  ├── QR decode & RS256 verify (zxing-cpp / PyJWT) ───────┐
  ├── R1: Patram, full JSON extraction                    │
  ├── R2: Patram, transcribe amount-in-words line         │
  └── R3: Patram, second read on a resized page (0.85x)   │
                          │                               │
              normalise (integer paise, dates, IDs) <─────┘
                          │
              witness engine → constraints (K1–K9)
                          │
              localiser → optional targeted re-read (max 2)
                          │
              decision: VERIFIED | AGREED | REVIEW | ABSTAIN
              action:   accept   | review | abstain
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

Constraints (`K1`–`K9`) cover line-item multiplication, subtotals, tax calculations, grand total reconciliation, intra/inter-state tax split (CGST/SGST vs. IGST; skips SEZ/export/reverse-charge), GSTIN check digits and state codes, amount in words, and invoice dates. Missing inputs evaluate to `NOT_EVALUATED`, never `PASS`.

| Tier | Action | Condition | Strict Mode (default) | Balanced Mode |
|---|---|---|---|---|
| `ABSTAIN` | `abstain` | Value missing or unreadable | Review | Review |
| `REVIEW` | `review` | Any constraint fails, verified witness contradicts, or R1 ≠ R3 | Review | Review |
| `VERIFIED` | `accept` | At least one non-`AGREE` witness passes with no contradictions | Auto-accept | Auto-accept |
| `AGREED` | `review` / `accept` | R1 = R3, no contradictions, no independent witness | Review | Auto-accept non-critical only |

---

## Quickstart (no GPU required)

```bash
pip install -r requirements.txt
python -m pytest -q
python data/generate.py --split dev --count 40 --seed 42
python eval/faults.py --data-dir data/dev --out results/faults.json
```

Once `outputs/cache/` is populated by a live Patram run:

```bash
python eval/evaluate.py --split test --cached --revision 02bef1fe7f87ee19288aacca852a7314567e3d96 --out results/eval.json
```

## Live Patram 1.5 Inference (20 GB+ GPU required)

- **Model:** [`bharatgenai/Patram1.5-7B`](https://huggingface.co/bharatgenai/Patram1.5-7B) at pinned revision `02bef1fe7f87ee19288aacca852a7314567e3d96` (gated repo; accept access and set `HF_TOKEN`).
- **Colab Pro (L4 24 GB / A100):** open [colab/vistadoc_patram.ipynb](colab/vistadoc_patram.ipynb), attach `HF_TOKEN` in Colab Secrets, and run all cells.
- **Adapter:** [scripts/run_patram.py](scripts/run_patram.py) matches `examples/inference_hf.py` with greedy decoding (`do_sample=False`).

> Never commit `HF_TOKEN`, private signing keys, or model weights. Synthetic specimen invoices are stamped `SYNTHETIC SPECIMEN` and contain no real personal or financial data.

---

## Repository Layout

```text
vista/          # reader, prompts, normalise, qr, checks, localise, decide, pipeline
data/           # generate.py, degrade.py, tamper.py, dev/ (40 pages)
eval/           # evaluate.py, faults.py, metrics.py
scripts/        # run_patram.py (Patram 1.5 HF adapter + smoke test)
colab/          # vistadoc_patram.ipynb (Colab Pro BF16 runner)
kaggle_job/     # run_smoke.py, run_smoke.ipynb, kernel-metadata.json
docs/           # track3_checklist.md
outputs/cache/  # raw Patram responses for GPU-free reproduction
results/        # faults.json and evaluation JSON outputs
tests/          # test_core.py, test_eval.py
```

---

## Scope & Limitations

We do **not** claim "zero errors", "first of its kind", or calibrated probabilities. Key limitations:

- A consistently altered invoice with matching words and no verified QR will pass.
- Fields without an independent witness can reach `AGREED` at best, never `VERIFIED`.
- Synthetic benchmark results do not establish real-world error rates.
- Handwritten invoices are out of scope unless a permitted public benchmark is added.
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
