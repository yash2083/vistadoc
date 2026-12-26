# VISTA-Doc

Verified Invoice extraction through Structural and Trust Anchors — Patram Innovision Hackathon by BharatGen, **Track 3 (Zero silent errors)**.

## What this repo implements

- **Witness-typed gating (`vista/`):** accepts critical invoice fields only when independent evidence backs them (`W-QR`, `W-WORDS`, `W-ARITH`, `W-CHECK`), never on repeated model agreement alone (`W-AGREE`).
- **Constraints K1–K9 (`vista/checks.py`):** line math, taxable sum, tax rate, grand total, intra/inter-state split (skips SEZ/export/reverse-charge), GSTIN check digit, GST state code, amount in words, and invoice date validity.
- **Error localisation (`vista/localise.py`):** finds smallest suspect field sets (`max_size=2`) for targeted re-reads; never writes solved values into output.
- **Synthetic generator, degradations & tamper slices (`data/`):** integer-paise invoices stamped `SYNTHETIC SPECIMEN`, templates `A–B` (dev) and `C–E` (unseen test), ~50% words lines, ~33% RS256-signed test QR codes, plus `words_mismatch`, `qr_edited`, and footer `injection` slices.
- **Reproducible evaluation (`eval/`):** compares `B0`–`B3`, `V-strict`, and `V-balanced` on identical truth fields with document-level bootstrap CIs, plus no-GPU verifier fault testing (`eval/faults.py`).

## Quickstart (no GPU required)

```bash
pip install -r requirements.txt
python -m pytest -q
python data/generate.py --split dev --count 40 --seed 42
python eval/faults.py --data-dir data/dev --out results/faults.json
```

Once `outputs/cache/` is populated by a live Patram run:

```bash
python eval/evaluate.py --split test --cached --revision <model-commit-hash> --out results/eval.json
```

## Patram 1.5 (cloud GPU required)

Local dev hardware checked here (RTX 3050 Laptop, 4 GB VRAM) cannot load `bharatgenai/Patram1.5-7B` BF16 (needs 20 GB+ VRAM). To run `--live`:
1. Request access on https://huggingface.co/bharatgenai/Patram1.5-7B and export `HF_TOKEN`.
2. On a 20 GB+ GPU machine, install the model-card packages from `VISTA_Doc_PRD.md` section 6.1.
3. Fill `scripts/run_patram.py` using the exact message/generation format from `examples/hf_examples.py` in the gated model repo (`do_sample=False`).
4. Run `eval/evaluate.py --split dev --live --revision <commit-hash>` first; freeze `data/test/` before running `--split test`.

## Data & safety

All generated invoices are synthetic and stamped `SYNTHETIC SPECIMEN`. No real Aadhaar, PAN, bank, or medical records are used. Never commit `HF_TOKEN` or private QR signing keys.
