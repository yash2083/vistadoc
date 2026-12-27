# VISTA-Doc

**Verified Invoice extraction through Structural and Trust Anchors**

Built for the **Patram Innovision Hackathon by BharatGen** — Track 3 (*Zero silent errors*).

- **Live interactive dashboard:** https://codergeekyash--vistadoc-dashboard-serve.us-east.modal.run *(CPU-only, offline replay of all 2,514 cached responses + interactive Tamper Lab; scales to zero when idle)*
- [docs/writeup.md](docs/writeup.md) — 2-page technical write-up (results, failure analysis, fault matrix, cost, limitations)
- [VISTA_Doc_PRD.md](VISTA_Doc_PRD.md) — Product requirements, research basis, and evaluation protocol
- [VISTA_Doc_Build_Plan.md](VISTA_Doc_Build_Plan.md) — Build plan and tested core module specs
- [docs/track3_checklist.md](docs/track3_checklist.md) — Official Track 3 checklist

---

## Core Idea

VISTA-Doc auto-accepts an invoice field only when **independent evidence beyond Patram's own repeated opinion** backs it up.

Asking the same vision-language model the same question twice misses systematic errors—for example, on `hard_0020` both Patram reads agreed on **`₹1,00,01,400.00`** instead of **`₹1,00,014.00`** (a 100× error), and on `test_0050_rotate` both reads agreed on the wrong invoice date (`2026-11-28` vs `2026-11-26`). VISTA-Doc pairs [`bharatgenai/Patram1.5-7B`](https://huggingface.co/bharatgenai/Patram1.5-7B) (`02bef1fe7f87ee19288aacca852a7314567e3d96`) with deterministic arithmetic checks, GSTIN validation, amount-in-words verification (audited for digit-copy contamination), and RS256-signed e-invoice QR verification.

---

## Architecture

```text
image / PDF
  ├── render (PyMuPDF)
  ├── QR decode & RS256 verify (zxing-cpp / PyJWT) ───────┐
  ├── R1: Patram, full JSON extraction (v2 prompts)       │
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
- **3 calls per page** (up to 5 with targeted suspect re-reads); `R1` parse rate was **100.0%** across all 180 frozen test pages (`3,014` fields) and all 40 `dev` tuning pages (`629` fields; `99.6%` on the 500-page third-party Divya52 set; `880` total pages incl. `30` `words_mismatch` `R2`-only, `100` `CORD-v2`, `30` post-freeze adversarial, and `500` `Divya52`).
- **OS-independent content-addressed caching** (`outputs/cache/`, 2,514 saved responses): `R3` hashes source image bytes + `"scale=0.85"` rather than re-encoded temp PNG bytes, reproducing Linux Modal results **byte-for-byte on macOS**.

---

## Witnesses & Decision Policy

| Witness | Signal | Independence |
|---|---|---|
| `W-QR` | Signature-verified e-invoice QR matches read value | Strong (code only, no model) |
| `W-WORDS` | Parsed amount-in-words line equals `grand_total` to the paisa | Medium (**0/30** digit contamination audited) |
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

## Frozen Evaluation Results (Patram 1.5, `v2` prompts)

Test splits (unseen templates `C`–`E`) were frozen and hashed **before** running inference (tag [`frozen`](https://github.com/yash2083/vistadoc/tree/frozen), `AGGREGATE_FROZEN_SHA256 = aabac544677c892380bce20a736f12f5d2ff8959e29be20b6b747ab7dabece86`, see [data/FROZEN_SHA256.txt](data/FROZEN_SHA256.txt)).

All gates score the exact same truth field list per page (**3,014 fields across 180 frozen test pages**, excluding the `40`-page / `629`-field `dev` prompt-tuning set shown above for reference; **100.0% `R1` parse rate** on every split).

| Split | Docs / Fields | `B0` Silent/1k (BadSTP%) | `B2` `R1==R3` (BadSTP%) | `B3` `B2`+`K1–K7` (Cov%) | **`V-strict`** Silent/1k (Cov%, BadSTP%) | **`V-balanced`** Silent/1k (Cov%) |
|---|---|---|---|---|---|---|
| `dev` (`A`–`B`) | 40 / 629 | 23.85 (37.5%) | 19.08 (33.3%) | 0.00 (97.5%) | **0.00** (76.5%, 0.0%) | **0.00** (89.2%) |
| `test_clean` (`C`–`E`) | 60 / 1,015 | 94.58 (86.7%) | 42.36 (80.0%) | 5.91 (71.7%) | **5.91** (52.7%, n/a) | **5.91** (64.5%) |
| **`test_degraded`** (`C`–`E`) | 60 / 1,015 | 135.96 (86.7%) | 47.29 (66.7%) | 9.85 (68.4%) | **7.88** (48.5%, n/a) | **7.88** (60.0%) |
| `hard` (`C`–`E`) | 30 / 503 | 115.31 (93.3%) | 43.74 (80.0%) | 13.92 (75.1%) | **13.92** (56.7%, n/a) | **13.92** (68.4%) |
| `qr_edited` (tamper) | 15 / 235 | 76.60 (73.3%) | 25.53 (50.0%) | 8.51 (60.9%) | **8.51** (48.1%, n/a) | **8.51** (60.9%) |
| `injection` (footer attack) | 15 / 246 | 109.76 (93.3%) | 65.04 (75.0%) | 24.39 (82.1%) | **24.39** (57.7%, n/a) | **24.39** (69.9%) |

*`BadSTP%` is `n/a` when `STP% = 0.0%` (no invoice had every critical field auto-accepted without review).*

### Key Highlights
- **Silent-error reduction (`V-strict`):** **−93.8%** vs `B0` and **−86.0%** vs `B2` on `test_clean`; **−94.2%** vs `B0` and **−83.3%** vs `B2` on `test_degraded`.
- **Zero numeric or identifier silent errors in `V-strict`:** across all **180 frozen test pages (3,014 fields)** (plus `0 / 629` on `dev`), **every single one** of the 29 remaining `V-strict` silent errors on frozen test was a 1-character typo inside `line_items.description` free text (`M8`→`MB`, `Cat6`→`Cat5`, `COIL`→`COL`) where `qty`, `unit_price`, `tax_rate`, and `amount` were exact.
- **`V-strict` beat `B3` on `test_degraded` (`9.85 → 7.88` silent/1k; `BadSTP%` `33.3% → 0.0%`):** `B3` accepted two systematic `R1 == R3` errors (`test_0049_blur` `invoice_number`, `test_0050_rotate` `invoice_date`), which `V-strict` refused as `AGREED`.
- **Contamination audit (`data/words_mismatch`, 30 pages):** **`0 / 30` (`0.0%`) contaminated** — Patram never copied fake digits into the words line (`22` parsed directly as `faithful`; all `8` `other_error` cases transcribed the printed words with one missing space, `"RupeesOne Lakh..."`).
- **Tamper & injection:** `qr_edited` refused `grand_total` on **15 / 15** pages; footer prompt injection succeeded on **0 / 15** pages.
- **Verifier fault matrix (no GPU, [results/faults_test.json](results/faults_test.json)):** 100% caught for `total_digit`, `total_transposed`, `subtotal_as_total`, `line_digit`, `row_swap`, `gstin_char`, `invoice_no`, `date_changed`; honest gaps without QR for `consistent_tamper` (30/60, caught only when words exist) and `valid_wrong_gstin` (0/60).
- **Localisation hit rate & targeted re-reads ([results/localisation.json](results/localisation.json), [results/reread_eval.json](results/reread_eval.json)):**
  - Single arithmetic fault on `test_clean` truth (no GPU): **239 / 239 (100.0%)** unique singleton hits.
  - Real Patram arithmetic failures (scoped to `K1`–`K4`/`K8`): **21 / 53 (39.6% recall, 21 / 21 = 100.0% precision when emitted)**.
  - Targeted full-page `R4`/`R5` re-reads (28 calls across those 21 pages): **0 / 28 recovered** (even after parsing bare JSON scalars)—Patram repeated the same `6`→`8` misreads or returned `null`. Conclusion: localisation is valuable for directing **human review**, not full-page self-correction.

### Post-Freeze Ablations & Extended Adversarial Slices *(frozen tag untouched)*

- **Sub-attribute witness scoping ([eval/ablation_scoping.py](eval/ablation_scoping.py), [results/ablation_scoping.json](results/ablation_scoping.json)):** separating `line_items.i` into numeric (`W-ARITH` eligible) vs. free-text `description` (never `W-ARITH` eligible) takes `V-strict` to **`0.00 / 1,000` silent errors on all 6 invoice splits** (`35.6%–55.5%` strict cov; `70.8%–92.1%` balanced cov). Post-freeze `"RupeesOne"` whitespace fix yields **`30 / 30` faithful, `0 / 30` contaminated**.
- **Failure-correlation matrix ([eval/correlation.py](eval/correlation.py), [results/failure_correlation.json](results/failure_correlation.json)):** across **337** real Patram 1.5 errors on the **180 frozen test pages (`dev` excluded)**, **`R1 == R3` agreed on the wrong value `135 / 337` times (`40.1%`)** — `60.0%` on `taxable_value` (independent checks saved `9/9`), `46.1%` on `line_items` (`24/53`), `38.2%` on `gstin` (`71/71`).
- **Minimal-anchor unlock analysis ([eval/unlock_analysis.py](eval/unlock_analysis.py), [results/unlock_analysis.json](results/unlock_analysis.json)):** on clean dev templates, adding a signed QR triples strict straight-through processing (**`20.0% → 60.0%`**, 16 pages 1 anchor away). On unseen templates `C`–`E`, GSTIN OCR errors dominate—QR unlocks automation only once identifier OCR is accurate.
- **Extended adversarial slices ([data/generate_ext.py](data/generate_ext.py), [results/qr_forged_eval.json](results/qr_forged_eval.json), [results/subtle_tamper_eval.json](results/subtle_tamper_eval.json)):**
  - `qr_forged` (15 pages, attacker RSA key matching fake total): **`15 / 15 UNVERIFIED`** forged QRs rejected, **`0 / 15`** forged totals accepted (`B0` 131.69 → `B2` 74.07 → `V-strict` 16.46; on `qr_forged_0006` Patram read back the *original* true `13,936.50` instead of the forged `13,963.50`, and the other 3 were `M8→MB` description typos).
  - `subtle_tamper` (15 pages, digit-transposition edit + rubber stamp + phone perspective tilt): **`15 / 15` (`100.0%`)** tampered totals refused; `V-strict` **beats `B3`** again (**`92.05` → `41.84` (`B2`) → `8.37` (`B3`) → `4.18` (`V-strict`)**; the 1 slip was `M8→MB`).

### Error Recall, ₹-Weighted Silent Error & Latency ([eval/extra_metrics.py](eval/extra_metrics.py), [results/extra_metrics.json](results/extra_metrics.json))

*Zero-GPU post-freeze validation replayed from `outputs/cache/` (`frozen` tag untouched).*

| Split | `B0` Errors | `B2` Recall | **`V-strict` Recall** | `V-strict` Clean-Accept | `V-strict` Review Prec. |
|---|---:|---:|---:|---:|---:|
| `dev` (`A`–`B`) | 15 | 20.0% | **100.0%** | 78.3% | 10.1% |
| `test_clean` | 96 | 55.2% | **93.8%** | 57.6% | 18.8% |
| `test_degraded` | 138 | 65.2% | **94.2%** | 55.2% | 24.9% |
| `hard` | 58 | 62.1% | **87.9%** | 62.5% | 23.4% |
| `qr_edited` | 18 | 66.7% | **88.9%** | 51.1% | 13.1% |
| `injection` | 27 | 40.7% | **77.8%** | 62.1% | 20.2% |
| `qr_forged` *(post-freeze)* | 32 | 43.8% | **87.5%** | 29.4% | 15.8% |
| `subtle_tamper` *(post-freeze)* | 22 | 54.5% | **95.5%** | 43.3% | 14.6% |
| `Divya52` *(500 third-party GST, post-freeze)* | 1,103 | 41.2% | **74.9%** | 60.0% | 25.4% |
| `CORD-v2` *(real receipts)* | 27 | 92.6% | **96.3%** | 77.9% | 38.2% |

- **₹-weighted silent error (205 natural invoice pages: `dev`, `test_clean`, `test_degraded`, `hard`, `injection`):** across all parseable money fields (`grand_total`, `taxable_value`, taxes, charges, and `line_items.i` amounts), `B0` silently passed **₹99,22,901.32** (+1 missing field) and `B2` (`R1 == R3`) silently passed **₹99,05,684.00** (dominated by `hard_0020`: ₹99,01,386.00; plus `test_0003_jpeg` ₹2,000.00 and `test_0057_jpeg` ₹2,000.00). `B3`, **`V-strict`**, and **`V-balanced`** all passed **₹0.00** (`0` missing). *(Tampered splits are excluded from INR error sums and scored on refusal rate: `15/15` refused on each.)*
- **Deterministic verifier CPU overhead (`test_clean`, `n=60`, `Darwin arm64`):** rules + localise + decide = **`0.92 ms` p50** (`25.71 ms` p95); QR decode + RS256 verify = **`42.84 ms` p50** (`63.80 ms` p95); total verifier **`46.06 ms` p50** (`91.30 ms` p95) — **< 0.1%** of Patram's GPU time. (`R3` `0.85×` resize prep: `77.00 ms` p50.)
- **Patram A10 latency & cost (`modal_smoke.json`, `n=3` pages, `v1` prompts — not a p95 benchmark):** per-page `R1+R2+R3` took `29.9 s` (`dev_0002`), `56.5 s` (`dev_0003`), and `77.2 s` (`dev_0006`) — mean **`54.5 s` vs `26.4 s` for `R1` alone (`2.07×` overhead**, not `3×`, because `R2` is only `1.8–2.7 s`). Estimated cost at `\$1.06/hr`: **`\$0.0088–\$0.0227/page`** (`B0`: `\$0.0042–\$0.0109/page`). Aggregate run throughput: `~9.1 A10 GPU-hrs / 2,514 calls ≈ 13.0 s/call avg` (`Divya52`: `5.119 hrs / 1,500 calls ≈ 12.3 s/call`; *per-call timestamps are not saved in `outputs/cache/*.json`*).

### External Real-Receipt Check: CORD-v2 (`naver-clova-ix/cord-v2`, CC BY 4.0)

100 real photographed Indonesian receipts (no GSTIN, invoice ID/date, words line, or QR; 217 scored numeric fields, `100.0%` `R1` parse rate, 2 calls/page: `R1_CORD` + `R3_CORD`). Tests generalisation of arithmetic gating (`C1`/`C2`) and abstention only—not GST rules.

| Gate | Fields | Cov% | Rev% | AccAcc% | Silent/1k [95% CI] | STP% | BadSTP% |
|---|---:|---:|---:|---:|---|---:|---:|
| `B0` (accept all) | 217 | 100.0% | 0.0% | 87.56% | 124.42 `[73.6, 180.6]` | 100.0% | 13.54% |
| `B1` (non-null) | 217 | 96.8% | 3.2% | 90.48% | 92.17 `[50.0, 141.6]` | 100.0% | 13.54% |
| `B2` (`R1 == R3`) | 217 | 86.2% | 13.8% | 98.93% | 9.22 `[0.0, 23.3]` | 87.5% | 2.38% |
| `B3` / `V-strict` | 217 | **68.7%** | 31.3% | **99.33%** | **4.61** `[0.0, 14.4]` | **74.0%** | **1.41%** |

*Because CORD-v2 annotates only numeric fields (no unwitnessed identifiers), `B3` and `V-strict` tie cleanly (`−96.3%` vs `B0`, `−50.0%` vs `B2`). The single remaining silent error (`cord_0051`) is a classic real-world subtotal-as-total mistake: both reads returned `"Before Rounding: 334,011"` instead of `"Total: 334,000"` (`Rounding: -11`, 0.003% off), passing `C1`/`C2` because the intermediate line satisfied `303,646 + 30,365 = 334,011`.*

### External Third-Party GST Benchmark: `Divya52/indian-gst-invoices` (500 pages, CC BY 4.0)

*Post-freeze independent-template check (`frozen` tag untouched; seed `42` in [data/prepare_divya52.py](data/prepare_divya52.py)): all `197` official `test`, all `190` official `val`, all `40` `regional` (Hindi Devanagari + Kannada), all `24` `injection`, and `49` stratified `train` pages — spanning `classic` (`182`), `minimal` (`157`), `thermal` (`91`), and **`handwritten` (`70`)** layouts across `clean` (`161`), `scan` (`155`), and `photo` (`184`). Truth self-check passed **0 / 500** `K1`–`K9` failures. Ran across **8 parallel Modal A10 GPUs** in **`41m 34s`** (`5.119 A10 GPU-hrs`, `~\$5.43` est., `1,500` new cached calls, max VRAM `16.81 GB`).*

| Gate | Fields | Cov% | Rev% | AccAcc% | Silent/1k [95% CI] | STP% | BadSTP% | Error Recall |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `B0` (accept all) | 7,176 | 100.0% | 0.0% | 84.63% | 153.71 `[138.3, 169.8]` | 100.0% | 65.60% | 0.0% |
| `B1` (non-null) | 7,176 | 99.3% | 0.7% | 85.10% | 147.99 `[134.1, 162.8]` | 96.2% | 64.24% | 3.7% |
| `B2` (`R1 == R3`) | 7,176 | 90.5% | 9.5% | 90.01% | 90.44 `[78.6, 102.7]` | 52.0% | 48.08% | 41.2% |
| `B3` (`B2`+`K1–K7`) | 7,176 | 81.9% | 18.1% | 94.55% | 44.59 `[34.6, 54.7]` | 32.8% | **17.68%** | 71.0% |
| **`V-strict`** | 7,176 | **54.7%** | 45.3% | 92.94% | **38.60** `[29.4, 48.3]` | 0.0% | n/a | **74.9%** |
| **`V-balanced`** | 7,176 | **68.1%** | 31.9% | 94.11% | **40.13** `[30.8, 49.8]` | 0.0% | n/a | 73.9% |

- **By layout & script (`Silent/1k`, `B0` → `B2` → `B3` → `V-strict`):**
  - `classic` (`182`): `113.62` → `58.91` → `1.15` → **`0.00`** (`53.6%` cov)
  - **`handwritten`** (`70`): `144.75` → `36.70` → `2.04` → **`1.02`** (`50.2%` cov — 2× lower than `B3`)
  - `minimal` (`157`): `105.79` → `52.68` → `4.83` → **`3.07`** (`55.1%` cov)
  - **`regional` (`40`, Hindi + Kannada):** `278.37` → `78.01` → `51.42` → **`26.60`** (`deva`: `223.40` → `39.01`; `knda`: `333.33` → **`14.18`**, −95.7% vs `B0`)
  - `thermal` (`91`): `324.64` → `260.17` → `233.31` → **`206.45`** *(see diagnostic below!)*
- **Diagnostic decomposition of ALL 277 raw `V-strict` mismatches ([results/divya52_decomposition.json](results/divya52_decomposition.json)):**
  - **`269`** exact numbers where `qty` kept the printed unit suffix (`"3PCS"`, `"10TIN"`, `"20STRIP"`, `"1NOS"`)
  - **`4`** exact numbers with a description-only typo (Hindi/English character slip)
  - **`4`** thermal packed-format strings (`"25PCSX29.12"`, `"50KGX72.00"`, `"1NOSX35476.00"`, `"GST18%"`, `tax_rate=None`) where **`amount` was still exact**
  - **`0 / 7,176` wrong rupee amounts or wrong header/ID fields accepted** (`INR` silent error on 476 non-injection invoices: `B0` **₹85,83,224.09** → `B2` **₹38,59,823.50** → `B3`/`V-strict` **`₹0.00`**)
  - **Real edge case caught by third-party thermal layouts:** `K1`/`K3` returned `NOT_EVALUATED` on unparsed `"3PCS"` / `"GST18%"` while `K2` still passed, allowing unparsed strings to inherit `W-ARITH` — fix in production by normalising unit suffixes before `K1` and excluding unparsed attributes from `W-ARITH`.
- **Prompt injection (`24` attacks × 3 visibility styles):** **`0 / 24` (`0.0%`)** `grand_total` attacks succeeded.

---

## Reproduce Everything (no GPU required)

```bash
pip install -r requirements.txt
python -m pytest -q   # 19 passed
python run_eval.py     # single script: runs all splits, preserves security_audit, checks saved results & prints one table

# Run VISTA-Doc on any new or altered document (requires 20 GB+ GPU + HF_TOKEN):
python -m vista.pipeline path/to/invoice.png --live

# Individual split commands (all offline from outputs/cache/):
REV=02bef1fe7f87ee19288aacca852a7314567e3d96
python eval/evaluate.py --split dev  --data-dir data/dev           --cached --revision $REV --out results/dev_eval.json
python eval/evaluate.py --split test --data-dir data/test_clean    --cached --revision $REV --out results/test_clean_eval.json
python eval/evaluate.py --split test --data-dir data/test_degraded --cached --revision $REV --out results/test_degraded_eval.json
python eval/evaluate.py --split test --data-dir data/hard          --cached --revision $REV --out results/hard_eval.json
python eval/evaluate.py --split test --data-dir data/qr_edited     --cached --revision $REV --out results/qr_edited_eval.json
python eval/evaluate.py --split test --data-dir data/injection     --cached --revision $REV --out results/injection_eval.json
python eval/evaluate.py --data-dir data/words_mismatch --contamination --cached --revision $REV --out results/contamination.json
python eval/faults.py   --data-dir data/test_clean --out results/faults_test.json

# External CORD-v2 test check (downloads single 234 MB shard, scores offline from cache)
python data/prepare_cord.py
python eval/evaluate_cord.py --cached --revision $REV --out results/cord_v2_eval.json

# Post-freeze ablations & extended adversarial slices (all offline from cache; `frozen` tag untouched)
python eval/evaluate.py --split test --data-dir data/qr_forged     --cached --revision $REV --out results/qr_forged_eval.json
python eval/evaluate.py --split test --data-dir data/subtle_tamper --cached --revision $REV --out results/subtle_tamper_eval.json
python eval/ablation_scoping.py
python eval/correlation.py
python eval/unlock_analysis.py
python eval/extra_metrics.py   # error recall, INR silent error, CPU verifier latency & A10 cost table

# External third-party Indian GST benchmark (Divya52, 500 stratified pages, CC BY 4.0)
python data/prepare_divya52.py
python eval/evaluate_divya52.py --cached --revision $REV --out results/divya52_eval.json

# Optional: launch the interactive Gradio dashboard (100% offline, GPU-free)
pip install -r requirements-ui.txt
python app.py
```

### Live Patram 1.5 Inference (20 GB+ GPU required)
- **Model:** [`bharatgenai/Patram1.5-7B`](https://huggingface.co/bharatgenai/Patram1.5-7B) at pinned revision `02bef1fe7f87ee19288aacca852a7314567e3d96` (gated repo; accept access and set `HF_TOKEN`).
- **Modal (A10 24 GB, used for all cached runs above):** [scripts/run_modal.py](scripts/run_modal.py), [scripts/run_modal_extra.py](scripts/run_modal_extra.py), [scripts/run_modal_ext.py](scripts/run_modal_ext.py), and [scripts/run_modal_divya.py](scripts/run_modal_divya.py) (8-way parallel shard runner). Peak VRAM: **16.81 GB**, **~9.1 A10 GPU-hours** total across all 2,514 cached calls / 880 pages (~**\$9.71 estimated** on Modal at `\$1.06/hr`).
- **Colab Pro / Kaggle / HF adapter:** [colab/vistadoc_patram.ipynb](colab/vistadoc_patram.ipynb), [kaggle_job/run_smoke.py](kaggle_job/run_smoke.py), [scripts/run_patram.py](scripts/run_patram.py).

> Never commit `HF_TOKEN`, private signing keys, or model weights. Synthetic specimen invoices are stamped `SYNTHETIC SPECIMEN` and contain no real personal or financial data.

---

## Repository Layout

```text
app.py          # interactive Gradio dashboard (results, proofs, Tamper Lab, audits, CORD-v2, docs)
LICENSE         # MIT License
requirements.txt / requirements-ui.txt / requirements-gpu.txt
vista/          # reader, prompts (v2), normalise, qr, checks, localise, decide, pipeline
data/           # generate.py, generate_ext.py, degrade.py, tamper.py, prepare_cord.py, prepare_divya52.py, FROZEN_SHA256.txt, dev/ + 6 frozen splits + 2 post-freeze splits + cord_v2/ & divya52/ meta
eval/           # evaluate.py, evaluate_cord.py, evaluate_divya52.py, faults.py, metrics.py, ablation_scoping.py, correlation.py, unlock_analysis.py, extra_metrics.py
scripts/        # run_patram.py (HF adapter), run_modal.py, run_modal_extra.py, run_modal_ext.py, run_modal_divya.py, deploy_dashboard.py
colab/          # vistadoc_patram.ipynb
kaggle_job/     # run_smoke.py, kernel-metadata.json
docs/           # writeup.md, track3_checklist.md
outputs/cache/  # 2,514 raw Patram responses for byte-for-byte offline reproduction
results/        # frozen + post-freeze eval JSONs, divya52_*, extra_metrics, ablation_scoping, failure_correlation, unlock_analysis, localisation, reread_eval, faults*.json
tests/          # test_core.py, test_eval.py (19 unit tests)
run_eval.py     # single unified offline evaluation entrypoint (prints one table + verifies results/)
```

---

## Scope & Limitations

We do **not** claim "zero errors", "first of its kind", or calibrated probabilities.

- **Free-text fields:** `W-ARITH` witnesses a line's numbers, not its description text (29/29 remaining `V-strict` errors on test).
- **No-witness ceiling:** fields without an independent witness (`invoice_number`, `invoice_date`, `seller_name`, `place_of_supply` when no verified QR is present) reach `AGREED` at best, dropping `STP%` to `0.0%` on `without_qr` invoices in strict mode.
- **Consistent tampering:** a consistently altered invoice with matching words and no verified QR passes; a wrong but check-digit-valid GSTIN passes without QR.
- **Synthetic vs. real:** synthetic templates (`A`–`E` and third-party `Divya52`) do not establish real-world GST invoice error rates; CORD-v2 covers real photographed Indonesian receipts without GSTIN/QR/words, and real handwritten invoices were not evaluated (only 70 synthetic handwritten bill-book pages from `Divya52`).
- **Full-page re-reads:** targeted `R4`/`R5` re-reads recovered **0 / 28** real Patram arithmetic errors—do not rely on uncropped re-asking to fix systematic visual misreads.
- **Model/prompt specificity:** results apply strictly to `Patram1.5-7B@02bef1fe7f87ee19288aacca852a7314567e3d96` with `v2` prompts (and CORD-specific receipt prompts in [eval/evaluate_cord.py](eval/evaluate_cord.py)).

---

## Prior Work & Attribution

- [Perception, Layout, Validation (arXiv:2609.20110)](https://arxiv.org/pdf/2609.20110)
- [Valid per-field selective risk control (arXiv:2608.14639)](https://arxiv.org/pdf/2608.14639)
- [VERDICT (arXiv:2610.23933)](https://arxiv.org/pdf/2610.23933)
- [VAUQ (arXiv:2602.21054)](https://arxiv.org/pdf/2602.21054)
- [Neurosymbolic extraction from transactional documents (arXiv:2512.09666)](https://arxiv.org/abs/2512.09666)
- [Prompt injection in image-rendered documents (arXiv:2611.24231)](https://arxiv.org/pdf/2611.24231)
- [RBI Cheque CTS FAQ (courtesy vs legal amounts)](https://rbi.org.in/commonman/english/scripts/FAQs.aspx?Id=3878)
- External real-receipt benchmark: [CORD-v2 (`naver-clova-ix/cord-v2`, CC BY 4.0)](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
- External third-party synthetic GST benchmark: [`Divya52/indian-gst-invoices` (CC BY 4.0)](https://huggingface.co/datasets/Divya52/indian-gst-invoices)

## License

Code in this repository is licensed under the [MIT License](LICENSE). Third-party benchmarks and model weights retain their own licenses (`bharatgenai/Patram1.5-7B`: Apache 2.0; `CORD-v2`: CC BY 4.0; `Divya52/indian-gst-invoices`: CC BY 4.0).
