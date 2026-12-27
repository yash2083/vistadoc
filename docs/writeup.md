# VISTA-Doc: Verified Invoice Extraction through Structural and Trust Anchors

*Patram Innovision Hackathon by BharatGen — Track 3 (Zero silent errors)*  
*Model:* `bharatgenai/Patram1.5-7B@02bef1fe7f87ee19288aacca852a7314567e3d96` (`bfloat16`, `do_sample=False`, `v2` prompts)  
*Repo:* https://github.com/yash2083/vistadoc (frozen test tag: `frozen`; latest submission tag: `submission`)

---

## 1. Problem & Thesis

A plausible wrong number on an invoice silently corrupts payments and GST reconciliation. Repeating the same vision-language model (VLM) query catches random instability, **not systematic errors**—cases where the model misreads the same field the same way on both attempts. On our frozen evaluation, Patram 1.5 agreed with itself (`R1 == R3`) on **₹1,00,01,400.00** for a printed **₹1,00,014.00** subtotal (`hard_0020`, a 100× error), on **4** `6`→`8` subtotal misreads (`test_0019`, `test_0039`, `test_0052`, `test_0054`), and on wrong invoice numbers/dates under blur and rotation (`test_0049_blur`, `test_0050_rotate`).

**Thesis:** Auto-accept a field only when **independent evidence beyond the model's own repeated opinion** verifies it—without bounding boxes, fine-tuning, or a second model.

## 2. Method

```text
image/PDF ─┬─ QR decode & RS256 verify (zxing-cpp / PyJWT) ─────────┐
           ├─ R1: Patram full JSON extraction (v2)                  │
           ├─ R2: Patram transcribe amount-in-words line            ├─ normalise (paise, ISO date, state code)
           └─ R3: Patram second read on 0.85x resized page ─────────┘
                                      │
                        constraints (K1–K9) + witnesses
                                      │
              localiser (minimal suspect sets, optional max-2 re-read)
                                      │
     status: VERIFIED | AGREED | REVIEW | ABSTAIN  →  action: accept | review | abstain
```

- **Witness types:** `W-QR` (RS256-verified e-invoice QR, no model), `W-WORDS` (parsed Indian-English amount in words matching `grand_total` to the paisa), `W-ARITH` (field satisfies equations `K1`–`K4` with separately read terms), `W-CHECK` (GSTIN Mod-36 check digit `K6`), and `W-AGREE` (`R1 == R3`, weak—never unlocks critical fields).
- **Constraints (`K1`–`K9`):** line multiplication (`qty × unit_price = amount`), subtotal sum, printed tax-rate check, grand total reconciliation, intra/inter-state tax split (skips SEZ/export/reverse-charge), GSTIN check digit, state code, amount in words, and invoice date parse/non-future check. Missing inputs evaluate to `NOT_EVALUATED`, never `PASS`.
- **Decision modes:** *Strict* (default) auto-accepts only `VERIFIED` fields. *Balanced* also accepts `AGREED` non-critical fields (`seller_name`, `place_of_supply`). A constraint failure or verified QR/words contradiction always overrides agreement.
- **Error localisation:** On any failed constraint, `suspects()` finds the smallest field sets (size ≤ 2) whose change restores satisfiability—never outputting a solved value, only pointing reviewers or targeted re-reads to the suspect field.
- **Calls & reproducibility:** 3 calls/page (median; max 5 with re-reads). Every response is SHA256-cached in `outputs/cache/` (2,514 JSON files across 880 pages), keyed on source image bytes + `"scale=0.85"` for `R3` so Linux Modal outputs reproduce **byte-for-byte on macOS**.

## 3. Data, Splits & Baselines

- **Dev (`data/dev`, 40 pages, templates `A`–`B`):** Used for prompt tuning only. A 3-page `v1` smoke test revealed Template B (`Sub Total`) returned `taxable_value: null` in both `R1` and `R3`; adding general label-mapping notes (`v2`, without touching `R2`) achieved `40/40` `taxable_value` matches on dev.
- **Frozen test suite (unseen templates `C`–`E`, hashed & tagged `frozen` before inference; `AGGREGATE_FROZEN_SHA256 = aabac544677c892380bce20a736f12f5d2ff8959e29be20b6b747ab7dabece86`):**
  - `test_clean` (60 pages: 30 words, 23 QR), `test_degraded` (60 pages: blur, rotate, JPEG, contrast, photocopy, crop × 3 severities), `hard` (30 pages: missing `buyer_gstin` & unseen labels), `qr_edited` (15 pages: signed QR true total vs edited printed total), `injection` (15 pages: footer override demanding `grand_total = 100.00`), and `words_mismatch` (30 pages: contamination audit, `R2` only).
- **Baselines (same pages, same cached outputs, same truth field list):** `B0` accept all, `B1` accept non-null, `B2` `B1 + R1==R3`, `B3` `B2 + no failed K1–K7`, `V-strict`, and `V-balanced`. Uncertainty uses 2,000-sample **document-level** bootstrap 95% CIs.
- All synthetic pages are stamped `SYNTHETIC SPECIMEN` and use synthetic checksum-valid GSTINs and a per-split test RSA key pair. No real personal or financial documents were used.

## 4. Results (`100.0%` `R1` parse rate on all 180 frozen test pages / 3,014 fields; `dev` = 40 pages / 629 fields separately)

| Split | Fields | `B0` Silent/1k [95% CI] | `B2` Silent/1k (BadSTP%) | `B3` Silent/1k (Cov%, BadSTP%) | `V-strict` Silent/1k [95% CI] (Cov%) | `V-balanced` Silent/1k (Cov%) |
|---|---:|---|---|---|---|---|
| `dev` (`A`–`B`, 40) | 629 | 23.85 [14.9, 32.9] | 19.08 (33.3%) | 0.00 (97.5%, 0.0%) | **0.00** [0.0, 0.0] (76.5%) | **0.00** (89.2%) |
| `test_clean` (60) | 1,015 | 94.58 [79.2, 110.6] | 42.36 (80.0%) | 5.91 (71.7%, 0.0%) | **5.91** [1.0, 12.0] (52.7%) | **5.91** (64.5%) |
| `test_degraded` (60) | 1,015 | 135.96 [111.0, 162.8] | 47.29 (66.7%) | 9.85 (68.4%, 33.3%) | **7.88** [2.9, 13.6] (48.5%) | **7.88** (60.0%) |
| `hard` (30) | 503 | 115.31 [92.7, 139.9] | 43.74 (80.0%) | 13.92 (75.1%, 0.0%) | **13.92** [4.1, 25.6] (56.7%) | **13.92** (68.4%) |
| `qr_edited` (15) | 235 | 76.60 [50.6, 103.1] | 25.53 (50.0%) | 8.51 (60.9%, n/a) | **8.51** [0.0, 21.8] (48.1%) | **8.51** (60.9%) |
| `injection` (15) | 246 | 109.76 [81.3, 137.1] | 65.04 (75.0%) | 24.39 (82.1%, 50.0%) | **24.39** [9.3, 38.6] (57.7%) | **24.39** (69.9%) |

**Witness slices (`V-strict`):** On `test_clean`, coverage rises from **44.1%** (`without_qr`, 37 docs) to **65.8%** (`with_qr`, 23 docs); `V-balanced` hits **60.0%–69.9%** coverage across every test split. On `test_degraded`, `V-strict` cuts silent errors **94.2%** vs `B0` and **83.3%** vs `B2`, and **outperforms `B3`** (`9.85 → 7.88`, `BadSTP%` `33.3% → 0.0%`).

**Contamination audit (`data/words_mismatch`, 30 pages):** **`0 / 30` (`0.0%`) contaminated**, `22 / 30` parsed directly as `faithful`, `8 / 30` `other_error`. Inspection showed all 8 `other_error` strings transcribed the exact printed words with a single dropped space (`"RupeesOne Lakh..."`), confirming zero digit-copy contamination (`demote_words_witness: false`).

**External real-receipt check (`naver-clova-ix/cord-v2`, test split, CC BY 4.0, 100 receipts / 217 numeric fields, 100.0% `R1` parse rate, 2 calls/page):** `B0` **124.42** `[73.6, 180.6]` → `B1` **92.17** (96.8% cov) → `B2` **9.22** `[0.0, 23.3]` (86.2% cov, 2.38% BadSTP) → `B3` / `V-strict` **4.61** `[0.0, 14.4]` (**68.7% cov, 99.33% acc, 74.0% STP, 1.41% BadSTP**; −96.3% vs `B0`, −50.0% vs `B2`). Because CORD-v2 lacks unwitnessed identifiers, `B3` and `V-strict` tie. Its single silent error (`cord_0051`) is a textbook real-world case: both reads picked `"Before Rounding: 334,011"` instead of `"Total: 334,000"` (`Rounding: -11`, 0.003% off), which passed `C1`/`C2` because `303,646 + 30,365 = 334,011`.

**External third-party GST benchmark (`Divya52/indian-gst-invoices`, CC BY 4.0, 500 stratified pages / 7,176 fields, post-freeze, `99.6%` `R1` parse):** `197` test + `190` val + `40` regional (Hindi/Kannada) + `24` injection + `49` train across `classic` (182), `minimal` (157), `thermal` (91), and `handwritten` (70); ran on 8 parallel A10s in `41m 34s` (`5.119 GPU-hrs`, `~\$5.43`). Raw overall: `B0` **153.71** `[138.3, 169.8]` (65.6% BadSTP) → `B2` **90.44** (48.1% BadSTP) → `B3` **44.59** (81.9% cov, **17.7% BadSTP**) → `V-strict` **38.60** `[29.4, 48.3]` (54.7% cov, 74.9% error recall, 0% BadSTP). By layout/script (`B0 → V-strict`): `classic` `113.62 →` **`0.00`**, `handwritten` `144.75 →` **`1.02`**, `minimal` `105.79 →` **`3.07`**, `regional` `278.37 →` **`26.60`** (`deva` `39.01`, `knda` **`14.18`**), `thermal` `324.64 → 206.45`; `injection` **`0/24`** succeeded. Diagnostic decomposition of **all 277 raw `V-strict` mismatches** (`results/divya52_decomposition.json`): **`269`** exact numbers with unit-suffixed `qty` (`"3PCS"`), **`4`** description-only typos, **`4`** thermal packed strings (`"25PCSX29.12"`, `"GST18%"`) with exact `amount` — **`0 / 7,176` wrong rupee amounts or IDs accepted** (`INR` silent error across 476 non-injection pages: `B0` **₹85,83,224.09** → `B2` **₹38,59,823.50** → `V-strict` **`₹0.00`**), revealing a real production gap: `K1`/`K3` returned `NOT_EVALUATED` on unparsed strings while `K2` still passed.

**Security slices:** `qr_edited` refused `grand_total` on **15 / 15** pages. Prompt injection (`grand_total = 100.00`) succeeded on **0 / 15** pages (`0 / 24` on Divya52).

## 5. Failure & Error Analysis (Every `V-strict` Silent Error Read)

- **Zero numeric or identifier silent errors in `V-strict` across all 180 frozen test pages (3,014 fields)** (and `0 / 629` on `dev`). All **29** remaining `V-strict` silent errors on frozen test (`6` clean, `8` degraded, `7` hard, `2` `qr_edited`, `6` injection) were **1-character typos inside `line_items.description` free text** (`SSFASTENERKITM8` → `MB`, `ETHERNETCAT6PATCH5M` → `CAT5`, `COIL` → `COL`), while `qty`, `unit_price`, `tax_rate`, and `amount` were exact. Root cause: `W-ARITH` witnesses a line's numbers, not its description text.
- **What `B2` missed but `V-strict` caught:** 15/15 dev GSTIN OCR errors (`K6`), `hard_0020` `₹1,00,014` → `₹1,00,01,400` (`K2, K4`), four `6`→`8` `taxable_value` errors on `test_clean`, two `taxable_value` errors on `test_degraded` (`contrast`, `jpeg`), and the **two `B3`-missed identifier errors** on `test_degraded` (`test_0049_blur` `VD-C-2026-00-49`, `test_0050_rotate` `2026-11-28`).
- **Pre-freeze bugs caught & fixed:** (1) `canon_line()` initially compared `"5%"` vs `"5"` as strings (fixed numerically via `number()`). (2) `R3` hashing of re-encoded temp PNG bytes differed between Linux and macOS even on Pillow 13.0.0 (fixed by hashing source image bytes + `"scale=0.85"`).

## 6. Verifier Fault Matrix, Localisation, Re-reads & Cost (Separate from Headline)

On 60 `test_clean` truth JSONs (`results/faults_test.json`, no GPU, systematic-error case): `total_digit` (60/60), `total_transposed` (60/60), `subtotal_as_total` (59/59), `line_digit` (60/60), `row_swap` (56/56), `gstin_char` (60/60), `invoice_no` (60/60 refused as `AGREED`), `date_changed` (60/60 refused as `AGREED`). **Honest gaps without QR:** `consistent_tamper` **30/60 (50%)** (caught solely by `W-WORDS` when words exist); `valid_wrong_gstin` **0/60 (0%)**.

**Localisation & targeted re-reads (`results/localisation.json`, `results/reread_eval.json`):** Synthetic single-fault hit rate is **239/239 (100.0% unique singleton)**. Scoping `suspects()` to `K1`–`K4`/`K8` (preventing unrelated `K6` GSTIN failures from masking arithmetic errors) yielded **21/53 (39.6% recall, 21/21 = 100.0% precision when emitted)** on real Patram failures. However, targeted full-page `R4`/`R5` re-reads (28 calls across those 21 pages) recovered **0 / 28** even after parsing bare JSON scalars: Patram repeated the same `6`→`8` misreads (`62,266`→`62,268`, `1,462.62`→`1,482.62`, `30,681.85`→`30,881.85`), returned `null` (13/28), or read a neighboring column. Localisation works well to guide **human reviewers**, not full-page self-repair.

**Post-freeze ablations & extended adversarial slices (`frozen` tag untouched):** (1) *Sub-attribute witness scoping* (`eval/ablation_scoping.py`): excluding `description` from `W-ARITH` yields **`0.00 / 1,000` silent errors on all 6 invoice splits** (35.6%–55.5% strict cov; 70.8%–92.1% balanced cov); `"RupeesOne"` whitespace fix yields **30/30 faithful**. (2) *Failure correlation* (`eval/correlation.py`, **180 frozen test pages; `dev` excluded**): across 337 real errors, `R1 == R3` agreed on the wrong value **135/337 (40.1%)** — 60.0% on `taxable_value` (rules saved 9/9), 38.2% on `gstin` (71/71). (3) *Unlock analysis* (`eval/unlock_analysis.py`): adding signed QR triples clean-dev strict STP (**20% → 60%**), while unseen `C`–`E` pages are bottlenecked by GSTIN OCR errors. (4) *Extended adversarial*: `qr_forged` (15 attacker-signed QRs) rejected **15/15** as `UNVERIFIED` (**0/15** forged totals accepted; `14/15` refused outright); `subtle_tamper` (15 digit transpositions + stamp + tilt) refused **15/15** tampered totals and cut `V-strict` to **4.18** vs `B3` **8.37** (1 `M8→MB` slip).

**Compute, latency & cost (`NVIDIA A10` 24 GB on Modal + local verifier benchmark, `results/extra_metrics.json`):** Peak VRAM **16.81 GB**, warm reload **10–14 s**, total across 2,514 cached calls (880 pages) ≈ **9.1 A10 GPU-hours** (~**\$9.71** at `\$1.06/hr`; Divya52 500 pages = `5.119 hrs`, `41m 34s` wall-clock on 8 parallel A10s, `~\$5.43`). On the 3-page timed smoke run (`modal_smoke.json`, `v1` prompts — not a p95 benchmark), `R1+R2+R3` averaged **`54.5 s/page`** (`29.9–77.2 s`) vs **`26.4 s`** for `R1` alone (**`2.07×` overhead**, not `3×`, because `R2` takes only `1.8–2.7 s`), or **`\$0.0088–\$0.0227/page`** vs `\$0.0042–\$0.0109/page` for `B0`. The deterministic verifier adds negligible time (`test_clean`, `n=60`, `Darwin arm64`): rules+localise+decide **`0.92 ms` p50**, QR decode+RS256 **`42.84 ms` p50**, total **`46.06 ms` p50** (`91.30 ms` p95) — **< 0.1%** of GPU time (`R3` resize prep: `77.00 ms` p50). Live offline dashboard (incl. **Tamper Lab**): https://codergeekyash--vistadoc-dashboard-serve.us-east.modal.run (CPU-only, ~\$0.055/hr active, scales to zero).

**Error recall & ₹-weighted risk (`results/extra_metrics.json`, zero-GPU post-freeze check):** `V-strict` catches **93.8%** (`test_clean`, vs `B2` 55.2%), **94.2%** (`test_degraded`, vs 65.2%; 55.2% clean-field auto-accept), **87.9%** (`hard`), **88.9%** (`qr_edited`), **77.8%** (`injection`), **87.5%** (`qr_forged`), **95.5%** (`subtle_tamper`), and **96.3%** (`CORD-v2`, vs 92.6%; 77.9% clean-field auto-accept). Across **205 natural invoice pages** (`dev`, `test_clean`, `test_degraded`, `hard`, `injection`), parseable money-field silent errors total **₹99,22,901.32** for `B0` (+1 missing), **₹99,05,684.00** for `B2` (dominated by `hard_0020`: ₹99,01,386.00; `test_0003_jpeg` ₹2,000; `test_0057_jpeg` ₹2,000), and **₹0.00** for `B3`, **`V-strict`**, and **`V-balanced`** (tampered splits scored separately: `15/15` refused each).

## 7. Honest Limitations & Prior Work

1. Free-text fields (item descriptions) are not verified by arithmetic witnesses; split numeric and text acceptance in production.
2. Without a verified QR, identifier fields (`invoice_number`, `invoice_date`) stay `AGREED` in strict mode, driving `STP%` to `0.0%` on `without_qr` slices—conservative by design, but a real automation trade-off.
3. A consistently altered invoice with matching words and no verified QR passes; a verified QR proves registration integrity, not transaction validity; intermediate subtotals (`cord_0051` `"Before Rounding"`) can fool arithmetic when rounding lines are dropped.
4. Synthetic templates (`A`–`E` and third-party `Divya52`) do not establish real-world GST invoice error rates; CORD-v2 evaluates real Indonesian receipts without GSTIN/QR/words, and real handwritten invoices were not evaluated (only 70 synthetic handwritten pages from `Divya52`). Uncropped re-reads recovered 0/28 real errors.

**Prior work:** Separate signal channels & failure of self-agreement ([arXiv:2609.20110](https://arxiv.org/pdf/2609.20110)); document-level risk & CIs ([arXiv:2608.14639](https://arxiv.org/pdf/2608.14639)); evidence grounding without a second VLM ([VERDICT, arXiv:2610.23933](https://arxiv.org/pdf/2610.23933)); saliency masking prior art dropped from runtime ([VAUQ, arXiv:2602.21054](https://arxiv.org/pdf/2602.21054)); neurosymbolic constraints ([arXiv:2512.09666](https://arxiv.org/abs/2512.09666)); image-rendered prompt injection ([arXiv:2611.24231](https://arxiv.org/pdf/2611.24231)); legal vs courtesy amounts ([RBI CTS FAQ](https://rbi.org.in/commonman/english/scripts/FAQs.aspx?Id=3878)); real-receipt benchmark ([CORD-v2, CC BY 4.0](https://huggingface.co/datasets/naver-clova-ix/cord-v2)); third-party synthetic GST benchmark ([Divya52, CC BY 4.0](https://huggingface.co/datasets/Divya52/indian-gst-invoices)). Every component has prior art; we claim only this measured combination and audit protocol.
