# VISTA-Doc — 3-Minute Demo Video Script

Target length: **2:55 – 3:00** (Track 3 limit: 3 minutes max). Every number and example below comes directly from the frozen cached Patram 1.5 outputs in this repo.

---

### [0:00 – 0:25] Hook: A ₹99 Lakh Silent Error
- **Visual:** Show `data/hard/hard_0020.png` side-by-side with `R1` and `R3` both outputting `taxable_value: "1,00,01,400.00"` (printed: **`1,00,014.00`**).
- **Voiceover:** "This invoice has a subtotal of one lakh fourteen rupees. Patram 1.5 read it as **one crore fourteen hundred**—a 100× error. We asked it again on a resized copy. It gave the **exact same wrong number**. Self-agreement says: safe, auto-accept. That is a silent error."

### [0:25 – 0:55] What VISTA-Doc Does Differently
- **Visual:** Architecture diagram from `README.md` (`R1`, `R2`, `R3`, QR verify → `K1–K9` → `VERIFIED | AGREED | REVIEW | ABSTAIN`).
- **Voiceover:** "VISTA-Doc auto-accepts an invoice field only when **independent evidence beyond Patram's repeated opinion** backs it up—no bounding boxes, no fine-tuning, no second model. Three calls per page: full JSON (`R1`), the amount-in-words line (`R2`), and a resized second read (`R3`). Deterministic code checks arithmetic, GSTIN check digits, amount in words, and RS256-signed e-invoice QR codes. Every field gets `accept`, `review`, or `abstain` with the named witness behind it."

### [0:55 – 1:25] Live Catch Walk-Through (Real Patram Errors)
- **Visual:** Split screen showing 3 real cached JSON diffs:
  1. `hard_0020` `taxable_value`: `₹1,00,01,400` vs `₹1,00,014` → **`REVIEW` (`K2, K4`)**
  2. `dev_0006` `seller_gstin`: `13VUUUCD0994M1ZA` (extra `U` in both reads) → **`REVIEW` (`K6`)**
  3. `test_0049_blur` `invoice_number` (`VD-C-2026-00-49`) & `test_0050_rotate` `invoice_date` (`2026-11-28` vs `2026-11-26`) → **`REVIEW` (`AGREED`, no witness)**
- **Voiceover:** "On `hard_0020`, `K2` and `K4` catch the 100× error immediately. On `dev_0006`, both reads inserted an extra `U` in the GSTIN—caught by the Mod-36 check digit. And on `test_degraded`, even rules plus agreement—baseline `B3`—silently accepted a wrong blurred invoice number and a wrong rotated date. VISTA-Doc refused both because neither had an independent witness."

### [1:25 – 2:00] Results Table (Frozen Unseen Templates `C`–`E`)
- **Visual:** Clean slide/terminal showing `test_clean` and `test_degraded` tables from `README.md` (`B0` → `B2` → `B3` → `V-strict` / `V-balanced`), highlighting coverage next to silent errors.
- **Voiceover:** "We froze 210 test pages on unseen templates before running Patram on Modal A10 GPUs, with 100% `R1` parse rate and byte-for-byte offline reproduction from 696 cached responses. On clean test pages, silent errors drop from **94.6** per 1,000 fields to **5.9**—a **94% cut**—and **86% better than self-agreement**. On degraded pages—blur, rotation, JPEG, low contrast, photocopy, crop—silent errors drop from **136.0** to **7.9**, beating `B3` (**9.9**) and taking bad straight-through rate from **33%** down to **0%**, with **48–53%** strict coverage and **60–65%** in balanced mode."

### [2:00 – 2:30] Contamination Audit, Security & Fault Matrix
- **Visual:** Quick cuts: `results/contamination.json` (`0/30` contaminated, `"RupeesOne Lakh..."` example), `qr_edited` (`15/15` refused), `injection` (`0/15`), and `results/faults_test.json` matrix.
- **Voiceover:** "Is the words line truly independent? On 30 invoices with deliberately mismatched digits and words, **0 of 30** copied the fake digits—22 parsed directly, and all 8 others just dropped one space after `Rupees`. On edited totals with a signed QR, **15 of 15** were refused. Footer prompt injections succeeded **0 of 15** times. And our GPU-free fault matrix locates single arithmetic faults **239 out of 239** times while exposing honest gaps—consistent tampering without words or QR, and valid wrong GSTINs without QR."

### [2:30 – 2:55] What Still Slips Through & Closing
- **Visual:** Show one `SSFASTENERKITMB` line-item error (`qty`, `unit_price`, `tax_rate`, `amount` all green; description red) + GitHub URL + one-line `--cached` command.
- **Voiceover:** "Across all 220 evaluated pages—3,643 fields—`V-strict` let through **zero** wrong numbers, totals, GSTINs, invoice numbers, or dates. Every one of its 29 remaining silent errors was a one-character typo in free-text item descriptions like `M8` read as `MB`, because arithmetic witnesses numbers, not text. We don't claim zero errors—we show what slips through, and every number reproduces offline with one command."

---

### Quick Recording Checklist
- Font size 16–18 pt in terminal / slides so GSTINs and digits stay crisp at 1080p.
- Keep `hard_0020` and `results/test_degraded_eval.json` open in tabs beforehand so there's zero dead air.
- Total runtime target: **2:55** (leaves a 5-second safety cushion under the 3:00 cap).
