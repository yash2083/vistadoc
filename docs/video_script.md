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

### [1:25 – 2:00] Results Tables (Frozen Test + Real CORD-v2 Receipts)
- **Visual:** Clean slide/terminal showing `test_clean`, `test_degraded`, and `CORD-v2` rows (`B0` → `B2` → `B3` → `V-strict` / `V-balanced`), highlighting coverage next to silent errors.
- **Voiceover:** "We froze **180 test pages** (`3,014` fields, plus `30` words-mismatch pages) on unseen templates—separate from our 40-page dev set—and ran Patram on Modal A10 GPUs, reproducing Linux outputs byte-for-byte from `2,514` cached responses. On degraded invoices, silent errors drop from **136.0** per 1,000 fields to **7.9**—a **94% cut**, beating `B3` (**9.9**) and dropping bad straight-through rate from **33%** to **0%**. On 100 real photographed **CORD-v2** receipts, silent errors fall from **124.4** to **4.6**—**99.3% accepted accuracy**, **68.7% coverage**, **74% straight-through**."

### [2:00 – 2:30] Live Tamper Lab, Correlation, Security & Negative Result
- **Visual:** Click through **Tamper lab** tab on the live link (`dev_0003`: clean pass → add ₹1 → forged QR + consistent tamper), then quick cuts to Failure Correlation (**`40.1%`** repeated errors on 180 frozen test pages), `qr_forged` (`15/15 UNVERIFIED`), `subtle_tamper` (`15/15` refused, `V-strict 4.18` vs `B3 8.37`), and `0/28` re-read recovery.
- **Voiceover:** "Watch the live Tamper Lab: change ₹1 on a clean invoice and it's blocked; forge a QR key and it's rejected **15 of 15** times with **0 forged totals accepted**. Across **337** real errors on the 180 frozen test pages, `R3` repeated `R1`'s exact mistake **40%** of the time—60% on subtotals. Subtle transposed totals with stamps and tilt were refused **15 of 15** times. And full-page re-reads fixed **0 of 28** flagged values, showing localisation should guide humans, not re-ask the same blind spot."

### [2:30 – 2:55] What Still Slips Through & Closing
- **Visual:** Show Sub-attribute Scoping chart (`0.00 / 1,000` on all 6 splits post-freeze!) + `cord_0051` (`Before Rounding: 334,011` vs `Total: 334,000`) + GitHub URL & live dashboard link.
- **Voiceover:** "Separating free-text descriptions from arithmetic takes `V-strict` to **0.00 silent errors per 1,000** across all 180 frozen test pages (and all 40 dev pages) post-freeze—zero wrong numbers, totals, GSTINs, invoice numbers, or dates. On real receipts, one `Before Rounding` line slipped through—11 Rupiah off. Every single number reproduces offline with **`python run_eval.py`**, and the live dashboard is linked in the README."

---

### Quick Recording Checklist
- Font size 16–18 pt in terminal / slides so GSTINs and digits stay crisp at 1080p.
- Keep `hard_0020` and `results/test_degraded_eval.json` open in tabs beforehand so there's zero dead air.
- Total runtime target: **2:55** (leaves a 5-second safety cushion under the 3:00 cap).
