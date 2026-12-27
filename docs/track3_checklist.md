# Track 3 Official Checklist (Patram Innovision Hackathon by BharatGen)

Source: pasted from HackerEarth / BharatGen hackathon page on 2026-12-27.

- [x] **Track 3:** Zero silent errors — "How do you make Patram's answers accurate enough to trust without a person checking each one?"
- [x] **Model:** `bharatgenai/Patram1.5-7B` at pinned revision `02bef1fe7f87ee19288aacca852a7314567e3d96` (open weights, gated Hugging Face repo, Apache 2.0)
- [x] **Required output:** Public code repository returning each answer with `action`: `"accept" | "review" | "abstain"` alongside `status`: `VERIFIED | AGREED | REVIEW | ABSTAIN`.
- [x] **Required evaluation:**
  - [x] Public benchmark: **CORD-v2** (`naver-clova-ix/cord-v2`, CC BY 4.0, 100 test receipts, `results/cord_v2_eval.json`)
  - [x] Own stress test suite (frozen): `test_clean` (60), `test_degraded` (60: blur, rotate, JPEG, contrast, photocopy, crop), `hard` (30), `qr_edited` (15), `injection` (15), `words_mismatch` (30) — plus post-freeze extended adversarial slices `qr_forged` (15) and `subtle_tamper` (15), and external third-party GST benchmark **`Divya52/indian-gst-invoices`** (500 stratified pages, CC BY 4.0: `classic`, `minimal`, `thermal`, `handwritten`, Hindi/Kannada `regional`, `injection`)
  - [x] Reports accuracy among accepted answers (`accepted_accuracy`) against review share (`review_share` / `1 - coverage`)
  - [x] One unified offline evaluation script (`python run_eval.py`, checking all splits + preserving `security_audit`, backed by `2,514` committed responses in `outputs/cache/` covering `880` pages total), plus `python -m vista.pipeline <file> --live` for new documents
  - [x] Stress tests covered: blurred, skewed (`rotate`), photocopied (`photocopy`), hidden instructions (`injection`), handwritten (`Divya52` 70 pages), thermal receipts (`Divya52` 91 pages), Hindi/Kannada (`Divya52` 40 pages)
- [x] **Extras built:** Live Gradio dashboard with interactive **Tamper Lab** ([Modal deployment](https://codergeekyash--vistadoc-dashboard-serve.us-east.modal.run), `app.py`, `scripts/deploy_dashboard.py`), MIT `LICENSE`, pinned `requirements.txt` / `requirements-ui.txt` / `requirements-gpu.txt`, verifier fault matrix (`results/faults_test.json`), localisation + targeted re-read negative result (`results/localisation.json`, `results/reread_eval.json`), and post-freeze ablations/metrics (`divya52_eval.json`, `divya52_decomposition.json`, `extra_metrics.json`, `ablation_scoping.json`, `failure_correlation.json`, `unlock_analysis.json`, `qr_forged_eval.json`, `subtle_tamper_eval.json`)
- **Required deliverables:**
  - [ ] Confirm public repo opens cleanly in an incognito window (https://github.com/yash2083/vistadoc)
  - [ ] Record & upload video ≤ 3 minutes
  - [x] Write-up ≤ 2 pages showing failures (`docs/writeup.md` — export to PDF if HackerEarth asks for PDF)
- **Judging rubric (100 pts):** Evaluation quality 25 · Results 25 · Use of Patram 1.5 20 · Problem & impact 15 · Demo & documentation 15
- **Data rule:** Synthetic (`SYNTHETIC SPECIMEN`) and public (`CORD-v2`, CC BY 4.0) documents only. Zero real Aadhaar, PAN, bank, or medical records.
- **Still to confirm on HackerEarth:** exact submission deadline timestamp and team-size rules.
