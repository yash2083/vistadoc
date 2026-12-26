# Track 3 Official Checklist (Patram Innovision Hackathon by BharatGen)

Source: pasted from HackerEarth / BharatGen hackathon page on 2026-12-27.

- **Track 3:** Zero silent errors — "How do you make Patram's answers accurate enough to trust without a person checking each one?"
- **Model:** `bharatgenai/Patram1.5-7B` (open weights, gated Hugging Face repo, Apache 2.0)
- **Required output:** Public code repository returning each answer with a status: `accept`, `send for review`, or `abstain` (implemented as `action`: `"accept" | "review" | "abstain"` alongside `status`: `VERIFIED | AGREED | REVIEW | ABSTAIN`).
- **Required evaluation:**
  - Public benchmarks (planned: CORD-v2, CC BY 4.0) + own stress test set.
  - Report accuracy among accepted answers (`accepted_accuracy`) against the share sent to a person (`review_share` / `1 - coverage`).
  - One reproducible script printing results.
  - Stress tests mentioned: blurred, skewed (`rotate`), photocopied (`photocopy`), handwritten (declared non-goal/limitation unless a public set is added), plus instructions hidden in documents (`injection`).
- **Required deliverables:**
  - Public repo (confirm clean clone runs in a private window)
  - Video up to 3 minutes
  - Write-up up to 2 pages showing failures
- **Judging rubric (100 pts):** Evaluation quality 25 · Results 25 · Use of Patram 1.5 20 · Problem & impact 15 · Demo & documentation 15
- **Winning criteria:** Most answers accepted, very few wrong ones among them, and a clearly measured trade-off.
- **Data rule:** Synthetic, public, or explicitly permitted documents only. Never real Aadhaar, PAN, bank, or medical records.
- **Still to confirm on HackerEarth:** exact submission deadline timestamp and team-size rules.
