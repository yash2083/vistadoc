# VISTA-Doc v2: Product Requirements Document

**Verified Invoice extraction through Structural and Trust Anchors**
Patram Innovision Hackathon by BharatGen, Track 3 (Zero silent errors)
Version 2.0, 27 December 2026

---

## 0. Read this first

| Item | Status |
|---|---|
| Deadline | 28 Dec 2026, 11:59 PM IST, taken from another team's public README. **Confirm on HackerEarth.** Target submission: 8 PM. |
| Model | [bharatgenai/Patram1.5-7B](https://huggingface.co/bharatgenai/Patram1.5-7B), gated repo, needs `HF_TOKEN` |
| GPU | Event page says 20 GB+ for full BF16 weights |
| Go/no-go | If Patram has not read one invoice within 3 hours, change the hardware route or move to Track 1 |
| Competition | Public Track 3 repos already do multi-prompt agreement, GSTIN checksums, arithmetic and injection screening. These are baselines here, not selling points. |

---

## 1. Product

### 1.1 One line
VISTA-Doc auto-accepts an invoice field only when something **other than Patram's own repeated opinion** backs it up.

### 1.2 Problem
A wrong amount that looks plausible passes into payment or reconciliation unnoticed. Asking the same model again does not catch errors it makes the same way each time. A [2026 study of financial documents](https://arxiv.org/pdf/2609.20110) found sampling agreement blind to such systematic errors.

### 1.3 User
An accounts-payable clerk at a small or mid-size business who today re-checks every supplier invoice by hand.

### 1.4 User story
"I upload an invoice. I see which fields are safe, which need my eyes, and exactly why."

### 1.5 Goals
1. Cut silent errors (wrong values that are auto-accepted) compared with raw Patram and with agreement-based gating.
2. Give a reason and a named evidence source for every accepted field.
3. Work on unseen invoices with no bounding boxes, no training and no second model.
4. Reproduce every reported number with one script.

### 1.6 Non-goals
Fine-tuning, handwriting, non-English invoices (the model card lists English and code-mixed pages), proof of tax compliance, fraud adjudication, a production web app.

### 1.7 What we will not claim
- Not "zero errors". We report what slips through.
- Not "first". We say what we combined and what we measured.
- Not "calibrated probability". Decisions are rule-based tiers.

---

## 2. What was wrong in v1, and the fix

| v1 problem | v2 fix |
|---|---|
| Evidence removal passes a confidently wrong field (subtotal read as total) | Acceptance needs an independent **witness** of the value |
| Needs bounding boxes, unavailable on judges' documents | No runtime step needs boxes |
| About 61 calls per invoice | 3 calls, at most 5 |
| Table swap needs known table structure at runtime | Moved offline, into verifier fault testing (section 8.4) |
| Learned weights from 10-15 documents | No learned weights |
| Nine modules, six baselines, React | One Python package, four baselines, optional Streamlit |

---

## 3. Research basis

| Work | What it shows | What we take | What we do differently |
|---|---|---|---|
| [Perception, Layout, Validation (2609.20110)](https://arxiv.org/pdf/2609.20110) | Fusing image, layout and validation signals beats VLM self-confidence for invoices. Rules added little where no checksummable IDs existed. | Separate signal channels; agreement is weak alone | No labelled history or trained fusion. GST invoices do have checksums and redundancy. |
| [Valid per-field selective risk control (2608.14639)](https://arxiv.org/pdf/2608.14639) | Simple add-one thresholds break their guarantee on documents; fields cluster by document. About 200 calibration documents could not certify 5% risk. | Split and bootstrap by **document**; no certificate claims | We report intervals, not guarantees |
| [VERDICT (2610.23933)](https://arxiv.org/pdf/2610.23933) | A second small VLM localises evidence and calibrates trust | Evidence matters | No second model |
| [VAUQ (2602.21054)](https://arxiv.org/pdf/2602.21054) | Masking salient regions to test visual dependence | Prior art for v1's masking, so masking is **not** claimed as novel | Dropped from runtime |
| [Neurosymbolic extraction from transactional documents (2512.09666)](https://arxiv.org/abs/2512.09666) | Arithmetic constraints filter model output | Constraint layer | We also use constraints to locate the suspect field |
| [Prompt injection in image-rendered documents (2611.24231)](https://arxiv.org/pdf/2611.24231) | Rendering as an image reduces injection success only conditionally | Include an injection test slice | Gate on witnesses, which page text cannot satisfy by asking |
| Cheque processing | Cheques carry the amount in figures and in words ([RBI calls these courtesy and legal amounts](https://rbi.org.in/commonman/english/scripts/FAQs.aspx?Id=3878)) | Words as a second encoding | Applied to VLM invoice extraction, with a copy-contamination test |
| Fellegi and Holt, 1976 (edit-imputation; cited from background knowledge, verify before quoting) | Find the smallest set of fields that explains failed edit rules | Error localisation | Triggers a targeted re-read, never an automatic repair |

Public hackathon work to differ from: [trust-gate](https://github.com/neevmodh/trust-gate) reports 2.8 silent errors per 1,000 fields on its own synthetic set, using four Patram reads and rules, with 39% auto-accept on CORD receipts. **Do not copy code. Do not compare our numbers with theirs**, since the datasets differ.

---

## 4. Our contributions

| # | Contribution | Why it helps | How we prove it | Priority |
|---|---|---|---|---|
| C1 | **Witness-typed acceptance.** Every accepted field names the independent evidence behind it. | Agreement alone cannot unlock a critical field | Baseline B2 vs V | P0 |
| C2 | **Amount-in-words witness with a contamination audit** | A different encoding of the same number. We test whether Patram actually reads the words or copies the digits. | Invoices with deliberately mismatched words and digits | P0 |
| C3 | **Signed e-invoice QR witness** | Decoded by code, not by the model, and signature-checked | QR-bearing and tampered invoices | P1 |
| C4 | **Constraint-based error localisation** | Points the reviewer at the likely wrong field and limits extra calls | Localisation hit rate on injected faults | P1 |
| C5 | **Verifier fault testing** | Shows which check catches which error, with no GPU | Catch-rate matrix | P0 |

Novelty statement for the write-up: "We did not find this combination in the sources we reviewed. Each ingredient has prior art."

---

## 5. System design

```
image/PDF
  |-- render (PyMuPDF)
  |-- QR decode (OpenCV/pyzbar) ----------------------.
  |-- R1: Patram, full JSON extraction                 |
  |-- R2: Patram, transcribe the amount-in-words line  |
  |-- R3: Patram, second prompt on a resized page      |
              |                                        |
          normalise (paise integers, dates, IDs) <-----'
              |
          witness engine  -> constraint checks
              |
          localiser -> optional R4/R5 targeted re-read
              |
          decision: VERIFIED | AGREED | REVIEW | ABSTAIN
              |
          audit JSON + report
```

### 5.1 Fields

| Field | Critical | Possible witnesses |
|---|---|---|
| grand_total | yes | words, QR, arithmetic |
| taxable_value, cgst, sgst, igst | yes | arithmetic |
| line_items (qty, unit_price, tax_rate, amount) | yes | arithmetic |
| seller_gstin, buyer_gstin | yes | check digit, QR |
| invoice_number, invoice_date | yes | QR |
| place_of_supply | no | tax-split rule |
| seller_name | no | none, AGREED at best |

### 5.2 Witness rules

| Witness | Passes when | Independence | Weakness |
|---|---|---|---|
| W-QR | Signature verifies and decoded value equals the read value | Strong: no model involved | Only some invoices carry it; covers few fields; proves what was registered, not that goods were supplied |
| W-WORDS | Parsed words equal the grand total to the paisa | Medium: same model, different text | Model may copy digits; measured in 8.3 |
| W-ARITH | Field takes part in a satisfied equation whose other terms were read separately | Medium | Consistent errors pass |
| W-CHECK | GSTIN check digit valid | Strong against single-character misreads | Does not prove it is the right party |
| W-AGREE | R1 equals R3 | **Weak: not a witness for critical fields** | Systematic errors |

### 5.3 Constraints
All money is stored as integer paise.

| ID | Rule | Tolerance |
|---|---|---|
| K1 | qty x unit_price = line amount | 1 paisa |
| K2 | sum(line amounts) = taxable_value (after any printed discount) | 1 paisa per line |
| K3 | tax = printed rate x taxable base | 1 rupee |
| K4 | taxable + cgst + sgst + igst + cess + other charges + round_off = grand_total | 1 paisa; round_off within 1 rupee |
| K5 | seller state equals place of supply: CGST = SGST and IGST = 0; otherwise IGST only | exact |
| K6 | GSTIN passes `stdnum.in_.gstin.is_valid` | exact |
| K7 | first two GSTIN digits are a valid state code | exact |
| K8 | amount in words = grand_total | exact |
| K9 | invoice date parses and is not in the future | exact |

Rules: a constraint with a missing input is **NOT_EVALUATED**, never passed. Do not hardcode tax slabs. SEZ, export and reverse-charge markers send K5 to REVIEW.

### 5.4 Decision policy

```
if value is missing or Patram says it cannot tell:      ABSTAIN
elif any constraint or verified witness contradicts it: REVIEW
elif R1 != R3:                                          REVIEW
elif at least one non-AGREE witness passes:             VERIFIED  (auto-accept)
else:                                                   AGREED    (auto-accept only in balanced mode)
```

- **Strict mode (default):** only VERIFIED is auto-accepted.
- **Balanced mode:** VERIFIED for all fields, plus AGREED for non-critical fields.
- **Document status:** straight-through only if every critical field is accepted.
- A QR or words contradiction always wins over agreement.

### 5.5 Error localisation (C4)
1. Each constraint lists the fields it touches.
2. When any fails, try every single field, then every pair: can it be given a value that satisfies all evaluated constraints touching it, holding the others fixed?
3. Keep the smallest such sets. Those fields are **suspects**.
4. Re-read only the suspects with a targeted question. Do **not** tell Patram the expected value.
5. Accept a changed value only if the re-read produces it **and** all constraints then pass. Otherwise REVIEW, showing both values.
6. Never write a solved value into the output as if it had been read.

For 20 fields this is at most 210 subsets, which is trivial to compute.

---

## 6. Model integration

### 6.1 Setup (from the model card)

```bash
pip install torch==2.10.0 torchvision transformers==4.57.6 accelerate einops pillow huggingface_hub
export HF_TOKEN=...   # after accepting access on the model page
```

- Load with `AutoProcessor` and `AutoModelForImageTextToText`, `trust_remote_code=True`, `torch.bfloat16`.
- Use greedy decoding (`do_sample=False`).
- **Copy the message and generation code from `examples/hf_examples.py` in the model repo.** Do not guess the chat format.
- vLLM route: `bash ./Patram1.5-7B/vllm_patch/launch_vllm.sh 0 8000 ./Patram1.5-7B`, then check `/v1/models` lists `patram`.
- `trust_remote_code` runs code from the repo, so use a throwaway cloud machine.

Hardware order: a rented 24 GB GPU, then Kaggle's two GPUs, then quantised loading. The last two are **untested with this model**. The card documents no bounding boxes or confidence scores, so nothing depends on them.

### 6.2 Adapter

```python
class Reader(Protocol):
    def ask(self, image: Image.Image, prompt: str) -> str: ...

# HFReader, VLLMReader, CachedReader (replays saved outputs), MockReader (tests)
```

Cache key: SHA256(image bytes + prompt + model revision). Every raw response is saved. **Build everything against MockReader first so work is not blocked on the GPU.**

### 6.3 Prompts (starting points, tune on dev only)

**R1**
```
Extract this invoice as JSON with exactly these keys:
seller_name, seller_gstin, buyer_gstin, invoice_number, invoice_date,
place_of_supply, line_items (list of description, qty, unit_price,
tax_rate, amount), taxable_value, cgst, sgst, igst, cess, other_charges,
round_off, grand_total.
Copy values as printed. Do not calculate. Use null if a value is not
visible or not readable. Return JSON only.
```

**R2**
```
Find the line that states the invoice amount in words. Transcribe that
line exactly, letter by letter. Do not convert it to digits and do not
correct it. If there is no such line, answer: NONE
```

**R3**
```
Read the totals block, the header identifiers and the item table of this
page. Report each value next to the label printed beside it, as JSON.
Use null for anything you cannot read.
```

Parser rule: strip code fences, parse JSON, validate with Pydantic. A parse failure means ABSTAIN for all affected fields, never a silent default.

---

## 7. Implementation

### 7.1 Repository

```
vista-doc/
  README.md  requirements.txt  LICENSE
  vista/
    reader.py      # adapters and cache
    prompts.py
    schema.py      # Pydantic models
    normalise.py   # money, dates, IDs, words
    qr.py          # decode and verify signature
    checks.py      # K1-K9
    localise.py
    decide.py
    pipeline.py    # CLI: one file in, audit JSON out
  data/
    generate.py  degrade.py  tamper.py
    dev/  test/    # images plus truth JSON
  eval/
    evaluate.py  faults.py  metrics.py
  outputs/cache/   # raw Patram responses, committed
  tests/
```

### 7.2 Tested helper code

Amount in words (100,000 random round trips passed against `num2words` `en_IN`; unsupported wording raises, which routes to review):

```python
import re
U = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
U.update({w: (i + 2) * 10 for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split())})
S = {"thousand": 10**3, "lakh": 10**5, "lakhs": 10**5, "lac": 10**5}

def _int(words):
    total = cur = 0
    for w in words:
        if w in U: cur += U[w]
        elif w == "hundred": cur *= 100
        elif w in ("crore", "crores"): total, cur = (total + cur) * 10**7, 0
        elif w in S: total, cur = total + cur * S[w], 0
        else: raise ValueError(w)
    return total + cur

def words_to_paise(s):
    toks = re.findall(r"[a-z]+", s.lower())
    toks = [w for w in toks if w not in {"rupees", "rupee", "only", "inr", "indian"}]
    paise = 0
    if toks and toks[-1] in ("paise", "paisa"):
        toks = toks[:-1]
        if "and" not in toks: raise ValueError("ambiguous paise")
        k = len(toks) - 1 - toks[::-1].index("and")
        paise, toks = _int(toks[k + 1:]), toks[:k]
        if not 0 < paise < 100: raise ValueError("bad paise")
    toks = [w for w in toks if w != "and"]
    if not toks: raise ValueError("no rupee words")
    return _int(toks) * 100 + paise
```

Synthetic but checksum-valid GSTIN:

```python
from stdnum.in_ import gstin
ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
L = ALNUM[10:]

def fake_gstin(rng, state="29"):
    pan = ("".join(rng.choice(L) for _ in range(3)) + "C" + rng.choice(L)
           + f"{rng.randrange(1, 10000):04d}" + rng.choice(L))
    stem = f"{state}{pan}1Z"
    return next(stem + c for c in ALNUM if gstin.is_valid(stem + c))
```

A generated GSTIN could match a real registration by chance. Stamp every page "SYNTHETIC SPECIMEN".

### 7.3 QR witness (P1)
- GST e-invoices carry an IRP-signed QR with invoice particulars including supplier and recipient GSTIN, invoice number, date and value.
- Expected payload: a signed JWT whose data holds `SellerGstin, BuyerGstin, DocNo, DocTyp, DocDt, TotInvVal, ItemCnt, MainHsnCode, Irn`. **Verify these key names against the current NIC e-invoice specification before coding.**
- Verify the RS256 signature with PyJWT. Real invoices need the IRP public key. Synthetic ones use our own test key pair, clearly labelled.
- **Unverified signature = no witness.** Otherwise a forger prints a matching QR. Report it as "QR present, unverified".
- Treat QR contents as data. Never follow text or links inside them.

---

## 8. Evaluation (25 points for quality, 25 for results)

### 8.1 Data

| Set | Size | Use |
|---|---|---|
| Dev | 40 pages, templates A-B | Prompt and rule tuning |
| Test: clean and degraded | 120 pages, templates C-E unseen in dev | Headline |
| Test: hard cases | 30 pages | Similar labels, duplicate values, missing fields |
| Test: tamper and injection | 30 pages | Security slice, reported separately |
| Contamination audit | 30 pages | Words differ from digits |
| CORD-v2 test receipts | 100 | External check, evaluation only |

- Degradations: blur, rotation, JPEG, low contrast, crop, three severities.
- About half carry words lines, a third carry QR. Report results **with and without** each, since judges' documents may have neither.
- CORD (CC BY 4.0) has Indonesian receipts with no GSTIN or QR. It tests generalisation of arithmetic and abstention only. Expect low coverage and say so.
- Public invoice benchmarks do not label GST rules, which justifies our own set.
- Freeze test data and record its hash **before** running it. No rule changes after seeing test results. If you must change one, report both runs.

### 8.2 Baselines (same pages, same cached outputs)

| ID | Gate |
|---|---|
| B0 | Accept everything Patram returns |
| B1 | Accept unless Patram abstains |
| B2 | B1 plus R1 = R3 agreement |
| B3 | B2 plus K1-K7 as pass/fail |
| V-strict | Full witness policy |
| V-balanced | Balanced mode |

### 8.3 Contamination audit (C2)
On 30 pages print words that differ from the digits. Score the R2 transcription:
- **Faithful:** transcribes the printed words.
- **Contaminated:** returns words matching the digits.
- **Other error.**

If contamination is above 10%, W-WORDS is not independent: first try R2 on a bottom-of-page crop, else demote it to weak and report that. This result is worth reporting either way.

### 8.4 Verifier fault testing (C5, no GPU)
Start from truth JSON, inject a fault, run the gate, record whether it was caught.

| Fault | Expected |
|---|---|
| One digit changed in total | Caught |
| Digits transposed | Caught |
| Subtotal reported as total | Caught |
| Amounts swapped between two rows | Caught by K1 unless qty and price swap too |
| Line, subtotal, tax and total all changed consistently | Only words or QR can catch |
| GSTIN one character changed | Caught |
| Wrong but valid GSTIN | Only QR can catch |
| Invoice number or date changed | Only QR or agreement |

Output a fault-by-witness matrix. The gaps are your honest limitations section. This measures the **verifier**, not Patram: keep it separate from headline results.

### 8.5 Metrics

| Metric | Definition |
|---|---|
| Silent errors per 1,000 fields | wrong AND auto-accepted / all scored fields x 1000 |
| Selective risk | wrong among accepted / accepted |
| Coverage | accepted / all scored fields |
| Straight-through rate | documents with all critical fields accepted / documents |
| Bad straight-through rate | of those, documents with any wrong critical field |
| Review precision | wrong among reviewed / reviewed |
| Localisation hit rate | faulty field is in the suspect set |
| Cost | calls per page, median and p95 seconds, peak GPU memory |

Reporting rules:
- Always show risk **with** coverage.
- Count a hallucinated value for a missing field as wrong.
- Bootstrap confidence intervals by document.
- Zero observed errors is not zero risk: with 100 independent accepted **documents** and no errors, the one-sided 95% upper bound is about 3%.

### 8.6 Success targets (targets, not predictions)
- V-strict cuts silent errors by at least 75% against B0 and beats B2.
- Coverage of at least 60% on synthetic test pages that have witnesses.
- Median of 3 Patram calls per page.
- If a target is missed, report it. Honest failures score under this rubric.

---

## 9. Requirements

| ID | Requirement | Priority | Acceptance test |
|---|---|---|---|
| F1 | PNG, JPG, single-page PDF input | P0 | Three sample files run |
| F2 | R1 extraction into the schema | P0 | Parses on 9 of 10 dev pages |
| F3 | R3 agreement | P0 | Disagreement yields REVIEW |
| F4 | Checks K1-K7, K9 | P0 | One pass and one fail unit test each |
| F5 | Words witness K8 | P0 | Round-trip test passes; mismatch yields REVIEW |
| F6 | Decision policy, both modes | P0 | Table-driven tests |
| F7 | Audit JSON per page | P0 | Schema in section 10 |
| F8 | `evaluate.py --cached` | P0 | Reproduces all tables without a GPU |
| F9 | `evaluate.py --live` | P0 | Re-runs Patram on a fresh machine |
| F10 | Fault testing | P0 | Matrix written to results/ |
| F11 | Localisation and re-read | P1 | Finds a single injected digit fault |
| F12 | QR witness | P1 | Edited total yields REVIEW; bad signature gives no witness |
| F13 | Streamlit viewer | P2 | Upload and see colour-coded fields |

**Cut order if late:** F13, F12, F11. Never cut F8, F10 or the baselines.

Non-functional: deterministic decoding, pinned versions, no real personal or financial documents, no secrets committed, one-command setup.

---

## 10. Audit output

Illustrative values only:

```json
{
  "document_id": "test_014",
  "mode": "strict",
  "document_status": "NEEDS_REVIEW",
  "fields": {
    "grand_total": {
      "value_paise": 12500000,
      "status": "VERIFIED",
      "witnesses": ["W-WORDS", "W-ARITH"],
      "contradictions": []
    },
    "invoice_number": {
      "value": "INV-0042",
      "status": "AGREED",
      "witnesses": [],
      "reason": "No independent witness on this page"
    }
  },
  "constraints": {"K4": "PASS", "K8": "PASS", "K5": "NOT_EVALUATED"},
  "model_revision": "<commit hash>",
  "prompt_version": "v1",
  "calls": 3
}
```

---

## 11. Schedule

| Time (IST) | Work | Done when |
|---|---|---|
| 27 Dec, 01:00-02:00 | Repo, HF access, confirm deadline and rules | Access granted |
| Sleep | | |
| 27 Dec, 08:00-11:00 | GPU and Patram smoke test | One invoice read, or switch route |
| 11:00-13:00 | Generator, degradations, truth JSON | 40 dev pages |
| 13:00-16:00 | normalise, checks, decide, tests | Pipeline runs on dev |
| 16:00-18:00 | R2, R3, contamination audit | Audit numbers |
| 18:00-20:00 | Freeze test set and code | Hash recorded |
| 20:00-23:00 | Live test run, cache outputs, CORD | All raw responses saved |
| 27 Dec late | Fault testing, localisation | Matrix done |
| 28 Dec, 09:00-12:00 | Metrics, error analysis, QR if on schedule | Tables final |
| 12:00-16:00 | README, 2-page write-up | Reviewed |
| 16:00-18:00 | Video | Under 3 minutes |
| 18:00-20:00 | Clean-clone reproduction, submit | Submission visible |

If QR is built on 28 Dec, its results need their own frozen slice.

With a teammate: one takes model and evaluation, the other takes data, checks and write-up.

---

## 12. Submission

**Video (3 min):** 0:00 a wrong total that looks right. 0:30 raw Patram accepts it. 1:00 VISTA-Doc refuses it and names the reason. 1:40 baseline table with coverage. 2:20 contamination audit and fault matrix. 2:45 what still slips through.

**Write-up (2 pages):** problem, witness idea, method diagram, data and splits, baseline table, fault matrix, failures, cost, limitations, prior work.

**Repo:** code, data generator, frozen test set, cached outputs, one evaluation command, licences and attributions.

---

## 13. Risks

| Risk | Response |
|---|---|
| Patram will not run | 3-hour gate, then another GPU or Track 1 |
| Poor JSON output | Smaller prompts per block; report parse failures |
| Judges' invoices lack words and QR | Coverage falls but gate stays conservative; show the no-witness slice |
| Words contaminated by digits | Audit, crop, or demote |
| Synthetic data too easy, B0 near perfect | Raise degradation and hard cases **on dev**, then freeze |
| Over-review | Publish balanced mode beside strict |
| Rules overfit to our templates | Unseen test templates and CORD |

## 14. Limitations to state
1. A consistently altered invoice with matching words and no verified QR will pass.
2. Fields with no witness cannot be verified, only agreed.
3. Synthetic results do not establish real-world error rates.
4. A verified QR shows registration, not that the transaction is genuine.
5. Results hold for one model revision and these prompts.

## 15. First five tasks
1. Request model access and confirm the deadline.
2. Create the repo with `schema.py` and `MockReader`.
3. Get one Patram response from one image.
4. Write `checks.py` with unit tests.
5. Write `generate.py` with truth JSON.
