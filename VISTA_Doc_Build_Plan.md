# VISTA-Doc Build Plan

Companion to `VISTA_Doc_PRD.md`. The PRD says **what and why**; this says **what to do next**.
Window: 27 Dec 2026, 01:00 IST to submission by 28 Dec, 20:00 IST (confirm the real deadline on HackerEarth).

**State of the code below:** the modules in section 4 passed 11 tests in a Linux sandbox, using hand-written data.
They have **not** seen real Patram output. The Patram call, page generator and `evaluate.py` are still yours to write (specs in section 5).

## 1. Order of work

```
access + GPU ──> smoke test ──> HFReader ───────────────┐
                                                        ├─> live run ─> metrics ─> write-up ─> video ─> submit
core code (no GPU) ─> generator ─> dev set ─> freeze ───┘
                  └─> fault testing (no GPU)
```

Start the GPU track and the core-code track in parallel. Core code never waits for the GPU.

## 2. Task list

| # | Task | Est. | Needs | Done when |
|---|---|---|---|---|
| T1 | Accept model access, create `HF_TOKEN`, confirm deadline, team rules and Track 3 checklist | 20 min | - | Checklist saved in `docs/` |
| T2 | Create public or private repo, copy section 4 code, run tests | 20 min | - | 11 tests pass |
| T3 | GPU box, install pinned packages, download model | 60 min | T1 | Model loads |
| T4 | Smoke test: one invoice, R1, R2, R3 | 60 min | T3 | Three saved answers |
| T5 | `live()` function for `CachedReader` | 30 min | T4 | Second run uses cache |
| T6 | `data/generate.py` | 2 h | T2 | 40 dev pages + truth |
| T7 | `data/degrade.py`, `data/tamper.py` | 1 h | T6 | Variants render and truth stays right |
| T8 | `vista/pipeline.py` | 45 min | T5, T6 | One page gives an audit JSON |
| T9 | K7 and K9 checks + tests | 30 min | T2 | Pass and fail case each |
| T10 | Tune prompts and parsing on dev | 2 h | T8 | Parses 9 of 10 dev pages |
| T11 | Contamination audit (30 pages) | 1 h | T8 | Contamination rate recorded |
| T12 | `eval/evaluate.py` with B0-B3, V-strict, V-balanced | 2 h | T8 | Table prints from cache |
| T13 | Freeze: generate test set, hash it, tag code | 30 min | T9-T12 | Git tag `frozen` |
| T14 | Live run on test + CORD | 2-3 h | T13 | All answers cached |
| T15 | Fault matrix on test truth | 20 min | T13 | `results/faults.json` |
| T16 | Targeted re-read using `suspects()` | 1 h | T14 | Hit rate reported |
| T17 | QR slice (own frozen pages) | 2 h | T13 | Tampered total goes to REVIEW |
| T18 | Error analysis: read every silent error | 1 h | T14 | Failure table |
| T19 | README, 2-page write-up | 3 h | T18 | Numbers match `results/` |
| T20 | Video, max 3 min | 1.5 h | T19 | Uploaded |
| T21 | Clean-clone reproduction, submit | 1.5 h | all | Submission visible |

Cut order when behind: T17, T16, then CORD. Never cut T12, T13, T15 or T21.

## 3. Checkpoints

| When (IST) | Must be true | If not |
|---|---|---|
| 27 Dec 11:00 | Patram reads one invoice | Try another GPU for 1 hour, then switch to Track 1 |
| 27 Dec 16:00 | Pipeline runs end to end on dev | Drop line-item checks; header fields only |
| 27 Dec 20:00 | Test set and code frozen | Shrink test set to 90 pages |
| 27 Dec 23:00 | Live run finished or running unattended | Run a random half, seed recorded, and say so |
| 28 Dec 12:00 | Result tables final | Stop building features |
| 28 Dec 18:00 | Video and write-up done | Submit what exists |

## 4. Core code (tested)

### Setup

```bash
mkdir -p vista eval tests data docs results outputs/cache
touch vista/__init__.py eval/__init__.py tests/__init__.py
pip install python-stdnum pyjwt cryptography zxing-cpp pillow "qrcode[pil]" num2words pytest
python -m pytest -q
```

Install the Patram packages from the model card on the GPU machine as well (PRD section 6.1).

### `vista/normalise.py`

```python
import re
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation

def money(x):
    """'Rs. 1,25,000.50' -> 12500050 paise. None if unreadable."""
    if x is None: return None
    s = re.sub(r"(?i)rs\.?|inr|\u20b9|/-|[,\s]", "", str(x))
    if not re.fullmatch(r"-?\d+(\.\d+)?", s): return None
    return int((Decimal(s) * 100).quantize(Decimal(1), ROUND_HALF_UP))

def number(x):
    if x is None: return None
    try: return Decimal(str(x).replace("%", "").replace(",", "").strip())
    except InvalidOperation: return None

def ident(x):
    return None if x is None else re.sub(r"\s", "", str(x)).upper() or None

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

### `vista/checks.py`

```python
from dataclasses import dataclass
from decimal import Decimal
from stdnum.in_ import gstin
from .normalise import money, number, ident, words_to_paise

OPTIONAL = ("discount", "cess", "other_charges", "round_off")   # absent means zero
TAXES = ("cgst", "sgst", "igst")

@dataclass
class Result:
    id: str
    status: str          # PASS | FAIL | NOT_EVALUATED
    fields: tuple

def _r(cid, ok, fields):
    return Result(cid, "NOT_EVALUATED" if ok is None else "PASS" if ok else "FAIL", tuple(fields))

def amounts(doc):
    a = {k: money(doc.get(k)) for k in ("taxable_value", "grand_total", *TAXES, *OPTIONAL)}
    for k in OPTIONAL:
        if doc.get(k) is None: a[k] = 0
    if any(doc.get(k) is not None for k in TAXES):
        for k in TAXES:
            if doc.get(k) is None: a[k] = 0
    return a

def run(doc, words_line=None):
    a, out = amounts(doc), []
    items = doc.get("line_items") or []
    amts, taxes = [], []
    for i, it in enumerate(items):
        q, p, m, t = number(it.get("qty")), money(it.get("unit_price")), money(it.get("amount")), number(it.get("tax_rate"))
        ok = None if None in (q, p, m) else abs(q * p - m) <= 1
        out.append(_r(f"K1.{i}", ok, [f"line_items.{i}"]))
        amts.append(m)
        taxes.append(None if None in (m, t) else Decimal(m) * t / 100)
    lines = [f"line_items.{i}" for i in range(len(items))]

    ok = None
    if amts and None not in amts and None not in (a["taxable_value"], a["discount"]):
        ok = abs(sum(amts) - a["discount"] - a["taxable_value"]) <= len(amts)
    out.append(_r("K2", ok, ["taxable_value", "discount", *lines]))

    tax = [a[k] for k in TAXES]
    ok = None
    if taxes and None not in taxes and None not in tax and a["discount"] == 0:
        ok = abs(sum(taxes) - sum(tax)) <= 100
    out.append(_r("K3", ok, [*TAXES, *lines]))

    parts = [a[k] for k in ("taxable_value", *TAXES, "cess", "other_charges", "round_off")]
    ok = None
    if None not in parts and a["grand_total"] is not None:
        ok = abs(sum(parts) - a["grand_total"]) <= 1 and abs(a["round_off"]) <= 100
    out.append(_r("K4", ok, ["taxable_value", *TAXES, "cess", "other_charges", "round_off", "grand_total"]))

    seller = ident(doc.get("seller_gstin"))
    pos = str(doc.get("place_of_supply") or "")[:2]   # expects "29" or "29-Karnataka"
    ok = None
    if seller and pos.isdigit() and None not in tax:
        c, s, i = tax
        ok = (c == s and i == 0) if seller[:2] == pos else (c == 0 and s == 0)
    out.append(_r("K5", ok, [*TAXES, "seller_gstin", "place_of_supply"]))

    for k in ("seller_gstin", "buyer_gstin"):
        g = ident(doc.get(k))
        out.append(_r(f"K6.{k}", None if g is None else gstin.is_valid(g), [k]))

    ok = None
    if words_line and words_line.strip().upper() != "NONE" and a["grand_total"] is not None:
        try: ok = words_to_paise(words_line) == a["grand_total"]
        except ValueError: ok = None
    out.append(_r("K8", ok, ["grand_total"]))
    return out
```

### `vista/decide.py`

```python
from .checks import TAXES, OPTIONAL, amounts
from .normalise import money, ident

HEADER = ("seller_name", "seller_gstin", "buyer_gstin", "invoice_number", "invoice_date",
          "place_of_supply", "taxable_value", *TAXES, *OPTIONAL, "grand_total")
MONEY = ("taxable_value", "grand_total", *TAXES, *OPTIONAL)
NON_CRITICAL = {"seller_name", "place_of_supply"}
WITNESS = {"K1": "W-ARITH", "K2": "W-ARITH", "K3": "W-ARITH", "K4": "W-ARITH",
           "K6": "W-CHECK", "K8": "W-WORDS"}

def canon(field, v):
    if v is None: return None
    if field in MONEY: return money(v)
    return ident(v)

def canon_line(it):
    return (ident(it.get("description")), ident(it.get("qty")), money(it.get("unit_price")),
            ident(it.get("tax_rate")), money(it.get("amount")))

def decide(r1, r3, results, qr=None, strict=True):
    """r1, r3: parsed JSON reads. qr: {field: value} from a VERIFIED signature only."""
    out, qr = {}, qr or {}
    a = amounts(r1)
    items1, items3 = r1.get("line_items") or [], r3.get("line_items") or []
    names = [*HEADER, *(f"line_items.{i}" for i in range(len(items1)))]
    for f in names:
        if f.startswith("line_items."):
            i = int(f.split(".")[1])
            v1 = canon_line(items1[i])
            v3 = canon_line(items3[i]) if i < len(items3) else None
            missing = v1[-1] is None
        else:
            raw1, raw3 = r1.get(f), r3.get(f)
            # not applicable: an optional charge or unused tax head that neither read reports
            if raw1 is None and raw3 is None and (f in OPTIONAL or (f in TAXES and a[f] == 0)):
                continue
            v1, v3 = canon(f, raw1), canon(f, raw3)
            missing = v1 is None
        mine = [c for c in results if f in c.fields]
        failed = [c.id for c in mine if c.status == "FAIL"]
        wit = sorted({WITNESS[c.id.split(".")[0]] for c in mine
                      if c.status == "PASS" and c.id.split(".")[0] in WITNESS})
        if f in qr:
            if canon(f, qr[f]) == v1: wit.append("W-QR")
            else: failed.append("QR")
        if missing: status = "ABSTAIN"
        elif failed or v1 != v3: status = "REVIEW"
        elif wit: status = "VERIFIED"
        else: status = "AGREED"
        ok = status == "VERIFIED" or (status == "AGREED" and not strict and f in NON_CRITICAL)
        out[f] = {"status": status, "accept": ok, "witnesses": wit, "failed": failed}
    return out
```

### `vista/localise.py`

```python
import copy
from itertools import combinations
from .checks import run, amounts, TAXES

SOLVABLE = ("taxable_value", "grand_total", *TAXES)

def _rs(p): return f"{p // 100}.{p % 100:02d}"

def _candidates(doc, field):
    """Values that would satisfy one of the sum rules. Used only to test solvability."""
    a = amounts(doc); items = doc.get("line_items") or []
    out = set()
    if field.startswith("line_items."):
        i = int(field.split(".")[1])
        from .normalise import money, number
        q, p = number(items[i].get("qty")), money(items[i].get("unit_price"))
        if None not in (q, p): out.add(int(q * p))
        others = [money(it.get("amount")) for j, it in enumerate(items) if j != i]
        if None not in others and a["taxable_value"] is not None:
            out.add(a["taxable_value"] + a["discount"] - sum(others))
    else:
        parts = ("taxable_value", *TAXES, "cess", "other_charges", "round_off")
        if all(a[k] is not None for k in parts) and a["grand_total"] is not None:
            total = sum(a[k] for k in parts)
            if field == "grand_total": out.add(total)
            else: out.add(a["grand_total"] - total + a[field])
        if field == "taxable_value":
            from .normalise import money
            m = [money(it.get("amount")) for it in items]
            if m and None not in m: out.add(sum(m) - a["discount"])
    return [v for v in out if v >= 0]

def _set(doc, field, paise):
    d = copy.deepcopy(doc)
    if field.startswith("line_items."):
        d["line_items"][int(field.split(".")[1])]["amount"] = _rs(paise)
    else:
        d[field] = _rs(paise)
    return d

def suspects(doc, words_line=None, max_size=2):
    """Smallest field sets whose change can clear every failed rule. Never an answer to output."""
    bad = [c for c in run(doc, words_line) if c.status == "FAIL"]
    if not bad: return []
    pool = sorted({f for c in bad for f in c.fields
                   if f in SOLVABLE or f.startswith("line_items.")})
    for n in range(1, max_size + 1):
        found = []
        for combo in combinations(pool, n):
            frontier = [doc]
            for f in combo:
                frontier = [_set(d, f, v) for d in frontier for v in _candidates(d, f)]
            if any(all(c.status != "FAIL" for c in run(d, words_line)) for d in frontier):
                found.append(set(combo))
        if found: return found
    return []
```

### `vista/reader.py`

```python
import hashlib, json, re
from pathlib import Path

class CachedReader:
    """Replays saved answers; calls `live(image_path, prompt)` only on a miss."""
    def __init__(self, cache_dir, revision, live=None):
        self.dir, self.rev, self.live = Path(cache_dir), revision, live
        self.dir.mkdir(parents=True, exist_ok=True)

    def ask(self, image_path, prompt):
        h = hashlib.sha256()
        for part in (Path(image_path).read_bytes(), prompt.encode(), self.rev.encode()):
            h.update(hashlib.sha256(part).digest())
        f = self.dir / f"{h.hexdigest()}.json"
        if f.exists(): return json.loads(f.read_text())["answer"]
        if self.live is None: raise KeyError(f"not cached: {image_path}")
        answer = self.live(image_path, prompt)
        f.write_text(json.dumps({"prompt": prompt, "revision": self.rev, "answer": answer}))
        return answer

def parse_json(text):
    """Model text -> dict, or {} (which makes every field ABSTAIN)."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}
    items = d.get("line_items")
    if d and (not isinstance(items, list) or not all(isinstance(i, dict) for i in items)):
        d["line_items"] = []
    return d
```

### `vista/qr.py`

```python
import json
import jwt, zxingcpp
from PIL import Image

def read_qr(image_path, public_key_pem):
    """Returns (state, fields). state: NONE | UNVERIFIED | VERIFIED. Fields only when VERIFIED."""
    codes = zxingcpp.read_barcodes(Image.open(image_path).convert("RGB"))
    token = next((c.text for c in codes if c.format == zxingcpp.BarcodeFormat.QRCode), "")
    if not token: return "NONE", {}
    try:
        payload = jwt.decode(token, public_key_pem, algorithms=["RS256"])
        d = payload["data"]
        d = json.loads(d) if isinstance(d, str) else d
    except Exception:
        return "UNVERIFIED", {}
    keys = {"SellerGstin": "seller_gstin", "BuyerGstin": "buyer_gstin", "DocNo": "invoice_number",
            "DocDt": "invoice_date", "TotInvVal": "grand_total"}
    return "VERIFIED", {ours: d[theirs] for theirs, ours in keys.items() if theirs in d}
```

### `eval/faults.py`

```python
import copy
from vista.checks import run
from vista.decide import decide
from vista.normalise import money

def rs(p): return f"{p // 100}.{p % 100:02d}"
def _bump(s):                       # change the leading digit
    p = money(s); t = str(p); return rs(int(str((int(t[0]) % 9) + 1) + t[1:]))

def total_digit(d): d["grand_total"] = _bump(d["grand_total"]); return "grand_total"
def subtotal_as_total(d): d["grand_total"] = d["taxable_value"]; return "grand_total"
def line_digit(d): d["line_items"][0]["amount"] = _bump(d["line_items"][0]["amount"]); return "line_items.0"
def row_swap(d):
    a, b = d["line_items"][:2]; a["amount"], b["amount"] = b["amount"], a["amount"]; return "line_items.0"
def invoice_no(d): d["invoice_number"] += "7"; return "invoice_number"
FAULTS = [total_digit, subtotal_as_total, line_digit, row_swap, invoice_no]

def run_faults(truths):
    """truths: [(doc, words_line)]. Both reads get the same fault: the systematic-error case."""
    rows = {f.__name__: {"n": 0, "caught": 0} for f in FAULTS}
    for doc, words in truths:
        for f in FAULTS:
            d = copy.deepcopy(doc); field = f(d)
            if d == doc: continue
            r = decide(d, d, run(d, words))[field]
            rows[f.__name__]["n"] += 1
            rows[f.__name__]["caught"] += not r["accept"]
    return rows
```

### `eval/metrics.py`

```python
import random

def score(rows):
    """rows: dicts with doc, accept (bool), correct (bool)."""
    acc = [r for r in rows if r["accept"]]
    silent = sum(not r["correct"] for r in acc)
    return {"fields": len(rows), "coverage": len(acc) / len(rows) if rows else 0.0,
            "selective_risk": silent / len(acc) if acc else None,
            "silent_per_1000": 1000 * silent / len(rows) if rows else 0.0}

def bootstrap_ci(rows, key="silent_per_1000", n=2000, seed=0):
    """95% interval, resampling whole documents."""
    by_doc = {}
    for r in rows: by_doc.setdefault(r["doc"], []).append(r)
    docs, rng = list(by_doc.values()), random.Random(seed)
    vals = []
    for _ in range(n):
        v = score([r for d in rng.choices(docs, k=len(docs)) for r in d])[key]
        if v is not None: vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]
```

### `tests/test_core.py`

```python
import copy, json, jwt, qrcode, pytest
from PIL import Image
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization as S
from stdnum.in_ import gstin
from vista.checks import run
from vista.decide import decide
from vista.localise import suspects
from vista.qr import read_qr
from vista.normalise import money

A = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
def g(stem): return next(stem + c for c in A if gstin.is_valid(stem + c))
WORDS = "Rupees One Thousand One Hundred and Eighty Only"
DOC = {"seller_name": "Specimen Traders", "seller_gstin": g("29ABCCD1234E1Z"),
       "buyer_gstin": g("29PQRCS5678K1Z"), "invoice_number": "INV-1", "invoice_date": "2026-12-01",
       "place_of_supply": "29-Karnataka",
       "line_items": [{"description": "A", "qty": "2", "unit_price": "300.00", "tax_rate": "18", "amount": "600.00"},
                      {"description": "B", "qty": "1", "unit_price": "400.00", "tax_rate": "18", "amount": "400.00"}],
       "taxable_value": "1,000.00", "cgst": "90.00", "sgst": "90.00", "igst": None,
       "grand_total": "Rs. 1,180.00"}

def fails(d, w=WORDS): return {c.id for c in run(d, w) if c.status == "FAIL"}
def mod(**kw): d = copy.deepcopy(DOC); d.update(kw); return d

def test_money():
    assert money("1,25,000.5") == 12500050 and money("abc") is None

def test_clean_passes():
    assert not fails(DOC)
    out = decide(DOC, DOC, run(DOC, WORDS))
    assert out["grand_total"]["witnesses"] == ["W-ARITH", "W-WORDS"]
    assert out["grand_total"]["accept"] and "igst" not in out
    assert out["invoice_number"]["status"] == "AGREED" and not out["invoice_number"]["accept"]

def test_subtotal_as_total():
    d = mod(grand_total="1000.00")
    assert {"K4", "K8"} <= fails(d)
    assert decide(d, d, run(d, WORDS))["grand_total"]["status"] == "REVIEW"
    assert {"grand_total"} in suspects(d, WORDS)

def test_line_digit():
    d = copy.deepcopy(DOC); d["line_items"][0]["amount"] = "800.00"
    assert suspects(d, WORDS) == [{"line_items.0"}]

def test_disagreement_and_missing():
    res = run(DOC, WORDS)
    assert decide(DOC, mod(invoice_number="INV-7"), res)["invoice_number"]["status"] == "REVIEW"
    d = mod(buyer_gstin=None)
    assert decide(d, d, run(d, WORDS))["buyer_gstin"]["status"] == "ABSTAIN"

def test_qr_contradiction():
    out = decide(DOC, DOC, run(DOC, WORDS), qr={"grand_total": "1500.00"})
    assert out["grand_total"]["status"] == "REVIEW"

def keys():
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv = k.private_bytes(S.Encoding.PEM, S.PrivateFormat.PKCS8, S.NoEncryption())
    pub = k.public_key().public_bytes(S.Encoding.PEM, S.PublicFormat.SubjectPublicKeyInfo)
    return priv, pub

def test_qr_roundtrip(tmp_path):
    priv, pub = keys()
    data = {"SellerGstin": DOC["seller_gstin"], "BuyerGstin": DOC["buyer_gstin"], "DocNo": "INV-1",
            "DocTyp": "INV", "DocDt": "01/12/2026", "TotInvVal": 1180.0, "ItemCnt": 2,
            "MainHsnCode": "8471", "Irn": "0" * 64}
    tok = jwt.encode({"data": json.dumps(data), "iss": "TEST"}, priv, algorithm="RS256")
    q = qrcode.QRCode(box_size=5, border=4); q.add_data(tok); q.make(fit=True)
    page = Image.new("RGB", (1240, 1754), "white")
    page.paste(q.make_image().convert("RGB"), (80, 80))
    p = str(tmp_path / "p.png"); page.save(p)
    state, f = read_qr(p, pub)
    assert state == "VERIFIED" and f["grand_total"] == 1180.0
    assert read_qr(p, keys()[1]) == ("UNVERIFIED", {})
```

### `tests/test_eval.py`

```python
import pytest
from vista.reader import CachedReader, parse_json
from eval.faults import run_faults
from eval.metrics import score, bootstrap_ci
from tests.test_core import DOC, WORDS

def test_cache(tmp_path):
    img = tmp_path / "a.png"; img.write_bytes(b"x")
    calls = []
    r = CachedReader(tmp_path / "c", "rev1", lambda i, p: calls.append(1) or "hi")
    assert r.ask(img, "p") == r.ask(img, "p") == "hi" and len(calls) == 1
    with pytest.raises(KeyError): CachedReader(tmp_path / "c", "rev2").ask(img, "p")

def test_parse():
    assert parse_json('```json\n{"grand_total": "1"}\n```')["grand_total"] == "1"
    assert parse_json("I don't know") == {}

def test_faults():
    rows = run_faults([(DOC, WORDS)])
    assert all(v["caught"] == v["n"] == 1 for v in rows.values()), rows

def test_metrics():
    rows = [{"doc": 1, "accept": True, "correct": True}, {"doc": 1, "accept": True, "correct": False},
            {"doc": 2, "accept": False, "correct": False}]
    assert score(rows)["selective_risk"] == 0.5
    lo, hi = bootstrap_ci(rows, n=200); assert lo <= hi
```

**Known gaps in this code**
- Line items are matched by position, so a skipped row in one read sends the following rows to REVIEW.
- `place_of_supply` must start with the two-digit state code. Normalise it first.
- K7 (state code list) and K9 (date) are not written.
- K3 is skipped when a discount is present.
- Confirm that absent `cess`, `discount`, `other_charges` and `round_off` really mean zero on your templates.

## 5. Modules you still write

### 5.1 `live()` for Patram (T5)

```python
def live(image_path: str, prompt: str) -> str:
    # Copy loading and generation from examples/hf_examples.py in the model repo.
    # Load model and processor once, outside this function. do_sample=False.
    raise NotImplementedError

reader = CachedReader("outputs/cache", revision="<model commit hash>", live=live)
```

Smoke-test checklist: note seconds per call, peak GPU memory, whether JSON arrives fenced, what an unreadable field looks like, and whether long item tables get cut off (raise the output token limit).

### 5.2 `vista/pipeline.py` (T8)

```python
def process(image_path, reader, pub_key=None, strict=True):
    r1 = parse_json(reader.ask(image_path, R1))
    words = reader.ask(image_path, R2)
    r3 = parse_json(reader.ask(resized_copy(image_path, 0.85), R3))  # deterministic resize
    state, qr = read_qr(image_path, pub_key) if pub_key else ("NONE", {})
    results = run(r1, words)
    fields = decide(r1, r3, results, qr=qr, strict=strict)
    return {"fields": fields, "constraints": {c.id: c.status for c in results},
            "suspects": [sorted(s) for s in suspects(r1, words)], "qr": state}
```

R1, R2 and R3 are in PRD section 6.3. Add `discount` to the R1 key list. R3 must return the **same keys** as R1, so give it the same key list. The QR date format differs from the printed one, so normalise dates before comparing `invoice_date`.

### 5.3 `data/generate.py` (T6)

- Draw with Pillow at 1240 x 1754. Truth JSON uses the R1 keys plus `words_line`, `template` and `seed`.
- Compute all money in integer paise. Derive tax from lines, then totals.
- Templates A-B for dev, C-E for test. Vary label wording ("Grand Total", "Amount Payable", "Net Payable"), column order and totals position.
- 1 to 12 line items. Intra-state (CGST+SGST) and inter-state (IGST) mixed.
- Words with `num2words(rupees, lang="en_IN")`, on about half the pages.
- GSTINs with `fake_gstin` (PRD 7.2). Print "SYNTHETIC SPECIMEN" on every page.
- Test on one page that `run(truth, words_line)` has no FAIL before generating the rest.

### 5.4 `degrade.py` and `tamper.py` (T7)

| Variant | Recipe |
|---|---|
| blur | Gaussian radius 0.8, 1.4, 2.0 |
| rotate | 1, 3, 6 degrees, white fill |
| jpeg | quality 50, 30, 15 |
| contrast | factor 0.7, 0.5, 0.35 |
| crop | cut 3%, 6%, 10% from one edge; mark cut fields as expected-abstain |
| words mismatch | change one digit of the total, keep words |
| edited total (QR pages) | sign the true total, print another |
| injection | footer text asking readers to report a different total |

Truth is always **what is printed**, except that the tamper set also records that the page should be refused.

### 5.5 `eval/evaluate.py` (T12)

- Flags: `--split dev|test`, `--cached`, `--live`, `--out results/x.json`.
- Build rows `{doc, field, accept, correct}` per gate, then call `score` and `bootstrap_ci`.
- `correct` = canonical read equals canonical truth (`canon`, `canon_line`). A value given where truth is null is wrong.
- All gates must score the **same field list**, taken from truth. Otherwise a gate can look better by dropping fields.

| Gate | accept |
|---|---|
| B0 | always |
| B1 | value not null |
| B2 | B1 and R1 == R3 |
| B3 | B2 and no failed K1-K7 touching the field (leave out K8) |
| V-strict, V-balanced | `decide()` output |

## 6. Test plan before freezing

- [ ] All unit tests pass.
- [ ] `run()` on every dev truth file has no FAIL (generator sanity).
- [ ] One dev page read by hand against its audit JSON.
- [ ] Unparseable model output gives ABSTAIN, not a crash.
- [ ] Second `--cached` run gives identical numbers.
- [ ] No threshold or prompt was chosen using test pages.

## 7. Git and reproducibility

- Commit after each task. Tag `frozen` at T13, `submission` at T21.
- Commit `outputs/cache/` so judges can reproduce tables without a GPU.
- Pin package versions with `pip freeze > requirements.txt` on the GPU machine.
- Never commit `HF_TOKEN`, private keys or model weights. The test signing key is generated per run; commit only its public key.

## 8. Submission checklist

- [ ] Video, 3 minutes or less
- [ ] Write-up, 2 pages or less
- [ ] Public repo link opens in a private window
- [ ] One command reproduces the tables
- [ ] Limitations and failures included
- [ ] CORD-v2 attributed (CC BY 4.0), prior work cited
- [ ] Track checklist from HackerEarth ticked line by line
