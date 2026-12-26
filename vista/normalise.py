from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re

from stdnum.in_ import gstin as _gstin

# Reuse stdnum's authoritative codes and add post-2019/special GST jurisdictions.
VALID_STATE_CODES = {
    **_gstin._STATE_CODES,
    "38": "Ladakh",
    "97": "Other Territory",
    "99": "Centre Jurisdiction",
}
_STATE_BY_NAME = {v.lower(): k for k, v in VALID_STATE_CODES.items()}
_STATE_BY_NAME.update({
    "odisha": "21",
    "chhattisgarh": "22",
    "dadra and nagar haveli": "26",
    "dadra and nagar haveli and daman and diu": "26",
    "andaman and nicobar islands": "35",
    "andhra pradesh": "37",
})

_DATE_FMTS = (
    "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
    "%d %b %Y", "%d %B %Y", "%d-%b-%Y", "%d-%B-%Y",
)


def money(x):
    """'Rs. 1,25,000.50' -> 12500050 paise. None if unreadable."""
    if x is None:
        return None
    s = re.sub(r"(?i)rs\.?|inr|\u20b9|/-|[,\s]", "", str(x))
    if not re.fullmatch(r"-?\d+(\.\d+)?", s):
        return None
    return int((Decimal(s) * 100).quantize(Decimal(1), ROUND_HALF_UP))


def number(x):
    if x is None:
        return None
    try:
        return Decimal(str(x).replace("%", "").replace(",", "").strip())
    except InvalidOperation:
        return None


def ident(x):
    return None if x is None else re.sub(r"\s", "", str(x)).upper() or None


def state_code(x):
    """Extract 2-digit GST state code from '29', '29-Karnataka', or 'Karnataka'."""
    if x is None:
        return None
    s = str(x).strip()
    m = re.match(r"^(\d{2})(?:\b|[-_\s])", s)
    if m and m.group(1) in VALID_STATE_CODES:
        return m.group(1)
    cleaned = re.sub(r"^\d+\s*[-_,]\s*", "", s).strip().lower()
    return _STATE_BY_NAME.get(cleaned)


def iso_date(x):
    """Parse common Indian/ISO invoice dates to datetime.date, or None."""
    if isinstance(x, date) and not isinstance(x, datetime):
        return x
    if x is None:
        return None
    s = re.sub(r"\s+", " ", str(x).strip())
    for fmt in _DATE_FMTS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


U = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
)}
U.update({w: (i + 2) * 10 for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split()
)})
S = {"thousand": 10**3, "lakh": 10**5, "lakhs": 10**5, "lac": 10**5}


def _int(words):
    total = cur = 0
    for w in words:
        if w in U:
            cur += U[w]
        elif w == "hundred":
            cur *= 100
        elif w in ("crore", "crores"):
            total, cur = (total + cur) * 10**7, 0
        elif w in S:
            total, cur = total + cur * S[w], 0
        else:
            raise ValueError(w)
    return total + cur


def words_to_paise(s):
    toks = re.findall(r"[a-z]+", s.lower())
    toks = [w for w in toks if w not in {"rupees", "rupee", "only", "inr", "indian"}]
    paise = 0
    if toks and toks[-1] in ("paise", "paisa"):
        toks = toks[:-1]
        if "and" not in toks:
            raise ValueError("ambiguous paise")
        k = len(toks) - 1 - toks[::-1].index("and")
        paise, toks = _int(toks[k + 1:]), toks[:k]
        if not 0 < paise < 100:
            raise ValueError("bad paise")
    toks = [w for w in toks if w != "and"]
    if not toks:
        raise ValueError("no rupee words")
    return _int(toks) * 100 + paise
