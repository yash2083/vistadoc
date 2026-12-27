import copy
from datetime import date
import json

from cryptography.hazmat.primitives import serialization as S
from cryptography.hazmat.primitives.asymmetric import rsa
import fitz
import jwt
from num2words import num2words
from PIL import Image
import pytest
import qrcode
from stdnum.in_ import gstin

from vista.checks import run
from vista.decide import decide
from vista.localise import suspects
from vista.normalise import iso_date, money, state_code, words_to_paise
from vista.pipeline import process
from vista.qr import read_qr
from vista.reader import CachedReader

A = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def g(stem):
    return next(stem + c for c in A if gstin.is_valid(stem + c))


WORDS = "Rupees One Thousand One Hundred and Eighty Only"
DOC = {
    "seller_name": "Specimen Traders",
    "seller_gstin": g("29ABCCD1234E1Z"),
    "buyer_gstin": g("29PQRCS5678K1Z"),
    "invoice_number": "INV-1",
    "invoice_date": "2026-12-01",
    "place_of_supply": "29-Karnataka",
    "line_items": [
        {"description": "A", "qty": "2", "unit_price": "300.00", "tax_rate": "18", "amount": "600.00"},
        {"description": "B", "qty": "1", "unit_price": "400.00", "tax_rate": "18", "amount": "400.00"},
    ],
    "taxable_value": "1,000.00",
    "cgst": "90.00",
    "sgst": "90.00",
    "igst": None,
    "grand_total": "Rs. 1,180.00",
}


def fails(d, w=WORDS, as_of=date(2026, 12, 27)):
    return {c.id for c in run(d, w, as_of=as_of) if c.status == "FAIL"}


def mod(**kw):
    d = copy.deepcopy(DOC)
    d.update(kw)
    return d


def keys():
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv = k.private_bytes(S.Encoding.PEM, S.PrivateFormat.PKCS8, S.NoEncryption())
    pub = k.public_key().public_bytes(S.Encoding.PEM, S.PublicFormat.SubjectPublicKeyInfo)
    return priv, pub


def test_money():
    assert money("1,25,000.5") == 12500050 and money("abc") is None


def test_words_roundtrip():
    for rupees in (1, 19, 100, 1180, 125000, 10000001):
        w = f"Rupees {num2words(rupees, lang='en_IN').replace(',', '').title()} Only"
        assert words_to_paise(w) == rupees * 100
    assert words_to_paise("Rupees Ten and Fifty Paise Only") == 1050
    with pytest.raises(ValueError):
        words_to_paise("unclear text")


def test_state_code_and_date():
    assert state_code("29-Karnataka") == "29"
    assert state_code("Odisha") == "21"
    assert state_code("99-bad") == "99"
    assert state_code("not-a-state") is None
    assert iso_date("01/12/2026") == date(2026, 12, 1)
    assert iso_date("01 Dec 2026") == date(2026, 12, 1)
    assert iso_date("bad-date") is None


def test_clean_passes():
    assert not fails(DOC)
    out = decide(DOC, DOC, run(DOC, WORDS, as_of=date(2026, 12, 27)))
    assert out["grand_total"]["witnesses"] == ["W-ARITH", "W-WORDS"]
    assert out["grand_total"]["accept"] and out["grand_total"]["action"] == "accept" and "igst" not in out
    assert out["invoice_number"]["status"] == "AGREED" and out["invoice_number"]["action"] == "review" and not out["invoice_number"]["accept"]
    assert out["seller_name"]["status"] == "AGREED" and not out["seller_name"]["accept"]
    bal = decide(DOC, DOC, run(DOC, WORDS, as_of=date(2026, 12, 27)), strict=False)
    assert bal["seller_name"]["accept"] and bal["seller_name"]["action"] == "accept" and not bal["invoice_number"]["accept"]


def test_k7_and_k9_and_sez():
    assert "K7.seller_gstin" in fails(mod(seller_gstin="90ABCCD1234E1Z0"))
    assert "K9" in fails(mod(invoice_date="2027-01-15"), as_of=date(2026, 12, 27))
    assert "K9" in fails(mod(invoice_date="not-a-date"), as_of=date(2026, 12, 27))
    # SEZ skips K5 rather than raising false FAIL.
    sez = mod(place_of_supply="27-Maharashtra (SEZ)", cgst="90.00", sgst="90.00", igst=None)
    assert "K5" not in fails(sez)


def test_subtotal_as_total():
    d = mod(grand_total="1000.00")
    assert {"K4", "K8"} <= fails(d)
    assert decide(d, d, run(d, WORDS, as_of=date(2026, 12, 27)))["grand_total"]["status"] == "REVIEW"
    assert {"grand_total"} in suspects(d, WORDS)


def test_line_digit():
    d = copy.deepcopy(DOC)
    d["line_items"][0]["amount"] = "800.00"
    assert suspects(d, WORDS) == [{"line_items.0"}]
    # An unrelated GSTIN check-digit failure must not mask arithmetic localisation.
    d["seller_gstin"] = "29ABCCD1234E1Z0"
    assert suspects(d, WORDS) == [{"line_items.0"}]


def test_disagreement_and_missing():
    res = run(DOC, WORDS, as_of=date(2026, 12, 27))
    assert decide(DOC, mod(invoice_number="INV-7"), res)["invoice_number"]["status"] == "REVIEW"
    # Different date formatting of the same date must agree.
    assert decide(DOC, mod(invoice_date="01/12/2026"), res)["invoice_date"]["status"] == "AGREED"
    # Printed '%' suffix and numeric qty/tax_rate forms must match in canon_line.
    items_pct = copy.deepcopy(DOC["line_items"])
    items_pct[0]["tax_rate"] = "18%"
    items_pct[0]["qty"] = 2.0
    assert decide(DOC, mod(line_items=items_pct), res)["line_items.0"]["status"] == "VERIFIED"
    d = mod(buyer_gstin=None)
    assert decide(d, d, run(d, WORDS, as_of=date(2026, 12, 27)))["buyer_gstin"]["status"] == "ABSTAIN"


def test_qr_contradiction():
    out = decide(DOC, DOC, run(DOC, WORDS, as_of=date(2026, 12, 27)), qr={"grand_total": "1500.00"})
    assert out["grand_total"]["status"] == "REVIEW"


def test_qr_roundtrip(tmp_path):
    priv, pub = keys()
    data = {
        "SellerGstin": DOC["seller_gstin"], "BuyerGstin": DOC["buyer_gstin"], "DocNo": "INV-1",
        "DocTyp": "INV", "DocDt": "01/12/2026", "TotInvVal": 1180.0, "ItemCnt": 2,
        "MainHsnCode": "8471", "Irn": "0" * 64,
    }
    tok = jwt.encode({"data": json.dumps(data), "iss": "TEST"}, priv, algorithm="RS256")
    q = qrcode.QRCode(box_size=5, border=4)
    q.add_data(tok)
    q.make(fit=True)
    page = Image.new("RGB", (1240, 1754), "white")
    page.paste(q.make_image().convert("RGB"), (80, 80))
    p = str(tmp_path / "p.png")
    page.save(p)
    state, f = read_qr(p, pub)
    assert state == "VERIFIED" and f["grand_total"] == 1180.0
    assert read_qr(p, keys()[1]) == ("UNVERIFIED", {})
    assert read_qr(p, None) == ("UNVERIFIED", {})


def test_pipeline_png_jpg_pdf_and_bad_json(tmp_path):
    img = tmp_path / "inv.png"
    Image.new("RGB", (400, 600), "white").save(img)
    jpg = tmp_path / "inv.jpg"
    Image.new("RGB", (400, 600), "white").save(jpg)
    pdf = tmp_path / "inv.pdf"
    doc = fitz.open()
    doc.new_page(width=400, height=600)
    doc.save(pdf)
    doc.close()

    def mock_live(_path, prompt):
        if "amount in words" in prompt:
            return WORDS
        return json.dumps(DOC)

    reader = CachedReader(tmp_path / "cache", "mock-v1", live=mock_live)
    for p in (img, jpg, pdf):
        audit = process(p, reader, as_of=date(2026, 12, 27))
        assert audit["calls"] == 3
        assert audit["fields"]["grand_total"]["status"] == "VERIFIED"
        assert audit["document_status"] == "NEEDS_REVIEW"  # invoice_number has no witness

    bad_reader = CachedReader(tmp_path / "bad_cache", "mock-bad", live=lambda _p, _pr: "unparseable")
    audit = process(img, bad_reader, as_of=date(2026, 12, 27))
    assert all(v["status"] == "ABSTAIN" and v["action"] == "abstain" for v in audit["fields"].values())
