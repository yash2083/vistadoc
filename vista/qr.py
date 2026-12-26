import json
import jwt
import zxingcpp
from PIL import Image

QR_KEYS = {
    "SellerGstin": "seller_gstin",
    "BuyerGstin": "buyer_gstin",
    "DocNo": "invoice_number",
    "DocDt": "invoice_date",
    "TotInvVal": "grand_total",
}


def read_qr(image_path, public_key_pem=None):
    """Returns (state, fields). state: NONE | UNVERIFIED | VERIFIED. Fields only when VERIFIED."""
    with Image.open(image_path) as im:
        codes = zxingcpp.read_barcodes(im.convert("RGB"))
    token = next((c.text for c in codes if c.format == zxingcpp.BarcodeFormat.QRCode), "")
    if not token:
        return "NONE", {}
    if not public_key_pem:
        return "UNVERIFIED", {}
    try:
        payload = jwt.decode(token, public_key_pem, algorithms=["RS256"])
        d = payload["data"]
        d = json.loads(d) if isinstance(d, str) else d
    except Exception:
        return "UNVERIFIED", {}
    if not isinstance(d, dict):
        return "UNVERIFIED", {}
    return "VERIFIED", {ours: d[theirs] for theirs, ours in QR_KEYS.items() if theirs in d}
