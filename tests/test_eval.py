from datetime import date
import json

from PIL import Image
import pytest

from data.degrade import apply_degradation
from data.generate import generate_split
from data.tamper import generate_tamper
from eval.evaluate import evaluate_contamination, evaluate_dir
from eval.faults import run_faults
from eval.metrics import bootstrap_ci, score
from tests.test_core import DOC, WORDS
from vista.checks import run
from vista.reader import CachedReader, parse_json


def test_cache(tmp_path):
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    resized1 = tmp_path / "r1.png"
    resized1.write_bytes(b"linux-png-bytes")
    resized2 = tmp_path / "r2.png"
    resized2.write_bytes(b"macos-png-bytes")
    calls = []
    r = CachedReader(tmp_path / "c", "rev1", lambda i, p: calls.append(1) or "hi")
    assert r.ask(img, "p") == r.ask(img, "p") == "hi" and len(calls) == 1
    assert r.ask(resized1, "p3", key_path=img, key_tag="scale=0.85") == "hi"
    assert r.ask(resized2, "p3", key_path=img, key_tag="scale=0.85") == "hi"
    assert len(calls) == 2
    with pytest.raises(KeyError):
        CachedReader(tmp_path / "c", "rev2").ask(img, "p")


def test_parse():
    assert parse_json('```json\n{"grand_total": "1"}\n```')["grand_total"] == "1"
    assert parse_json("I don't know") == {}
    assert parse_json('["not", "a", "dict"]') == {}


def test_faults():
    rows = run_faults([(DOC, WORDS)])
    # With words present and no QR: consistent_tamper, valid_wrong_gstin, invoice_no, date_changed show honest gaps.
    assert rows["total_digit"]["caught"] == 1
    assert rows["total_transposed"]["caught"] == 1
    assert rows["subtotal_as_total"]["caught"] == 1
    assert rows["line_digit"]["caught"] == 1
    assert rows["row_swap"]["caught"] == 1
    assert rows["consistent_tamper"]["caught"] == 1  # caught by W-WORDS
    assert rows["gstin_char"]["caught"] == 1
    # Without QR: valid_wrong_gstin passes W-CHECK (genuine gap); invoice_no & date_changed are refused as AGREED (no witness).
    assert rows["valid_wrong_gstin"]["caught"] == 0
    assert rows["invoice_no"]["caught"] == 1
    assert rows["date_changed"]["caught"] == 1
    assert run_faults([(DOC, None)])["consistent_tamper"]["caught"] == 0  # no words/QR -> gap


def test_metrics():
    rows = [
        {"doc": 1, "accept": True, "correct": True},
        {"doc": 1, "accept": True, "correct": False},
        {"doc": 2, "accept": False, "correct": False},
    ]
    s = score(rows)
    assert s["selective_risk"] == 0.5 and s["accepted_accuracy"] == 0.5
    assert pytest.approx(s["review_share"]) == 1 / 3
    lo, hi = bootstrap_ci(rows, n=200)
    assert lo <= hi


def test_generator_all_templates_and_degrade(tmp_path):
    for split, count in (("dev", 4), ("test", 6), ("hard", 3)):
        out = tmp_path / split
        m = generate_split(out, split=split, count=count, seed=11)
        assert m["count"] == count
        for p in out.glob(f"{split}_*.json"):
            t = json.loads(p.read_text(encoding="utf-8"))
            assert not [c for c in run(t, t.get("words_line"), as_of=date(2026, 12, 27)) if c.status == "FAIL"]

    sample_img = next((tmp_path / "dev").glob("*.png"))
    with Image.open(sample_img) as im:
        for kind, param in (("blur", 1.4), ("rotate", 3), ("jpeg", 30), ("contrast", 0.5), ("photocopy", 180), ("crop", 0.1)):
            out_im = apply_degradation(im, kind, param)
            assert out_im.mode == "RGB"


def test_evaluate_cached_and_contamination(tmp_path):
    dev = tmp_path / "dev"
    generate_split(dev, split="dev", count=4, seed=5)
    pub = (dev / "qr_public_key.pem").read_bytes()

    truths = {
        (dev / p.name).with_suffix(".png").read_bytes(): json.loads(p.read_text(encoding="utf-8"))
        for p in dev.glob("dev_*.json")
    }

    def mock_live(img_path, prompt):
        t = truths.get(img_path.read_bytes())
        if "amount in words" in prompt:
            return (t.get("words_line") if t else None) or "NONE"
        if t is None:
            # Resized R3 copy: return the matching first truth for deterministic cache test.
            return json.dumps(next(iter(truths.values())))
        return json.dumps(t)

    r_live = CachedReader(tmp_path / "cache", "mock-1", live=mock_live)
    res1 = evaluate_dir(dev, r_live, pub_key=pub, n_boot=50, as_of=date(2026, 12, 27))
    r_replay = CachedReader(tmp_path / "cache", "mock-1")
    res2 = evaluate_dir(dev, r_replay, pub_key=pub, n_boot=50, as_of=date(2026, 12, 27))
    assert res1 == res2 and res1["docs"] == 4

    wm = tmp_path / "wm"
    generate_tamper(wm, "words_mismatch", count=3, seed=9)
    wm_by_bytes = {
        p.with_suffix(".png").read_bytes(): json.loads(p.read_text(encoding="utf-8"))
        for p in wm.glob("words_mismatch_*.json")
    }
    wm_reader = CachedReader(
        tmp_path / "wm_cache", "mock-1",
        live=lambda ip, pr: wm_by_bytes[ip.read_bytes()]["words_line"],
    )
    cont = evaluate_contamination(wm, wm_reader)
    assert cont["summary"]["faithful"] == 3 and not cont["summary"]["demote_words_witness"]
