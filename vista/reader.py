import hashlib
import json
import re
from pathlib import Path


class CachedReader:
    """Replays saved answers; calls `live(image_path, prompt)` only on a miss."""

    def __init__(self, cache_dir, revision, live=None):
        self.dir, self.rev, self.live = Path(cache_dir), revision, live
        self.dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0

    def cache_key(self, image_path, prompt, key_path=None, key_tag=""):
        h = hashlib.sha256()
        src = Path(key_path if key_path is not None else image_path).read_bytes()
        parts = [src, prompt.encode("utf-8"), self.rev.encode("utf-8")]
        if key_tag:
            parts.append(key_tag.encode("utf-8"))
        for part in parts:
            h.update(hashlib.sha256(part).digest())
        return h.hexdigest()

    def ask(self, image_path, prompt, key_path=None, key_tag=""):
        f = self.dir / f"{self.cache_key(image_path, prompt, key_path=key_path, key_tag=key_tag)}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))["answer"]
        if self.live is None:
            raise KeyError(f"not cached: {image_path}")
        self.calls += 1
        answer = self.live(image_path, prompt)
        rec = {"prompt": prompt, "revision": self.rev, "answer": answer}
        if key_tag:
            rec["key_tag"] = key_tag
        f.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        return answer


def parse_json(text):
    """Model text -> dict, or {} (which makes every field ABSTAIN)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}
    if not isinstance(d, dict):
        return {}
    if d:
        items = d.get("line_items")
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            d["line_items"] = []
    return d
