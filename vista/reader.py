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

    def ask(self, image_path, prompt):
        h = hashlib.sha256()
        for part in (Path(image_path).read_bytes(), prompt.encode("utf-8"), self.rev.encode("utf-8")):
            h.update(hashlib.sha256(part).digest())
        f = self.dir / f"{h.hexdigest()}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))["answer"]
        if self.live is None:
            raise KeyError(f"not cached: {image_path}")
        self.calls += 1
        answer = self.live(image_path, prompt)
        f.write_text(
            json.dumps({"prompt": prompt, "revision": self.rev, "answer": answer}, ensure_ascii=False),
            encoding="utf-8",
        )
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
