"""Build a JSONL video list (input of `bgom extract`) from a folder of videos or Kubric clip dirs."""
from __future__ import annotations

import glob
import json
import os


def make_video_list(root: str, out: str, pattern: str = "*.mp4", kubric: bool = False) -> int:
    """kubric=True: every sub-directory holding an events.json is one clip (id/meta from events.json)."""
    recs = []
    if kubric:
        for ev in sorted(glob.glob(os.path.join(root, "**", "events.json"), recursive=True)):
            d = os.path.dirname(ev)
            with open(ev) as f:
                meta = json.load(f).get("meta", {})
            recs.append({"id": meta.get("clip_id", os.path.basename(d)), "path": d, "meta": meta})
    else:
        for v in sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True)):
            recs.append({"id": os.path.splitext(os.path.basename(v))[0], "path": v, "meta": {}})
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"{len(recs)} videos -> {out}")
    return len(recs)
