"""Local labeling tool for the evaluation frames. Everything stays on this computer.

    .venv/bin/python tools/label.py           the 75 original frames, saved in labels/
    .venv/bin/python tools/label.py --test    the 30 fresh test frames, saved in labels_test/

Then open http://localhost:8765
"""

import argparse
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from plancheck.run_policy import THRESHOLD_CLIPS, eval_frames, load_clip, test_frames  # noqa: E402

PORT, LABELS, FRAMES = 8765, ROOT / "labels", ROOT / "runs/label_frames"
NAME = re.compile(r"[0-9a-f]{8}_\d{3}")
SAVING = threading.Lock()
REVIEW = ROOT / "runs/label_review.json"  # {frame: what to touch up}


def extract(fresh=False):
    for clip in sorted(p for p in (ROOT.parent / "FlowPilot-main/mini_data").iterdir() if p.is_dir()):
        if fresh and clip.name[:8] in THRESHOLD_CLIPS:
            continue
        if len(list(FRAMES.glob(f"{clip.name[:8]}_*.png"))) == (10 if fresh else 15):
            continue
        frames = load_clip(clip)["frames"]
        FRAMES.mkdir(parents=True, exist_ok=True)
        for t in test_frames(len(frames)) if fresh else eval_frames(len(frames), 15):
            cv2.imwrite(str(FRAMES / f"{clip.name[:8]}_{t:03d}.png"), frames[t][..., ::-1])


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, kind="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        name = Path(path).stem
        if path == "/":
            self.reply((ROOT / "tools/label.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/list":
            out, notes = [], json.loads(REVIEW.read_text()) if REVIEW.exists() else {}
            for f in sorted(FRAMES.glob("*.png")):
                saved = LABELS / f"{f.stem}.json"
                out.append({"name": f.stem, "note": notes.get(f.stem, ""), **(json.loads(saved.read_text()) if saved.exists() else {"done": False, "polygons": []})})
            self.reply(json.dumps(out).encode())
        elif path.startswith("/frame/") and NAME.fullmatch(name) and (FRAMES / f"{name}.png").exists():
            self.reply((FRAMES / f"{name}.png").read_bytes(), "image/png")
        else:
            self.reply(b"{}", code=404)

    def do_POST(self):
        name = Path(self.path).stem
        # JSON only: a page on another site can't send that here without permission.
        if not NAME.fullmatch(name) or self.headers.get("Content-Type") != "application/json":
            return self.reply(b"{}", code=400)
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with SAVING:
            LABELS.mkdir(exist_ok=True)
            tmp = LABELS / f".{name}.tmp"
            tmp.write_text(json.dumps({"done": bool(data["done"]), "reviewed": bool(data.get("reviewed")), "polygons": data["polygons"]}))
            tmp.replace(LABELS / f"{name}.json")
        self.reply(b'{"ok": true}')

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="the fresh test frames")
    fresh = ap.parse_args().test
    if fresh:  # separate folders, so the original labels can't be touched
        LABELS, FRAMES, REVIEW = ROOT / "labels_test", ROOT / "runs/test_frames", ROOT / "runs/test_review.json"
    extract(fresh)
    print(f"Labeling tool: http://localhost:{PORT}  (Ctrl+C to stop; labels save by themselves)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
