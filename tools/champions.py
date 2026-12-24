#!/usr/bin/env python3
"""Freeze the live HEIST crews into web/champions/heist.json, so the page works with no
training server (a fresh clone, plain static hosting): it falls back to this file.

    python3 tools/champions.py [--server http://127.0.0.1:8642]
"""
import argparse
import json
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--server", default="http://127.0.0.1:8642")
a = ap.parse_args()
with urllib.request.urlopen(f"{a.server}/api/heist?max=300") as r:
    h = json.load(r)
h["mps"] = 0  # frozen, not live
h["snapshots"] = []
h["bundled"] = True
out = Path(__file__).resolve().parent.parent / "web" / "champions" / "heist.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(h, separators=(",", ":")))
print(f"{out}: gen {h['latest']}, {len(h['lineages'])} crews, {out.stat().st_size // 1024} KB")
