"""Build ``docs/atlas.html``: a single self-contained, offline interactive explorer.

Reads ``results/analysis.json`` (from ``scripts/user_analysis.py``). The page embeds only aggregated
numbers, cluster names, generic keywords and 2-D coordinates: **no message text**.

    python scripts/build_atlas.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EMO_ES = {"admiration": "admiración", "amusement": "diversión", "anger": "enfado", "annoyance": "fastidio",
          "approval": "aprobación", "caring": "cuidado", "confusion": "confusión", "curiosity": "curiosidad",
          "desire": "deseo", "disappointment": "decepción", "disapproval": "desaprobación", "disgust": "asco",
          "embarrassment": "vergüenza", "excitement": "entusiasmo", "fear": "miedo", "gratitude": "gratitud",
          "grief": "duelo", "joy": "alegría", "love": "amor", "nervousness": "nerviosismo", "optimism": "optimismo",
          "pride": "orgullo", "realization": "comprensión", "relief": "alivio", "remorse": "remordimiento",
          "sadness": "tristeza", "surprise": "sorpresa", "neutral": "neutral"}
# Generic function words / chat noise that say nothing about a cluster, and emoji-description words.
GENERIC = {"más", "así", "ahora", "hacer", "cosas", "hace", "siempre", "también", "está", "años", "día", "vida",
           "creo", "verdad", "igual", "mejor", "bueno", "claro", "mano", "tono", "piel", "grupo", "hashtag", "mía"}


def clean_keywords(kws, n=6):
    out = []
    for w in kws:
        parts = w.split()
        if any(p in GENERIC for p in parts) or (len(parts) == 2 and parts[0] == parts[1]):
            continue
        if any(w in o.split() or o in w.split() for o in out):
            continue
        out.append(w)
        if len(out) == n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="results/analysis.json")
    ap.add_argument("--discovery", default="results/discovery.json")
    ap.add_argument("--names", default="docs/discovery_names.json")
    ap.add_argument("--out", default="docs/atlas.html")
    a = ap.parse_args()
    data = json.loads(Path(a.analysis).read_text(encoding="utf-8"))
    for c in data["clusters"]:
        c["kw"] = clean_keywords(c.pop("keywords"))
        c["emo"] = [EMO_ES.get(e, e) for e in c.pop("emotions_high")][:3]
        c.pop("emotions_low", None)
    disc_path = Path(a.discovery)
    disc = json.loads(disc_path.read_text(encoding="utf-8"))
    disc["names"] = json.loads(Path(a.names).read_text(encoding="utf-8"))
    for tp in disc["topics"]:
        tp["keywords"] = tp["keywords"][:8]
    data["disc"] = disc
    tpl = Path(__file__).with_name("atlas_template.html").read_text(encoding="utf-8")
    html = tpl.replace("/*__DATA__*/", "const DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(html, encoding="utf-8")
    print(f"wrote {a.out} ({len(html) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
