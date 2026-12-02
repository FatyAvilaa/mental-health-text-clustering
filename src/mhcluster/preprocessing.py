"""Corpus loading, text cleaning, sentence segmentation and leakage-free splitting.

The raw corpus is a folder tree ``corpus/<label>/<subset>/subject<ID>.json`` where every file
is a list of ``{"id_message", "message", "date"}`` records.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

MIN_LEN = 6            # minimum length of a final sentence
SEG_THRESHOLD = 400    # only messages longer than this are split into sentences

# Spoken-form "emojis" found in the corpus ("cara llorando de risa", "corazon", ...).
EMOJI_KEYS = frozenset({
    "cara", "carita", "emoji", "llorando", "sonriendo", "risa", "risas", "riendo",
    "corazon", "corazón", "beso", "besitos", "aplausos", "aplauso",
    "manos", "mano", "pulgar", "fuego", "triste", "feliz", "ojos", "lagrimas", "lágrimas",
    "sonrisa",
})

_URL_RE = re.compile(r"http\S+|www\.\S+", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
_REPEAT_RE = re.compile(r"(.)\1{2,}")
_SENT_SPLIT_RE = re.compile(r"(?<=[\.\?\!¡¿])\s+(?=[A-ZÁÉÍÓÚÜÑ0-9<])")
_TOKEN_RE = re.compile(r"[a-zA-ZáéíóúüñÁÉÍÓÚÜ]+")
_DISALLOWED_RE = re.compile(r"[^0-9a-zA-ZáéíóúüÁÉÍÓÚÜñÑ¿¡().,!?;:\-\s<>]")


# --------------------------------------------------------------------------- loading
def load_corpus(root: str | Path) -> pd.DataFrame:
    """Read every ``*.json`` under ``root`` into one DataFrame.

    Columns: ``label`` (disorder), ``subset`` (Train/Trial/Test), ``subject``,
    ``id_message``, ``date``, ``message``.
    """
    root = Path(root)
    rows = []
    for fp in sorted(root.rglob("subject*.json")):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, list):
            continue
        rel = fp.relative_to(root).parts
        label = rel[0] if len(rel) > 1 else None
        subset = rel[1] if len(rel) > 2 else None
        for item in data:
            if isinstance(item, dict) and "message" in item:
                rows.append({
                    "label": label, "subset": subset, "subject": fp.stem,
                    "id_message": item.get("id_message"), "date": item.get("date"),
                    "message": item.get("message", ""),
                })
    return pd.DataFrame(rows, columns=["label", "subset", "subject", "id_message", "date", "message"])


def load_gold(root: str | Path) -> pd.DataFrame:
    """Per-user ground truth: ``root/<label>/<subset>/Gold/gold_a.txt`` (case=1 / control=0) and
    ``gold_b.txt`` (a 0..1 severity / confidence score). Columns: label, subset, subject, case, severity."""
    root = Path(root)
    frames = []
    for ga in sorted(root.glob("*/*/Gold/gold_a.txt")):
        a = pd.read_csv(ga).rename(columns={"Subject": "subject", "label": "case"})
        gb = ga.with_name("gold_b.txt")
        if gb.exists():
            a = a.merge(pd.read_csv(gb).rename(columns={"Subject": "subject", "label": "severity"}),
                        on="subject", how="left")
        else:
            a["severity"] = np.nan
        a["label"], a["subset"] = ga.parts[-4], ga.parts[-3]
        frames.append(a[["label", "subset", "subject", "case", "severity"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["label", "subset", "subject", "case", "severity"])


def attach_gold(df: pd.DataFrame, root: str | Path) -> pd.DataFrame:
    """Add ``case`` / ``severity`` to a frame with label, subset and subject columns."""
    return df.merge(load_gold(root), on=["label", "subset", "subject"], how="left")


# --------------------------------------------------------------------------- emoji phrases
def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def _ngrams(tokens: list[str], n: int) -> list[str]:
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def emoji_tag(phrase: str) -> str:
    """Map a textual emoji phrase to a coarse ``<emoji_*>`` tag."""
    rules = [
        (("llorando", "triste", "lagrimas", "lágrimas"), "<emoji_triste>"),
        (("sonriendo", "sonrisa", "feliz", "risa", "risas", "riendo"), "<emoji_feliz>"),
        (("corazon", "corazón"), "<emoji_corazon>"),
        (("beso", "besitos"), "<emoji_beso>"),
        (("aplauso", "aplausos"), "<emoji_aplauso>"),
        (("manos", "mano", "pulgar"), "<emoji_mano>"),
        (("fuego",), "<emoji_fuego>"),
        (("ojos",), "<emoji_ojos>"),
        (("cara", "carita", "emoji"), "<emoji_cara>"),
    ]
    for keys, tag in rules:
        if any(k in phrase for k in keys):
            return tag
    return "<emoji>"


def build_emoji_map(messages, min_count: int = 1, max_n: int = 5) -> dict[str, str]:
    """Mine 2..``max_n``-grams that contain an emoji keyword and map each to a tag."""
    counters = {n: Counter() for n in range(2, max_n + 1)}
    for txt in messages:
        toks = _tokenize(txt)
        for n, counter in counters.items():
            if len(toks) >= n:
                counter.update(_ngrams(toks, n))
    selected = {}
    for counter in counters.values():
        for gram, c in counter.items():
            if c >= min_count and any(k in gram for k in EMOJI_KEYS):
                selected[gram] = c
    return {p: emoji_tag(p) for p in selected}


def _compile_emoji_pattern(keys):
    keys = sorted(keys, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(map(re.escape, keys)) + r")\b", flags=re.IGNORECASE)


def _replace_emoji_phrases(text: str, emoji_map: dict[str, str], max_n: int = 5) -> str:
    """Replace known emoji phrases, building the regex only from phrases present in ``text``.

    Equivalent to one giant alternation over the whole map (a match needs its phrase to be
    among the message's own n-grams) but orders of magnitude faster on a large map.
    """
    toks = _tokenize(text)
    cands = {g for n in range(2, max_n + 1) for g in _ngrams(toks, n) if g in emoji_map}
    if not cands:
        return text
    return _compile_emoji_pattern(cands).sub(lambda m: emoji_map.get(m.group(1).lower(), "<emoji>"), text)


# --------------------------------------------------------------------------- cleaning
def fix_double_encoding(text: str) -> str:
    """Repair mojibake such as ``olÃ©`` -> ``olé``; return the input if it is not applicable."""
    try:
        return text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def clean_text(text: str, emoji_map: dict[str, str] | None = None, fix_encoding: bool = True) -> str:
    """Normalise one message: encoding, emoji phrases, URLs, @mentions, letter repetitions."""
    t = str(text)
    if fix_encoding and ("Ã" in t or "Â" in t):
        t = fix_double_encoding(t)
    if emoji_map:
        t = _replace_emoji_phrases(t, emoji_map)
    t = _URL_RE.sub("", t)
    t = _MENTION_RE.sub("", t)
    t = _REPEAT_RE.sub(r"\1\1", t)
    t = _DISALLOWED_RE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def segment_if_long(text: str, threshold: int = SEG_THRESHOLD, min_len: int = MIN_LEN) -> list[str]:
    """Split long messages into sentences; short ones are returned unchanged."""
    if len(text) <= threshold:
        return [text]
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(text) if len(p.strip()) > min_len]
    return parts or [text]


def clean_corpus(df_raw: pd.DataFrame, min_len: int = MIN_LEN, seg_threshold: int = SEG_THRESHOLD,
                 min_emoji_count: int = 1) -> pd.DataFrame:
    """Clean, segment and de-duplicate a raw corpus (output of :func:`load_corpus`)."""
    emoji_map = build_emoji_map(df_raw["message"].astype(str), min_count=min_emoji_count)
    keep = [c for c in ("label", "subset", "subject", "id_message", "date", "case", "severity")
            if c in df_raw.columns]
    rows = []
    for rec in df_raw.to_dict("records"):
        cleaned = clean_text(rec["message"], emoji_map)
        for sent in segment_if_long(cleaned, seg_threshold, min_len):
            if len(sent) >= min_len:
                rows.append({**{c: rec[c] for c in keep}, "text": sent})
    return pd.DataFrame(rows).drop_duplicates(subset=["text"]).reset_index(drop=True)


# --------------------------------------------------------------------------- splitting
def group_split(df: pd.DataFrame, group_col: str = "id_message", label_col: str = "label",
                test_size: float = 0.2, seed: int = 42) -> pd.DataFrame:
    """Add a ``split`` column ("train"/"test") so a group never spans both splits.

    The split is stratified by ``label_col`` whenever every class has at least two groups.
    """
    from sklearn.model_selection import train_test_split

    out = df.copy()
    if group_col not in out.columns or out[group_col].isna().all():
        out[group_col] = out.index.astype(str)
    groups = out.groupby(group_col, dropna=False).agg(label=(label_col, "first")).reset_index()
    counts = groups["label"].value_counts()
    stratify = groups["label"].values if (counts.min() >= 2 and counts.size > 1) else None
    _, test_groups = train_test_split(groups[group_col].values, test_size=test_size,
                                      random_state=seed, shuffle=True, stratify=stratify)
    out["split"] = np.where(out[group_col].isin(set(test_groups)), "test", "train")
    return out
