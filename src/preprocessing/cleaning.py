"""Text preparation for network, topic modeling, entity extraction, and sentiment analysis."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, FrozenSet

import pandas as pd

import config
from src.network_analysis.network import prepare_accounts

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"[@#][\w-]+", re.UNICODE)
# ASCII alphanumeric + underscore agar text_light & keep_sentiment 100% identik dengan tahap sentimen.
NON_ALNUM_RE = re.compile(r"[^a-z0-9_\s]")
SPACE_RE = re.compile(r"\s+")
PURE_NUMBER_RE = re.compile(r"^\d+$")
# Normalisasi huruf berulang >=3x khusus jalur topik (mis. "yesssss" -> "yes", "noooo" -> "no").
ELONGATED_RE = re.compile(r"(.)\1{2,}")


def _load_slang_map(path: Path) -> Dict[str, str]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {str(k).strip().lower(): str(v).strip().lower() for k, v in data.items() if str(k).strip()}


def _load_stopwords(path: Path) -> FrozenSet[str]:
    words = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            word = line.strip().lower()
            if word and not word.startswith("#"):
                words.append(word)
    return frozenset(words)


SLANG_MAP: Dict[str, str] = _load_slang_map(config.SLANG_MAP_PATH)
TOPIC_STOPWORDS: FrozenSet[str] = _load_stopwords(config.STOPWORDS_PATH)


def normalize_text(value: object) -> str:
    """Normalisasi dasar: Unicode NFKC, huruf kecil, hapus URL & @mention/#tagar."""
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text)
    return text.strip()


def make_text_light(value: object) -> str:
    """Jalur Data Teks Ringan (Tabel 3.1): bersih dari URL/mention/tanda baca, tanpa hapus stopword."""
    text = normalize_text(value)
    text = NON_ALNUM_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text)
    return text.strip()


def make_text_topic(text_light: str) -> str:
    """Jalur Data Teks Topik (Tabel 3.1): normalisasi huruf berulang & slang + seleksi token informatif."""
    tokens = []
    for raw_tok in str(text_light or "").split():
        norm_tok = ELONGATED_RE.sub(r"\1", raw_tok)
        mapped = SLANG_MAP.get(norm_tok, norm_tok)
        for tok in mapped.split():
            tok = ELONGATED_RE.sub(r"\1", tok)
            if len(tok) < 2:
                continue
            if PURE_NUMBER_RE.match(tok) and tok not in config.KEEP_NUMERIC_TOKENS:
                continue
            if tok in TOPIC_STOPWORDS:
                continue
            tokens.append(tok)
    return " ".join(tokens)


def clean_comments(input_path: Path, output_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    comments, _ = prepare_accounts(raw)
    comments["text_light"] = comments["text"].map(make_text_light)
    comments["text_full"] = comments["text_light"].map(make_text_topic)
    token_count_light = comments["text_light"].str.split().str.len().fillna(0)
    unique_token_count_topic = comments["text_full"].str.split().map(
        lambda xs: len(set(xs)) if isinstance(xs, list) else 0
    )
    comments["keep_sentiment"] = (
        comments["text_light"].ne("")
        & token_count_light.ge(config.PREPROCESSING_MIN_TOKENS_SENTIMENT)
    )
    comments["keep_topic"] = (
        comments["text_light"].ne("")
        & token_count_light.ge(config.PREPROCESSING_MIN_TOKENS_TOPIC)
        & unique_token_count_topic.ge(config.PREPROCESSING_MIN_UNIQUE_TOKENS_TOPIC)
    )
    comments["mentions"] = comments["text"].str.findall(r"[@#][\w-]+").str.join(";")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    comments.to_csv(output_path, index=False, encoding="utf-8-sig")
    return comments
