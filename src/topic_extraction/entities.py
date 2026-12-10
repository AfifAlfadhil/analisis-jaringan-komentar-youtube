"""
entities.py
===========
Ekstraksi nama tokoh/kandidat dan partai dari teks komentar berbasis kamus gazetteer
eksternal (resources/entity_gazetteer.json) + regex batas kata (BAB III 3.9 Proposal).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, FrozenSet, List, Tuple

import config


def _load_gazetteer(path: Path) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], FrozenSet[str]]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    tokoh = {str(k): [str(a) for a in v] for k, v in data["tokoh"].items()}
    partai = {str(k): [str(a) for a in v] for k, v in data["partai"].items()}
    short_aliases = frozenset(str(a).strip().lower() for a in data.get("short_or_nickname_aliases", []))
    return tokoh, partai, short_aliases


def _compile(lex: Dict[str, List[str]]) -> Dict[str, re.Pattern]:
    """Satu regex per entitas; alias terpanjang dicoba dulu; batas kata = bukan huruf."""
    out = {}
    for name, aliases in lex.items():
        alts = sorted({a.strip().lower() for a in aliases if a.strip()}, key=len, reverse=True)
        body = "|".join(re.escape(a).replace(r"\ ", r"\s+") for a in alts)
        out[name] = re.compile(rf"(?<![a-z])(?:{body})(?![a-z])")
    return out


TOKOH, PARTAI, SHORT_OR_NICKNAME_ALIASES = _load_gazetteer(config.ENTITY_GAZETTEER_PATH)
PATTERNS = {"tokoh": _compile(TOKOH), "partai": _compile(PARTAI)}


def find_entity_matches(text: str, group: str = "tokoh") -> List[Tuple[str, str]]:
    """Kembalikan daftar (nama_kanonik, alias_tercocokkan) unik per entitas."""
    t = str(text).lower()
    matches: List[Tuple[str, str]] = []
    for name, pat in PATTERNS[group].items():
        m = pat.search(t)
        if m:
            matches.append((name, " ".join(m.group(0).split())))
    return matches
