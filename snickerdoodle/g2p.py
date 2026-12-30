"""Fast plain-text to ARPAbet phoneme ID frontend for Snickerdoodle (Apache 2.0 g2p_en)."""

from __future__ import annotations

import re

import nltk

from snickerdoodle.vocab import BOS_ID, EOS_ID, SP_ID, TOKEN_TO_ID, UNK_ID

_G2P = None

# Custom CMUdict overrides for words absent from CMUdict (prevents OOV mispronunciations)
_CUSTOM_LEXICON: dict[str, list[list[str]]] = {
    "snickerdoodle": [["S", "N", "IH1", "K", "ER0", "D", "UW2", "D", "AH0", "L"]],
    "snickerdoodles": [["S", "N", "IH1", "K", "ER0", "D", "UW2", "D", "AH0", "L", "Z"]],
}


def _ensure_nltk():
    for pkg, path in [
        ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
        ("cmudict", "corpora/cmudict"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


def get_g2p():
    global _G2P
    if _G2P is None:
        _ensure_nltk()
        from g2p_en import G2p

        _G2P = G2p()
        if hasattr(_G2P, "cmu") and isinstance(_G2P.cmu, dict):
            _G2P.cmu.update(_CUSTOM_LEXICON)
    return _G2P


def normalize_plain_text(text: str) -> str:
    """Clean plain text while preserving natural expressive punctuation (..., !, ?, —)."""
    text = text.strip()
    text = text.replace("—", " - ").replace("–", " - ").replace("…", "...")
    text = text.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    text = re.sub(r"\s+", " ", text)
    return text


def text_to_tokens(text: str) -> list[str]:
    """Convert plain English text (no markup) into ARPAbet + punctuation tokens."""
    g2p = get_g2p()
    clean = normalize_plain_text(text)
    raw = g2p(clean)
    tokens = ["<bos>"]
    for tok in raw:
        if tok == " ":
            if tokens[-1] != "<sp>":
                tokens.append("<sp>")
        elif tok in TOKEN_TO_ID:
            tokens.append(tok)
        elif tok.strip():
            # Map rare punctuation gracefully
            if tok in ("(", ")", "[", "]"):
                tokens.append(",")
    tokens.append("<eos>")
    return tokens


def text_to_ids(text: str) -> list[int]:
    return [TOKEN_TO_ID.get(tok, UNK_ID) for tok in text_to_tokens(text)]


if __name__ == "__main__":
    sample = "Wait, seriously? I didn't think you actually pulled that off!"
    toks = text_to_tokens(sample)
    ids = text_to_ids(sample)
    print(f"Input:  {sample}")
    print(f"Tokens ({len(toks)}): {' '.join(toks)}")
    print(f"IDs:    {ids[:20]} ...")
