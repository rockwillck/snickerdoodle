"""Expressive ARPAbet phoneme + internal paralinguistic vocabulary for Snickerdoodle.

User input is ALWAYS pure plain English text (no markup required).
PARALINGUISTIC_TOKENS are purely internal tokens inserted automatically by Graph 1 (MicroDirector).
"""

from __future__ import annotations

SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<sp>",  # word boundary space
]

# Purely internal paralinguistic & timing tokens (automatically predicted by Graph 1)
PARALINGUISTIC_TOKENS = [
    "<breath>",
    "<inhale>",
    "<exhale>",
    "<chuckle>",
    "<laugh>",
    "<giggle>",
    "<sigh>",
    "<gasp>",
    "<cough>",
    "<throat_clear>",
    "<hesitate>",
    "<stutter_brk>",
    "<p:100>",
    "<p:250>",
    "<p:500>",
    "<p:900>",
]

# Full CMU ARPAbet phoneme set with lexical stress (0/1/2) for natural English prosody
ARPABET_PHONEMES = [
    "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2",
    "AO0", "AO1", "AO2", "AW0", "AW1", "AW2", "AY0", "AY1", "AY2",
    "B", "CH", "D", "DH",
    "EH0", "EH1", "EH2", "ER0", "ER1", "ER2", "EY0", "EY1", "EY2",
    "F", "G", "HH",
    "IH0", "IH1", "IH2", "IY0", "IY1", "IY2",
    "JH", "K", "L", "M", "N", "NG",
    "OW0", "OW1", "OW2", "OY0", "OY1", "OY2",
    "P", "R", "S", "SH", "T", "TH",
    "UH0", "UH1", "UH2", "UW0", "UW1", "UW2",
    "V", "W", "Y", "Z", "ZH",
]

# Punctuation carries huge natural prosody/pause cues directly from plain text
PUNCTUATION = [".", ",", "!", "?", ";", ":", "-", "'", '"']

EMOTIONS = [
    "neutral",
    "happy",
    "excited",
    "amused",
    "thinking",
    "serious",
    "whisper",
    "shout",
    "empathetic",
    "sarcastic",
]

VOCAB: list[str] = SPECIAL_TOKENS + PARALINGUISTIC_TOKENS + ARPABET_PHONEMES + PUNCTUATION
TOKEN_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(VOCAB)}
ID_TO_TOKEN: dict[int, str] = {i: tok for i, tok in enumerate(VOCAB)}
EMOTION_TO_ID: dict[str, int] = {e: i for i, e in enumerate(EMOTIONS)}

PAD_ID = TOKEN_TO_ID["<pad>"]
BOS_ID = TOKEN_TO_ID["<bos>"]
EOS_ID = TOKEN_TO_ID["<eos>"]
UNK_ID = TOKEN_TO_ID["<unk>"]
SP_ID = TOKEN_TO_ID["<sp>"]
