"""Fast plain-text normalizer and ARPAbet phoneme ID frontend for Snickerdoodle (Apache 2.0 g2p_en)."""

from __future__ import annotations

import re

import nltk

from snickerdoodle.vocab import BOS_ID, EOS_ID, SP_ID, TOKEN_TO_ID, UNK_ID

_G2P = None

# Spoken letter names (guaranteed unambiguous ARPAbet for initialisms like ISBN, NPU, CPU, AI, USA)
_LETTER_PHONES: dict[str, list[str]] = {
    "a": ["EY1"], "b": ["B", "IY1"], "c": ["S", "IY1"], "d": ["D", "IY1"],
    "e": ["IY1"], "f": ["EH1", "F"], "g": ["JH", "IY1"], "h": ["EY1", "CH"],
    "i": ["AY1"], "j": ["JH", "EY1"], "k": ["K", "EY1"], "l": ["EH1", "L"],
    "m": ["EH1", "M"], "n": ["EH1", "N"], "o": ["OW1"], "p": ["P", "IY1"],
    "q": ["K", "Y", "UW1"], "r": ["AA1", "R"], "s": ["EH1", "S"], "t": ["T", "IY1"],
    "u": ["Y", "UW1"], "v": ["V", "IY1"], "w": ["D", "AH1", "B", "AH0", "L", "Y", "UW0"],
    "x": ["EH1", "K", "S"], "y": ["W", "AY1"], "z": ["Z", "IY1"],
}

# Unambiguous initialisms that should be spelled letter-by-letter even when written lowercase
_LOWERCASE_INITIALISMS: set[str] = {
    "isbn", "issn", "npu", "cpu", "gpu", "tpu", "api", "apis", "url", "urls",
    "uri", "pdf", "tts", "cli", "gui", "http", "https", "html", "css", "sql",
    "ssh", "usb", "vpn", "dns", "fps", "gps", "hdmi", "lcd", "led", "nfc",
    "ocr", "rgb", "sdk", "ssd", "ssn", "faq", "fyi", "diy", "atm", "fbi",
    "cia", "nsa", "ceo", "cfo", "cto", "ai", "ui", "ux", "wer", "rtf", "xdna",
    "qdq", "int8", "fp32", "fp16",
}

# Custom CMUdict overrides for domain words and pronounceable acronyms absent/mangled in CMUdict
_CUSTOM_LEXICON: dict[str, list[list[str]]] = {
    "snickerdoodle": [["S", "N", "IH1", "K", "ER0", "D", "UW2", "D", "AH0", "L"]],
    "snickerdoodles": [["S", "N", "IH1", "K", "ER0", "D", "UW2", "D", "AH0", "L", "Z"]],
    "json": [["JH", "EY1", "S", "AA2", "N"]],
    "onnx": [["AA1", "N", "IH0", "K", "S"]],
    "wifi": [["W", "AY1", "F", "AY2"]],
    "wav": [["W", "EY1", "V"]],
    "github": [["G", "IH1", "T", "HH", "AH2", "B"]],
    "kilohertz": [["K", "IH1", "L", "AH0", "HH", "ER2", "T", "S"]],
    "megahertz": [["M", "EH1", "G", "AH0", "HH", "ER2", "T", "S"]],
    "gigahertz": [["G", "IH1", "G", "AH0", "HH", "ER2", "T", "S"]],
    "megabytes": [["M", "EH1", "G", "AH0", "B", "AY2", "T", "S"]],
    "megabyte": [["M", "EH1", "G", "AH0", "B", "AY2", "T"]],
    "gigabytes": [["G", "IH1", "G", "AH0", "B", "AY2", "T", "S"]],
    "gigabyte": [["G", "IH1", "G", "AH0", "B", "AY2", "T"]],
    "terabytes": [["T", "EH1", "R", "AH0", "B", "AY2", "T", "S"]],
    "kilobytes": [["K", "IH1", "L", "AH0", "B", "AY2", "T", "S"]],
    "milliseconds": [["M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D", "Z"]],
    "millisecond": [["M", "IH1", "L", "IH0", "S", "EH2", "K", "AH0", "N", "D"]],
}

# Pre-populate lowercase initialisms into _CUSTOM_LEXICON with crisp letter-separated phones
for _acro in _LOWERCASE_INITIALISMS:
    if _acro in _CUSTOM_LEXICON:
        continue
    if _acro == "int8":
        _CUSTOM_LEXICON[_acro] = [["IH1", "N", "T", "<sp>", "EY1", "T"]]
    elif _acro == "fp32":
        _CUSTOM_LEXICON[_acro] = [["EH1", "F", "<sp>", "P", "IY1", "<sp>", "TH", "ER1", "T", "IY0", "<sp>", "T", "UW1"]]
    elif _acro == "fp16":
        _CUSTOM_LEXICON[_acro] = [["EH1", "F", "<sp>", "P", "IY1", "<sp>", "S", "IH0", "K", "S", "T", "IY1", "N"]]
    elif _acro.endswith("s") and _acro[:-1] in _LOWERCASE_INITIALISMS:
        _phones: list[str] = []
        for _i, _ch in enumerate(_acro[:-1]):
            if _i > 0:
                _phones.append("<sp>")
            _phones.extend(_LETTER_PHONES[_ch])
        _phones.append("Z")
        _CUSTOM_LEXICON[_acro] = [_phones]
    elif _acro.isalpha():
        _phones = []
        for _i, _ch in enumerate(_acro):
            if _i > 0:
                _phones.append("<sp>")
            _phones.extend(_LETTER_PHONES[_ch])
        _CUSTOM_LEXICON[_acro] = [_phones]

_DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_TEENS = [
    "ten", "eleven", "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_ORDINAL_ONES = {
    "one": "first", "two": "second", "three": "third", "four": "fourth", "five": "fifth",
    "six": "sixth", "seven": "seventh", "eight": "eighth", "nine": "ninth", "ten": "tenth",
    "eleven": "eleventh", "twelve": "twelfth", "thirteen": "thirteenth", "fourteen": "fourteenth",
    "fifteen": "fifteenth", "sixteen": "sixteenth", "seventeen": "seventeenth",
    "eighteen": "eighteenth", "nineteen": "nineteenth", "twenty": "twentieth",
    "thirty": "thirtieth", "forty": "fortieth", "fifty": "fiftieth", "sixty": "sixtieth",
    "seventy": "seventieth", "eighty": "eightieth", "ninety": "ninetieth",
    "hundred": "hundredth", "thousand": "thousandth", "million": "millionth",
}


def _int_to_words(n: int) -> str:
    """Convert non-negative integer to space-separated English words (no hyphens for g2p_en to mangle)."""
    if n < 0:
        return f"minus {_int_to_words(-n)}"
    if n < 10:
        return _DIGITS[n]
    if n < 20:
        return _TEENS[n - 10]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] if r == 0 else f"{_TENS[t]} {_DIGITS[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_DIGITS[h]} hundred" if r == 0 else f"{_DIGITS[h]} hundred {_int_to_words(r)}"
    for scale, name in ((1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand")):
        if n >= scale:
            q, r = divmod(n, scale)
            return f"{_int_to_words(q)} {name}" if r == 0 else f"{_int_to_words(q)} {name} {_int_to_words(r)}"
    return " ".join(_DIGITS[int(c)] for c in str(n))


def _digits_to_words(s: str) -> str:
    return " ".join(_DIGITS[int(c)] for c in s if c.isdigit())


def _year_to_words(y: int) -> str:
    if 2000 <= y <= 2009:
        return _int_to_words(y)
    hi, lo = divmod(y, 100)
    if lo == 0:
        return f"{_int_to_words(hi)} hundred"
    if lo < 10:
        return f"{_int_to_words(hi)} oh {_DIGITS[lo]}"
    return f"{_int_to_words(hi)} {_int_to_words(lo)}"


def _decimal_to_words(num_str: str) -> str:
    int_part, frac_part = num_str.split(".", 1)
    int_w = _int_to_words(int(int_part.replace(",", ""))) if int_part else "zero"
    frac_w = _digits_to_words(frac_part)
    return f"{int_w} point {frac_w}"


def _ordinal_to_words(n: int) -> str:
    words = _int_to_words(n).split()
    if words and words[-1] in _ORDINAL_ONES:
        words[-1] = _ORDINAL_ONES[words[-1]]
    elif words:
        words[-1] = words[-1] + "th"
    return " ".join(words)


def _expand_numbers_and_symbols(text: str) -> str:
    """Normalize ISBNs, phone/serial codes, times, money, decimals, units, ordinals, and numbers cleanly."""
    # 1. Hyphenated multi-group numeric codes (ISBNs, phone numbers, SSNs, serials):
    #    3+ digit groups (e.g. 978-0-8467-4871-9, 555-867-5309) -> digit-by-digit with comma pauses.
    def _repl_code(m: re.Match) -> str:
        groups = m.group(0).split("-")
        return ", ".join(_digits_to_words(g) for g in groups)

    text = re.sub(r"\b\d+(?:-\d+){2,}\b", _repl_code, text)

    # 2. Clock times (e.g. 9:30, 12:05, 9:00)
    def _repl_time(m: re.Match) -> str:
        h, mins = int(m.group(1)), int(m.group(2))
        if mins == 0:
            return f"{_int_to_words(h)} o'clock"
        if mins < 10:
            return f"{_int_to_words(h)} oh {_DIGITS[mins]}"
        return f"{_int_to_words(h)} {_int_to_words(mins)}"

    text = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", _repl_time, text)

    # 3. Dollar amounts ($12.50, $100)
    def _repl_money(m: re.Match) -> str:
        dollars = int(m.group(1).replace(",", ""))
        cents = m.group(2)
        d_word = "dollar" if dollars == 1 else "dollars"
        if cents is not None:
            c_val = int(cents)
            if c_val == 0:
                return f"{_int_to_words(dollars)} {d_word}"
            c_word = "cent" if c_val == 1 else "cents"
            return f"{_int_to_words(dollars)} {d_word} and {_int_to_words(c_val)} {c_word}"
        return f"{_int_to_words(dollars)} {d_word}"

    text = re.sub(r"\$(\d{1,3}(?:,\d{3})*|\d+)(?:\.(\d{2}))?\b", _repl_money, text)

    # 4. Percentages (7.4%, 100%)
    def _repl_pct(m: re.Match) -> str:
        s = m.group(1)
        return f"{_decimal_to_words(s) if '.' in s else _int_to_words(int(s.replace(',', '')))} percent"

    text = re.sub(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)%", _repl_pct, text)

    # 5. Numeric units (24 kHz, 28.81 MiB, 500 ms, 7.4x, 16 GB, 25.59M)
    _unit_map = {
        "khz": "kilohertz", "mhz": "megahertz", "ghz": "gigahertz", "hz": "hertz",
        "ms": "milliseconds", "mib": "megabytes", "mb": "megabytes",
        "gib": "gigabytes", "gb": "gigabytes", "tb": "terabytes", "kb": "kilobytes",
        "db": "decibels",
    }

    def _repl_unit(m: re.Match) -> str:
        num_s, unit_s = m.group(1), m.group(2)
        num_w = _decimal_to_words(num_s) if "." in num_s else _int_to_words(int(num_s.replace(",", "")))
        ul = unit_s.lower()
        if ul in _unit_map:
            return f"{num_w} {_unit_map[ul]}"
        if unit_s in ("M", "B", "K"):
            scale = {"M": "million", "B": "billion", "K": "thousand"}[unit_s]
            return f"{num_w} {scale}"
        if ul in ("x", "×"):
            return f"{num_w} times"
        return f"{num_w} {unit_s}"

    text = re.sub(
        r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(kHz|MHz|GHz|Hz|ms|MiB|GiB|MB|GB|TB|KB|dB)(?=\b|[^\w]|$)",
        _repl_unit,
        text,
    )
    text = re.sub(
        r"\b(\d+(?:,\d{3})*(?:\.\d+)?)(M|B|K|x|×)(?=\b|[^\w]|$)",
        _repl_unit,
        text,
    )

    # 6. Two-group numeric ranges (e.g. 5-10, 2024-2026) vs 2-group leading-zero/4+ digit codes (012-3456)
    def _repl_pair(m: re.Match) -> str:
        a, b = m.group(1), m.group(2)
        if (a.startswith("0") and len(a) > 1) or (b.startswith("0") and len(b) > 1) or len(a) >= 5 or len(b) >= 5:
            return f"{_digits_to_words(a)}, {_digits_to_words(b)}"
        ai, bi = int(a), int(b)
        aw = _year_to_words(ai) if 1900 <= ai <= 2099 else _int_to_words(ai)
        bw = _year_to_words(bi) if 1900 <= bi <= 2099 else _int_to_words(bi)
        return f"{aw} to {bw}"

    text = re.sub(r"\b(\d+)-(\d+)\b", _repl_pair, text)

    # 7. Ordinals (1st, 2nd, 3rd, 21st)
    text = re.sub(
        r"\b(\d+)(?:st|nd|rd|th)\b",
        lambda m: _ordinal_to_words(int(m.group(1))),
        text,
        flags=re.IGNORECASE,
    )

    # 8. Decimals (25.59, 0.75)
    text = re.sub(r"\b(\d+(?:,\d{3})*\.\d+)\b", lambda m: _decimal_to_words(m.group(1)), text)

    # 9. Standalone integers (preserve leading-zero codes and 6+ digit IDs digit-by-digit; natural years for 1900-2099)
    def _repl_int(m: re.Match) -> str:
        s = m.group(0)
        if "," in s:
            return _int_to_words(int(s.replace(",", "")))
        if (s.startswith("0") and len(s) > 1) or len(s) >= 6:
            return _digits_to_words(s)
        val = int(s)
        if len(s) == 4 and 1900 <= val <= 2099:
            return _year_to_words(val)
        return _int_to_words(val)

    text = re.sub(r"\b\d{1,3}(?:,\d{3})+\b|\b\d+\b", _repl_int, text)
    return text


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


def spell_word_phones(word: str) -> list[str]:
    """Return letter-by-letter ARPAbet phones separated by light `<sp>` breaks for initialisms."""
    out: list[str] = []
    for ch in word.lower():
        if ch in _LETTER_PHONES:
            if out:
                out.append("<sp>")
            out.extend(_LETTER_PHONES[ch])
    return out


def lookup_custom_phones(word: str) -> list[str] | None:
    """Resolve custom lexicon entries or unknown ALL-CAPS initialisms (e.g. 'ISBN', 'XDNA', 'NPU')."""
    low = word.lower()
    if low in _CUSTOM_LEXICON:
        return list(_CUSTOM_LEXICON[low][0])
    # Spell out unknown 2-5 letter ALL-CAPS initialisms not in CMUdict (leaves shouted words like WAIT/STOP alone)
    if word.isupper() and word.isalpha() and 2 <= len(word) <= 5:
        g2p = get_g2p()
        cmu = getattr(g2p, "cmu", {})
        if low not in cmu:
            return spell_word_phones(word)
    return None


def normalize_plain_text(text: str) -> str:
    """Clean plain text while preserving natural expressive punctuation (..., !, ?, —)."""
    text = text.strip()
    text = text.replace("—", " - ").replace("–", " - ").replace("…", "...")
    text = text.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    text = _expand_numbers_and_symbols(text)
    text = re.sub(r"\s+", " ", text)
    return text


def text_to_tokens(text: str) -> list[str]:
    """Convert plain English text (no markup) into ARPAbet + punctuation tokens."""
    g2p = get_g2p()
    clean = normalize_plain_text(text)
    # Tokenize word-by-word so custom lexicon & ALL-CAPS initialisms work consistently with voice_layer
    pieces = re.findall(r"[A-Za-z0-9']+|[^\sA-Za-z0-9']+", clean)
    tokens = ["<bos>"]
    for piece in pieces:
        if re.match(r"^[A-Za-z0-9']+$", piece):
            if len(tokens) > 1 and tokens[-1] not in ("<sp>", "<bos>"):
                tokens.append("<sp>")
            custom = lookup_custom_phones(piece)
            w_toks = custom if custom is not None else [t for t in g2p(piece) if t in TOKEN_TO_ID and t != "<sp>"]
            tokens.extend(w_toks)
        else:
            for ch in piece:
                if ch in TOKEN_TO_ID:
                    if tokens[-1] not in ("<sp>", "<bos>"):
                        tokens.append("<sp>")
                    tokens.append(ch)
                elif ch in ("(", ")", "[", "]"):
                    if tokens[-1] not in ("<sp>", "<bos>"):
                        tokens.append("<sp>")
                    tokens.append(",")
    tokens.append("<eos>")
    return tokens


def text_to_ids(text: str) -> list[int]:
    return [TOKEN_TO_ID.get(tok, UNK_ID) for tok in text_to_tokens(text)]


if __name__ == "__main__":
    for sample in [
        "the isbn is 978-0-8467-4871-9",
        "Wait, seriously? It runs at 7.4x on an AMD XDNA 2 NPU in 28.81 MiB!",
        "Call 555-867-5309 at 9:30 for $12.50 (21st order).",
    ]:
        print("Input: ", sample)
        print("Norm:  ", normalize_plain_text(sample))
        print("Tokens:", " ".join(text_to_tokens(sample)))
        print()
