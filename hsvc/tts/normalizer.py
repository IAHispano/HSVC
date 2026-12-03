"""Zero-dependency multilingual TTS text normalizer for numbers, units, currencies, symbols & abbreviations.

Prevents raw digits, decimals (``3.14``), times (``10:30``), currencies (``$12.50``), units
(``48 kHz``, ``-20 dB``), percentages (``50%``), symbols (``&``, ``+``, ``@``), and abbreviations
(``Dr.``, ``Sr.``, ``etc.``) from being split on punctuation or mispronounced.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Tuple

# ---------------------------------------------------------------------------
# English integer -> words (0 .. 999,999,999,999)
# ---------------------------------------------------------------------------
_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_EN_ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
    11: "eleventh", 12: "twelfth", 13: "thirteenth", 20: "twentieth",
    30: "thirtieth", 40: "fortieth", 50: "fiftieth", 60: "sixtieth",
    70: "seventieth", 80: "eightieth", 90: "ninetieth",
}


def _int_to_en(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_en(-n)
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _EN_TENS[t] if r == 0 else f"{_EN_TENS[t]} {_EN_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_EN_ONES[h]} hundred" if r == 0 else f"{_EN_ONES[h]} hundred {_int_to_en(r)}"
    for scale, name in ((1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand")):
        if n >= scale:
            q, r = divmod(n, scale)
            return f"{_int_to_en(q)} {name}" if r == 0 else f"{_int_to_en(q)} {name} {_int_to_en(r)}"
    return " ".join(_EN_ONES[int(d)] for d in str(n))


def _ordinal_to_en(n: int) -> str:
    if n in _EN_ORDINALS:
        return _EN_ORDINALS[n]
    if n < 20:
        return _int_to_en(n) + "th"
    if n < 100:
        t, r = divmod(n, 10)
        if r == 0:
            return _EN_ORDINALS.get(n, _EN_TENS[t] + "th")
        return f"{_EN_TENS[t]} {_ordinal_to_en(r)}"
    base = _int_to_en(n)
    if base.endswith("y"):
        return base[:-1] + "ieth"
    return base + "th"


# ---------------------------------------------------------------------------
# Spanish integer -> words (0 .. 999,999,999,999)
# ---------------------------------------------------------------------------
_ES_ONES = (
    "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
    "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete",
    "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés",
    "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve",
)
_ES_TENS = ("", "", "veinte", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa")
_ES_HUNDREDS = (
    "", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos",
    "seiscientos", "setecientos", "ochocientos", "novecientos",
)


def _int_to_es(n: int) -> str:
    if n < 0:
        return "menos " + _int_to_es(-n)
    if n < 30:
        return _ES_ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _ES_TENS[t] if r == 0 else f"{_ES_TENS[t]} y {_ES_ONES[r]}"
    if n == 100:
        return "cien"
    if n < 1000:
        h, r = divmod(n, 100)
        return _ES_HUNDREDS[h] if r == 0 else f"{_ES_HUNDREDS[h]} {_int_to_es(r)}"
    if n < 1_000_000:
        q, r = divmod(n, 1000)
        prefix = "mil" if q == 1 else f"{_int_to_es(q)} mil"
        prefix = prefix.replace("uno mil", "un mil")
        return prefix if r == 0 else f"{prefix} {_int_to_es(r)}"
    if n < 1_000_000_000:
        q, r = divmod(n, 1_000_000)
        prefix = "un millón" if q == 1 else f"{_int_to_es(q)} millones"
        return prefix if r == 0 else f"{prefix} {_int_to_es(r)}"
    return " ".join(_ES_ONES[int(d)] for d in str(n))


def _number_to_words(num_str: str, lang: str) -> str:
    """Convert an integer or decimal numeric string (no thousands commas) to spoken words."""
    neg = num_str.startswith("-")
    s = num_str[1:] if neg else num_str
    if "." in s or "," in s:
        sep = "." if "." in s else ","
        whole_s, frac_s = s.split(sep, 1)
        whole = int(whole_s) if whole_s else 0
        if lang == "es":
            w_part = ("menos " if neg else "") + _int_to_es(whole)
            if len(frac_s) <= 2 and not frac_s.startswith("0"):
                f_part = _int_to_es(int(frac_s))
            else:
                f_part = " ".join(_ES_ONES[int(d)] for d in frac_s if d.isdigit())
            return f"{w_part} coma {f_part}"
        if lang == "en":
            w_part = ("minus " if neg else "") + _int_to_en(whole)
            f_part = " ".join(_EN_ONES[int(d)] for d in frac_s if d.isdigit())
            return f"{w_part} point {f_part}"
        # Other languages: keep decimal with spoken separator word so punctuation splitter doesn't break it
        word_sep = {"fr": " virgule ", "de": " Komma ", "it": " virgola ", "pt": " vírgula "}.get(lang, " point ")
        return f"{'-' if neg else ''}{whole_s}{word_sep}{frac_s}"

    val = int(s)
    if lang == "es":
        return ("menos " if neg else "") + _int_to_es(val)
    if lang == "en":
        # Natural 4-digit year reading (1900..2099 -> "nineteen ninety eight" / "twenty twenty six")
        if not neg and 1900 <= val <= 2099 and len(s) == 4:
            hi, lo = divmod(val, 100)
            if lo == 0:
                return f"{_int_to_en(hi)} hundred" if hi < 20 else "two thousand"
            if hi == 20 and lo < 10:
                return f"two thousand {_int_to_en(lo)}"
            if lo < 10:
                return f"{_int_to_en(hi)} oh {_int_to_en(lo)}"
            return f"{_int_to_en(hi)} {_int_to_en(lo)}"
        return ("minus " if neg else "") + _int_to_en(val)
    return num_str


# ---------------------------------------------------------------------------
# Language tables: abbreviations, units, currencies, symbols
# ---------------------------------------------------------------------------
_ABBREV: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "en": (
        (r"\bDr\.", "Doctor"),
        (r"\bMr\.", "Mister"),
        (r"\bMrs\.", "Missus"),
        (r"\bMs\.", "Miss"),
        (r"\bProf\.", "Professor"),
        (r"\bSt\.", "Saint"),
        (r"\bJr\.", "Junior"),
        (r"\bSr\.", "Senior"),
        (r"\bvs\.?", "versus"),
        (r"\betc\.", "et cetera"),
        (r"\be\.g\.", "for example"),
        (r"\bi\.e\.", "that is"),
    ),
    "es": (
        (r"\bDr\.", "Doctor"),
        (r"\bDra\.", "Doctora"),
        (r"\bSr\.", "Señor"),
        (r"\bSra\.", "Señora"),
        (r"\bSrta\.", "Señorita"),
        (r"\bProf\.", "Profesor"),
        (r"\bUd\.", "usted"),
        (r"\bUds\.", "ustedes"),
        (r"\bvs\.?", "versus"),
        (r"\betc\.", "etcétera"),
    ),
}

_UNITS: Dict[str, Dict[str, str]] = {
    "en": {
        "khz": "kilohertz", "mhz": "megahertz", "ghz": "gigahertz", "hz": "hertz",
        "db": "decibels", "dbfs": "decibels full scale", "ms": "milliseconds",
        "gb": "gigabytes", "mb": "megabytes", "kb": "kilobytes", "tb": "terabytes",
        "km": "kilometers", "cm": "centimeters", "mm": "millimeters",
        "kg": "kilograms", "fps": "frames per second", "bpm": "beats per minute",
    },
    "es": {
        "khz": "kilohercios", "mhz": "megahercios", "ghz": "gigahercios", "hz": "hercios",
        "db": "decibelios", "dbfs": "decibelios", "ms": "milisegundos",
        "gb": "gigabytes", "mb": "megabytes", "kb": "kilobytes", "tb": "terabytes",
        "km": "kilómetros", "cm": "centímetros", "mm": "milímetros",
        "kg": "kilogramos", "fps": "cuadros por segundo", "bpm": "pulsaciones por minuto",
    },
}

_CURRENCIES: Dict[str, Dict[str, Tuple[str, str, str]]] = {
    "en": {
        "$": ("dollar", "dollars", "cents"),
        "€": ("euro", "euros", "cents"),
        "£": ("pound", "pounds", "pence"),
        "¥": ("yen", "yen", ""),
    },
    "es": {
        "$": ("dólar", "dólares", "centavos"),
        "€": ("euro", "euros", "céntimos"),
        "£": ("libra", "libras", "peniques"),
        "¥": ("yen", "yenes", ""),
    },
}

_SYMBOLS: Dict[str, Dict[str, str]] = {
    "en": {
        "&": " and ", "+": " plus ", "=": " equals ", "@": " at ",
        "%": " percent ", "°C": " degrees Celsius ", "°F": " degrees Fahrenheit ",
        "°": " degrees ", "×": " times ", "÷": " divided by ", "~": " about ",
    },
    "es": {
        "&": " y ", "+": " más ", "=": " igual a ", "@": " arroba ",
        "%": " por ciento ", "°C": " grados Celsius ", "°F": " grados Fahrenheit ",
        "°": " grados ", "×": " por ", "÷": " dividido entre ", "~": " aproximadamente ",
    },
    "fr": {"&": " et ", "+": " plus ", "=": " égal ", "%": " pour cent ", "@": " arobase "},
    "de": {"&": " und ", "+": " plus ", "=": " gleich ", "%": " Prozent ", "@": " at "},
    "it": {"&": " e ", "+": " più ", "=": " uguale ", "%": " per cento ", "@": " chiocciola "},
}

_WS_RE = re.compile(r"\s+")
_THOUSANDS_RE = re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})+)(?!\d)")
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?:\s*(am|pm|a\.m\.|p\.m\.))?\b", re.IGNORECASE)
_CUR_PREFIX_RE = re.compile(r"([$€£¥])\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)")
_CUR_SUFFIX_RE = re.compile(r"(\d+(?:,\d{3})*(?:[.,]\d{1,2})?)\s*([€£$])")
_TEMP_RE = re.compile(r"(-?\d+(?:[.,]\d+)?)\s*°\s*([CFcf])\b")
_PCT_RE = re.compile(r"(-?\d+(?:[.,]\d+)?)\s*%")
_UNIT_RE = re.compile(
    r"(-?\d+(?:[.,]\d+)?)\s*(kHz|MHz|GHz|Hz|dBFS|dB|ms|GB|MB|KB|TB|km|cm|mm|kg|fps|bpm)\b",
    re.IGNORECASE,
)
_ORD_EN_RE = re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
_NUM_RE = re.compile(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9])")


def normalize_for_tts(text: str, lang: str = "en") -> str:
    """Normalize numbers, decimals, currencies, times, units, symbols, and abbreviations for TTS."""
    lang_code = str(lang or "en").lower().strip().split("-")[0].split("_")[0]
    t = unicodedata.normalize("NFKC", str(text))
    # Normalize curly quotes & dashes
    t = t.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    t = t.replace("—", ", ").replace("–", ", ")

    # 1. Language-specific abbreviations (before punctuation splitting!)
    for pat, repl in _ABBREV.get(lang_code, ()):
        t = re.sub(pat, repl, t)

    # 2. Times (e.g. 10:30, 09:05 pm)
    def _rep_time(m: re.Match) -> str:
        hh, mm = int(m.group(1)), int(m.group(2))
        ampm = (m.group(3) or "").replace(".", "").upper()
        if lang_code == "es":
            base = f"{_int_to_es(hh)} en punto" if mm == 0 else f"{_int_to_es(hh)} y {_int_to_es(mm)}"
            return f"{base} {ampm}".strip()
        if lang_code == "en":
            if mm == 0:
                base = f"{_int_to_en(hh)} o'clock" if not ampm else _int_to_en(hh)
            elif mm < 10:
                base = f"{_int_to_en(hh)} oh {_int_to_en(mm)}"
            else:
                base = f"{_int_to_en(hh)} {_int_to_en(mm)}"
            if ampm == "AM":
                return f"{base} A M"
            if ampm == "PM":
                return f"{base} P M"
            return base
        return f"{hh} {mm:02d}"

    t = _TIME_RE.sub(_rep_time, t)

    # 3. Currencies ($12.50, €20, 15€)
    cur_tbl = _CURRENCIES.get(lang_code, _CURRENCIES["en"])

    def _fmt_currency(sym: str, amt: str) -> str:
        clean = amt.replace(",", "")
        sing, plur, sub = cur_tbl.get(sym, ("dollar", "dollars", "cents"))
        if "." in clean:
            w_s, c_s = clean.split(".", 1)
            w, c = int(w_s or "0"), int(c_s.ljust(2, "0")[:2])
            w_word = _number_to_words(str(w), lang_code)
            u_word = sing if w == 1 else plur
            if c == 0 or not sub:
                return f"{w_word} {u_word}"
            c_word = _number_to_words(str(c), lang_code)
            conj = "con" if lang_code == "es" else "and"
            return f"{w_word} {u_word} {conj} {c_word} {sub}"
        w = int(clean)
        return f"{_number_to_words(str(w), lang_code)} {sing if w == 1 else plur}"

    t = _CUR_PREFIX_RE.sub(lambda m: _fmt_currency(m.group(1), m.group(2)), t)
    t = _CUR_SUFFIX_RE.sub(lambda m: _fmt_currency(m.group(2), m.group(1).replace(",", ".")), t)

    # 4. Strip thousands commas in standalone numbers (48,000 -> 48000) before comma pausing
    t = _THOUSANDS_RE.sub(lambda m: m.group(1).replace(",", ""), t)

    # 5. Temperatures (25°C, 72°F)
    def _rep_temp(m: re.Match) -> str:
        n_w = _number_to_words(m.group(1), lang_code)
        scale = m.group(2).upper()
        if lang_code == "es":
            return f"{n_w} grados {'Celsius' if scale == 'C' else 'Fahrenheit'}"
        return f"{n_w} degrees {'Celsius' if scale == 'C' else 'Fahrenheit'}"

    t = _TEMP_RE.sub(_rep_temp, t)

    # 6. Percentages (50%, 12.5%)
    pct_word = _SYMBOLS.get(lang_code, _SYMBOLS["en"]).get("%", " percent ").strip()
    t = _PCT_RE.sub(lambda m: f"{_number_to_words(m.group(1), lang_code)} {pct_word}", t)

    # 7. Units (48 kHz, 44.1 kHz, -20 dB, 100 ms, 16 GB)
    unit_tbl = _UNITS.get(lang_code, _UNITS["en"])
    t = _UNIT_RE.sub(
        lambda m: f"{_number_to_words(m.group(1), lang_code)} {unit_tbl.get(m.group(2).lower(), m.group(2))}",
        t,
    )

    # 8. English ordinals (1st, 2nd, 3rd, 21st)
    if lang_code == "en":
        t = _ORD_EN_RE.sub(lambda m: _ordinal_to_en(int(m.group(1))), t)

    # 9. Standalone integers & decimals (3.14, 2026, -5)
    t = _NUM_RE.sub(lambda m: _number_to_words(m.group(1), lang_code), t)

    # 10. Remaining common symbols (&, +, =, @, %, °, ×, ÷)
    sym_tbl = _SYMBOLS.get(lang_code, _SYMBOLS["en"])
    for sym, word in sym_tbl.items():
        if sym in t:
            t = t.replace(sym, word)

    t = _WS_RE.sub(" ", t).strip()
    return t
