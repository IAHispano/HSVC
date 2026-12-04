"""Multilingual IPA / UTF-8 text frontend with language IDs and prosody boundary tokens."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from hsvc.tts.normalizer import normalize_for_tts

SUPPORTED_LANGUAGES: Tuple[str, ...] = (
    "en",
    "es",
    "fr",
    "de",
    "it",
    "ru",
    "ar",
    "hi",
    "ta",
    "tr",
    "vi",
    "zh",
    "ja",
    "ko",
    "pt",
)
LANG_TO_ID: Dict[str, int] = {lang: i for i, lang in enumerate(SUPPORTED_LANGUAGES)}

# Special token IDs:
#   0 = PAD
#   1 = BOS
#   2 = EOS
#   3 = BLANK / inter-token boundary (for VITS/Matcha-style interspersing if desired)
#   4 = PAUSE_SHORT (comma, semicolon, colon)
#   5 = PAUSE_LONG  (period, newline, ellipsis)
#   6 = QUESTION    (question mark)
#   7 = EXCLAMATION (exclamation mark)
#   8..263 = UTF-8 bytes 0..255 (handles 100% of IPA and all supported scripts with zero OOV!)
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BLANK_ID = 3
PAUSE_SHORT_ID = 4
PAUSE_LONG_ID = 5
QUESTION_ID = 6
EXCLAMATION_ID = 7
BYTE_OFFSET = 8
VOCAB_SIZE = BYTE_OFFSET + 256  # 264

_ESPEAK_LANG_MAP: Dict[str, str] = {
    "en": "en-us",
    "es": "es",
    "es-419": "es-419",
    "fr": "fr-fr",
    "de": "de",
    "it": "it",
    "ru": "ru",
    "ar": "ar",
    "hi": "hi",
    "ta": "ta",
    "tr": "tr",
    "vi": "vi",
    "zh": "cmn",
    "ja": "ja",
    "ko": "ko",
    "pt": "pt-br",
}

_PUNCT_MAP: Dict[str, int] = {
    ",": PAUSE_SHORT_ID,
    ";": PAUSE_SHORT_ID,
    ":": PAUSE_SHORT_ID,
    "،": PAUSE_SHORT_ID,
    "、": PAUSE_SHORT_ID,
    "，": PAUSE_SHORT_ID,
    ".": PAUSE_LONG_ID,
    "。": PAUSE_LONG_ID,
    "…": PAUSE_LONG_ID,
    "?": QUESTION_ID,
    "？": QUESTION_ID,
    "؟": QUESTION_ID,
    "!": EXCLAMATION_ID,
    "！": EXCLAMATION_ID,
}

class MultilingualTextFrontend:
    """Zero-OOV multilingual text/IPA tokenizer covering the supported HSVC languages.

    When ``use_phonemizer=True`` and ``phonemizer`` + ``espeak-ng`` are installed, converts
    text chunks to IPA before byte-encoding while preserving explicit punctuation/pause
    prosody tokens. Falls back seamlessly to NFKC-normalized UTF-8 byte encoding when
    ``espeak-ng`` is unavailable when IPA conversion is unavailable.
    """

    def __init__(self, use_phonemizer: bool = True, intersperse_blank: bool = False):
        self.use_phonemizer = bool(use_phonemizer)
        self.intersperse_blank = bool(intersperse_blank)
        self._espeak_cls = None
        self._backends: Dict[str, object] = {}
        if self.use_phonemizer:
            try:
                try:
                    import espeakng_loader
                    from phonemizer.backend.espeak.wrapper import EspeakWrapper

                    EspeakWrapper.set_library(espeakng_loader.get_library_path())
                    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
                except Exception:
                    pass

                from phonemizer.backend import EspeakBackend

                if EspeakBackend.is_available():
                    self._espeak_cls = EspeakBackend
            except Exception:
                self._espeak_cls = None

    @property
    def phonemizer_active(self) -> bool:
        return self._espeak_cls is not None

    def _get_backend(self, espeak_lang: str):
        be = self._backends.get(espeak_lang)
        if be is None and self._espeak_cls is not None:
            be = self._espeak_cls(
                language=espeak_lang,
                preserve_punctuation=False,
                with_stress=True,
            )
            self._backends[espeak_lang] = be
        return be

    @staticmethod
    def resolve_lang_id(lang: str) -> int:
        code = str(lang or "en").lower().strip().split("-")[0].split("_")[0]
        return LANG_TO_ID.get(code, 0)

    def normalize_text(self, text: str, lang: str = "en") -> str:
        return normalize_for_tts(text, lang=lang)

    def _phonemize_segment(self, seg: str, lang: str) -> str:
        if self._espeak_cls is None or not seg.strip():
            return seg
        espeak_lang = _ESPEAK_LANG_MAP.get(lang, "en-us")
        try:
            be = self._get_backend(espeak_lang)
            if be is None:
                return seg
            res = be.phonemize([seg], strip=True)
            out = res[0] if res else ""
            return out if isinstance(out, str) and out.strip() else seg
        except Exception:
            return seg

    def encode(self, text: str, lang: str = "en") -> Tuple[List[int], int]:
        """Encode ``text`` into ``(token_ids, lang_id)`` with BOS/EOS and prosody markers."""
        locale = str(lang or "en").lower().strip().replace("_", "-")
        lang_code = locale.split("-")[0]
        lang_id = self.resolve_lang_id(lang_code)
        norm = self.normalize_text(text, lang=lang_code)
        if not norm:
            return [BOS_ID, PAUSE_LONG_ID, EOS_ID], lang_id

        # Split around prosody-bearing punctuation while keeping punctuation tokens explicit
        tokens: List[int] = [BOS_ID]
        buf: List[str] = []

        def _flush_buf() -> None:
            if not buf:
                return
            seg = "".join(buf).strip()
            buf.clear()
            if not seg:
                return
            surface = self._phonemize_segment(seg, locale if locale in _ESPEAK_LANG_MAP else lang_code)
            for b in surface.encode("utf-8"):
                tokens.append(BYTE_OFFSET + int(b))

        for ch in norm:
            if ch in _PUNCT_MAP:
                _flush_buf()
                tokens.append(_PUNCT_MAP[ch])
            elif ch in ("¿", "¡"):
                # Opening Spanish markers are reflected by the closing ? / !
                continue
            else:
                buf.append(ch)
        _flush_buf()

        if tokens[-1] not in (PAUSE_SHORT_ID, PAUSE_LONG_ID, QUESTION_ID, EXCLAMATION_ID):
            tokens.append(PAUSE_LONG_ID)
        tokens.append(EOS_ID)

        if self.intersperse_blank:
            spaced = [BLANK_ID] * (2 * len(tokens) + 1)
            spaced[1::2] = tokens
            tokens = spaced
        return tokens, lang_id

    def encode_batch(
        self, texts: List[str], langs: Optional[List[str]] = None
    ) -> Tuple[List[List[int]], List[int]]:
        if langs is None:
            langs = ["en"] * len(texts)
        seqs, lids = [], []
        for t, l in zip(texts, langs):
            toks, lid = self.encode(t, l)
            seqs.append(toks)
            lids.append(lid)
        return seqs, lids
