from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Callable, Mapping

from ..errors import CapabilityError, RuntimeContractError

MAX_PHONEMES = 350
_SENTENCE_END = re.compile(r"(?<=[.!?…।])\s+|(?<=[。！？])")
_ESPEAK_LANGUAGE = {
    "de": "de",
    "es": "es",
    "it": "it",
    "pt": "pt-br",
    "ru": "ru",
    "hi": "hi",
    "fr": "fr-fr",
    "da": "da",
    "fi": "fi",
    "ko": "ko",
    "nl": "nl",
    "sv": "sv",
    "sw": "sw",
    "tr": "tr",
}


_V1_FOLD = {
    "\u032a": "",
    "\u0329": "",
    "\u030d": "",
    "\u032f": "",
    "ɭ": "l",
    "ɫ": "l",
    "ɵ": "ø",
    "ε": "ɛ",
    "\x05": "",
    "\x06": "",
    "\x07": "",
    "\x08": "",
    "{": "",
    "}": "",
    "[": "",
    "]": "",
    "¿": "",
    "¡": "",
    "\u202f": " ",
}
_V2_FOLD_EXTRA = {
    "\u2009": " ",
    "\t": " ",
    "«": "",
    "»": "",
    "‘": "",
    "’": "",
    "'": "",
    "~": "",
    "·": "",
    "#": "",
    "g": "ɡ",
}


class KittenTTS2TextFrontend:
    def __init__(
        self,
        language: str,
        phonemizer_version: str,
        vocab: Mapping[str, int],
        *,
        g2p: Callable[[str], str] | None = None,
    ) -> None:
        if phonemizer_version not in {"v1", "v2"}:
            raise RuntimeContractError("Kitten TTS 2 phonemizer version must be 'v1' or 'v2'")
        if language not in {*_ESPEAK_LANGUAGE, "en", "ja"}:
            raise CapabilityError(f"Kitten TTS 2 text frontend does not support {language!r}")
        self.language = language
        self.phonemizer_version = phonemizer_version
        self.vocab = dict(vocab)
        if not self.vocab or any(
            not isinstance(symbol, str) or not isinstance(token, int) or isinstance(token, bool)
            for symbol, token in self.vocab.items()
        ):
            raise RuntimeContractError(
                "Kitten TTS 2 frontend vocabulary must map symbols to token IDs"
            )
        self._g2p = g2p or self._load_g2p()

    def token_chunks(self, text: str) -> list[list[int]]:
        phonemes = self._phoneme_chunks(text)
        return [[self.vocab[char] for char in chunk if char in self.vocab] for chunk in phonemes]

    def _phoneme_chunks(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("Kitten TTS 2 text must be a string")
        if not text.strip():
            return []
        original_text = text
        if self.language == "en":
            text = self._normalize_english(text)
        elif self.phonemizer_version == "v2" and self.language == "hi":
            text = text.replace("।", ".").replace("॥", ".")
        phonemes = self._g2p(text).strip()
        if self.language != "en":
            if self.phonemizer_version == "v2":
                phonemes = self._fold_v2(phonemes)
            else:
                phonemes = self._fold_v1(phonemes)
        elif self.phonemizer_version == "v2":
            phonemes = self._fold_v2_extra(phonemes)
        if self.phonemizer_version == "v2":
            if self.language == "hi":
                phonemes = phonemes.replace("r.h", "ɽʰ")
                phonemes = re.sub(r"r\.(?=[^\s.,?!;:…])", "ɽ", phonemes)
                if re.search(r"[ड़ढ़]|[डढ]़", original_text):
                    phonemes = phonemes.replace("r.", "ɽ")
            if self.language == "ja":
                phonemes = "".join(
                    char for char in phonemes if char not in "-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                )
        phonemes = "".join(char for char in phonemes if char in self.vocab or char.isspace())
        return self._split(phonemes)

    @staticmethod
    def _normalize_english(text: str) -> str:
        from num2words import num2words

        text = unicodedata.normalize("NFKC", text)
        return re.sub(r"\b\d+\b", lambda match: num2words(int(match.group())), text)

    @staticmethod
    def _apply_folds(phonemes: str, folds: Mapping[str, str]) -> str:
        for source, replacement in folds.items():
            phonemes = phonemes.replace(source, replacement)
        return phonemes

    @staticmethod
    def _fold_v1(phonemes: str) -> str:
        return KittenTTS2TextFrontend._apply_folds(phonemes, _V1_FOLD)

    @staticmethod
    def _fold_v2_extra(phonemes: str) -> str:
        return KittenTTS2TextFrontend._apply_folds(phonemes, _V2_FOLD_EXTRA)

    @staticmethod
    def _fold_v2(phonemes: str) -> str:
        return KittenTTS2TextFrontend._fold_v2_extra(KittenTTS2TextFrontend._fold_v1(phonemes))

    @staticmethod
    def _split(phonemes: str) -> list[str]:
        if len(phonemes) <= MAX_PHONEMES:
            return [phonemes] if phonemes else []
        chunks: list[str] = []
        current = ""
        for sentence in _SENTENCE_END.split(phonemes):
            for word in sentence.split():
                while len(word) > MAX_PHONEMES:
                    if current:
                        chunks.append(current)
                        current = ""
                    chunks.append(word[:MAX_PHONEMES])
                    word = word[MAX_PHONEMES:]
                if current and len(current) + len(word) + 1 > MAX_PHONEMES:
                    chunks.append(current)
                    current = word
                else:
                    current = f"{current} {word}".strip()
        if current:
            chunks.append(current)
        return chunks

    def _load_g2p(self) -> Callable[[str], str]:
        if self.language == "en":
            import spacy

            if not spacy.util.is_package("en_core_web_sm"):
                raise CapabilityError(
                    "Kitten TTS 2 English text synthesis requires the spaCy en_core_web_sm model. "
                    "Install it with: python -m spacy download en_core_web_sm"
                )
            from misaki import en, espeak

            self._configure_espeak()
            g2p = en.G2P(trf=False, fallback=espeak.EspeakFallback(british=False), unk="")
            return lambda text: self._phoneme_text(g2p(text))
        if self.language == "ja":
            try:
                from misaki.ja import JAG2P
            except ImportError as exc:
                raise CapabilityError(
                    "Kitten TTS 2 Japanese text synthesis requires the kitten2-text-ja extra"
                ) from exc
            g2p = JAG2P()
            return lambda text: self._phoneme_text(g2p(text))

        try:
            from misaki.espeak import EspeakG2P
        except ImportError as exc:
            raise CapabilityError(
                "Kitten TTS 2 text synthesis requires the kitten2-text extra"
            ) from exc
        self._configure_espeak()
        g2p = EspeakG2P(language=_ESPEAK_LANGUAGE[self.language])
        return lambda text: self._phoneme_text(g2p(text))

    @staticmethod
    def _configure_espeak() -> None:
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        os.environ.setdefault("ESPEAK_DATA_PATH", espeakng_loader.get_data_path())
        if hasattr(EspeakWrapper, "set_data_path"):
            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())

    @staticmethod
    def _phoneme_text(result: object) -> str:
        if isinstance(result, tuple):
            result = result[0]
        if not isinstance(result, str):
            raise RuntimeContractError("Kitten TTS 2 G2P must return phoneme text")
        return result
