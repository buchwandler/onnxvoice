from __future__ import annotations

import pytest

from onnxvoice.errors import CapabilityError, RuntimeContractError
from onnxvoice.systems.kitten_tts_2_frontend import KittenTTS2TextFrontend


def test_frontend_converts_supported_phonemes_to_token_chunks() -> None:
    frontend = KittenTTS2TextFrontend("de", "v1", {"a": 1, "b": 2}, g2p=lambda text: "a ? b")

    assert frontend.token_chunks("text") == [[1, 2]]


def test_frontend_normalizes_english_numbers_before_g2p() -> None:
    seen: list[str] = []

    def g2p(text: str) -> str:
        seen.append(text)
        return "a"

    frontend = KittenTTS2TextFrontend("en", "v1", {"a": 1}, g2p=g2p)

    assert frontend.token_chunks("42") == [[1]]
    assert seen == ["forty-two"]


def test_frontend_splits_long_phonemes_at_word_boundaries() -> None:
    frontend = KittenTTS2TextFrontend(
        "de", "v1", {"a": 1}, g2p=lambda text: " ".join(["a" * 10] * 36)
    )

    chunks = frontend._phoneme_chunks("long text")

    assert len(chunks) == 2
    assert all(len(chunk) <= 350 for chunk in chunks)


def test_frontend_returns_no_chunks_for_empty_or_unpronounceable_text() -> None:
    frontend = KittenTTS2TextFrontend("de", "v1", {"a": 1}, g2p=lambda text: "?")

    assert frontend.token_chunks("  ") == []
    assert frontend.token_chunks("unknown") == []


def test_frontend_rejects_unsupported_language_and_version() -> None:
    with pytest.raises(CapabilityError, match="does not support"):
        KittenTTS2TextFrontend("zh", "v1", {"a": 1}, g2p=lambda text: text)
    with pytest.raises(RuntimeContractError, match="version"):
        KittenTTS2TextFrontend("en", "v3", {"a": 1}, g2p=lambda text: text)


def test_frontend_rejects_non_string_text() -> None:
    frontend = KittenTTS2TextFrontend("de", "v1", {"a": 1}, g2p=lambda text: "a")

    with pytest.raises(TypeError, match="text must be a string"):
        frontend.token_chunks(12)  # type: ignore[arg-type]


def test_v2_frontend_folds_language_specific_punctuation() -> None:
    frontend = KittenTTS2TextFrontend("fr", "v2", {"a": 1, "b": 2}, g2p=lambda text: "a\u2009b")

    assert frontend._phoneme_chunks("text") == ["a b"]


def test_v1_frontend_applies_pinned_espeak_folds() -> None:
    frontend = KittenTTS2TextFrontend(
        "de",
        "v1",
        {char: index for index, char in enumerate("aløɛ b")},
        g2p=lambda text: "a\u0329ɭɵε\u202fb",
    )

    assert frontend._phoneme_chunks("text") == ["aløɛ b"]


def test_v2_frontend_applies_v1_and_mini_extra_folds() -> None:
    frontend = KittenTTS2TextFrontend(
        "fr",
        "v2",
        {char: index for index, char in enumerate("aløɛ bɡ")},
        g2p=lambda text: "a\u0329ɭɵε\u202fb\tg",
    )

    assert frontend._phoneme_chunks("text") == ["aløɛ b ɡ"]
