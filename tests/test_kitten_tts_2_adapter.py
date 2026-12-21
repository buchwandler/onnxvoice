from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from onnxvoice.errors import CapabilityError, RuntimeContractError, VoiceNotFoundError
from onnxvoice.systems import KittenAdapter, KittenTTS2TinyAdapter, get_adapter
from onnxvoice.types import Installation, InstalledArtifact, TensorSpec

_INPUT_SPECS = (
    TensorSpec("input_ids", "tensor(int64)", (1, "tokens")),
    TensorSpec("style", "tensor(float)", (1, 256)),
    TensorSpec("speed", "tensor(float)", (1,)),
)
_OUTPUT_SPECS = (
    TensorSpec("waveform", "tensor(float)", ("samples",)),
    TensorSpec("durations", "tensor(int64)", ("tokens",)),
)


class FakeTinySession:
    def __init__(
        self,
        *,
        input_specs: tuple[TensorSpec, ...] = _INPUT_SPECS,
        output_specs: tuple[TensorSpec, ...] = _OUTPUT_SPECS,
        input_names: tuple[str, ...] | None = None,
        output_names: tuple[str, ...] | None = None,
        outputs: list[np.ndarray] | None = None,
    ) -> None:
        self.input_specs = input_specs
        self.output_specs = output_specs
        self.input_names = input_names or tuple(spec.name for spec in input_specs)
        self.output_names = output_names or tuple(spec.name for spec in output_specs)
        self.outputs = outputs or [
            np.linspace(-2, 2, 1000, dtype=np.float32),
            np.asarray([2, 3, 4, 5, 6], dtype=np.int64),
        ]
        self.calls: list[dict[str, np.ndarray]] = []

    def run(self, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append({name: np.array(value, copy=True) for name, value in inputs.items()})
        return self.outputs


def _installation(tmp_path: Path) -> Installation:
    model_path = tmp_path / "model.onnx"
    voice_path = tmp_path / "voices_de.npz"
    model_path.write_bytes(b"fixture model")
    rows = np.tile(np.arange(256, dtype=np.float32), (510, 1))
    np.savez_compressed(voice_path, ada=rows, bob=np.full((510, 256), 0.5, dtype=np.float32))
    return Installation(
        system="kitten",
        id="kitten-tts-2-pico",
        kind="model",
        path=tmp_path,
        artifacts=(
            InstalledArtifact(
                role="model",
                filename=model_path.name,
                path=model_path,
                sha256="a" * 64,
                size=model_path.stat().st_size,
                quality="int4",
                component="de",
                format="onnx",
            ),
            InstalledArtifact(
                role="voices",
                filename=voice_path.name,
                path=voice_path,
                sha256="b" * 64,
                size=voice_path.stat().st_size,
                component="de",
                format="npz",
            ),
        ),
        sample_rate=24000,
        metadata={
            "runtime": {"profile": "KITTEN2_TINY"},
            "family_id": "kitten-tts-2-pico",
            "variant_id": "kitten-tts-2-pico-de-int4",
            "selected_language": "de",
            "selected_quality": "int4",
            "voice_aliases": {"de-ada": "ada", "de-bob": "bob"},
            "voice_details": {
                "de-ada": {"name": "Ada", "description": "First fixture voice"},
                "de-bob": {"name": "Bob", "description": "Second fixture voice"},
            },
            "voices_by_language": {
                "de": [
                    {"key": "ada", "name": "Ada", "description": "First fixture voice"},
                    {"key": "bob", "name": "Bob", "description": "Second fixture voice"},
                ]
            },
        },
    )


def _adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    session: FakeTinySession | None = None,
) -> tuple[KittenTTS2TinyAdapter, FakeTinySession]:
    selected_session = session or FakeTinySession()
    created: list[Path] = []

    def create_session(path: Path, **kwargs: Any) -> FakeTinySession:
        created.append(path)
        return selected_session

    monkeypatch.setattr("onnxvoice.systems.kitten.OnnxSession", create_session)
    adapter = KittenTTS2TinyAdapter(_installation(tmp_path))
    assert created == []
    return adapter, selected_session


def test_profile_selects_distinct_adapter_without_changing_legacy_registration() -> None:
    assert get_adapter("kitten") is KittenAdapter
    assert get_adapter("kitten", profile="KITTEN2_TINY") is KittenTTS2TinyAdapter


def test_infer_frames_tokens_selects_voice_style_and_applies_verified_postprocessing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, session = _adapter(tmp_path, monkeypatch)
    result = adapter.infer([31, 32], voice="Bob", speed=1.2)

    assert len(session.calls) == 1
    feed = session.calls[0]
    assert feed["input_ids"].tolist() == [[0, 31, 32, 10, 0]]
    assert feed["input_ids"].dtype == np.int64
    np.testing.assert_array_equal(feed["style"], np.full((1, 256), 0.5, dtype=np.float32))
    np.testing.assert_array_equal(feed["speed"], np.asarray([1.2], dtype=np.float32))

    assert result.sample_rate == 24000
    assert result.audio.dtype == np.float32
    assert result.audio.ndim == 1
    assert result.audio.shape == (750,)
    assert result.audio[100] == np.clip(np.linspace(-2, 2, 1000, dtype=np.float32)[100], -1, 1)
    assert result.audio[0] == 0
    assert result.audio[-1] == 0
    assert result.metadata["voice"] == "de-bob"
    assert result.metadata["upstream_voice_id"] == "bob"
    assert result.metadata["trailing_trim_samples"] == 250
    assert result.metadata["fade_samples"] == 93


def test_later_chunk_trims_both_duration_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _session = _adapter(tmp_path, monkeypatch)
    result = adapter.infer([31, 32], keep_start=False)

    raw_audio = np.clip(np.linspace(-2, 2, 1000, dtype=np.float32), -1, 1)
    assert result.audio.shape == (700,)
    assert result.audio[100] == raw_audio[150]
    assert result.metadata["leading_trim_samples"] == 50
    assert result.metadata["trailing_trim_samples"] == 250


def test_default_voice_and_unknown_language_are_checked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, session = _adapter(tmp_path, monkeypatch)
    result = adapter.infer([1, 2])
    assert result.metadata["voice"] == "de-ada"
    with pytest.raises(RuntimeContractError, match="Installed Kitten TTS 2 language"):
        adapter.infer([1], language="en")
    with pytest.raises(VoiceNotFoundError, match="no voice"):
        adapter.infer([1], voice="unknown")
    assert len(session.calls) == 1


def test_int4_requires_onnxruntime_120(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, session = _adapter(tmp_path, monkeypatch)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(__version__="1.19.2"))

    with pytest.raises(CapabilityError, match="requires ONNX Runtime >=1.20.0"):
        adapter.infer([1, 2])
    assert session.calls == []


def test_invalid_sample_rate_fails_before_creating_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, session = _adapter(tmp_path, monkeypatch)
    adapter.installation = replace(adapter.installation, sample_rate=16000)

    with pytest.raises(RuntimeContractError, match="requires a 24000 Hz sample rate"):
        adapter.infer([1, 2])

    assert adapter._session is None
    assert session.calls == []


@pytest.mark.parametrize(
    ("session", "message"),
    [
        (
            FakeTinySession(input_names=("input_ids", "style")),
            "input names are invalid",
        ),
        (
            FakeTinySession(
                input_specs=(
                    _INPUT_SPECS[0],
                    TensorSpec("style", "tensor(float)", (1, 4)),
                    _INPUT_SPECS[2],
                )
            ),
            "style must have shape",
        ),
        (
            FakeTinySession(
                output_names=("waveform", "other"),
            ),
            "output names are invalid",
        ),
        (
            FakeTinySession(
                outputs=[
                    np.ones(1000, dtype=np.float32),
                    np.ones(3, dtype=np.int64),
                ]
            ),
            "durations must be an int64 vector",
        ),
        (
            FakeTinySession(
                outputs=[
                    np.full(1000, np.nan, dtype=np.float32),
                    np.ones(4, dtype=np.int64),
                ]
            ),
            "invalid waveform or durations",
        ),
    ],
)
def test_rejects_graph_and_output_contract_mismatches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    session: FakeTinySession,
    message: str,
) -> None:
    adapter, selected_session = _adapter(tmp_path, monkeypatch, session=session)
    with pytest.raises(RuntimeContractError, match=message):
        adapter.infer([1])
    assert selected_session.calls == [] or message in {
        "durations must be an int64 vector",
        "invalid waveform or durations",
    }


def test_text_frontend_dispatch_uses_installed_language_and_family_vocab(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    class FakeFrontend:
        def __init__(self, language: str, phonemizer_version: str, vocab: dict[str, int]) -> None:
            seen.update(language=language, version=phonemizer_version, vocab=vocab)

        def token_chunks(self, text: str) -> list[list[int]]:
            seen["text"] = text
            return [[47, 48]]

    monkeypatch.setattr("onnxvoice.systems.kitten.KittenTTS2TextFrontend", FakeFrontend)
    adapter, _session = _adapter(tmp_path, monkeypatch)

    assert adapter.phonemize("hello", voice="Bob", speed=1.2) == [[47, 48]]
    assert seen["language"] == "de"
    assert seen["version"] == "v1"
    assert seen["vocab"]["ɡ"] == 92
    assert seen["text"] == "hello"

    with pytest.raises(RuntimeContractError, match="Installed Kitten TTS 2 language"):
        adapter.phonemize("hello", language="en")
    with pytest.raises(RuntimeContractError, match="speed must be"):
        adapter.phonemize("hello", speed=0)
    with pytest.raises(VoiceNotFoundError):
        adapter.phonemize("hello", voice="Missing")
