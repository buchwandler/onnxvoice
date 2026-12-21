from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from onnxvoice.errors import IntegrityError, RuntimeContractError
from onnxvoice.manager import OnnxVoice
from onnxvoice.systems import KittenTTS2TinyAdapter
from onnxvoice.types import InferenceResult, Installation, InstalledArtifact


def _installation(tmp_path: Path, *, sample_rate: int | None = 24000) -> Installation:
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"fixture model")
    voice_path = tmp_path / "voices_de.npz"
    np.savez_compressed(voice_path, ada=np.zeros((510, 256), dtype=np.float32))
    model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    voice_sha256 = hashlib.sha256(voice_path.read_bytes()).hexdigest()
    return Installation(
        system="kitten",
        id="kitten-tts-2-mini",
        kind="model",
        path=tmp_path,
        artifacts=(
            InstalledArtifact(
                role="model",
                filename=model_path.name,
                path=model_path,
                sha256=model_sha256,
                size=model_path.stat().st_size,
                quality="int8",
                component="shared",
                format="onnx",
            ),
            InstalledArtifact(
                role="voices",
                filename=voice_path.name,
                path=voice_path,
                sha256=voice_sha256,
                size=voice_path.stat().st_size,
                quality=None,
                component="de",
                format="npz",
            ),
        ),
        sample_rate=sample_rate,
        metadata={
            "runtime": {"profile": "KITTEN2_TINY"},
            "family_id": "kitten-tts-2-mini",
            "variant_id": "kitten-tts-2-mini-de-int8",
            "selected_language": "de",
            "selected_quality": "int8",
            "voice_aliases": {"de-ada": "ada"},
            "voice_details": {"de-ada": {"name": "Ada", "description": "Default voice"}},
            "voices_by_language": {
                "de": [{"key": "ada", "name": "Ada", "description": "Default voice"}]
            },
        },
    )


def test_text_synthesis_infers_chunks_and_joins_them_with_upstream_gap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = KittenTTS2TinyAdapter(_installation(tmp_path))
    infer_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(adapter, "phonemize", lambda text, **kwargs: [[1], [2]])

    def infer(token_ids: list[int], **kwargs: Any) -> InferenceResult:
        infer_calls.append({"token_ids": token_ids, **kwargs})
        audio = np.asarray([0.25, 0.5] if token_ids == [1] else [0.75], dtype=np.float32)
        return InferenceResult(audio=audio, sample_rate=24000, metadata={})

    monkeypatch.setattr(adapter, "infer", infer)
    result = adapter.synthesize("text", speed=1.2)

    assert result.sample_rate == 24000
    assert result.audio.dtype == np.float32
    assert result.audio.shape == (3603,)
    np.testing.assert_array_equal(result.audio[:2], np.asarray([0.25, 0.5], dtype=np.float32))
    np.testing.assert_array_equal(result.audio[2:-1], np.zeros(3600, dtype=np.float32))
    assert result.audio[-1] == 0.75
    assert [call["keep_start"] for call in infer_calls] == [True, False]
    assert [call["token_ids"] for call in infer_calls] == [[1], [2]]
    assert all(call["voice"] == "de-ada" and call["speed"] == 1.2 for call in infer_calls)
    assert result.metadata["chunks"] == 2
    assert result.metadata["voice"] == "de-ada"


def test_empty_text_returns_empty_float_audio_without_graph_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = KittenTTS2TinyAdapter(_installation(tmp_path))
    monkeypatch.setattr(adapter, "phonemize", lambda text, **kwargs: [])

    result = adapter.synthesize("")

    assert result.audio.dtype == np.float32
    assert result.audio.shape == (0,)
    assert result.sample_rate == 24000
    assert result.metadata["chunks"] == 0


def test_text_synthesis_rejects_non_24khz_installation_before_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = KittenTTS2TinyAdapter(_installation(tmp_path, sample_rate=22050))
    monkeypatch.setattr(adapter, "phonemize", lambda text, **kwargs: [])

    with pytest.raises(RuntimeContractError, match="24000 Hz"):
        adapter.synthesize("")


def test_open_reuses_selected_offline_assets_and_rejects_modified_voice_pack(
    tmp_path: Path,
) -> None:
    installation = _installation(tmp_path)
    manager = OnnxVoice(cache_dir=tmp_path / "cache", offline=True)

    adapter = manager.open(installation)
    assert adapter.installation.metadata["selected_language"] == "de"
    assert [
        (artifact.role, artifact.component, artifact.quality) for artifact in installation.artifacts
    ] == [
        ("model", "shared", "int8"),
        ("voices", "de", None),
    ]
    assert adapter._load_voice_pack("de")["ada"].shape == (510, 256)
    assert manager.open(installation).installation.metadata["selected_language"] == "de"

    voice_artifact = installation.require_artifact("voices")
    voice_artifact.path.write_bytes(b"x" * voice_artifact.size)
    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        manager.open(installation)


def test_shared_mini_session_lives_until_last_adapter_closes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions: list[Any] = []

    class FakeSession:
        input_names = ("input_ids", "style", "speed")

        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    def create_session(*args: Any, **kwargs: Any) -> FakeSession:
        session = FakeSession()
        sessions.append(session)
        return session

    monkeypatch.setattr("onnxvoice.systems.kitten.OnnxSession", create_session)
    first = KittenTTS2TinyAdapter(_installation(tmp_path))
    second = KittenTTS2TinyAdapter(_installation(tmp_path))

    assert first.session is second.session
    assert len(sessions) == 1
    first.close()
    assert not sessions[0].closed
    second.close()
    assert sessions[0].closed


def test_shared_mini_session_key_includes_provider_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions: list[Any] = []

    class FakeSession:
        input_names = ("input_ids", "style", "speed")

        def close(self) -> None:
            pass

    def create_session(*args: Any, **kwargs: Any) -> FakeSession:
        session = FakeSession()
        sessions.append(session)
        return session

    monkeypatch.setattr("onnxvoice.systems.kitten.OnnxSession", create_session)
    first = KittenTTS2TinyAdapter(
        _installation(tmp_path),
        provider_options={"CPUExecutionProvider": {"arena_extend_strategy": "kNextPowerOfTwo"}},
    )
    second = KittenTTS2TinyAdapter(
        _installation(tmp_path),
        provider_options={"CPUExecutionProvider": {"arena_extend_strategy": "kSameAsRequested"}},
    )

    assert first.session is not second.session
    assert len(sessions) == 2
    first.close()
    second.close()


def test_shared_mini_session_key_includes_graph_sha256(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions: list[Any] = []

    class FakeSession:
        input_names = ("input_ids", "style", "speed")

        def close(self) -> None:
            pass

    def create_session(*args: Any, **kwargs: Any) -> FakeSession:
        session = FakeSession()
        sessions.append(session)
        return session

    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()
    first_installation = _installation(first_root)
    second_installation = _installation(second_root)
    second_model = second_installation.require_artifact("model")
    second_model.path.write_bytes(b"different fixture model")
    second_model = replace(
        second_model,
        sha256=hashlib.sha256(second_model.path.read_bytes()).hexdigest(),
        size=second_model.path.stat().st_size,
    )
    second_installation = replace(
        second_installation,
        artifacts=(second_model, second_installation.artifacts[1]),
    )

    monkeypatch.setattr("onnxvoice.systems.kitten.OnnxSession", create_session)
    first = KittenTTS2TinyAdapter(first_installation)
    second = KittenTTS2TinyAdapter(second_installation)

    assert first.session is not second.session
    assert len(sessions) == 2
    first.close()
    second.close()
