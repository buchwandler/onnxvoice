from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import snapshot_download
from kittenml.kittentts2_tiny.model import KittenTTS2Tiny

from onnxvoice.catalog import CatalogClient
from onnxvoice.catalog_tools.kitten_tts_2_tiny import build_models, load_seed
from onnxvoice.manager import OnnxVoice


class PinnedTiny(KittenTTS2Tiny):
    def __init__(
        self,
        repository: str,
        snapshot: str,
        artifacts: dict[str, Path],
        *,
        quality: str,
    ) -> None:
        config = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
        self._resolved = (snapshot, repository, config)
        self._artifact_paths = artifacts
        super().__init__(model_name=repository, backend="onnx", weights=quality)

    def _fetch(self, filename: str) -> str:
        artifact = self._artifact_paths.get(filename)
        if artifact is not None:
            return str(artifact)
        return super()._fetch(filename)


def _compare_audio(actual: np.ndarray, expected: np.ndarray, label: str) -> float:
    if actual.ndim != 1 or actual.dtype != np.float32 or not np.isfinite(actual).all():
        raise RuntimeError(f"{label}: OnnxVoice did not return finite mono float32 audio")
    if expected.ndim != 1 or expected.dtype != np.float32 or not np.isfinite(expected).all():
        raise RuntimeError(f"{label}: upstream did not return finite mono float32 audio")
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-6)
    return float(np.max(np.abs(actual - expected)))


def main() -> None:
    languages = ("en", "de", "fr")
    texts = {"en": "Hello world.", "de": "Hallo Welt.", "fr": "Bonjour le monde."}
    seed_path = Path(__file__).parents[1] / "onnxvoice/catalog_tools/kitten_tts_2_seed.json"
    seed = load_seed(seed_path)
    models = build_models(seed)
    catalog = {"schema": 1, "kind": "kitten-onnx-model-catalog", "models": models}
    original_load_raw = CatalogClient.load_raw

    def load_raw(self, system: str, *, refresh: bool = False, progress: Any = None):
        if system == "kitten":
            return catalog
        return original_load_raw(self, system, refresh=refresh, progress=progress)

    CatalogClient.load_raw = load_raw
    try:
        with tempfile.TemporaryDirectory(prefix="onnxvoice-kitten-tts-2-smoke-") as temp_dir:
            manager = OnnxVoice(cache_dir=Path(temp_dir) / "cache")
            for family in ("pico", "nano", "mini"):
                family_id = f"kitten-tts-2-{family}"
                repository = seed["families"][family_id]["repository"]
                revision = seed["families"][family_id]["revision"]
                snapshot = snapshot_download(
                    repo_id=repository,
                    revision=revision,
                    allow_patterns=["config.json", "vocab.json", "g2p/**"],
                )
                config = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))
                for quality in ("int8", "int4"):
                    for language in languages:
                        installation = manager.install(
                            f"kitten:{family_id}", language=language, quality=quality
                        )
                        model_artifact = installation.require_artifact("model")
                        voice_artifact = installation.require_artifact("voices")
                        language_entry = config["languages"][language]
                        voice = config["voices"][language][0]["name"]
                        upstream = PinnedTiny(
                            repository,
                            snapshot,
                            {
                                language_entry["model_files"][quality]: model_artifact.path,
                                language_entry["voices"]: voice_artifact.path,
                            },
                            quality=quality,
                        )
                        text = texts[language]
                        phoneme_chunks = upstream.phonemize(text, language=language)
                        if len(phoneme_chunks) != 1:
                            raise RuntimeError(
                                f"{family_id}/{language}: expected one smoke-test chunk"
                            )
                        framed_tokens = upstream._tokens(phoneme_chunks[0])
                        expected_first = upstream.generate(
                            text, voice=voice, language=language, speed=1.0
                        )
                        resolved_language, voice_key = upstream.resolve_voice(voice, language)
                        expected_later = upstream._chunk(
                            resolved_language, voice_key, phoneme_chunks[0], 1.0, keep_start=False
                        )
                        expected_text = upstream.generate(
                            text, voice=voice, language=language, speed=1.0
                        )
                        adapter = manager.open(installation)
                        try:
                            first_result = adapter.infer(
                                framed_tokens[1:-2], voice=voice, speed=1.0, keep_start=True
                            )
                            later_result = adapter.infer(
                                framed_tokens[1:-2], voice=voice, speed=1.0, keep_start=False
                            )
                            frontend_token_chunks = adapter.phonemize(
                                text,
                                voice=voice,
                                language=language,
                                speed=1.0,
                            )
                            if frontend_token_chunks != [framed_tokens[1:-2]]:
                                raise RuntimeError(
                                    f"{family_id}/{language}: text frontend token mismatch"
                                )
                            text_result = adapter.synthesize(
                                text,
                                voice=voice,
                                language=language,
                                speed=1.0,
                            )
                            if (
                                first_result.sample_rate != 24000
                                or later_result.sample_rate != 24000
                                or text_result.sample_rate != 24000
                            ):
                                raise RuntimeError(
                                    f"{family_id}/{language}: expected 24 kHz output"
                                )
                            actual_first = first_result.audio
                            actual_later = later_result.audio
                            actual_text = text_result.audio
                        finally:
                            adapter.close()
                        first_error = _compare_audio(
                            actual_first,
                            expected_first,
                            f"{family_id}/{language}/{quality} first chunk",
                        )
                        later_error = _compare_audio(
                            actual_later,
                            expected_later,
                            f"{family_id}/{language}/{quality} later chunk",
                        )
                        text_error = _compare_audio(
                            actual_text,
                            expected_text,
                            f"{family_id}/{language}/{quality} text synthesis",
                        )
                        text_parity = f"{text_error:.8g}"
                        print(
                            f"{family_id} revision={revision} quality={quality} language={language} "
                            f"voice={voice} sample_rate=24000 first_samples={actual_first.size} "
                            f"later_samples={actual_later.size} text_samples={actual_text.size} "
                            f"max_abs_error_first={first_error:.8g} "
                            f"max_abs_error_later={later_error:.8g} text_parity_error={text_parity}"
                        )
    finally:
        CatalogClient.load_raw = original_load_raw


if __name__ == "__main__":
    main()
