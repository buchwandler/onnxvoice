from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from importlib.resources import files
from numbers import Real
from typing import Any, cast

import numpy as np

from ..checksums import digest_file
from ..errors import CapabilityError, RuntimeContractError, VoiceNotFoundError
from ..runtime import OnnxSession, provider_preference
from ..types import InferenceResult, Installation, TensorSpec
from .base import SystemAdapter
from .kitten_tts_2_frontend import KittenTTS2TextFrontend
from .kitten_tts_2_session import (
    acquire_shared_kitten2_session,
    release_shared_kitten2_session,
)

_UPSTREAM_TAIL_TRIM_SAMPLES = 5000
_EXPECTED_INPUTS = {"input_ids", "style", "speed"}
_TENSOR_DTYPES = {
    "tensor(int8)": np.dtype(np.int8),
    "tensor(int16)": np.dtype(np.int16),
    "tensor(int32)": np.dtype(np.int32),
    "tensor(int64)": np.dtype(np.int64),
    "tensor(float16)": np.dtype(np.float16),
    "tensor(float)": np.dtype(np.float32),
    "tensor(double)": np.dtype(np.float64),
}


class KittenAdapter(SystemAdapter):
    """Execute model-ready Kitten token IDs with caller-selected style and speed."""

    system = "kitten"

    def __init__(self, installation: Installation, **kwargs: Any) -> None:
        super().__init__(installation, **kwargs)

    @property
    def session(self) -> OnnxSession:
        if self._session is None:
            try:
                model_path = self.installation.require_artifact("model").path
            except KeyError as exc:
                raise CapabilityError("Kitten installation is missing its model artifact") from exc
            self._session = OnnxSession(
                model_path,
                providers=self.providers,
                provider_options=self.provider_options,
                session_options=self.session_options,
            )
        return self._session

    def infer(
        self,
        token_ids: Sequence[int],
        *,
        style: np.ndarray | None = None,
        speed: float = 1.0,
        **kwargs: Any,
    ) -> InferenceResult:
        if style is None:
            raise TypeError("Kitten inference requires a style tensor")
        if kwargs:
            names = ", ".join(sorted(kwargs))
            raise TypeError(f"Kitten inference got unexpected arguments: {names}")
        sample_rate = self._sample_rate()
        specs = self._validate_graph_contract()
        ids = self._tokens(token_ids, specs["input_ids"])
        style_input = self._style(style, specs["style"])
        speed_input = self._speed(speed, specs["speed"])

        outputs = self.session.run({"input_ids": ids, "style": style_input, "speed": speed_input})
        if not outputs:
            raise RuntimeContractError("Kitten model returned no outputs")
        raw_audio = np.asarray(outputs[0])
        if raw_audio.ndim == 0 or raw_audio.shape[-1] <= _UPSTREAM_TAIL_TRIM_SAMPLES:
            raise RuntimeContractError(
                "Kitten model output is too short for the required 5000-sample tail trim"
            )
        audio = np.squeeze(raw_audio[..., :-_UPSTREAM_TAIL_TRIM_SAMPLES])
        if audio.ndim != 1:
            raise RuntimeContractError("Kitten audio output must be mono and one-dimensional")
        if not np.issubdtype(audio.dtype, np.number) or np.issubdtype(
            audio.dtype, np.complexfloating
        ):
            raise RuntimeContractError("Kitten audio output must contain real numeric samples")
        if not np.all(np.isfinite(audio)):
            raise RuntimeContractError("Kitten model returned non-finite audio")
        audio = audio.astype(np.float32, copy=False)
        if audio.size == 0 or not np.all(np.isfinite(audio)):
            raise RuntimeContractError("Kitten audio output must be non-empty and finite float32")

        return InferenceResult(
            audio=audio,
            sample_rate=sample_rate,
            metadata={
                "system": self.system,
                "speed": float(speed),
                "tail_trim_samples": _UPSTREAM_TAIL_TRIM_SAMPLES,
            },
        )

    def _sample_rate(self) -> int:
        sample_rate = self.installation.sample_rate
        if sample_rate is None:
            return 24000
        if sample_rate != 24000:
            raise RuntimeContractError("Kitten v0.8 requires a 24000 Hz sample rate")
        return sample_rate

    def _validate_graph_contract(self) -> dict[str, TensorSpec]:
        names = set(self.session.input_names)
        if names != _EXPECTED_INPUTS:
            missing = sorted(_EXPECTED_INPUTS - names)
            unexpected = sorted(names - _EXPECTED_INPUTS)
            details = []
            if missing:
                details.append(f"missing: {', '.join(missing)}")
            if unexpected:
                details.append(f"unexpected: {', '.join(unexpected)}")
            raise RuntimeContractError(
                f"Kitten graph input contract mismatch ({'; '.join(details)})"
            )

        specs = {spec.name: spec for spec in self.session.input_specs}
        if set(specs) != _EXPECTED_INPUTS:
            raise RuntimeContractError("Kitten graph input specifications are incomplete")
        return specs

    @staticmethod
    def _dtype(spec: TensorSpec, name: str) -> np.dtype[Any]:
        try:
            return cast(np.dtype[Any], _TENSOR_DTYPES[spec.ort_type.lower()])
        except KeyError as exc:
            raise RuntimeContractError(
                f"Kitten input {name!r} has unsupported tensor type {spec.ort_type!r}"
            ) from exc

    @staticmethod
    def _validate_shape(array: np.ndarray, spec: TensorSpec, name: str) -> None:
        if array.ndim != len(spec.shape):
            raise RuntimeContractError(
                f"Kitten input {name!r} must have rank {len(spec.shape)}, got {array.ndim}"
            )
        for axis, (actual, declared) in enumerate(zip(array.shape, spec.shape, strict=True)):
            if isinstance(declared, int) and not isinstance(declared, bool) and declared != actual:
                raise RuntimeContractError(
                    f"Kitten input {name!r} axis {axis} must have size {declared}, got {actual}"
                )

    @classmethod
    def _tokens(cls, token_ids: Sequence[int], spec: TensorSpec) -> np.ndarray:
        dtype = cls._dtype(spec, "input_ids")
        if not np.issubdtype(dtype, np.integer):
            raise RuntimeContractError("Kitten input 'input_ids' must use an integer tensor type")
        if isinstance(token_ids, (str, bytes)):
            raise RuntimeContractError("Kitten token_ids must be a non-empty integer sequence")
        try:
            raw_values = list(token_ids)
        except TypeError as exc:
            raise RuntimeContractError(
                "Kitten token_ids must be a non-empty integer sequence"
            ) from exc
        if any(isinstance(value, (bool, np.bool_)) for value in raw_values):
            raise RuntimeContractError("Kitten token_ids must be a non-empty integer sequence")
        try:
            values = np.asarray(raw_values)
        except (TypeError, ValueError) as exc:
            raise RuntimeContractError(
                "Kitten token_ids must be a non-empty integer sequence"
            ) from exc
        if values.ndim != 1 or values.size == 0 or not np.issubdtype(values.dtype, np.integer):
            raise RuntimeContractError("Kitten token_ids must be a non-empty integer sequence")
        bounds = np.iinfo(dtype)
        if np.any(values < bounds.min) or np.any(values > bounds.max):
            raise RuntimeContractError(f"Kitten token_ids do not fit graph dtype {dtype.name}")
        if len(spec.shape) != 2:
            raise RuntimeContractError("Kitten input 'input_ids' must have rank 2")
        batched = values.astype(dtype, copy=False)[None, :]
        if batched.shape[0] != 1:
            raise RuntimeContractError("Kitten input 'input_ids' batch size must be 1")
        cls._validate_shape(batched, spec, "input_ids")
        return batched

    @classmethod
    def _style(cls, style: np.ndarray, spec: TensorSpec) -> np.ndarray:
        dtype = cls._dtype(spec, "style")
        if not np.issubdtype(dtype, np.floating):
            raise RuntimeContractError("Kitten input 'style' must use a floating tensor type")
        try:
            values = np.asarray(style)
        except (TypeError, ValueError) as exc:
            raise RuntimeContractError("Kitten style must be a finite floating array") from exc
        if not np.issubdtype(values.dtype, np.floating) or not np.all(np.isfinite(values)):
            raise RuntimeContractError("Kitten style must be a finite floating array")
        if values.ndim < 2 or values.shape[0] != 1:
            raise RuntimeContractError("Kitten style must have a batch dimension of 1")
        if len(spec.shape) < 2:
            raise RuntimeContractError("Kitten input 'style' must have rank 2 or greater")
        cls._validate_shape(values, spec, "style")
        with np.errstate(over="ignore", invalid="ignore"):
            normalized = values.astype(dtype, copy=False)
        if not np.all(np.isfinite(normalized)):
            raise RuntimeContractError("Kitten style is not finite in the graph tensor dtype")
        return normalized

    @classmethod
    def _speed(cls, speed: float, spec: TensorSpec) -> np.ndarray:
        if isinstance(speed, bool) or not isinstance(speed, Real):
            raise RuntimeContractError("Kitten speed must be a finite positive number")
        speed_value = float(speed)
        if not math.isfinite(speed_value) or speed_value <= 0:
            raise RuntimeContractError("Kitten speed must be a finite positive number")
        dtype = cls._dtype(spec, "speed")
        if not np.issubdtype(dtype, np.floating):
            raise RuntimeContractError("Kitten input 'speed' must use a floating tensor type")
        if len(spec.shape) != 1:
            raise RuntimeContractError("Kitten input 'speed' must have rank 1")
        speed_input = np.asarray([speed_value], dtype=dtype)
        cls._validate_shape(speed_input, spec, "speed")
        if not np.all(np.isfinite(speed_input)) or speed_input[0] <= 0:
            raise RuntimeContractError(
                "Kitten speed must be finite and positive in the graph dtype"
            )
        return speed_input


class KittenTTS2TinyAdapter(SystemAdapter):
    """Run the official non-autoregressive Kitten TTS 2 ONNX profile."""

    system = "kitten"
    _PROFILE = "KITTEN2_TINY"
    _INPUT_TYPES = {
        "input_ids": "tensor(int64)",
        "style": "tensor(float)",
        "speed": "tensor(float)",
    }
    _OUTPUT_TYPES = {"waveform": "tensor(float)", "durations": "tensor(int64)"}
    _PHONEMIZER_VERSION = {
        "kitten-tts-2-pico": "v1",
        "kitten-tts-2-nano": "v1",
        "kitten-tts-2-mini": "v2",
    }

    def __init__(self, installation: Installation, **kwargs: Any) -> None:
        super().__init__(installation, **kwargs)
        runtime = installation.metadata.get("runtime")
        if not isinstance(runtime, Mapping) or runtime.get("profile") != self._PROFILE:
            raise CapabilityError("Installation does not use the KITTEN2_TINY runtime profile")
        self._voice_pack: dict[str, np.ndarray] | None = None
        self._text_frontend: KittenTTS2TextFrontend | None = None
        self._shared_session_key: tuple[Any, ...] | None = None

    def phonemize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> list[list[int]]:
        selected_language = self.installation.metadata.get("selected_language")
        if not isinstance(selected_language, str):
            raise CapabilityError("Kitten TTS 2 installation has no selected language")
        if language is not None and language != selected_language:
            raise RuntimeContractError(
                f"Installed Kitten TTS 2 language is {selected_language!r}, not {language!r}"
            )
        self._resolve_voice(voice, selected_language)
        if isinstance(speed, bool) or not isinstance(speed, Real):
            raise RuntimeContractError("Kitten speed must be a finite positive number")
        speed_value = float(speed)
        if not math.isfinite(speed_value) or speed_value <= 0:
            raise RuntimeContractError("Kitten speed must be a finite positive number")
        if self._text_frontend is None:
            family_id = self.installation.metadata.get("family_id", self.installation.id)
            phonemizer_version = self._PHONEMIZER_VERSION.get(family_id)
            if phonemizer_version is None:
                raise CapabilityError(f"Unknown Kitten TTS 2 family {family_id!r}")
            vocab_path = files("onnxvoice.catalog_tools").joinpath("kitten_tts_2_vocab.json")
            vocabs = json.loads(vocab_path.read_text(encoding="utf-8"))
            self._text_frontend = KittenTTS2TextFrontend(
                selected_language,
                phonemizer_version,
                vocabs[phonemizer_version],
            )
        return self._text_frontend.token_chunks(text)

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> InferenceResult:
        selected_language = self.installation.metadata.get("selected_language")
        if not isinstance(selected_language, str):
            raise CapabilityError("Kitten TTS 2 installation has no selected language")
        sample_rate = self.installation.sample_rate
        if sample_rate is None:
            sample_rate = 24000
        if sample_rate != 24000:
            raise RuntimeContractError("KITTEN2_TINY requires a 24000 Hz sample rate")
        voice_id, voice_key = self._resolve_voice(voice, selected_language)
        chunks = self.phonemize(
            text,
            voice=voice_id,
            language=language,
            speed=speed,
        )
        metadata = {
            "system": self.system,
            "runtime_profile": self._PROFILE,
            "family_id": self.installation.metadata.get("family_id", self.installation.id),
            "variant_id": self.installation.metadata.get("variant_id"),
            "language": selected_language,
            "voice": voice_id,
            "upstream_voice_id": voice_key,
            "speed": float(speed),
            "chunks": len(chunks),
        }
        if not chunks:
            return InferenceResult(
                audio=np.zeros(0, dtype=np.float32),
                sample_rate=sample_rate,
                metadata=metadata,
            )
        silence = np.zeros(round(0.15 * sample_rate), dtype=np.float32)
        pieces: list[np.ndarray] = []
        for index, token_ids in enumerate(chunks):
            result = self.infer(
                token_ids,
                voice=voice_id,
                language=selected_language,
                speed=speed,
                keep_start=index == 0,
            )
            pieces.append(result.audio)
            if index < len(chunks) - 1:
                pieces.append(silence)
        return InferenceResult(
            audio=np.concatenate(pieces),
            sample_rate=sample_rate,
            metadata=metadata,
        )

    def _require_runtime_int4_support(self) -> None:
        if self.installation.metadata.get("selected_quality") != "int4":
            return
        try:
            import onnxruntime
        except ImportError:
            return
        version_parts = [int(part) for part in onnxruntime.__version__.split(".") if part.isdigit()]
        version = tuple(version_parts[:2])
        if version < (1, 20):
            raise CapabilityError(
                f"KITTEN2_TINY int4 requires ONNX Runtime >=1.20.0 "
                f"(found {onnxruntime.__version__})"
            )

    @property
    def session(self) -> OnnxSession:
        if self._session is None:
            self._require_runtime_int4_support()
            try:
                model_artifact = self.installation.require_artifact("model")
            except KeyError as exc:
                raise CapabilityError(
                    "Kitten TTS 2 installation is missing its model artifact"
                ) from exc
            model_path = model_artifact.path
            family_id = self.installation.metadata.get("family_id", self.installation.id)
            if family_id == "kitten-tts-2-mini":
                model_identity = model_artifact.sha256 or digest_file(model_path)
                provider_options = json.dumps(
                    self.provider_options,
                    sort_keys=True,
                    default=repr,
                )
                session_options_identity = None if self.session_options is None else id(self)
                key = (
                    model_identity,
                    provider_preference(self.providers).requested,
                    provider_options,
                    session_options_identity,
                )
                self._shared_session_key = key
                self._session = acquire_shared_kitten2_session(
                    key,
                    lambda: OnnxSession(
                        model_path,
                        providers=self.providers,
                        provider_options=self.provider_options,
                        session_options=self.session_options,
                    ),
                )
            else:
                self._session = OnnxSession(
                    model_path,
                    providers=self.providers,
                    provider_options=self.provider_options,
                    session_options=self.session_options,
                )
        return self._session

    def close(self) -> None:
        key = self._shared_session_key
        session = self._session
        self._shared_session_key = None
        if key is not None and session is not None:
            self._session = None
            release_shared_kitten2_session(key, session)
        super().close()

    def infer(
        self,
        token_ids: Sequence[int],
        *,
        voice: str | None = None,
        language: str | None = None,
        style: np.ndarray | None = None,
        speed: float = 1.0,
        keep_start: bool = True,
        **kwargs: Any,
    ) -> InferenceResult:
        if kwargs:
            names = ", ".join(sorted(kwargs))
            raise TypeError(f"Kitten TTS 2 inference got unexpected arguments: {names}")
        if style is not None:
            raise TypeError("KITTEN2_TINY selects style from its installed voice pack")
        if not isinstance(keep_start, bool):
            raise TypeError("KITTEN2_TINY keep_start must be a bool")
        selected_language = self.installation.metadata.get("selected_language")
        if not isinstance(selected_language, str):
            raise CapabilityError("Kitten TTS 2 installation has no selected language")
        sample_rate = self.installation.sample_rate
        if sample_rate not in (None, 24000):
            raise RuntimeContractError("KITTEN2_TINY requires a 24000 Hz sample rate")
        if language is not None and language != selected_language:
            raise RuntimeContractError(
                f"Installed Kitten TTS 2 language is {selected_language!r}, not {language!r}"
            )
        voice_id, voice_key = self._resolve_voice(voice, selected_language)
        pack = self._load_voice_pack(selected_language)
        style_rows = pack[voice_key]
        specs = self._validate_graph_contract()
        model_ready_ids = KittenAdapter._tokens(token_ids, specs["input_ids"])
        phoneme_ids = model_ready_ids[0].tolist()
        framed_ids = [0, *phoneme_ids, 10, 0]
        ids = KittenAdapter._tokens(framed_ids, specs["input_ids"])
        style_row = style_rows[min(ids.shape[1] - 1, style_rows.shape[0] - 1)][None, :]
        style_input = KittenAdapter._style(style_row, specs["style"])
        speed_input = KittenAdapter._speed(speed, specs["speed"])
        outputs = self.session.run({"input_ids": ids, "style": style_input, "speed": speed_input})
        if len(outputs) != len(self._OUTPUT_TYPES):
            raise RuntimeContractError("Kitten TTS 2 graph returned an unexpected output count")
        output_map = dict(zip(self.session.output_names, outputs, strict=True))
        waveform = np.asarray(output_map["waveform"])
        durations = np.asarray(output_map["durations"])
        if waveform.dtype != np.dtype(np.float32) or waveform.ndim != 1 or waveform.size == 0:
            raise RuntimeContractError("Kitten TTS 2 waveform must be a non-empty float32 vector")
        if durations.dtype != np.dtype(np.int64) or durations.shape != (ids.shape[1],):
            raise RuntimeContractError(
                "Kitten TTS 2 durations must be an int64 vector matching input tokens"
            )
        if np.any(durations < 0) or not np.all(np.isfinite(waveform)):
            raise RuntimeContractError("Kitten TTS 2 graph returned invalid waveform or durations")

        audio = np.clip(waveform, -1.0, 1.0).astype(np.float32, copy=False)
        samples_per_frame = max(1, round(len(audio) / max(int(durations.sum()), 1)))
        samples_per_frame = max(1, round(len(audio) / max(int(durations.sum()), 1)))
        leading_trim = 0 if keep_start else max(0, int(durations[0]) - 1) * samples_per_frame
        trailing_trim = max(0, int(durations[-1]) - 1) * samples_per_frame
        actual_leading_trim = 0
        actual_trailing_trim = 0
        if leading_trim + trailing_trim + samples_per_frame < len(audio):
            end = len(audio) - trailing_trim if trailing_trim else len(audio)
            audio = audio[leading_trim:end]
            actual_leading_trim = leading_trim
            actual_trailing_trim = trailing_trim
        audio = np.ascontiguousarray(audio)
        fade_samples = min(120, len(audio) // 8)
        if fade_samples:
            audio[:fade_samples] *= np.linspace(0, 1, fade_samples, dtype=np.float32)
            audio[-fade_samples:] *= np.linspace(1, 0, fade_samples, dtype=np.float32)
        if audio.size == 0 or not np.all(np.isfinite(audio)):
            raise RuntimeContractError("Kitten TTS 2 audio must be non-empty and finite")
        return InferenceResult(
            audio=audio,
            sample_rate=24000,
            metadata={
                "system": self.system,
                "runtime_profile": self._PROFILE,
                "family_id": self.installation.metadata.get("family_id", self.installation.id),
                "variant_id": self.installation.metadata.get("variant_id"),
                "language": selected_language,
                "voice": voice_id,
                "upstream_voice_id": voice_key,
                "speed": float(speed),
                "leading_trim_samples": actual_leading_trim,
                "trailing_trim_samples": actual_trailing_trim,
                "fade_samples": fade_samples,
            },
        )

    def _resolve_voice(self, voice: str | None, language: str) -> tuple[str, str]:
        aliases = self.installation.metadata.get("voice_aliases")
        details = self.installation.metadata.get("voice_details")
        voices_by_language = self.installation.metadata.get("voices_by_language")
        if not isinstance(aliases, Mapping) or not isinstance(details, Mapping):
            raise CapabilityError("Kitten TTS 2 installation has no voice metadata")
        language_voices = (
            voices_by_language.get(language) if isinstance(voices_by_language, Mapping) else None
        )
        if not isinstance(language_voices, Sequence) or isinstance(language_voices, (str, bytes)):
            raise CapabilityError("Kitten TTS 2 installation has no selected voice inventory")
        if voice is None:
            if not language_voices or not isinstance(language_voices[0], Mapping):
                raise CapabilityError("Kitten TTS 2 installation has no default voice")
            voice_key = language_voices[0].get("key")
            voice_id = next(
                (name for name, internal_id in aliases.items() if internal_id == voice_key), None
            )
            if not isinstance(voice_id, str) or not isinstance(voice_key, str):
                raise CapabilityError("Kitten TTS 2 default voice metadata is invalid")
            return voice_id, voice_key
        if not isinstance(voice, str):
            raise VoiceNotFoundError(f"Invalid Kitten TTS 2 voice: {voice!r}")
        wanted = voice.casefold()
        hits: dict[str, str] = {}
        for voice_id, internal_id in aliases.items():
            voice_details = details.get(voice_id)
            if not isinstance(voice_details, Mapping):
                continue
            candidates = {
                voice_id.casefold(),
                internal_id.casefold(),
                str(voice_details.get("name", "")).casefold(),
                str(voice_details.get("description", "")).casefold(),
            }
            if wanted in candidates:
                hits[voice_id] = internal_id
        if len(hits) != 1:
            if len(hits) > 1:
                raise VoiceNotFoundError(
                    f"Kitten TTS 2 voice {voice!r} is ambiguous for language {language!r}"
                )
            raise VoiceNotFoundError(
                f"Kitten TTS 2 has no voice {voice!r} for language {language!r}"
            )
        voice_id, voice_key = next(iter(hits.items()))
        return voice_id, voice_key

    def _load_voice_pack(self, language: str) -> dict[str, np.ndarray]:
        if self._voice_pack is not None:
            return self._voice_pack
        voices_by_language = self.installation.metadata.get("voices_by_language")
        language_voices = (
            voices_by_language.get(language) if isinstance(voices_by_language, Mapping) else None
        )
        if not isinstance(language_voices, Sequence) or isinstance(language_voices, (str, bytes)):
            raise CapabilityError("Kitten TTS 2 installation has no selected voice inventory")
        expected_keys = {
            voice.get("key") for voice in language_voices if isinstance(voice, Mapping)
        }
        if len(expected_keys) != len(language_voices) or not expected_keys:
            raise RuntimeContractError("Kitten TTS 2 voice inventory is invalid")
        try:
            voice_path = self.installation.require_artifact("voices").path
        except KeyError as exc:
            raise CapabilityError(
                "Kitten TTS 2 installation is missing its voice-pack artifact"
            ) from exc
        try:
            with np.load(voice_path, allow_pickle=False) as archive:
                if set(archive.files) != expected_keys:
                    raise RuntimeContractError("Kitten TTS 2 NPZ keys do not match voice metadata")
                voice_pack: dict[str, np.ndarray] = {}
                for key in sorted(expected_keys):
                    values = archive[key]
                    if (
                        values.dtype != np.dtype(np.float32)
                        or values.shape != (510, 256)
                        or not np.all(np.isfinite(values))
                    ):
                        raise RuntimeContractError(
                            f"Kitten TTS 2 voice style {key!r} must be finite float32 [510, 256]"
                        )
                    voice_pack[key] = np.array(values, copy=True)
        except (OSError, ValueError, EOFError) as exc:
            raise RuntimeContractError(
                "Kitten TTS 2 voice pack is not a valid NPZ archive"
            ) from exc
        self._voice_pack = voice_pack
        return voice_pack

    def _validate_graph_contract(self) -> dict[str, TensorSpec]:
        if set(self.session.input_names) != set(self._INPUT_TYPES):
            raise RuntimeContractError("KITTEN2_TINY graph input names are invalid")
        if set(self.session.output_names) != set(self._OUTPUT_TYPES):
            raise RuntimeContractError("KITTEN2_TINY graph output names are invalid")
        input_specs = {spec.name: spec for spec in self.session.input_specs}
        output_specs = {spec.name: spec for spec in self.session.output_specs}
        if set(input_specs) != set(self._INPUT_TYPES) or set(output_specs) != set(
            self._OUTPUT_TYPES
        ):
            raise RuntimeContractError("KITTEN2_TINY graph tensor specifications are incomplete")
        for name, expected_type in self._INPUT_TYPES.items():
            if input_specs[name].ort_type != expected_type:
                raise RuntimeContractError(f"KITTEN2_TINY input {name!r} must use {expected_type}")
        for name, expected_type in self._OUTPUT_TYPES.items():
            if output_specs[name].ort_type != expected_type:
                raise RuntimeContractError(f"KITTEN2_TINY output {name!r} must use {expected_type}")
        if len(input_specs["input_ids"].shape) != 2 or input_specs["input_ids"].shape[0] != 1:
            raise RuntimeContractError("KITTEN2_TINY input_ids must have shape [1, tokens]")
        if input_specs["style"].shape != (1, 256):
            raise RuntimeContractError("KITTEN2_TINY style must have shape [1, 256]")
        if input_specs["speed"].shape != (1,):
            raise RuntimeContractError("KITTEN2_TINY speed must have shape [1]")
        if len(output_specs["waveform"].shape) != 1 or len(output_specs["durations"].shape) != 1:
            raise RuntimeContractError("KITTEN2_TINY outputs must be one-dimensional vectors")
        return input_specs
