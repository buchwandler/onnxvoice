"""Build official Kitten TTS 2 Pico, Nano, and Mini catalog entries."""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np

from . import kitten as legacy_kitten

SEED_KIND = "kitten-tts-2-tiny-seed"
RUNTIME_PROFILE = "KITTEN2_TINY"
FAMILIES = ("pico", "nano", "mini")
QUALITIES = ("int8", "int4")


class CatalogError(ValueError):
    """Raised when official Kitten TTS 2 metadata or artifacts are invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CatalogError(message)


def _safe_name(value: Any, label: str) -> str:
    _require(
        isinstance(value, str) and legacy_kitten._SAFE_FILENAME_RE.fullmatch(value) is not None,
        f"{label} is unsafe: {value!r}",
    )
    return cast(str, value)


def _text(value: Any, label: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()), f"{label} must be non-empty text")
    return cast(str, value)


def _validate_seed(seed: Any) -> dict[str, Any]:
    if not isinstance(seed, Mapping) or set(seed) != {"schema", "kind", "families"}:
        raise CatalogError("Kitten TTS 2 seed must contain exactly schema, kind, and families")
    if type(seed.get("schema")) is not int or seed["schema"] != 1:
        raise CatalogError("Kitten TTS 2 seed schema must be 1")
    if seed.get("kind") != SEED_KIND:
        raise CatalogError("Unexpected Kitten TTS 2 seed kind")
    families = seed.get("families")
    expected_ids = {f"kitten-tts-2-{family}" for family in FAMILIES}
    if not isinstance(families, Mapping) or set(families) != expected_ids:
        raise CatalogError("Kitten TTS 2 seed must contain exactly pico, nano, and mini families")
    for family_id, item in families.items():
        if not isinstance(item, Mapping) or set(item) != {"repository", "revision", "license"}:
            raise CatalogError(f"{family_id}: family seed fields do not match the contract")
        family = family_id.removeprefix("kitten-tts-2-")
        if item["repository"] != f"KittenML/kitten-tts-2-{family}":
            raise CatalogError(f"{family_id}: repository does not match the canonical family ID")
        revision = item["revision"]
        if not isinstance(revision, str) or legacy_kitten._SHA_RE.fullmatch(revision) is None:
            raise CatalogError(
                f"{family_id}: revision must be an immutable lowercase 40-character SHA"
            )
        _text(item["license"], f"{family_id} license")
    return cast(dict[str, Any], seed)


def load_seed(path: Path) -> dict[str, Any]:
    """Load and validate the separately versioned official-family seed."""
    try:
        seed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CatalogError(f"Unable to read Kitten TTS 2 seed: {path}") from exc
    return _validate_seed(seed)


def _config_languages(
    config: Mapping[str, Any], family_id: str
) -> tuple[list[str], dict[str, Any]]:
    raw_languages = config.get("languages")
    raw_voices = config.get("voices")
    if not isinstance(raw_languages, Mapping) or not raw_languages:
        raise CatalogError(f"{family_id}: languages must be a non-empty object")
    if not isinstance(raw_voices, Mapping):
        raise CatalogError(f"{family_id}: voices must be an object")
    raw_codes = list(raw_languages)
    _require(
        all(isinstance(code, str) for code in raw_codes), f"{family_id}: invalid language code"
    )
    language_codes = sorted(cast(list[str], raw_codes))
    for code in language_codes:
        _safe_name(code, f"{family_id} language code")
    _require(
        set(language_codes) == set(raw_voices),
        f"{family_id}: language and voice inventories differ",
    )
    return language_codes, dict(raw_languages)


def _validate_voice_pack(payload: bytes, filename: str, expected_keys: set[str]) -> None:
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            actual_keys = set(archive.files)
            _require(
                actual_keys == expected_keys,
                f"{filename}: NPZ keys do not match config.json voices",
            )
            for key in sorted(actual_keys):
                values = archive[key]
                _require(
                    values.dtype == np.dtype(np.float32)
                    and values.shape == (510, 256)
                    and bool(np.isfinite(values).all()),
                    f"{filename}/{key}: expected finite float32 [510, 256] voice style data",
                )
    except (OSError, ValueError, EOFError) as exc:
        raise CatalogError(f"{filename}: invalid NPZ voice pack") from exc


def _build_family(family_id: str, seed: Mapping[str, Any]) -> dict[str, Any]:
    family = family_id.removeprefix("kitten-tts-2-")
    repository = cast(str, seed["repository"])
    revision = cast(str, seed["revision"])
    tree = legacy_kitten._repository_tree(repository, revision)
    config_path = "config.json"
    _require(config_path in tree, f"{repository}: missing upstream {config_path}")
    config = legacy_kitten._decode_json(
        legacy_kitten._read_url(
            legacy_kitten.huggingface_resolve_url(repository, revision, config_path)
        ),
        f"{repository}/{config_path}",
    )
    _require(isinstance(config, Mapping), f"{repository}/config.json must contain an object")
    _require(config.get("type") == RUNTIME_PROFILE, f"{repository}: unsupported runtime type")
    _require(config.get("family") == family, f"{repository}: family does not match the seed")
    name = _text(config.get("name"), f"{repository}: name")
    version = _text(config.get("version"), f"{repository}: version")
    sample_rate = config.get("sample_rate")
    _require(
        type(sample_rate) is int and sample_rate == 24000,
        f"{repository}: sample_rate must be 24000",
    )
    default_language = _text(config.get("default_language"), f"{repository}: default_language")
    default_quality = config.get("default_weights")
    _require(default_quality in QUALITIES, f"{repository}: default_weights must be int8 or int4")
    language_codes, languages = _config_languages(config, family_id)
    _require(default_language in languages, f"{repository}: default language is not advertised")

    raw_voice_map = config.get("voices")
    assert isinstance(raw_voice_map, Mapping)
    model_files_by_language: dict[str, dict[str, str]] = {}
    voices_by_language: dict[str, list[dict[str, str]]] = {}
    voice_aliases: dict[str, str] = {}
    voice_details: dict[str, dict[str, str]] = {}
    for language in language_codes:
        entry = languages[language]
        _require(
            isinstance(entry, Mapping), f"{family_id}/{language}: language entry must be an object"
        )
        model_files = entry.get("model_files")
        _require(
            isinstance(model_files, Mapping) and set(model_files) == set(QUALITIES),
            f"{family_id}/{language}: model_files must declare int8 and int4",
        )
        model_files_by_language[language] = {
            quality: _safe_name(
                model_files[quality], f"{family_id}/{language}/{quality} model filename"
            )
            for quality in QUALITIES
        }
        model_file = _safe_name(entry.get("model_file"), f"{family_id}/{language} model_file")
        _require(
            model_file == model_files_by_language[language]["int8"],
            f"{family_id}/{language}: model_file does not match the int8 graph",
        )
        for quality, filename in model_files_by_language[language].items():
            _require(
                filename.endswith(".onnx"),
                f"{family_id}/{language}/{quality}: model must be ONNX",
            )
            _require(filename in tree, f"{repository}: missing upstream artifact {filename}")

        voice_filename = _safe_name(entry.get("voices"), f"{family_id}/{language} voices filename")
        _require(
            voice_filename.endswith(".npz") and voice_filename in tree,
            f"{repository}: missing voice pack {voice_filename}",
        )
        raw_voices = raw_voice_map[language]
        _require(
            isinstance(raw_voices, list) and bool(raw_voices),
            f"{family_id}/{language}: voices must be non-empty",
        )
        voice_records: list[dict[str, str]] = []
        language_keys: set[str] = set()
        language_names: set[str] = set()
        for raw_voice in raw_voices:
            _require(
                isinstance(raw_voice, Mapping),
                f"{family_id}/{language}: voice metadata must be an object",
            )
            key = _safe_name(raw_voice.get("key"), f"{family_id}/{language} upstream voice key")
            public_name = _text(raw_voice.get("name"), f"{family_id}/{language} voice name")
            description = _text(
                raw_voice.get("description"),
                f"{family_id}/{language}/{public_name} description",
            )
            _require(
                key not in language_keys and public_name not in language_names,
                f"{family_id}/{language}: duplicate voice key or name",
            )
            language_keys.add(key)
            language_names.add(public_name)
            voice_id = f"{language}-{key}"
            voice_aliases[voice_id] = key
            voice_details[voice_id] = {
                "id": voice_id,
                "name": public_name,
                "description": description,
                "upstream_voice_id": key,
                "language": language,
                "locale": language,
                "language_label": language,
                "gender": "unknown",
            }
            voice_records.append({"key": key, "name": public_name, "description": description})
        voices_by_language[language] = voice_records

        payload = legacy_kitten._read_url(
            legacy_kitten.huggingface_resolve_url(repository, revision, voice_filename)
        )
        size, digest = legacy_kitten._artifact_integrity(
            repository, revision, voice_filename, tree[voice_filename]
        )
        _require(
            len(payload) == size,
            f"{voice_filename}: downloaded size does not match repository metadata",
        )
        _require(
            hashlib.sha256(payload).hexdigest() == digest,
            f"{voice_filename}: checksum does not match repository metadata",
        )
        _validate_voice_pack(payload, voice_filename, language_keys)

    model_artifacts: list[dict[str, Any]] = []
    for quality in QUALITIES:
        by_filename: dict[str, list[str]] = {}
        for language in language_codes:
            filename = model_files_by_language[language][quality]
            by_filename.setdefault(filename, []).append(language)
        for filename, sharing_languages in sorted(by_filename.items()):
            _require(
                len(sharing_languages) == 1 or len(sharing_languages) == len(language_codes),
                f"{family_id}/{quality}: graph is shared by only part of the language inventory",
            )
            component = (
                "shared" if len(sharing_languages) == len(language_codes) else sharing_languages[0]
            )
            size, sha256 = legacy_kitten._artifact_integrity(
                repository, revision, filename, tree[filename]
            )
            model_artifacts.append(
                {
                    "role": "model",
                    "format": "onnx",
                    "filename": filename,
                    "url": legacy_kitten.huggingface_resolve_url(repository, revision, filename),
                    "size": size,
                    "sha256": sha256,
                    "component": component,
                    "quality": quality,
                }
            )
    voice_artifacts: list[dict[str, Any]] = []
    for language in language_codes:
        filename = cast(str, languages[language]["voices"])
        size, sha256 = legacy_kitten._artifact_integrity(
            repository, revision, filename, tree[filename]
        )
        voice_artifacts.append(
            {
                "role": "voices",
                "format": "npz",
                "filename": filename,
                "url": legacy_kitten.huggingface_resolve_url(repository, revision, filename),
                "size": size,
                "sha256": sha256,
                "component": language,
            }
        )

    variant_ids = {
        language: {quality: f"{family_id}-{language}-{quality}" for quality in QUALITIES}
        for language in language_codes
    }
    metadata = {
        "family": family,
        "language_codes": language_codes,
        "default_language": default_language,
        "default_quality": default_quality,
        "variant_ids": variant_ids,
        "model_files": model_files_by_language,
        "voices_by_language": voices_by_language,
        "voice_details": voice_details,
        "frontend": {
            "profile": f"kitten-tts-2-tiny-{config.get('phonemizer')}",
            "phonemizer": config.get("phonemizer"),
            "vocab": config.get("vocab"),
            "g2p_dir": config.get("g2p_dir"),
        },
    }
    model = {
        "id": family_id,
        "aliases": [],
        "name": name,
        "version": version,
        "language": "multi",
        "sample_rate": sample_rate,
        "quality": None,
        "runtime": {"profile": RUNTIME_PROFILE},
        "upstream": {
            "provider": "huggingface",
            "repository": repository,
            "revision": revision,
            "license": seed["license"],
        },
        "artifacts": [*model_artifacts, *voice_artifacts],
        "voice_aliases": voice_aliases,
        "speed_priors": {},
        "metadata": metadata,
    }
    return model


def build_models(seed: Any) -> dict[str, dict[str, Any]]:
    """Build normalized family entries from an immutable official-model seed."""
    validated_seed = _validate_seed(seed)
    families = validated_seed["families"]
    return {
        family_id: _build_family(family_id, cast(Mapping[str, Any], families[family_id]))
        for family_id in sorted(families)
    }
