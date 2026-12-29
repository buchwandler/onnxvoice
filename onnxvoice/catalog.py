from __future__ import annotations

import builtins
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from platformdirs import user_cache_path

from .errors import AssetNotFoundError, CatalogError, OfflineError
from .inventory import VALID_GENDERS, language_base, normalize_language_tag
from .store import FileLock, ProgressCallback
from .types import (
    Artifact,
    AssetProgress,
    CatalogItem,
    validate_relative_path,
    validate_safe_component,
)

POCKET_ARTIFACT_ROLES = frozenset(
    {
        "bundle_metadata",
        "tokenizer",
        "bos_conditioning",
        "flow_lm_main",
        "flow_lm_flow",
        "mimi_decoder",
        "text_conditioner",
    }
)
_POCKET_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_POCKET_HF_REPOSITORY_RE = re.compile(r"^[^/\\\s]+/[^/\\\s]+$")
_POCKET_HF_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_ST_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ST_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_ST_REPOSITORY_RE = re.compile(r"^[^/\\\s]+/[^/\\\s]+$")
_ST_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
ST_MODEL_COMPONENTS = frozenset(
    {"duration_predictor", "text_encoder", "vector_estimator", "vocoder"}
)
ST_ARTIFACT_ROLES = frozenset({"config", "unicode_indexer", "model", "voice_style"})

_SOPRO_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SOPRO_LANGUAGE_RE = re.compile(r"^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*$")
_SOPRO_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SOPRO_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SOPRO_ARTIFACT_ROLES = frozenset({"manifest", "tokenizer", "graph", "shard"})

POCKET_QUALIFIED_ROLES = frozenset(
    {"flow_lm_main", "flow_lm_flow", "mimi_decoder", "text_conditioner"}
)
POCKET_OPTIONAL_QUALIFIED_ROLES: frozenset[str] = frozenset()
POCKET_SOURCE_REPOSITORY = "theoracleguy/pocket-tts-onnx-v2"

_KITTEN2_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_KITTEN2_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_KITTEN2_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_KITTEN2_RUNTIME_NAMESPACES = frozenset({"decoder", "lm", "speaker", "tokenizer", "voices"})
DEFAULT_SOURCES = {
    "piper": "https://raw.githubusercontent.com/buchwandler/piper-onnx-voices/main/catalog/voices.json",
    "kokoro": "https://raw.githubusercontent.com/buchwandler/kokoro-onnx-models/main/catalog/models.json",
    "pocket": "https://raw.githubusercontent.com/buchwandler/pocket-onnx-bundles/main/catalog/bundles.json",
    "supertonic": "https://raw.githubusercontent.com/buchwandler/supertonic-onnx-bundles/main/catalog/bundles.json",
    "kitten": "https://raw.githubusercontent.com/buchwandler/kitten-onnx-bundles/main/catalog/models.json",
    "inflect": "https://raw.githubusercontent.com/buchwandler/inflect-onnx-bundles/main/catalog/models.json",
    "sopro": "https://raw.githubusercontent.com/buchwandler/sopro-onnx-bundles/main/catalog/bundles.json",
    "chatterbox": "https://raw.githubusercontent.com/buchwandler/chatterbox-onnx-bundles/main/catalog/bundles.json",
    "qwen3": "https://raw.githubusercontent.com/buchwandler/qwen3-onnx-bundles/main/catalog/bundles.json",
    "kitten2": "https://raw.githubusercontent.com/buchwandler/kitten2-onnx-bundles/main/catalog/bundles.json",
    "phonon": "https://raw.githubusercontent.com/buchwandler/phonon-onnx-bundles/main/catalog/bundles.json",
}
_KOKORO_LANGUAGE_ROUTER_LAYOUT = "language-router-onnx-v1"
_KOKORO_LANGUAGE_ROUTER_MODELS = {"en": "model_en", "de": "model_de"}
_KOKORO_LANGUAGE_ROUTER_COMPONENTS = frozenset(_KOKORO_LANGUAGE_ROUTER_MODELS.values())
_KOKORO_CLONING_MODEL_COMPONENTS = frozenset(
    {
        "reference_wavlm",
        "reference_encoders",
        "reference_mapper",
        "prosody",
        "curves",
        "decoder",
    }
)


@dataclass(slots=True)
class CatalogClient:
    """Read and normalize configured system catalogs.


    A catalog load can read the network when cached data is stale or missing. In
    offline mode, only cached catalog data is available.
    """

    cache_dir: Path | None = None
    sources: dict[str, str] | None = None
    ttl_seconds: int = 24 * 60 * 60
    offline: bool = False

    def __post_init__(self) -> None:
        cache_root = Path(self.cache_dir or user_cache_path("onnxvoice")) / "catalogs"
        self.cache_dir = cache_root
        cache_root.mkdir(parents=True, exist_ok=True)
        merged = dict(DEFAULT_SOURCES)
        if self.sources:
            merged.update(self.sources)
        for system in tuple(merged):
            env_name = f"ONNXVOICE_{system.upper()}_CATALOG"
            if os.environ.get(env_name):
                merged[system] = os.environ[env_name]
        self.sources = merged

    def systems(self) -> tuple[str, ...]:
        """Return configured systems with catalog sources."""
        return tuple(sorted(self.sources or {}))

    def _cache_path(self, system: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f"{system}.json"

    @staticmethod
    def _cache_generation(path: Path) -> tuple[int, int, int, int, int] | None:
        """Return a stat fingerprint that changes when atomic cache publication replaces a file."""
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )

    def _catalog_lock_path(self, system: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir.parent / "locks" / "catalog" / f"{system}.lock"

    def _read_source(self, source: str) -> bytes:
        if source.startswith(("http://", "https://")):
            if self.offline:
                raise OfflineError(f"Catalog source requires network access: {source}")
            request = urllib.request.Request(source, headers={"User-Agent": "onnxvoice/0"})
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read()
        return Path(source).expanduser().read_bytes()

    def load_raw(
        self,
        system: str,
        *,
        refresh: bool = False,
        progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Load raw catalog data from cache or its configured source.

        Network access occurs when the cache cannot satisfy the request and offline
        mode is disabled. ``refresh=True`` bypasses normal cache freshness, but callers
        waiting behind an overlapping refresh reuse a cache generation published after
        they began waiting. Calls that start after publication perform their own refresh.
        """
        system = system.lower()
        if not self.sources or system not in self.sources:
            raise CatalogError(f"No catalog source configured for system {system!r}")
        self._emit(progress, AssetProgress("catalog_started", ref=system))
        cache_path = self._cache_path(system)

        def cached(
            generation: tuple[int, int, int, int, int] | None,
            *,
            accept_refresh: bool = False,
        ) -> dict[str, Any] | None:
            fresh = (
                generation is not None
                and time.time_ns() - generation[3] < self.ttl_seconds * 1_000_000_000
            )
            if generation is not None and (
                accept_refresh or ((fresh or self.offline) and not refresh)
            ):
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                self._emit(progress, AssetProgress("catalog_cached", ref=system))
                return data
            return None

        # Snapshot before waiting. For refreshes, this distinguishes our own forced
        # fetch from a newer cache another overlapping caller has already published.
        cache_generation = self._cache_generation(cache_path)
        data = cached(cache_generation)
        if data is not None:
            return data

        with FileLock(self._catalog_lock_path(system)):
            current_generation = self._cache_generation(cache_path)
            if refresh and not self.offline and current_generation != cache_generation:
                data = cached(current_generation, accept_refresh=True)
                if data is not None:
                    return data
            data = cached(current_generation)
            if data is not None:
                return data
            payload = self._read_source(self.sources[system])
            try:
                data = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise CatalogError(f"Invalid JSON in {system} catalog") from exc
            tmp = cache_path.with_suffix(".json.tmp")
            tmp.write_bytes(payload)
            os.replace(tmp, cache_path)

        self._emit(progress, AssetProgress("catalog_completed", ref=system))
        return data

    def list(
        self,
        system: str,
        *,
        refresh: bool = False,
        progress: ProgressCallback | None = None,
    ) -> builtins.list[CatalogItem]:
        """Return parsed catalog items for a system."""
        system = system.lower()
        raw = self.load_raw(system, refresh=refresh, progress=progress)
        if system == "chatterbox":
            return _parse_chatterbox(raw)
        if system == "qwen3":
            return _parse_qwen3(raw)
        if system == "kitten2":
            return _parse_kitten2(raw)
        if system == "piper":
            return _parse_piper(raw)
        if system == "kokoro":
            return _parse_kokoro(raw)
        if system == "pocket":
            return _parse_pocket(raw)
        if system == "supertonic":
            return _parse_supertonic(raw)
        if system == "kitten":
            return _parse_kitten(raw)
        if system == "sopro":
            return _parse_sopro(raw)
        if system == "inflect":
            return _parse_inflect(raw)
        if system == "phonon":
            return _parse_phonon(raw)
        raise CatalogError(f"No parser for system {system!r}")

    def resolve(
        self,
        ref: str,
        *,
        refresh: bool = False,
        quality: str | None = None,
        language: str | None = None,
        distribution: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> CatalogItem:
        """Resolve a canonical reference or alias to a selected catalog item.


        This may load the system catalog and can perform network I/O. Quality and
        distribution select system-specific artifact variants.
        """
        system, item_id = parse_ref(ref)
        if language is not None and system != "kitten":
            raise AssetNotFoundError(
                "Language selection is only supported for official Kitten TTS 2 families"
            )
        if system == "chatterbox":
            item = next(
                (
                    candidate
                    for candidate in self.list(system, refresh=refresh, progress=progress)
                    if candidate.id == item_id or item_id in candidate.aliases
                ),
                None,
            )
            if item is None:
                raise AssetNotFoundError(f"Unknown catalog item: {ref}")
            return _select_chatterbox_profile(item, quality)
        if system == "qwen3":
            item = next(
                (
                    candidate
                    for candidate in self.list(system, refresh=refresh, progress=progress)
                    if candidate.id == item_id or item_id in candidate.aliases
                ),
                None,
            )
            if item is None:
                raise AssetNotFoundError(f"Unknown catalog item: {ref}")
            return _select_qwen3_profile(item, quality)
        if system == "kokoro":
            raw = self.load_raw(system, refresh=refresh, progress=progress)
            models = _kokoro_models(raw)
            entry = models.get(item_id)
            if entry is None:
                # Check aliases
                for mid, mentry in models.items():
                    aliases = mentry.get("aliases") or ()
                    if item_id in aliases:
                        entry = mentry
                        item_id = mid
                        break
            if entry is None:
                raise AssetNotFoundError(f"Unknown catalog item: {ref}")
            item = _parse_kokoro_entry(item_id, entry, distribution=distribution)
        else:
            items = self.list(system, refresh=refresh, progress=progress)
            item = None
            requested_variant_id = None
            for candidate in items:
                if candidate.id == item_id or item_id in candidate.aliases:
                    item = candidate
                    break
            if item is None and system == "kitten":
                for candidate in items:
                    runtime = candidate.metadata.get("runtime")
                    if not isinstance(runtime, Mapping) or runtime.get("profile") != "KITTEN2_TINY":
                        continue
                    variant_ids = candidate.metadata.get("variant_ids")
                    if not isinstance(variant_ids, Mapping):
                        continue
                    if any(
                        isinstance(by_quality, Mapping) and item_id in by_quality.values()
                        for by_quality in variant_ids.values()
                    ):
                        item = candidate
                        requested_variant_id = item_id
                        break
            if item is None:
                raise AssetNotFoundError(f"Unknown catalog item: {ref}")
            runtime = item.metadata.get("runtime")
            if (
                item.system == "kitten"
                and isinstance(runtime, Mapping)
                and runtime.get("profile") == "KITTEN2_TINY"
            ):
                return _select_kitten_tiny_variant(
                    item,
                    language=language,
                    quality=quality,
                    distribution=distribution,
                    requested_variant_id=requested_variant_id,
                )
            if language is not None:
                raise AssetNotFoundError(f"{ref} does not support language selection")
        assert item is not None
        if item.system == "supertonic" and quality is not None:
            raise AssetNotFoundError("Supertonic has no quality profiles")
        if item.system == "sopro":
            return _select_sopro_profile(item, quality)
        if item.system == "pocket":
            return _select_pocket_profile(item, quality)
        if item.system == "phonon":
            return _select_phonon_profile(item, quality)
        selected_quality = quality
        model_artifacts = [
            artifact
            for artifact in item.artifacts
            if artifact.role == "model"
            and not (item.system == "kokoro" and artifact.component == _KOKORO_INNO_GRAPH_COMPONENT)
        ]
        if selected_quality is None and len(model_artifacts) > 1:
            selected_quality = (
                "fp32"
                if any(a.quality == "fp32" for a in model_artifacts)
                else model_artifacts[0].quality
            )
        if selected_quality is None:
            return item
        artifacts = tuple(
            artifact
            for artifact in item.artifacts
            if (
                artifact.role != "model"
                or (item.system == "kokoro" and artifact.component == _KOKORO_INNO_GRAPH_COMPONENT)
                or artifact.quality in {None, selected_quality}
            )
        )
        if not any(
            artifact.role == "model"
            and not (item.system == "kokoro" and artifact.component == _KOKORO_INNO_GRAPH_COMPONENT)
            for artifact in artifacts
        ):
            raise AssetNotFoundError(
                f"{ref} has no model artifact with quality={selected_quality!r}"
            )
        return CatalogItem(
            system=item.system,
            id=item.id,
            kind=item.kind,
            artifacts=artifacts,
            aliases=item.aliases,
            sample_rate=item.sample_rate,
            voices=item.voices,
            default_voice=item.default_voice,
            metadata={**item.metadata, "selected_quality": selected_quality},
        )

    @staticmethod
    def _emit(progress: ProgressCallback | None, event: AssetProgress) -> None:
        if progress is not None:
            progress(event)


def parse_ref(ref: str) -> tuple[str, str]:
    if ":" not in ref:
        raise ValueError(
            "Expected reference in the form 'system:id', e.g. piper:en_US-lessac-medium"
        )
    system, item_id = ref.split(":", 1)
    if not system or not item_id:
        raise ValueError(f"Invalid reference: {ref!r}")
    return system.lower(), item_id


def _parse_piper(data: dict[str, Any]) -> list[CatalogItem]:
    voices = data.get("voices")
    if not isinstance(voices, dict):
        raise CatalogError("Piper catalog is missing the 'voices' mapping")
    source = data.get("source") or {}
    if not isinstance(source, dict):
        raise CatalogError("Piper catalog source metadata must be an object")
    result: list[CatalogItem] = []
    for voice_id, entry in voices.items():
        artifacts: list[Artifact] = []
        for key, raw in (entry.get("artifacts") or {}).items():
            artifacts.append(
                Artifact(
                    role=str(raw.get("role") or key),
                    filename=str(raw.get("filename") or Path(str(raw.get("path", key))).name),
                    url=raw.get("url"),
                    size=raw.get("size"),
                    md5=raw.get("md5"),
                    quality=raw.get("quality"),
                    component=raw.get("component"),
                    format=raw.get("format"),
                    metadata={"path": raw.get("path"), **(raw.get("metadata") or {})},
                )
            )
        language = entry.get("language") or {}
        result.append(
            CatalogItem(
                system="piper",
                id=str(entry.get("id") or voice_id),
                kind="voice",
                artifacts=tuple(artifacts),
                aliases=tuple(entry.get("aliases") or ()),
                metadata={
                    "language": language,
                    "quality": entry.get("quality"),
                    "name": entry.get("name"),
                    "gender": entry.get("gender"),
                    "num_speakers": entry.get("num_speakers"),
                    "speaker_id_map": entry.get("speaker_id_map") or {},
                    "source_revision": source.get("revision"),
                    "source_repository": source.get("repository"),
                    "requested_revision": source.get("requested_revision"),
                },
            )
        )
    return result


def _normalize_kokoro_runtime(
    entry: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Copy and normalize Kokoro runtime and ONNX contract metadata."""
    raw_runtime = entry.get("runtime") or {}
    if not isinstance(raw_runtime, Mapping):
        raise CatalogError("Kokoro runtime metadata must be an object")
    runtime = dict(raw_runtime)
    raw_contract = entry.get("onnx_contract") or {}
    if not isinstance(raw_contract, Mapping):
        raise CatalogError("Kokoro ONNX contract metadata must be an object")
    onnx_contract = dict(raw_contract)
    raw_timing = onnx_contract.get("timing") or {}
    if not isinstance(raw_timing, Mapping):
        raise CatalogError("Kokoro ONNX timing metadata must be an object")
    runtime_output = runtime.get("timings_output")
    contract_output = raw_timing.get("output")
    if (
        isinstance(runtime_output, str)
        and runtime_output
        and isinstance(contract_output, str)
        and contract_output
        and runtime_output != contract_output
    ):
        raise CatalogError(
            "Conflicting Kokoro timing declarations: "
            f"runtime.timings_output={runtime_output!r} conflicts with "
            f"onnx_contract.timing.output={contract_output!r}"
        )
    if isinstance(contract_output, str) and contract_output:
        runtime["timings_output"] = contract_output
    return runtime, onnx_contract


_KOKORO_INNO_ID = "inno-v0.2"
_KOKORO_INNO_GRAPH_COMPONENT = "inno_voicepack"
_KOKORO_INNO_METADATA_COMPONENT = "inno_tuner"
_KOKORO_SPLIT_MODEL_COMPONENTS = frozenset({"prosody", "curves", "decoder"})
_KOKORO_INNO_LAYOUTS = frozenset({"single", "single-onnx-v1", "split", "multi", "split-onnx-v1"})


def _validate_kokoro_language_router(
    entry: Mapping[str, Any], runtime: Mapping[str, Any], artifacts: Sequence[Artifact]
) -> None:
    if runtime.get("layout") != _KOKORO_LANGUAGE_ROUTER_LAYOUT:
        return

    language_models = runtime.get("language_models")
    if not isinstance(language_models, Mapping):
        raise CatalogError("Kokoro language-router requires runtime.language_models")
    if dict(language_models) != _KOKORO_LANGUAGE_ROUTER_MODELS:
        raise CatalogError(
            "Kokoro language-router runtime.language_models must map en to model_en "
            "and de to model_de"
        )

    language_codes = entry.get("language_codes")
    if not isinstance(language_codes, (list, tuple)):
        raise CatalogError("Kokoro language-router requires language_codes including en and de")
    normalized_codes = {language_base(code) for code in language_codes}
    if not set(_KOKORO_LANGUAGE_ROUTER_MODELS) <= normalized_codes:
        raise CatalogError("Kokoro language-router language_codes must include en and de")

    model_artifacts = [artifact for artifact in artifacts if artifact.role == "model"]
    unexpected = {
        artifact.component for artifact in model_artifacts
    } - _KOKORO_LANGUAGE_ROUTER_COMPONENTS
    if unexpected:
        raise CatalogError(
            "Kokoro language-router has unsupported model components: "
            + ", ".join(sorted(str(component) for component in unexpected))
        )

    seen: set[tuple[str | None, str | None]] = set()
    for artifact in model_artifacts:
        identity = (artifact.component, artifact.quality)
        if identity in seen:
            raise CatalogError(
                "Kokoro language-router has duplicate model component/quality "
                f"combination {identity!r}"
            )
        seen.add(identity)

    qualities = {artifact.quality for artifact in model_artifacts}
    selected_qualities: set[str | None] = {
        quality for quality in qualities if quality is not None
    } or {None}
    for quality in selected_qualities:
        selected = [
            artifact
            for artifact in model_artifacts
            if artifact.quality is None or artifact.quality == quality
        ]
        counts = {
            component: sum(artifact.component == component for artifact in selected)
            for component in _KOKORO_LANGUAGE_ROUTER_COMPONENTS
        }
        missing = {component for component, count in counts.items() if count == 0}
        if missing:
            raise CatalogError(
                f"Kokoro language-router quality {quality!r} is missing model components: "
                + ", ".join(sorted(missing))
            )
        duplicates = {component for component, count in counts.items() if count > 1}
        if duplicates:
            raise CatalogError(
                f"Kokoro language-router quality {quality!r} has duplicate model components: "
                + ", ".join(sorted(duplicates))
            )


def _normalize_kokoro_voice_enrollers(
    runtime: Mapping[str, Any], artifacts: Sequence[Artifact]
) -> tuple[Mapping[str, Any], ...] | None:
    """Keep only capabilities whose assets are included in the selected distribution."""
    capabilities = runtime.get("voice_enrollers")
    if capabilities is None:
        return None
    if not isinstance(capabilities, (list, tuple)):
        raise CatalogError("Kokoro runtime voice_enrollers must be a list")
    available: list[Mapping[str, Any]] = []
    seen_ids: set[str] = set()
    for capability in capabilities:
        if not isinstance(capability, Mapping):
            raise CatalogError("Kokoro voice enroller declarations must be objects")
        enroller_id = capability.get("id")
        if not isinstance(enroller_id, str) or not enroller_id:
            raise CatalogError("Kokoro voice enroller declaration is missing its id")
        if enroller_id in seen_ids:
            raise CatalogError(f"Kokoro voice enroller id {enroller_id!r} is duplicated")
        seen_ids.add(enroller_id)
        if not isinstance(capability.get("kind"), str) or not capability["kind"]:
            raise CatalogError(f"Kokoro voice enroller {enroller_id!r} is missing its kind")
        if enroller_id != _KOKORO_INNO_ID:
            available.append(capability)
            continue

        expected = {
            "kind": "kokoro-voicepack-tuner",
            "input": "reference-audio",
            "model_component": _KOKORO_INNO_GRAPH_COMPONENT,
            "metadata_component": _KOKORO_INNO_METADATA_COMPONENT,
        }
        for key, value in expected.items():
            if capability.get(key) != value:
                raise CatalogError(f"Kokoro Inno capability has invalid {key!r}")
        if capability.get("transcript_required") is not False:
            raise CatalogError("Kokoro Inno capability must declare transcript_required=false")
        for key, expected_seconds in (
            ("min_seconds", 3.0),
            ("recommended_seconds", 5.0),
            ("max_seconds", 30.0),
        ):
            actual = capability.get(key)
            if isinstance(actual, bool) or not isinstance(actual, (int, float)):
                raise CatalogError(f"Kokoro Inno capability has invalid {key!r}")
            try:
                actual_value = float(actual)
            except (OverflowError, ValueError):
                raise CatalogError(f"Kokoro Inno capability has invalid {key!r}") from None
            if not math.isfinite(actual_value) or actual_value != expected_seconds:
                raise CatalogError(f"Kokoro Inno capability has invalid {key!r}")
        output = capability.get("output")
        shape = output.get("shape") if isinstance(output, Mapping) else None
        if (
            not isinstance(output, Mapping)
            or output.get("format") != "kokoro-voicepack-v1"
            or not isinstance(shape, (list, tuple))
            or tuple(shape) != (510, 1, 256)
            or output.get("dtype") != "float32"
        ):
            raise CatalogError("Kokoro Inno capability has an invalid output contract")

        graph_artifacts = [
            artifact
            for artifact in artifacts
            if artifact.role == "model" and artifact.component == _KOKORO_INNO_GRAPH_COMPONENT
        ]
        metadata_artifacts = [
            artifact
            for artifact in artifacts
            if artifact.role == "metadata" and artifact.component == _KOKORO_INNO_METADATA_COMPONENT
        ]
        if not graph_artifacts and not metadata_artifacts:
            continue
        if len(graph_artifacts) != 1 or len(metadata_artifacts) != 1:
            raise CatalogError(
                "Kokoro Inno distribution requires one model:inno_voicepack and "
                "one metadata:inno_tuner artifact"
            )

        layout = runtime.get("layout", "single")
        if not isinstance(layout, str) or layout not in _KOKORO_INNO_LAYOUTS:
            raise CatalogError(f"Kokoro Inno capability does not support layout {layout!r}")
        base_models = [
            artifact
            for artifact in artifacts
            if artifact.role == "model" and artifact.component != _KOKORO_INNO_GRAPH_COMPONENT
        ]
        if not base_models:
            raise CatalogError("Kokoro Inno distribution is missing its base model artifacts")
        for quality in {artifact.quality for artifact in base_models}:
            selected_models = [
                artifact for artifact in base_models if artifact.quality in {None, quality}
            ]
            components = {artifact.component for artifact in selected_models}
            if layout in {"single", "single-onnx-v1"}:
                if None not in components:
                    raise CatalogError(
                        f"Kokoro Inno quality {quality!r} is missing its single base model"
                    )
            elif not components >= _KOKORO_SPLIT_MODEL_COMPONENTS:
                missing = _KOKORO_SPLIT_MODEL_COMPONENTS - components
                raise CatalogError(
                    f"Kokoro Inno quality {quality!r} is missing base model components: "
                    + ", ".join(sorted(missing))
                )

        graph, metadata = graph_artifacts[0], metadata_artifacts[0]
        if graph.quality is not None or metadata.quality is not None:
            raise CatalogError("Kokoro Inno artifacts must be shared across base model qualities")
        if graph.format not in {None, "onnx"}:
            raise CatalogError("Kokoro Inno model:inno_voicepack must use ONNX format")
        if metadata.format not in {None, "npz", "numpy-npz", "json"}:
            raise CatalogError("Kokoro Inno metadata:inno_tuner must use NPZ or JSON format")
        available.append(capability)
    return tuple(available)


def _parse_kokoro_entry(
    model_id: str,
    entry: Mapping[str, Any],
    *,
    distribution: str | None = None,
) -> CatalogItem:
    """Parse a single Kokoro catalog model entry.

    When *distribution* is ``None`` the first runtime-ready distribution
    is chosen (the catalog default).  When a distribution id is supplied it
    must match one of the model's own distributions — no other model's
    distributions are inspected.
    """
    raw_distributions = entry.get("distributions", ())
    distributions = [value for value in raw_distributions if value.get("runtime_ready", True)]
    if not distributions:
        raise CatalogError(f"Kokoro model {model_id!r} has no runtime-ready distributions")
    choices = tuple(str(value.get("id")) for value in distributions if value.get("id"))
    if distribution is None:
        selected = distributions[0]
    else:
        selected = next(
            (value for value in distributions if str(value.get("id")) == distribution),
            None,
        )
        if selected is None:
            raise CatalogError(
                f"Unknown Kokoro distribution {distribution!r} for {model_id!r}; "
                f"valid choices: {', '.join(choices)}"
            )
    artifacts: list[Artifact] = []
    for raw in selected.get("artifacts", ()):
        artifacts.append(
            Artifact(
                role=str(raw.get("role") or raw.get("id") or "artifact"),
                filename=str(raw.get("local_name") or raw.get("id")),
                url=raw.get("url"),
                size=raw.get("size"),
                sha256=raw.get("sha256"),
                quality=raw.get("quality"),
                component=raw.get("component"),
                format=raw.get("format"),
                metadata={
                    "id": raw.get("id"),
                    "handling": raw.get("handling"),
                    **(raw.get("metadata") or {}),
                },
            )
        )
    runtime, onnx_contract = _normalize_kokoro_runtime(entry)
    _validate_kokoro_language_router(entry, runtime, artifacts)
    available_enrollers = _normalize_kokoro_voice_enrollers(runtime, artifacts)
    if available_enrollers is not None:
        runtime["voice_enrollers"] = list(available_enrollers)
    if runtime.get("layout") == "cloning-onnx-v1":
        model_artifacts = [artifact for artifact in artifacts if artifact.role == "model"]
        model_components = {artifact.component for artifact in model_artifacts}
        missing = _KOKORO_CLONING_MODEL_COMPONENTS - model_components
        if missing:
            raise CatalogError(
                "Kokoro cloning distribution is missing model components: "
                + ", ".join(sorted(missing))
            )
        for quality in {artifact.quality for artifact in model_artifacts}:
            quality_components = {
                artifact.component
                for artifact in model_artifacts
                if artifact.quality in {None, quality}
            }
            missing_for_quality = _KOKORO_CLONING_MODEL_COMPONENTS - quality_components
            if missing_for_quality:
                raise CatalogError(
                    f"Kokoro cloning quality {quality!r} is missing model components: "
                    + ", ".join(sorted(missing_for_quality))
                )
        if not any(
            artifact.role == "metadata" and artifact.component == "source_params"
            for artifact in artifacts
        ):
            raise CatalogError("Kokoro cloning distribution is missing metadata source_params")
        if not any(artifact.role in {"config", "bundle", "manifest"} for artifact in artifacts):
            raise CatalogError("Kokoro cloning distribution is missing its config/bundle")
    metadata = {
        "model_version": entry.get("model_version"),
        "frontend": entry.get("frontend"),
        "language_codes": entry.get("language_codes") or [],
        "runtime": runtime,
        "onnx_contract": onnx_contract,
        "distribution_id": selected.get("id"),
        "distribution_choices": choices,
        "release_tag": selected.get("release_tag"),
    }
    return CatalogItem(
        system="kokoro",
        id=str(model_id),
        kind="model",
        artifacts=tuple(artifacts),
        sample_rate=entry.get("sample_rate"),
        voices=tuple(runtime.get("voices") or ()),
        default_voice=runtime.get("default_voice"),
        metadata=metadata,
    )


def _parse_kokoro(data: dict[str, Any]) -> list[CatalogItem]:
    """Parse the full Kokoro catalog — each model uses its own default distribution."""
    models = data.get("models")
    if not isinstance(models, dict):
        raise CatalogError("Kokoro catalog is missing the 'models' mapping")
    result: list[CatalogItem] = []
    for model_id, entry in models.items():
        distributions = entry.get("distributions", ())
        if not any(distribution.get("runtime_ready", True) for distribution in distributions):
            continue
        result.append(_parse_kokoro_entry(model_id, entry))
    return result


def _kokoro_models(data: dict[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Return the raw models mapping from Kokoro catalog data."""
    models = data.get("models")
    if not isinstance(models, dict):
        raise CatalogError("Kokoro catalog is missing the 'models' mapping")
    return models


def _validate_canonical_pocket_integrity(
    raw: Mapping[str, Any],
    bundle_id: str,
    role: str,
    *,
    canonical: bool,
) -> None:
    if not canonical:
        return
    size = raw.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise CatalogError(f"{bundle_id}/{role}: canonical artifact size must be positive")
    sha256 = raw.get("sha256")
    if not isinstance(sha256, str) or _POCKET_SHA256_RE.fullmatch(sha256) is None:
        raise CatalogError(f"{bundle_id}/{role}: canonical artifact sha256 must be lowercase hex")


def _pocket_voice_source_url(repository: str, revision: str, path: str) -> str:
    repo = "/".join(urllib.parse.quote(part, safe="") for part in repository.split("/"))
    encoded_revision = urllib.parse.quote(revision, safe="")
    encoded_path = urllib.parse.quote(path, safe="/")
    return f"https://huggingface.co/{repo}/resolve/{encoded_revision}/{encoded_path}?download=true"


def _parse_pocket_voice_states(
    entry: Mapping[str, Any],
    bundle_id: str,
) -> tuple[tuple[str, ...], list[dict[str, Any]]]:
    raw_states = entry.get("voice_states", [])
    if raw_states in (None, []):
        return (), []
    if not isinstance(raw_states, Sequence) or isinstance(raw_states, (str, bytes)):
        raise CatalogError(f"{bundle_id}: voice_states must be a sequence")
    names: list[str] = []
    records: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_states):
        if not isinstance(raw, Mapping):
            raise CatalogError(f"{bundle_id}: voice state {index} must be an object")
        name = raw.get("name")
        if not isinstance(name, str):
            raise CatalogError(f"{bundle_id}: voice state {index} has no name")
        _require_pocket_safe_id(name, f"{bundle_id} voice state name")
        if name in names:
            raise CatalogError(f"{bundle_id}: duplicate voice state {name!r}")
        if raw.get("compatible_bundle") != bundle_id:
            raise CatalogError(f"{bundle_id}/{name}: incompatible bundle")
        source = raw.get("source")
        if not isinstance(source, Mapping):
            raise CatalogError(f"{bundle_id}/{name}: source must be an object")
        for field in ("provider", "repository", "revision", "path"):
            if not isinstance(source.get(field), str) or not source[field]:
                raise CatalogError(f"{bundle_id}/{name}: source.{field} is required")
        if source["provider"] != "huggingface":
            raise CatalogError(f"{bundle_id}/{name}: source provider must be huggingface")
        source_repository = source["repository"]
        if _POCKET_HF_REPOSITORY_RE.fullmatch(source_repository) is None:
            raise CatalogError(f"{bundle_id}/{name}: invalid source repository")
        source_revision = source["revision"]
        if _POCKET_HF_REVISION_RE.fullmatch(source_revision) is None:
            raise CatalogError(f"{bundle_id}/{name}: source revision must be a 40-character SHA")
        source_path = source["path"]
        try:
            validate_relative_path(source_path, field_name="Pocket voice-state source path")
        except ValueError as exc:
            raise CatalogError(f"{bundle_id}/{name}: {exc}") from exc
        access = raw.get("access")
        if not isinstance(access, Mapping):
            raise CatalogError(f"{bundle_id}/{name}: access must be an object")
        if not isinstance(access.get("gated"), bool) or not isinstance(
            access.get("distributable"), bool
        ):
            raise CatalogError(f"{bundle_id}/{name}: access flags must be boolean")
        if not isinstance(access.get("license"), str) or not access["license"]:
            raise CatalogError(f"{bundle_id}/{name}: access.license is required")
        if raw.get("format") != "safetensors":
            raise CatalogError(f"{bundle_id}/{name}: format must be safetensors")
        size = raw.get("size")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise CatalogError(f"{bundle_id}/{name}: size must be positive")
        sha256 = raw.get("sha256")
        if not isinstance(sha256, str) or _POCKET_SHA256_RE.fullmatch(sha256) is None:
            raise CatalogError(f"{bundle_id}/{name}: sha256 must be lowercase hex")
        url = raw.get("url")
        resolver = raw.get("resolver")
        if url is not None and (not isinstance(url, str) or not url):
            raise CatalogError(f"{bundle_id}/{name}: url must be a non-empty string")
        if url is not None and url != _pocket_voice_source_url(
            source_repository, source_revision, source_path
        ):
            raise CatalogError(f"{bundle_id}/{name}: url is not pinned to its source")
        if resolver is not None and (not isinstance(resolver, str) or not resolver):
            raise CatalogError(f"{bundle_id}/{name}: resolver must be a non-empty string")
        if access["distributable"] and not isinstance(url, str):
            raise CatalogError(f"{bundle_id}/{name}: distributable state requires a url")
        if (
            not access["distributable"]
            and not isinstance(url, str)
            and not isinstance(resolver, str)
        ):
            raise CatalogError(f"{bundle_id}/{name}: state requires a resolver or url")
        names.append(name)
        records.append(dict(raw))
    return tuple(names), records


def _parse_pocket_kokoro_voice_states(
    entry: Mapping[str, Any], bundle_id: str, voice_source: Mapping[str, Any] | None
) -> tuple[tuple[str, ...], list[dict[str, Any]]]:
    raw_states = entry.get("kokoro_voice_states", [])
    if voice_source is None:
        if raw_states not in (None, []):
            raise CatalogError(f"{bundle_id}: schema 1 cannot contain Kokoro voices")
        return (), []
    if not isinstance(raw_states, Sequence) or isinstance(raw_states, (str, bytes)):
        raise CatalogError(f"{bundle_id}: kokoro_voice_states must be a sequence")
    ids: list[str] = []
    records: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_states):
        if not isinstance(raw, Mapping):
            raise CatalogError(f"{bundle_id}: Kokoro state {index} must be an object")
        name = raw.get("name")
        provider_id = raw.get("id")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise CatalogError(f"{bundle_id}: invalid Kokoro voice name")
        if provider_id != f"kokoro:{name}" or not isinstance(provider_id, str):
            raise CatalogError(f"{bundle_id}/{name}: invalid provider-qualified id")
        if raw.get("display_name") != name or raw.get("compatible_bundle") != bundle_id:
            raise CatalogError(
                f"{bundle_id}/{name}: display name or model compatibility is invalid"
            )
        if raw.get("representation") != "pocket-flow-lm-state":
            raise CatalogError(f"{bundle_id}/{name}: unsupported Pocket voice representation")
        source = raw.get("source")
        expected_path = f"{bundle_id}/{name}.safetensors"
        if (
            not isinstance(source, Mapping)
            or source.get("provider") != "huggingface"
            or source.get("repository") != voice_source.get("repository")
            or source.get("revision") != voice_source.get("revision")
            or source.get("path") != expected_path
        ):
            raise CatalogError(
                f"{bundle_id}/{name}: Kokoro state source is not pinned to its provider"
            )
        access = raw.get("access")
        if (
            not isinstance(access, Mapping)
            or access.get("gated") is not False
            or access.get("distribution") != "download-from-source"
            or access.get("state_license") != "cc-by-4.0"
            or access.get("voicepack_license") != "apache-2.0"
            or access.get("additional_license") != ("cc-by-4.0" if name == "ff_siwis" else None)
        ):
            raise CatalogError(f"{bundle_id}/{name}: invalid access or license metadata")
        size = raw.get("size")
        sha256 = raw.get("sha256")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise CatalogError(f"{bundle_id}/{name}: state size must be positive")
        if not isinstance(sha256, str) or _POCKET_SHA256_RE.fullmatch(sha256) is None:
            raise CatalogError(f"{bundle_id}/{name}: invalid state SHA-256")
        if raw.get("format") != "safetensors" or raw.get("resolver") != "huggingface_hub":
            raise CatalogError(f"{bundle_id}/{name}: invalid state format or resolver")
        expected_url = _pocket_voice_source_url(
            str(source["repository"]), str(source["revision"]), str(source["path"])
        )
        if raw.get("url") != expected_url:
            raise CatalogError(f"{bundle_id}/{name}: state URL is not pinned to its source")
        ids.append(provider_id)
        records.append(dict(raw))
    if len(ids) != voice_source.get("voice_count") or ids != sorted(ids):
        raise CatalogError(f"{bundle_id}: Kokoro inventory is incomplete or unsorted")
    if len(set(ids)) != len(ids):
        raise CatalogError(f"{bundle_id}: duplicate Kokoro provider-qualified id")
    return tuple(ids), records


def _normalize_pocket_voice_tag(value: Any, field: str, bundle_id: str) -> str:
    if value is None or value == "":
        return ""
    if not isinstance(value, str):
        raise CatalogError(f"{bundle_id}: voice detail {field} must be a string")
    normalized = normalize_language_tag(value)
    if not normalized or any(
        not part or any(char.isspace() for char in part) for part in normalized.split("-")
    ):
        raise CatalogError(f"{bundle_id}: invalid voice detail {field}")
    if not normalized.split("-", 1)[0].isalpha():
        raise CatalogError(f"{bundle_id}: invalid voice detail {field}")
    return normalized


def _parse_pocket_voice_details(
    raw: Any, bundle_id: str, declared_names: set[str]
) -> list[dict[str, str]]:
    if raw is None:
        return []
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise CatalogError(f"{bundle_id}: voice_details must be a sequence")
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    allowed = {"id", "language", "locale", "language_label", "gender"}
    for index, value in enumerate(raw):
        if not isinstance(value, Mapping):
            raise CatalogError(f"{bundle_id}: voice detail {index} must be an object")
        if set(value) - allowed:
            raise CatalogError(f"{bundle_id}: voice detail {index} has unexpected fields")
        voice_id = value.get("id")
        if not isinstance(voice_id, str):
            raise CatalogError(f"{bundle_id}: voice detail {index} has no id")
        _require_pocket_safe_id(voice_id, f"{bundle_id} voice detail id")
        if voice_id not in declared_names:
            raise CatalogError(f"{bundle_id}: voice detail references unknown voice {voice_id!r}")
        if voice_id in seen:
            raise CatalogError(f"{bundle_id}: duplicate voice detail {voice_id!r}")
        seen.add(voice_id)

        language_tag = _normalize_pocket_voice_tag(value.get("language"), "language", bundle_id)
        locale = _normalize_pocket_voice_tag(value.get("locale"), "locale", bundle_id)
        if language_tag and locale and language_base(language_tag) != language_base(locale):
            raise CatalogError(f"{bundle_id}/{voice_id}: language and locale do not agree")
        locale = locale or language_tag
        language = language_base(locale) if locale else ""

        label = value.get("language_label")
        label = "" if not isinstance(label, str) else label.strip()
        if not label or (len(label) == 2 and label.isalpha() and label.isupper()):
            label = locale or language or "unknown"
        gender = value.get("gender", "unknown")
        if not isinstance(gender, str) or gender not in VALID_GENDERS:
            raise CatalogError(f"{bundle_id}/{voice_id}: invalid gender")
        result.append(
            {
                "id": voice_id,
                "language": language,
                "locale": locale,
                "language_label": label,
                "gender": gender,
            }
        )
    return result


def _require_supertonic_safe_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or _ST_SAFE_ID_RE.fullmatch(value) is None:
        raise CatalogError(f"{label} is unsafe: {value!r}")
    return value


def _supertonic_artifact_url(repository: str, revision: str, path: str) -> str:
    repo = "/".join(urllib.parse.quote(part, safe="") for part in repository.split("/"))
    encoded_path = urllib.parse.quote(path, safe="/")
    return f"https://huggingface.co/{repo}/resolve/{revision}/{encoded_path}?download=true"


def _parse_supertonic(data: dict[str, Any]) -> list[CatalogItem]:
    if not isinstance(data, Mapping):
        raise CatalogError("Supertonic catalog must be an object")
    if set(data) != {"schema", "kind", "source", "bundles"}:
        raise CatalogError("Supertonic catalog must contain exactly schema, kind, source, bundles")
    if type(data.get("schema")) is not int or data.get("schema") != 1:
        raise CatalogError("Supertonic catalog schema must be 1")
    if data.get("kind") != "supertonic-onnx-bundle-catalog":
        raise CatalogError(f"Unexpected Supertonic catalog kind: {data.get('kind')!r}")

    source = data.get("source")
    if not isinstance(source, Mapping):
        raise CatalogError("Supertonic catalog source metadata must be an object")
    if source.get("provider") != "huggingface":
        raise CatalogError("Supertonic source provider must be huggingface")
    repository = source.get("repository")
    if not isinstance(repository, str) or _ST_REPOSITORY_RE.fullmatch(repository) is None:
        raise CatalogError("Supertonic source repository must have owner/name form")
    revision = source.get("revision")
    if not isinstance(revision, str) or _ST_SHA_RE.fullmatch(revision) is None:
        raise CatalogError("Supertonic source revision must be a lowercase 40-character SHA")
    requested_revision = source.get("requested_revision")
    if not isinstance(requested_revision, str) or not requested_revision.strip():
        raise CatalogError("Supertonic source requested_revision is required")

    bundles = data.get("bundles")
    if not isinstance(bundles, Mapping):
        raise CatalogError("Supertonic catalog bundles must be a mapping")
    bundle_ids = set(bundles)
    if any(not isinstance(bundle_id, str) for bundle_id in bundle_ids):
        raise CatalogError("Supertonic bundle IDs must be strings")
    bundle_count = source.get("bundle_count")
    if bundle_count is not None and (
        isinstance(bundle_count, bool)
        or not isinstance(bundle_count, int)
        or bundle_count != len(bundles)
    ):
        raise CatalogError("Supertonic source bundle_count does not match bundles")

    result: list[CatalogItem] = []
    all_aliases: set[str] = set()
    for bundle_id, raw_entry in bundles.items():
        _require_supertonic_safe_id(bundle_id, "Supertonic bundle ID")
        if not isinstance(raw_entry, Mapping):
            raise CatalogError(f"{bundle_id}: bundle entry must be an object")
        entry = raw_entry
        if "id" in entry and entry["id"] != bundle_id:
            raise CatalogError(f"Supertonic bundle map key {bundle_id!r} does not match id")

        aliases = entry.get("aliases", [])
        if not isinstance(aliases, Sequence) or isinstance(aliases, (str, bytes)):
            raise CatalogError(f"{bundle_id}: aliases must be a sequence")
        parsed_aliases: list[str] = []
        for alias in aliases:
            _require_supertonic_safe_id(alias, f"{bundle_id} alias")
            if alias == bundle_id or alias in bundle_ids or alias in all_aliases:
                raise CatalogError(f"{bundle_id}: duplicate or conflicting alias {alias!r}")
            all_aliases.add(alias)
            parsed_aliases.append(alias)

        raw_artifacts = entry.get("artifacts")
        if not isinstance(raw_artifacts, Sequence) or isinstance(raw_artifacts, (str, bytes)):
            raise CatalogError(f"{bundle_id}: artifacts must be a sequence")
        artifacts: list[Artifact] = []
        seen_pairs: set[tuple[str, str | None]] = set()
        seen_roles: set[str] = set()
        style_components: set[str] = set()
        for raw in raw_artifacts:
            if not isinstance(raw, Mapping):
                raise CatalogError(f"{bundle_id}: artifact must be an object")
            role = raw.get("role")
            if not isinstance(role, str) or role not in ST_ARTIFACT_ROLES:
                raise CatalogError(f"{bundle_id}: unknown Supertonic artifact role {role!r}")
            component = raw.get("component")
            if role in {"model", "voice_style"}:
                component = _require_supertonic_safe_id(component, f"{bundle_id}/{role} component")
            elif component is not None:
                raise CatalogError(f"{bundle_id}/{role}: component must be omitted")
            if role == "model" and component not in ST_MODEL_COMPONENTS:
                raise CatalogError(f"{bundle_id}: unknown model component {component!r}")
            pair = (role, component)
            if pair in seen_pairs:
                raise CatalogError(f"{bundle_id}: duplicate (role, component) pair {pair!r}")
            seen_pairs.add(pair)
            if role in {"config", "unicode_indexer"}:
                if role in seen_roles:
                    raise CatalogError(f"{bundle_id}: duplicate {role!r} artifact")
                seen_roles.add(role)
            if role == "voice_style":
                assert component is not None
                if component in style_components:
                    raise CatalogError(
                        f"{bundle_id}: duplicate voice style component {component!r}"
                    )
                style_components.add(component)

            filename = raw.get("filename")
            if not isinstance(filename, str):
                raise CatalogError(f"{bundle_id}/{role}: invalid filename")
            try:
                validate_safe_component(filename, field_name="Supertonic artifact filename")
            except ValueError as exc:
                raise CatalogError(f"{bundle_id}/{role}: invalid filename") from exc
            path = raw.get("path")
            if not isinstance(path, str):
                raise CatalogError(f"{bundle_id}/{role}: unsafe artifact path")
            try:
                validate_relative_path(path, field_name="Supertonic artifact path")
            except ValueError as exc:
                raise CatalogError(f"{bundle_id}/{role}: unsafe artifact path") from exc
            url = raw.get("url")
            expected_url = _supertonic_artifact_url(repository, revision, path)
            if not isinstance(url, str) or url != expected_url:
                raise CatalogError(f"{bundle_id}/{role}: artifact URL is not pinned to source")
            size = raw.get("size")
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                raise CatalogError(f"{bundle_id}/{role}: artifact size must be a positive integer")
            sha256 = raw.get("sha256")
            if not isinstance(sha256, str) or _ST_SHA256_RE.fullmatch(sha256) is None:
                raise CatalogError(f"{bundle_id}/{role}: artifact sha256 must be lowercase hex")
            format_name = raw.get("format")
            if not isinstance(format_name, str) or not format_name:
                raise CatalogError(f"{bundle_id}/{role}: artifact format is required")
            raw_metadata = raw.get("metadata", {})
            if not isinstance(raw_metadata, Mapping):
                raise CatalogError(f"{bundle_id}/{role}: artifact metadata must be an object")
            artifacts.append(
                Artifact(
                    role=role,
                    component=component,
                    filename=filename,
                    url=url,
                    size=size,
                    sha256=sha256,
                    format=format_name,
                    metadata={
                        **raw_metadata,
                        "path": path,
                        "source": {
                            "provider": "huggingface",
                            "repository": repository,
                            "revision": revision,
                            "path": path,
                            "gated": False,
                        },
                    },
                )
            )

        for role in ("config", "unicode_indexer"):
            if role not in seen_roles:
                raise CatalogError(f"{bundle_id}: missing required {role!r} artifact")
        for component_name in ST_MODEL_COMPONENTS:
            if ("model", component_name) not in seen_pairs:
                raise CatalogError(f"{bundle_id}: missing model component {component_name!r}")

        languages = entry.get("languages")
        if (
            not isinstance(languages, Sequence)
            or isinstance(languages, (str, bytes))
            or not languages
        ):
            raise CatalogError(f"{bundle_id}: languages must be a non-empty sequence")
        if any(not isinstance(language, str) or not language for language in languages):
            raise CatalogError(f"{bundle_id}: languages must contain non-empty strings")
        if len(set(languages)) != len(languages):
            raise CatalogError(f"{bundle_id}: languages must be unique")
        default_language = entry.get("default_language")
        if default_language not in languages:
            raise CatalogError(f"{bundle_id}: default_language must be included in languages")
        sample_rate = entry.get("sample_rate")
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise CatalogError(f"{bundle_id}: sample_rate must be a positive integer")
        runtime = entry.get("runtime")
        if not isinstance(runtime, Mapping):
            raise CatalogError(f"{bundle_id}: runtime metadata must be an object")
        if runtime.get("layout") != "supertonic-3-v1":
            raise CatalogError(f"{bundle_id}: runtime layout must be 'supertonic-3-v1'")

        voices = entry.get("voices")
        if not isinstance(voices, Sequence) or isinstance(voices, (str, bytes)) or not voices:
            raise CatalogError(f"{bundle_id}: voices must be a non-empty sequence")
        voice_names: list[str] = []
        for voice in voices:
            if not isinstance(voice, Mapping):
                raise CatalogError(f"{bundle_id}: voice entry must be an object")
            name = _require_supertonic_safe_id(voice.get("name"), f"{bundle_id} voice name")
            if name in voice_names:
                raise CatalogError(f"{bundle_id}: duplicate voice {name!r}")
            voice_names.append(name)
            component = _require_supertonic_safe_id(
                voice.get("artifact_component"), f"{bundle_id}/{name} voice style component"
            )
            if ("voice_style", component) not in seen_pairs:
                raise CatalogError(
                    f"{bundle_id}/{name}: voice references missing style artifact {component!r}"
                )
        default_voice = entry.get("default_voice")
        if default_voice not in voice_names:
            raise CatalogError(f"{bundle_id}: default_voice must name a declared voice")
        metadata = entry.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise CatalogError(f"{bundle_id}: metadata must be an object")
        result.append(
            CatalogItem(
                system="supertonic",
                id=bundle_id,
                kind="bundle",
                artifacts=tuple(artifacts),
                aliases=tuple(parsed_aliases),
                sample_rate=sample_rate,
                voices=tuple(voice_names),
                default_voice=default_voice,
                metadata={
                    **metadata,
                    "language_codes": tuple(languages),
                    "runtime": dict(runtime),
                    "voices": list(voices),
                    "source_revision": revision,
                    "source_repository": repository,
                    "requested_revision": requested_revision,
                },
            )
        )
    return result


def _require_sopro_safe_id(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or value in {".", ".."}
        or _SOPRO_SAFE_ID_RE.fullmatch(value) is None
    ):
        raise CatalogError(f"{label} is unsafe: {value!r}")
    return value


def _sopro_artifact_url(repository: str, commit: str, path: str) -> str:
    repo = "/".join(urllib.parse.quote(part, safe="") for part in repository.split("/"))
    encoded_path = urllib.parse.quote(path, safe="/")
    return f"https://huggingface.co/{repo}/resolve/{commit}/{encoded_path}?download=true"


def _parse_sopro(data: Mapping[str, Any]) -> list[CatalogItem]:
    """Parse a pinned Sopro ONNX export catalog without losing bundle layout."""
    if not isinstance(data, Mapping):
        raise CatalogError("Sopro catalog must be an object")
    if type(data.get("schema")) is not int or data.get("schema") != 1:
        raise CatalogError("Sopro catalog schema must be 1")
    if data.get("kind") != "sopro-onnx-bundle-catalog":
        raise CatalogError(f"Unexpected Sopro catalog kind: {data.get('kind')!r}")
    if data.get("status") != "pinned":
        raise CatalogError(
            "Sopro catalog status must be 'pinned'; bootstrap catalogs are not installable"
        )

    bundles = data.get("bundles")
    if not isinstance(bundles, Mapping) or not bundles:
        raise CatalogError("Sopro catalog bundles must be a non-empty mapping")
    bundle_ids: set[str] = set()
    for bundle_id in bundles:
        bundle_ids.add(_require_sopro_safe_id(bundle_id, "Sopro bundle ID"))

    all_names = set(bundle_ids)
    result: list[CatalogItem] = []
    for bundle_id, raw_entry in bundles.items():
        if not isinstance(raw_entry, Mapping):
            raise CatalogError(f"{bundle_id}: bundle entry must be an object")
        entry = raw_entry
        if entry.get("id") != bundle_id:
            raise CatalogError(f"Sopro bundle map key {bundle_id!r} does not match id")
        if entry.get("ref") != f"sopro:{bundle_id}":
            raise CatalogError(f"{bundle_id}: canonical ref must be 'sopro:{bundle_id}'")

        aliases_raw = entry.get("aliases", [])
        if not isinstance(aliases_raw, Sequence) or isinstance(aliases_raw, (str, bytes)):
            raise CatalogError(f"{bundle_id}: aliases must be a sequence")
        aliases: list[str] = []
        for raw_alias in aliases_raw:
            alias = _require_sopro_safe_id(raw_alias, f"{bundle_id} alias")
            if alias in all_names:
                raise CatalogError(f"{bundle_id}: duplicate or conflicting alias {alias!r}")
            all_names.add(alias)
            aliases.append(alias)

        repository = entry.get("model")
        if not isinstance(repository, str):
            raise CatalogError(f"{bundle_id}: model must be an owner/name repository identifier")
        repo_parts = repository.split("/")
        if len(repo_parts) != 2 or any(
            part in {".", ".."} or re.fullmatch(r"[A-Za-z0-9_.-]+", part) is None
            for part in repo_parts
        ):
            raise CatalogError(f"{bundle_id}: model must be an owner/name repository identifier")
        source_commit = entry.get("source_commit")
        if not isinstance(source_commit, str) or _SOPRO_COMMIT_RE.fullmatch(source_commit) is None:
            raise CatalogError(f"{bundle_id}: source_commit must be a lowercase 40-character SHA")
        revision = entry.get("revision")
        if revision is not None and (
            not isinstance(revision, str)
            or not revision
            or re.fullmatch(r"[A-Za-z0-9_.-]+", revision) is None
        ):
            raise CatalogError(f"{bundle_id}: upstream manifest revision is invalid")

        sample_rate = entry.get("sample_rate")
        if type(sample_rate) is not int or sample_rate <= 0:
            raise CatalogError(f"{bundle_id}: sample_rate must be a positive integer")
        raw_languages = entry.get("languages")
        if (
            not isinstance(raw_languages, Sequence)
            or isinstance(raw_languages, (str, bytes))
            or not raw_languages
        ):
            raise CatalogError(f"{bundle_id}: languages must be a non-empty sequence")
        languages: list[str] = []
        for language in raw_languages:
            if not isinstance(language, str) or _SOPRO_LANGUAGE_RE.fullmatch(language) is None:
                raise CatalogError(f"{bundle_id}: languages must contain valid language tags")
            if language in languages:
                raise CatalogError(f"{bundle_id}: duplicate language {language!r}")
            languages.append(language)

        raw_profiles = entry.get("profiles")
        if not isinstance(raw_profiles, Mapping) or not raw_profiles:
            raise CatalogError(f"{bundle_id}: profiles must be a non-empty mapping")
        profiles: dict[str, dict[str, Any]] = {}
        for raw_profile, raw_profile_data in raw_profiles.items():
            profile_name = _require_sopro_safe_id(raw_profile, f"{bundle_id} profile")
            if re.fullmatch(r"[a-z0-9][a-z0-9-]*", profile_name) is None:
                raise CatalogError(f"{bundle_id}: invalid profile name {profile_name!r}")
            if not isinstance(raw_profile_data, Mapping):
                raise CatalogError(f"{bundle_id}/{profile_name}: profile must be an object")
            provider = raw_profile_data.get("provider")
            dtype = raw_profile_data.get("dtype")
            if not isinstance(provider, str) or not provider:
                raise CatalogError(f"{bundle_id}/{profile_name}: provider is required")
            if not isinstance(dtype, str) or not dtype:
                raise CatalogError(f"{bundle_id}/{profile_name}: dtype is required")
            normalized_profile: dict[str, Any] = {"provider": provider, "dtype": dtype}
            for category in ("graphs", "shards"):
                raw_paths = raw_profile_data.get(category)
                if not isinstance(raw_paths, Mapping) or not raw_paths:
                    raise CatalogError(
                        f"{bundle_id}/{profile_name}: {category} must be a non-empty mapping"
                    )
                paths: dict[str, str] = {}
                for raw_role, raw_path in raw_paths.items():
                    path_role = _require_sopro_safe_id(
                        raw_role, f"{bundle_id}/{profile_name} {category} role"
                    )
                    if not isinstance(raw_path, str):
                        raise CatalogError(
                            f"{bundle_id}/{profile_name}/{path_role}: artifact path must be a string"
                        )
                    try:
                        validate_relative_path(raw_path, field_name="Sopro profile artifact path")
                    except ValueError as exc:
                        raise CatalogError(
                            f"{bundle_id}/{profile_name}/{path_role}: {exc}"
                        ) from exc
                    paths[path_role] = raw_path
                normalized_profile[category] = paths
            profiles[profile_name] = normalized_profile

        raw_artifacts = entry.get("artifacts")
        if not isinstance(raw_artifacts, Sequence) or isinstance(raw_artifacts, (str, bytes)):
            raise CatalogError(f"{bundle_id}: artifacts must be a sequence")
        artifacts: list[Artifact] = []
        seen_artifact_keys: set[tuple[str, str | None, str | None]] = set()
        path_pins: dict[str, tuple[str, str | None, str | None, int | None, str | None]] = {}
        profile_artifacts: dict[str, dict[str, dict[str, str]]] = {
            profile: {"graphs": {}, "shards": {}} for profile in profiles
        }
        static_roles: set[str] = set()
        for raw_artifact in raw_artifacts:
            if not isinstance(raw_artifact, Mapping):
                raise CatalogError(f"{bundle_id}: artifact must be an object")
            role: Any = raw_artifact.get("role")
            if not isinstance(role, str) or role not in _SOPRO_ARTIFACT_ROLES:
                raise CatalogError(f"{bundle_id}: unknown artifact role {role!r}")
            component: Any = raw_artifact.get("component")
            profile: Any = raw_artifact.get("profile")
            if role in {"manifest", "tokenizer"}:
                if component is not None or profile is not None:
                    raise CatalogError(
                        f"{bundle_id}/{role}: static artifacts cannot have component/profile"
                    )
                if role in static_roles:
                    raise CatalogError(f"{bundle_id}: duplicate {role!r} artifact")
                static_roles.add(role)
            else:
                component = _require_sopro_safe_id(component, f"{bundle_id}/{role} component")
                if not isinstance(profile, str) or profile not in profiles:
                    raise CatalogError(
                        f"{bundle_id}/{role}/{component}: unknown profile {profile!r}"
                    )
                category = "graphs" if role == "graph" else "shards"
                expected_path = profiles[profile][category].get(component)
                if expected_path is None:
                    raise CatalogError(
                        f"{bundle_id}/{profile}: undeclared {role} component {component!r}"
                    )
            key = (role, component, profile)
            if key in seen_artifact_keys:
                raise CatalogError(f"{bundle_id}: duplicate artifact declaration {key!r}")
            seen_artifact_keys.add(key)

            path = raw_artifact.get("path")
            if not isinstance(path, str):
                raise CatalogError(f"{bundle_id}/{role}: artifact path is required")
            try:
                validate_relative_path(path, field_name="Sopro artifact path")
            except ValueError as exc:
                raise CatalogError(f"{bundle_id}/{role}: {exc}") from exc
            filename = raw_artifact.get("filename")
            if not isinstance(filename, str):
                raise CatalogError(f"{bundle_id}/{role}: artifact filename is required")
            try:
                validate_safe_component(filename, field_name="Sopro artifact filename")
            except ValueError as exc:
                raise CatalogError(f"{bundle_id}/{role}: {exc}") from exc
            if filename != Path(path).name:
                raise CatalogError(
                    f"{bundle_id}/{role}: filename must match the final path component"
                )
            if role in {"graph", "shard"} and path != expected_path:
                raise CatalogError(
                    f"{bundle_id}/{profile}/{component}: artifact path disagrees with profile manifest"
                )

            expected_url = _sopro_artifact_url(repository, source_commit, path)
            url = raw_artifact.get("url")
            if not isinstance(url, str) or url != expected_url:
                raise CatalogError(
                    f"{bundle_id}/{role}: artifact URL is not pinned to source commit"
                )
            size = raw_artifact.get("bytes")
            if size is not None and (type(size) is not int or size <= 0):
                raise CatalogError(
                    f"{bundle_id}/{role}: bytes must be a positive integer when supplied"
                )
            sha256 = raw_artifact.get("sha256")
            if sha256 is not None and (
                not isinstance(sha256, str) or _SOPRO_SHA256_RE.fullmatch(sha256) is None
            ):
                raise CatalogError(f"{bundle_id}/{role}: sha256 must be lowercase 64-character hex")
            if role in {"graph", "shard"} and (size is None or sha256 is None):
                raise CatalogError(
                    f"{bundle_id}/{role}/{component}: pinned size and sha256 are required"
                )
            pin = (role, component, url, size, sha256)
            if path in path_pins and path_pins[path] != pin:
                raise CatalogError(f"{bundle_id}: conflicting duplicate artifact path {path!r}")
            path_pins[path] = pin
            if role in {"graph", "shard"}:
                category = "graphs" if role == "graph" else "shards"
                profile_artifacts[profile][category][component] = path

            raw_provider = raw_artifact.get("provider")
            raw_dtype = raw_artifact.get("dtype")
            for field_name, value in (("provider", raw_provider), ("dtype", raw_dtype)):
                if value is not None and (not isinstance(value, str) or not value):
                    raise CatalogError(
                        f"{bundle_id}/{role}: {field_name} must be a non-empty string"
                    )
            metadata = {
                "path": path,
                "profile": profile,
                "source_commit": source_commit,
                "source_repository": repository,
            }
            if raw_provider is not None:
                metadata["provider"] = raw_provider
            if raw_dtype is not None:
                metadata["dtype"] = raw_dtype
            artifacts.append(
                Artifact(
                    role=role,
                    component=component,
                    filename=path,
                    url=url,
                    size=size,
                    sha256=sha256,
                    quality=profile,
                    format={
                        "manifest": "json",
                        "tokenizer": "json",
                        "graph": "onnx",
                        "shard": "external-data",
                    }[role],
                    metadata=metadata,
                )
            )

        if static_roles != {"manifest", "tokenizer"}:
            missing = {"manifest", "tokenizer"} - static_roles
            raise CatalogError(
                f"{bundle_id}: missing required static artifacts: {', '.join(sorted(missing))}"
            )
        for profile, declarations in profiles.items():
            for category in ("graphs", "shards"):
                if profile_artifacts[profile][category] != declarations[category]:
                    raise CatalogError(
                        f"{bundle_id}/{profile}: {category} artifacts do not match profile declarations"
                    )

        result.append(
            CatalogItem(
                system="sopro",
                id=bundle_id,
                kind="bundle",
                artifacts=tuple(artifacts),
                aliases=tuple(aliases),
                sample_rate=sample_rate,
                metadata={
                    "language_codes": tuple(languages),
                    "source_repository": repository,
                    "source_commit": source_commit,
                    "source_revision": revision,
                    "manifest_revision": revision,
                    "profiles": profiles,
                    "steps": entry.get("steps"),
                    "catalog_status": "pinned",
                    "runtime": {"layout": "multi", "profile": None, "revision": revision},
                },
            )
        )
    return result


def _select_sopro_profile(item: CatalogItem, quality: str | None) -> CatalogItem:
    profiles = item.metadata.get("profiles") or {}
    if not isinstance(profiles, Mapping) or not profiles:
        raise CatalogError(f"Sopro bundle {item.id!r} has invalid profiles metadata")
    choices = ", ".join(sorted(str(profile) for profile in profiles))
    if quality is None:
        if len(profiles) == 1:
            quality = next(iter(profiles))
        else:
            raise AssetNotFoundError(
                f"Sopro profile must be selected with quality=; available profiles: {choices}"
            )
    profile = profiles.get(quality)
    if not isinstance(profile, Mapping):
        raise AssetNotFoundError(
            f"Unknown Sopro profile {quality!r}; available profiles: {choices}"
        )

    static = [artifact for artifact in item.artifacts if artifact.role in {"manifest", "tokenizer"}]
    if {artifact.role for artifact in static} != {"manifest", "tokenizer"} or len(static) != 2:
        raise CatalogError(f"Sopro bundle {item.id!r} must contain one manifest and tokenizer")
    selected = list(static)
    for role, category in (("graph", "graphs"), ("shard", "shards")):
        declarations = profile.get(category)
        if not isinstance(declarations, Mapping) or not declarations:
            raise CatalogError(f"Sopro profile {quality!r} has invalid {category} metadata")
        for component, path in declarations.items():
            matches = [
                artifact
                for artifact in item.artifacts
                if artifact.role == role
                and artifact.component == component
                and artifact.quality == quality
                and artifact.filename == path
            ]
            if len(matches) != 1:
                raise CatalogError(
                    f"Sopro profile {quality!r} requires exactly one {role}:{component} artifact; "
                    f"found {len(matches)}"
                )
            selected.append(matches[0])
    return CatalogItem(
        system=item.system,
        id=item.id,
        kind=item.kind,
        artifacts=tuple(selected),
        aliases=item.aliases,
        sample_rate=item.sample_rate,
        voices=item.voices,
        default_voice=item.default_voice,
        metadata={
            **item.metadata,
            "selected_quality": quality,
            "runtime": {
                **(item.metadata.get("runtime") or {}),
                "layout": "multi",
                "profile": quality,
            },
        },
    )


_QWEN3_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_QWEN3_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_QWEN3_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_QWEN3_TOKENIZER_COMPONENTS = {
    "tokenizer_json",
    "vocab",
    "merges",
    "tokenizer_config",
    "special_tokens",
    "added_tokens",
}
_QWEN3_EMBEDDING_COMPONENTS = {
    "text_embedding",
    "text_projection_fc1_weight",
    "text_projection_fc1_bias",
    "text_projection_fc2_weight",
    "text_projection_fc2_bias",
    "talker_codec_embedding",
    *(f"cp_codec_embedding_{index}" for index in range(15)),
}
_QWEN3_OPTIONAL_EMBEDDING_COMPONENTS = {
    "small_to_mtp_projection_bias",
    "small_to_mtp_projection_weight",
}
_QWEN3_GENERATION_COMPONENTS = {"talker_prefill", "talker_decode", "code_predictor", "vocoder"}
_QWEN3_ENCODER_COMPONENTS = {"speaker_encoder", "tokenizer_encoder"}
_QWEN3_BUNDLE_TYPES = {"base-0.6b": "base", "voice-design-1.7b": "voice_design"}


def _qwen3_artifact_url(repository: str, revision: str, path: str) -> str:
    repo = "/".join(urllib.parse.quote(part, safe="") for part in repository.split("/"))
    asset = urllib.parse.quote(path, safe="/")
    return f"https://huggingface.co/{repo}/resolve/{revision}/{asset}?download=true"


def _parse_qwen3(data: Mapping[str, Any]) -> list[CatalogItem]:
    """Parse and strictly validate normalized WaveKat Qwen3 bundle records."""
    if not isinstance(data, Mapping) or set(data) != {"schema", "kind", "source", "bundles"}:
        raise CatalogError("Qwen3 catalog must contain exactly schema, kind, source, and bundles")
    if type(data.get("schema")) is not int or data.get("schema") != 1:
        raise CatalogError("Qwen3 catalog schema must be 1")
    if data.get("kind") != "qwen3-onnx-bundle-catalog":
        raise CatalogError(f"Unexpected Qwen3 catalog kind: {data.get('kind')!r}")
    source = data.get("source")
    if not isinstance(source, Mapping) or set(source) != {"provider", "bundle_count"}:
        raise CatalogError("Qwen3 catalog source metadata must contain provider and bundle_count")
    if source.get("provider") != "huggingface":
        raise CatalogError("Qwen3 source provider must be huggingface")
    bundles = data.get("bundles")
    if not isinstance(bundles, Mapping) or set(bundles) != set(_QWEN3_BUNDLE_TYPES):
        raise CatalogError("Qwen3 catalog must contain exactly the Base and VoiceDesign bundles")
    if type(source.get("bundle_count")) is not int or source["bundle_count"] != len(bundles):
        raise CatalogError("Qwen3 source bundle_count does not match bundles")

    all_names = set(bundles)
    result: list[CatalogItem] = []
    for bundle_id in sorted(bundles):
        raw = bundles[bundle_id]
        if not isinstance(raw, Mapping):
            raise CatalogError(f"{bundle_id}: bundle entry must be an object")
        fields = {
            "id",
            "aliases",
            "layout",
            "model_type",
            "sample_rate",
            "source",
            "profiles",
            "artifacts",
        }
        if set(raw) != fields:
            raise CatalogError(
                f"{bundle_id}: Qwen3 bundle fields do not match the normalized contract"
            )
        if raw.get("id") != bundle_id:
            raise CatalogError(f"{bundle_id}: bundle map key does not match id")
        expected_type = _QWEN3_BUNDLE_TYPES[bundle_id]
        if raw.get("model_type") != expected_type:
            raise CatalogError(f"{bundle_id}: model_type must be {expected_type!r}")
        if raw.get("layout") != "qwen3-wavekat-v1":
            raise CatalogError(f"{bundle_id}: unsupported Qwen3 layout {raw.get('layout')!r}")
        sample_rate = raw.get("sample_rate")
        if type(sample_rate) is not int or sample_rate != 24000:
            raise CatalogError(f"{bundle_id}: sample_rate must be 24000")

        aliases_raw = raw.get("aliases")
        if not isinstance(aliases_raw, Sequence) or isinstance(aliases_raw, (str, bytes)):
            raise CatalogError(f"{bundle_id}: aliases must be a sequence")
        aliases: list[str] = []
        for alias in aliases_raw:
            if not isinstance(alias, str) or _QWEN3_ID_RE.fullmatch(alias) is None:
                raise CatalogError(f"{bundle_id}: unsafe alias {alias!r}")
            if alias in all_names:
                raise CatalogError(f"{bundle_id}: duplicate or ambiguous alias {alias!r}")
            all_names.add(alias)
            aliases.append(alias)

        raw_source = raw.get("source")
        if not isinstance(raw_source, Mapping) or set(raw_source) != {
            "provider",
            "repository",
            "revision",
            "license",
        }:
            raise CatalogError(
                f"{bundle_id}: source must contain provider, repository, revision, and license"
            )
        repository = raw_source.get("repository")
        if (
            not isinstance(repository, str)
            or re.fullmatch(r"[^/\\\s]+/[^/\\\s]+", repository) is None
        ):
            raise CatalogError(f"{bundle_id}: invalid Hugging Face repository")
        revision = raw_source.get("revision")
        if not isinstance(revision, str) or _QWEN3_SHA_RE.fullmatch(revision) is None:
            raise CatalogError(f"{bundle_id}: source revision must be a lowercase 40-character SHA")
        if raw_source.get("provider") != "huggingface":
            raise CatalogError(f"{bundle_id}: source provider must be huggingface")
        license_name = raw_source.get("license")
        if not isinstance(license_name, str) or not license_name:
            raise CatalogError(f"{bundle_id}: source license is required")

        profiles = raw.get("profiles")
        if not isinstance(profiles, Mapping) or set(profiles) != {"fp32", "int4"}:
            raise CatalogError(f"{bundle_id}: profiles must contain exactly fp32 and int4")
        expected_models = set(_QWEN3_GENERATION_COMPONENTS)
        if expected_type == "base":
            expected_models.update(_QWEN3_ENCODER_COMPONENTS)
        for quality, profile in profiles.items():
            if not isinstance(profile, Mapping) or set(profile) != {"components"}:
                raise CatalogError(f"{bundle_id}/{quality}: profile must declare model components")
            components = profile.get("components")
            if not isinstance(components, Sequence) or isinstance(components, (str, bytes)):
                raise CatalogError(f"{bundle_id}/{quality}: profile components must be a sequence")
            if list(components) != sorted(expected_models):
                raise CatalogError(
                    f"{bundle_id}/{quality}: profile is missing required model components"
                )

        raw_artifacts = raw.get("artifacts")
        if not isinstance(raw_artifacts, Sequence) or isinstance(raw_artifacts, (str, bytes)):
            raise CatalogError(f"{bundle_id}: artifacts must be a sequence")
        artifacts: list[Artifact] = []
        keys: set[tuple[str, str | None, str | None]] = set()
        paths: set[str] = set()
        component_by_quality: dict[str | None, set[str]] = {None: set()}
        data_by_quality: dict[str | None, set[str]] = {None: set()}
        tokenizer_components: set[str] = set()
        embedding_components: set[str] = set()
        config_count = 0
        for index, item in enumerate(raw_artifacts):
            if not isinstance(item, Mapping) or set(item) != {
                "role",
                "component",
                "quality",
                "path",
                "url",
                "size",
                "sha256",
            }:
                raise CatalogError(
                    f"{bundle_id}: artifact {index} has unexpected or missing fields"
                )
            role = item.get("role")
            component = item.get("component")
            quality = item.get("quality")
            path = item.get("path")
            if not isinstance(role, str) or role not in {
                "config",
                "tokenizer",
                "embedding",
                "model",
                "model_data",
            }:
                raise CatalogError(f"{bundle_id}: unknown artifact role {role!r}")
            if not isinstance(path, str):
                raise CatalogError(f"{bundle_id}/{role}: artifact path is required")
            try:
                validate_relative_path(path, field_name="Qwen3 artifact path")
            except ValueError as exc:
                raise CatalogError(f"{bundle_id}/{role}: {exc}") from exc
            if path in paths:
                raise CatalogError(f"{bundle_id}: duplicate artifact path {path!r}")
            paths.add(path)
            if component is not None and not isinstance(component, str):
                raise CatalogError(f"{bundle_id}/{role}: component must be a string or null")
            if quality is not None and not isinstance(quality, str):
                raise CatalogError(f"{bundle_id}/{role}: quality must be a string or null")
            key = (role, component, quality)
            if key in keys:
                raise CatalogError(f"{bundle_id}: duplicate role/component/quality {key!r}")
            keys.add(key)
            if role == "config":
                if component is not None or quality is not None or path != "config.json":
                    raise CatalogError(
                        f"{bundle_id}: config must be the shared config.json artifact"
                    )
                config_count += 1
            elif role == "tokenizer":
                if component not in _QWEN3_TOKENIZER_COMPONENTS or quality is not None:
                    raise CatalogError(f"{bundle_id}: invalid tokenizer component or quality")
                expected_file = {
                    "tokenizer_json": "tokenizer.json",
                    "vocab": "vocab.json",
                    "merges": "merges.txt",
                    "tokenizer_config": "tokenizer_config.json",
                    "special_tokens": "special_tokens_map.json",
                    "added_tokens": "added_tokens.json",
                }[component]
                if path != f"tokenizer/{expected_file}":
                    raise CatalogError(
                        f"{bundle_id}: tokenizer path disagrees with component {component!r}"
                    )
                tokenizer_components.add(component)
            elif role == "embedding":
                if (
                    component
                    not in (_QWEN3_EMBEDDING_COMPONENTS | _QWEN3_OPTIONAL_EMBEDDING_COMPONENTS)
                    or quality is not None
                ):
                    raise CatalogError(f"{bundle_id}: invalid embedding component or quality")
                if path != f"embeddings/{component}.npy":
                    raise CatalogError(
                        f"{bundle_id}: embedding path disagrees with component {component!r}"
                    )
                embedding_components.add(component)
            else:
                is_generation_component = component in _QWEN3_GENERATION_COMPONENTS
                if not isinstance(component, str):
                    raise CatalogError(f"{bundle_id}: model component must be a string")
                is_encoder_component = (
                    expected_type == "base" and component in _QWEN3_ENCODER_COMPONENTS
                )
                if not (is_generation_component or is_encoder_component):
                    raise CatalogError(f"{bundle_id}: unknown model component {component!r}")
                if is_generation_component and quality not in {"fp32", "int4"}:
                    raise CatalogError(f"{bundle_id}: generation artifact must select fp32 or int4")
                if is_encoder_component and quality is not None:
                    raise CatalogError(f"{bundle_id}: Base encoders must be shared across profiles")
                graph_path = (
                    f"{quality}/{component}.onnx"
                    if is_generation_component
                    else f"{component}.onnx"
                )
                expected_path = f"{graph_path}.data" if role == "model_data" else graph_path
                if path != expected_path:
                    raise CatalogError(
                        f"{bundle_id}: path disagrees with {role}:{component}:{quality}"
                    )
                target = component_by_quality if role == "model" else data_by_quality
                target.setdefault(quality, set()).add(component)

            url = item.get("url")
            if not isinstance(url, str) or url != _qwen3_artifact_url(repository, revision, path):
                raise CatalogError(f"{bundle_id}/{role}: artifact URL is not pinned to its source")
            size = item.get("size")
            if type(size) is not int or size <= 0:
                raise CatalogError(f"{bundle_id}/{role}: size must be a positive integer")
            sha256 = item.get("sha256")
            if not isinstance(sha256, str) or _QWEN3_SHA256_RE.fullmatch(sha256) is None:
                raise CatalogError(f"{bundle_id}/{role}: sha256 must be lowercase 64-character hex")
            artifacts.append(
                Artifact(
                    role=role,
                    component=component,
                    filename=path,
                    url=url,
                    size=size,
                    sha256=sha256,
                    quality=quality,
                    format=Path(path).suffix.lower().lstrip("."),
                    metadata={
                        "path": path,
                        "source_repository": repository,
                        "source_revision": revision,
                    },
                )
            )

        if config_count != 1:
            raise CatalogError(f"{bundle_id}: exactly one config artifact is required")
        if tokenizer_components != _QWEN3_TOKENIZER_COMPONENTS:
            missing = _QWEN3_TOKENIZER_COMPONENTS - tokenizer_components
            raise CatalogError(
                f"{bundle_id}: missing tokenizer components: {', '.join(sorted(missing))}"
            )
        missing_embeddings = _QWEN3_EMBEDDING_COMPONENTS - embedding_components
        unknown_embeddings = embedding_components - (
            _QWEN3_EMBEDDING_COMPONENTS | _QWEN3_OPTIONAL_EMBEDDING_COMPONENTS
        )
        if missing_embeddings or unknown_embeddings:
            missing_embedding_names = sorted(missing_embeddings)
            unknown_embedding_names = sorted(unknown_embeddings)
            raise CatalogError(
                f"{bundle_id}: invalid embedding inventory; missing={missing_embedding_names}, unknown={unknown_embedding_names}"
            )
        if component_by_quality.get(None, set()) != (
            set(_QWEN3_ENCODER_COMPONENTS) if expected_type == "base" else set()
        ):
            raise CatalogError(f"{bundle_id}: missing or unexpected shared model components")
        if data_by_quality.get(None, set()) != (
            set(_QWEN3_ENCODER_COMPONENTS) if expected_type == "base" else set()
        ):
            raise CatalogError(f"{bundle_id}: missing Base encoder external-data dependencies")
        for quality in ("fp32", "int4"):
            if component_by_quality.get(quality, set()) != _QWEN3_GENERATION_COMPONENTS:
                raise CatalogError(f"{bundle_id}/{quality}: missing required model components")
            if data_by_quality.get(quality, set()) != _QWEN3_GENERATION_COMPONENTS:
                raise CatalogError(f"{bundle_id}/{quality}: missing external-data dependencies")

        result.append(
            CatalogItem(
                system="qwen3",
                id=bundle_id,
                kind="bundle",
                artifacts=tuple(artifacts),
                aliases=tuple(aliases),
                sample_rate=sample_rate,
                metadata={
                    "layout": "qwen3-wavekat-v1",
                    "model_type": expected_type,
                    "source_repository": repository,
                    "source_revision": revision,
                    "license": license_name,
                    "profiles": {quality: dict(profile) for quality, profile in profiles.items()},
                    "runtime": {
                        "layout": "qwen3-wavekat-v1",
                        "model_type": expected_type,
                        "quality": None,
                        "sample_rate": sample_rate,
                    },
                },
            )
        )
    return result


def _select_qwen3_profile(item: CatalogItem, quality: str | None) -> CatalogItem:
    choices = ("fp32", "int4")
    selected = quality or "fp32"
    if selected not in choices:
        raise AssetNotFoundError(
            f"Unknown Qwen3 quality {selected!r}; available profiles: {', '.join(choices)}"
        )
    artifacts = tuple(
        artifact
        for artifact in item.artifacts
        if artifact.quality is None or artifact.quality == selected
    )
    models = {artifact.component for artifact in artifacts if artifact.role == "model"}
    required = set(_QWEN3_GENERATION_COMPONENTS)
    if item.metadata.get("model_type") == "base":
        required.update(_QWEN3_ENCODER_COMPONENTS)
    if models != required:
        raise CatalogError(f"Qwen3 profile {selected!r} is missing required model components")
    runtime = dict(item.metadata.get("runtime") or {})
    runtime["quality"] = selected
    return CatalogItem(
        system=item.system,
        id=item.id,
        kind=item.kind,
        artifacts=artifacts,
        aliases=item.aliases,
        sample_rate=item.sample_rate,
        voices=item.voices,
        default_voice=item.default_voice,
        metadata={**item.metadata, "selected_quality": selected, "runtime": runtime},
    )


_KITTEN_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_KITTEN_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_KITTEN_HF_REPOSITORY_RE = re.compile(r"^[^/\\\\\s]+/[^/\\\\\s]+$")
_KITTEN_HF_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_KITTEN_MODEL_FIELDS = frozenset(
    {
        "id",
        "aliases",
        "name",
        "version",
        "language",
        "sample_rate",
        "quality",
        "runtime",
        "upstream",
        "artifacts",
        "voice_aliases",
        "speed_priors",
        "metadata",
    }
)


def _require_kitten_safe_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or _KITTEN_SAFE_ID_RE.fullmatch(value) is None:
        raise CatalogError(f"{label} is unsafe: {value!r}")
    return value


def _require_kitten_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{label} must be a non-empty string")
    return value


def _require_kitten_fields(
    value: Mapping[str, Any], expected: set[str] | frozenset[str], label: str
) -> None:
    if set(value) != set(expected):
        missing = sorted(set(expected) - set(value))
        unexpected = sorted(set(value) - set(expected))
        details = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected: {', '.join(unexpected)}")
        raise CatalogError(f"{label} fields mismatch ({'; '.join(details)})")


def _kitten_artifact_url(repository: str, revision: str, filename: str) -> str:
    repo = "/".join(urllib.parse.quote(part, safe="") for part in repository.split("/"))
    name = urllib.parse.quote(filename, safe="")
    return f"https://huggingface.co/{repo}/resolve/{revision}/{name}"


def _validate_kitten_tiny_entry(
    model_id: str,
    language: str,
    sample_rate: int,
    artifacts: Sequence[Artifact],
    voice_aliases: Mapping[str, str],
    metadata: Mapping[str, Any],
) -> None:
    if language != "multi" or sample_rate != 24000:
        raise CatalogError(
            f"{model_id}: KITTEN2_TINY families require multi-language 24 kHz metadata"
        )
    family = model_id.removeprefix("kitten-tts-2-")
    if family not in {"pico", "nano", "mini"} or metadata.get("family") != family:
        raise CatalogError(f"{model_id}: invalid official Kitten TTS 2 family")

    raw_languages = metadata.get("language_codes")
    if (
        not isinstance(raw_languages, Sequence)
        or isinstance(raw_languages, (str, bytes))
        or not raw_languages
    ):
        raise CatalogError(f"{model_id}: language_codes must be a non-empty sequence")
    language_codes = [
        _require_kitten_safe_id(code, f"{model_id} language code") for code in raw_languages
    ]
    if len(set(language_codes)) != len(language_codes):
        raise CatalogError(f"{model_id}: language_codes contains duplicates")
    if metadata.get("default_language") not in language_codes:
        raise CatalogError(f"{model_id}: default_language is not advertised")
    if not isinstance(metadata.get("default_quality"), str) or metadata.get(
        "default_quality"
    ) not in {
        "int8",
        "int4",
    }:
        raise CatalogError(f"{model_id}: default_quality must be int8 or int4")

    variant_ids = metadata.get("variant_ids")
    expected_variant_ids = {
        code: {quality: f"{model_id}-{code}-{quality}" for quality in ("int8", "int4")}
        for code in language_codes
    }
    if variant_ids != expected_variant_ids:
        raise CatalogError(f"{model_id}: variant_ids do not cover every language and quality")

    model_artifacts = [artifact for artifact in artifacts if artifact.role == "model"]
    voice_artifacts = [artifact for artifact in artifacts if artifact.role == "voices"]
    for code in language_codes:
        matching_voices = [artifact for artifact in voice_artifacts if artifact.component == code]
        if len(matching_voices) != 1:
            raise CatalogError(f"{model_id}/{code}: expected exactly one voice-pack artifact")
        for quality in ("int8", "int4"):
            matching_models = [
                artifact
                for artifact in model_artifacts
                if artifact.quality == quality and artifact.component in {code, "shared"}
            ]
            if len(matching_models) != 1:
                raise CatalogError(
                    f"{model_id}/{code}/{quality}: expected exactly one model artifact"
                )
    if any(
        artifact.component not in set(language_codes) | {"shared"} for artifact in model_artifacts
    ):
        raise CatalogError(f"{model_id}: model artifact has an unknown language component")
    if any(artifact.component not in set(language_codes) for artifact in voice_artifacts):
        raise CatalogError(f"{model_id}: voice artifact has an unknown language component")
    if len([artifact for artifact in model_artifacts if artifact.component == "shared"]) not in {
        0,
        2,
    }:
        raise CatalogError(f"{model_id}: shared graphs must include both int8 and int4 qualities")

    raw_details = metadata.get("voice_details")
    if not isinstance(raw_details, Mapping) or set(raw_details) != set(voice_aliases):
        raise CatalogError(f"{model_id}: voice_details must match the voice_aliases inventory")
    expected_by_language: dict[str, set[str]] = {code: set() for code in language_codes}
    for voice_id, internal_id in voice_aliases.items():
        details = raw_details[voice_id]
        if not isinstance(details, Mapping):
            raise CatalogError(f"{model_id}/{voice_id}: voice details must be an object")
        voice_language = details.get("language")
        if (
            not isinstance(voice_language, str)
            or voice_language not in expected_by_language
            or voice_id != f"{voice_language}-{internal_id}"
        ):
            raise CatalogError(f"{model_id}/{voice_id}: voice identity is not language-scoped")
        if details.get("upstream_voice_id") != internal_id:
            raise CatalogError(f"{model_id}/{voice_id}: upstream voice identity does not match")
        _require_kitten_text(details.get("name"), f"{model_id}/{voice_id} name")
        _require_kitten_text(details.get("description"), f"{model_id}/{voice_id} description")
        expected_by_language[voice_language].add(internal_id)

    voices_by_language = metadata.get("voices_by_language")
    if not isinstance(voices_by_language, Mapping) or set(voices_by_language) != set(
        language_codes
    ):
        raise CatalogError(f"{model_id}: voices_by_language must cover every language")
    for code, expected_keys in expected_by_language.items():
        raw_voices = voices_by_language[code]
        if not isinstance(raw_voices, Sequence) or isinstance(raw_voices, (str, bytes)):
            raise CatalogError(f"{model_id}/{code}: voice inventory must be a sequence")
        actual_keys = {voice.get("key") for voice in raw_voices if isinstance(voice, Mapping)}
        if len(actual_keys) != len(raw_voices) or actual_keys != expected_keys:
            raise CatalogError(f"{model_id}/{code}: voice metadata does not match voice_aliases")

    model_files = metadata.get("model_files")
    if not isinstance(model_files, Mapping) or set(model_files) != set(language_codes):
        raise CatalogError(f"{model_id}: model_files must cover every language")
    for code in language_codes:
        files = model_files[code]
        if not isinstance(files, Mapping) or set(files) != {"int8", "int4"}:
            raise CatalogError(f"{model_id}/{code}: model_files must declare int8 and int4")
        for quality in ("int8", "int4"):
            filename = files[quality]
            selected = [
                artifact
                for artifact in model_artifacts
                if artifact.quality == quality
                and artifact.filename == filename
                and artifact.component in {code, "shared"}
            ]
            if len(selected) != 1:
                raise CatalogError(
                    f"{model_id}/{code}/{quality}: model_files do not match artifacts"
                )

    frontend = metadata.get("frontend")
    expected_phonemizer = "v2" if family == "mini" else "v1"
    if (
        not isinstance(frontend, Mapping)
        or frontend.get("phonemizer") != expected_phonemizer
        or frontend.get("profile") != f"kitten-tts-2-tiny-{expected_phonemizer}"
    ):
        raise CatalogError(f"{model_id}: frontend profile does not match the official family")


def _select_kitten_tiny_variant(
    item: CatalogItem,
    *,
    language: str | None,
    quality: str | None,
    distribution: str | None,
    requested_variant_id: str | None = None,
) -> CatalogItem:
    if distribution is not None:
        raise AssetNotFoundError("KITTEN2_TINY has no distribution selector")
    if language is not None and not isinstance(language, str):
        raise AssetNotFoundError(f"Invalid Kitten TTS 2 language: {language!r}")
    if quality is not None and (not isinstance(quality, str) or quality not in {"int8", "int4"}):
        raise AssetNotFoundError(f"Unsupported Kitten TTS 2 quality: {quality!r}")

    variant_ids = item.metadata.get("variant_ids")
    if not isinstance(variant_ids, Mapping):
        raise CatalogError(f"{item.id}: official family has no variant ID map")
    encoded_language = None
    encoded_quality = None
    if requested_variant_id is not None:
        for candidate_language, by_quality in variant_ids.items():
            if isinstance(by_quality, Mapping):
                for candidate_quality, candidate_id in by_quality.items():
                    if candidate_id == requested_variant_id:
                        encoded_language = candidate_language
                        encoded_quality = candidate_quality
                        break
            if encoded_language is not None:
                break
        if encoded_language is None or encoded_quality is None:
            raise CatalogError(
                f"{item.id}: unresolved concrete variant ID {requested_variant_id!r}"
            )
        if language is not None and language != encoded_language:
            raise AssetNotFoundError(
                "Concrete Kitten TTS 2 variant conflicts with language selection"
            )
        if quality is not None and quality != encoded_quality:
            raise AssetNotFoundError(
                "Concrete Kitten TTS 2 variant conflicts with quality selection"
            )

    selected_language = (
        encoded_language
        if encoded_language is not None
        else language
        if language is not None
        else item.metadata.get("default_language")
    )
    selected_quality = (
        encoded_quality
        if encoded_quality is not None
        else quality
        if quality is not None
        else item.metadata.get("default_quality")
    )
    if selected_language not in variant_ids:
        raise AssetNotFoundError(
            f"{item.id} has no language {selected_language!r}; languages: {item.metadata.get('language_codes')}"
        )
    by_quality = variant_ids[selected_language]
    if not isinstance(by_quality, Mapping) or selected_quality not in by_quality:
        raise AssetNotFoundError(
            f"{item.id}/{selected_language} has no quality {selected_quality!r}"
        )
    variant_id = by_quality[selected_quality]
    model_artifacts = [
        artifact
        for artifact in item.artifacts
        if artifact.role == "model"
        and artifact.quality == selected_quality
        and artifact.component in {selected_language, "shared"}
    ]
    voice_artifacts = [
        artifact
        for artifact in item.artifacts
        if artifact.role == "voices" and artifact.component == selected_language
    ]
    if len(model_artifacts) != 1 or len(voice_artifacts) != 1:
        raise CatalogError(
            f"{item.id}/{selected_language}/{selected_quality}: catalog artifact selection is ambiguous"
        )

    all_details = item.metadata.get("voice_details")
    all_aliases = item.metadata.get("voice_aliases")
    all_voices = item.metadata.get("voices_by_language")
    all_model_files = item.metadata.get("model_files")
    if not (
        isinstance(all_details, Mapping)
        and isinstance(all_aliases, Mapping)
        and isinstance(all_voices, Mapping)
        and isinstance(all_model_files, Mapping)
    ):
        raise CatalogError(f"{item.id}: official voice or model metadata is incomplete")
    selected_aliases = {
        voice_id: internal_id
        for voice_id, internal_id in all_aliases.items()
        if isinstance(all_details.get(voice_id), Mapping)
        and all_details[voice_id].get("language") == selected_language
    }
    selected_details = {voice_id: all_details[voice_id] for voice_id in selected_aliases}
    selected_voices = all_voices.get(selected_language)
    selected_model_files = all_model_files.get(selected_language)
    if (
        not selected_aliases
        or not isinstance(selected_voices, Sequence)
        or not isinstance(selected_model_files, Mapping)
    ):
        raise CatalogError(f"{item.id}/{selected_language}: selected metadata is incomplete")
    metadata = {
        **item.metadata,
        "family_id": item.id,
        "language": selected_language,
        "language_codes": [selected_language],
        "selected_language": selected_language,
        "quality": selected_quality,
        "selected_quality": selected_quality,
        "variant_id": variant_id,
        "voice_aliases": selected_aliases,
        "voice_details": selected_details,
        "voices_by_language": {selected_language: selected_voices},
        "model_files": {selected_language: selected_model_files},
    }
    if requested_variant_id is not None:
        metadata["requested_variant_id"] = requested_variant_id
    default_voice = next(iter(selected_aliases))
    return CatalogItem(
        system=item.system,
        id=item.id,
        kind=item.kind,
        artifacts=(*model_artifacts, *voice_artifacts),
        aliases=item.aliases,
        sample_rate=item.sample_rate,
        voices=tuple(selected_aliases),
        default_voice=default_voice,
        metadata=metadata,
    )


def _parse_kitten(data: Mapping[str, Any]) -> list[CatalogItem]:
    if not isinstance(data, Mapping):
        raise CatalogError("Kitten catalog must be an object")
    if set(data) != {"schema", "kind", "models"}:
        raise CatalogError("Kitten catalog must contain exactly schema, kind, and models")
    if type(data.get("schema")) is not int or data["schema"] != 1:
        raise CatalogError("Kitten catalog schema must be 1")
    if data.get("kind") != "kitten-onnx-model-catalog":
        raise CatalogError(f"Unexpected Kitten catalog kind: {data.get('kind')!r}")

    models = data.get("models")
    if not isinstance(models, Mapping) or not models:
        raise CatalogError("Kitten catalog models must be a non-empty mapping")
    model_ids = set(models)
    for model_id in model_ids:
        _require_kitten_safe_id(model_id, "Kitten model ID")

    result: list[CatalogItem] = []
    all_aliases: set[str] = set()
    for model_id, raw_model in models.items():
        if not isinstance(raw_model, Mapping):
            raise CatalogError(f"{model_id}: model entry must be an object")
        _require_kitten_fields(raw_model, _KITTEN_MODEL_FIELDS, f"{model_id} model")
        if raw_model.get("id") != model_id:
            raise CatalogError(f"Kitten model map key {model_id!r} does not match id")

        raw_aliases = raw_model["aliases"]
        if not isinstance(raw_aliases, Sequence) or isinstance(raw_aliases, (str, bytes)):
            raise CatalogError(f"{model_id}: aliases must be a sequence")
        aliases: list[str] = []
        for raw_alias in raw_aliases:
            alias = _require_kitten_safe_id(raw_alias, f"{model_id} alias")
            if alias == model_id or alias in model_ids or alias in all_aliases:
                raise CatalogError(f"{model_id}: duplicate or conflicting alias {alias!r}")
            all_aliases.add(alias)
            aliases.append(alias)

        name = _require_kitten_text(raw_model["name"], f"{model_id} name")
        version = _require_kitten_text(raw_model["version"], f"{model_id} version")
        language = _require_kitten_text(raw_model["language"], f"{model_id} language")
        sample_rate = raw_model["sample_rate"]
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise CatalogError(f"{model_id}: sample_rate must be a positive integer")

        runtime = raw_model["runtime"]
        if not isinstance(runtime, Mapping):
            raise CatalogError(f"{model_id}: runtime must be an object")
        _require_kitten_fields(runtime, {"profile"}, f"{model_id} runtime")
        if not isinstance(runtime["profile"], str) or runtime["profile"] not in {
            "ONNX1",
            "ONNX2",
            "KITTEN2_TINY",
        }:
            raise CatalogError(
                f"{model_id}: runtime profile must be ONNX1, ONNX2, or KITTEN2_TINY, got {runtime.get('profile')!r}"
            )
        is_official_tiny = runtime["profile"] == "KITTEN2_TINY"

        quality = raw_model["quality"]
        if is_official_tiny:
            if quality is not None:
                raise CatalogError(f"{model_id}: family-level quality must be null")
        elif quality is not None and (
            not isinstance(quality, str) or quality not in {"int8", "fp32"}
        ):
            raise CatalogError(f"{model_id}: quality must be 'int8', 'fp32', or null")
        upstream = raw_model["upstream"]
        if not isinstance(upstream, Mapping):
            raise CatalogError(f"{model_id}: upstream must be an object")
        _require_kitten_fields(
            upstream, {"provider", "repository", "revision", "license"}, f"{model_id} upstream"
        )
        if upstream["provider"] != "huggingface":
            raise CatalogError(f"{model_id}: upstream provider must be huggingface")
        repository = upstream["repository"]
        if (
            not isinstance(repository, str)
            or _KITTEN_HF_REPOSITORY_RE.fullmatch(repository) is None
        ):
            raise CatalogError(f"{model_id}: upstream repository must have owner/name form")
        revision = upstream["revision"]
        if not isinstance(revision, str) or _KITTEN_HF_REVISION_RE.fullmatch(revision) is None:
            raise CatalogError(
                f"{model_id}: upstream revision must be a lowercase 40-character SHA"
            )
        license_name = _require_kitten_text(upstream["license"], f"{model_id} upstream license")

        raw_artifacts = raw_model["artifacts"]
        if not isinstance(raw_artifacts, Sequence) or isinstance(raw_artifacts, (str, bytes)):
            raise CatalogError(f"{model_id}: artifacts must be a sequence")
        artifacts: list[Artifact] = []
        seen_roles: set[str] = set()
        seen_artifact_keys: set[tuple[str, str | None, str | None]] = set()
        for raw_artifact in raw_artifacts:
            if not isinstance(raw_artifact, Mapping):
                raise CatalogError(f"{model_id}: artifact must be an object")
            base_fields = {"role", "format", "filename", "url", "size", "sha256"}
            if is_official_tiny:
                allowed_fields = base_fields | {"component", "quality"}
                if not base_fields.issubset(raw_artifact) or set(raw_artifact) - allowed_fields:
                    raise CatalogError(
                        f"{model_id}: official artifact fields do not match the catalog contract"
                    )
                if "component" not in raw_artifact:
                    raise CatalogError(f"{model_id}: official artifacts require a component")
            else:
                _require_kitten_fields(raw_artifact, base_fields, f"{model_id} artifact")
            role = raw_artifact["role"]
            expected_formats = {"model": "onnx", "voices": "npz"}
            if not isinstance(role, str) or role not in expected_formats:
                raise CatalogError(f"{model_id}: unknown Kitten artifact role {role!r}")
            component: str | None = None
            artifact_quality: str | None = None
            if is_official_tiny:
                component = _require_kitten_safe_id(
                    raw_artifact["component"], f"{model_id}/{role} component"
                )
                if role == "model":
                    artifact_quality = raw_artifact.get("quality")
                    if not isinstance(artifact_quality, str) or artifact_quality not in {
                        "int8",
                        "int4",
                    }:
                        raise CatalogError(
                            f"{model_id}/{component}: model quality must be int8 or int4"
                        )
                elif "quality" in raw_artifact and raw_artifact["quality"] is not None:
                    raise CatalogError(
                        f"{model_id}/{component}: voice artifacts cannot have a quality"
                    )
            elif role == "model":
                artifact_quality = quality
            artifact_key = (role, component, artifact_quality)
            if artifact_key in seen_artifact_keys:
                raise CatalogError(f"{model_id}: duplicate {role!r} artifact component/quality")
            seen_artifact_keys.add(artifact_key)
            seen_roles.add(role)
            format_name = raw_artifact["format"]
            if format_name != expected_formats[role]:
                raise CatalogError(f"{model_id}/{role}: format must be {expected_formats[role]!r}")
            filename = _require_kitten_safe_id(
                raw_artifact["filename"], f"{model_id}/{role} filename"
            )
            url = raw_artifact["url"]
            if not isinstance(url, str) or url != _kitten_artifact_url(
                repository, revision, filename
            ):
                raise CatalogError(
                    f"{model_id}/{role}: URL is not pinned to upstream repository/revision"
                )
            size = raw_artifact["size"]
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                raise CatalogError(f"{model_id}/{role}: size must be a positive integer")
            sha256 = raw_artifact["sha256"]
            if not isinstance(sha256, str) or _KITTEN_SHA256_RE.fullmatch(sha256) is None:
                raise CatalogError(f"{model_id}/{role}: sha256 must be lowercase 64-character hex")
            artifacts.append(
                Artifact(
                    role=role,
                    filename=filename,
                    url=url,
                    size=size,
                    sha256=sha256,
                    quality=artifact_quality,
                    component=component,
                    format=format_name,
                    metadata={
                        "source": {
                            "provider": "huggingface",
                            "repository": repository,
                            "revision": revision,
                            "path": filename,
                            "filename": filename,
                        }
                    },
                )
            )
        if is_official_tiny:
            if not {"model", "voices"}.issubset(seen_roles):
                raise CatalogError(f"{model_id}: official family needs model and voices artifacts")
        elif seen_roles != {"model", "voices"}:
            raise CatalogError(f"{model_id}: artifacts must contain exactly model and voices roles")
        raw_voice_aliases = raw_model["voice_aliases"]
        if not isinstance(raw_voice_aliases, Mapping) or not raw_voice_aliases:
            raise CatalogError(f"{model_id}: voice_aliases must be a non-empty mapping")
        voice_aliases: dict[str, str] = {}
        for public_name, internal_id in raw_voice_aliases.items():
            public_name = _require_kitten_safe_id(public_name, f"{model_id} public voice alias")
            internal_id = _require_kitten_safe_id(
                internal_id, f"{model_id}/{public_name} internal voice ID"
            )
            voice_aliases[public_name] = internal_id

        raw_speed_priors = raw_model["speed_priors"]
        if not isinstance(raw_speed_priors, Mapping):
            raise CatalogError(f"{model_id}: speed_priors must be an object")
        speed_priors: dict[str, float] = {}
        internal_ids = set(voice_aliases.values())
        for internal_id, speed in raw_speed_priors.items():
            if internal_id not in internal_ids:
                raise CatalogError(
                    f"{model_id}: speed prior references unknown voice {internal_id!r}"
                )
            if isinstance(speed, bool) or not isinstance(speed, (int, float)):
                raise CatalogError(
                    f"{model_id}/{internal_id}: speed prior must be a positive finite number"
                )
            try:
                speed_value = float(speed)
            except OverflowError as exc:
                raise CatalogError(
                    f"{model_id}/{internal_id}: speed prior must be a positive finite number"
                ) from exc
            if not math.isfinite(speed_value) or speed_value <= 0:
                raise CatalogError(
                    f"{model_id}/{internal_id}: speed prior must be a positive finite number"
                )
            speed_priors[internal_id] = speed_value

        raw_metadata = raw_model["metadata"]
        if not isinstance(raw_metadata, Mapping):
            raise CatalogError(f"{model_id}: metadata must be an object")
        metadata = {
            **raw_metadata,
            "name": name,
            "version": version,
            "language": language,
            "quality": quality,
            "runtime": dict(runtime),
            "upstream": dict(upstream),
            "source_repository": repository,
            "source_revision": revision,
            "license": license_name,
            "voice_aliases": voice_aliases,
            "speed_priors": speed_priors,
        }
        if is_official_tiny:
            _validate_kitten_tiny_entry(
                model_id,
                language,
                sample_rate,
                artifacts,
                voice_aliases,
                metadata,
            )
        result.append(
            CatalogItem(
                system="kitten",
                id=model_id,
                kind="model",
                artifacts=tuple(artifacts),
                aliases=tuple(aliases),
                sample_rate=sample_rate,
                voices=tuple(voice_aliases),
                default_voice=None,
                metadata=metadata,
            )
        )
    return result


_INFLECT_MODEL_FIELDS = frozenset(
    {
        "id",
        "aliases",
        "name",
        "version",
        "language",
        "sample_rate",
        "voice_mode",
        "default_voice",
        "voices",
        "controls",
        "runtime",
        "upstream",
        "artifacts",
        "metadata",
    }
)
_INFLECT_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_INFLECT_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_INFLECT_HF_REPOSITORY_RE = re.compile(r"^[^/\\\\\s]+/[^/\\\\\s]+$")
_INFLECT_HF_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_INFLECT_LANGUAGE_RE = re.compile(r"^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*$")
_INFLECT_ARTIFACT_FILENAMES = {"duration": "duration.onnx", "decode": "decode.onnx"}


def _require_inflect_fields(
    value: Mapping[str, Any], expected: set[str] | frozenset[str], label: str
) -> None:
    if set(value) == set(expected):
        return
    missing = sorted(set(expected) - set(value))
    unexpected = sorted(set(value) - set(expected))
    details = []
    if missing:
        details.append(f"missing: {', '.join(missing)}")
    if unexpected:
        details.append(f"unexpected: {', '.join(unexpected)}")
    raise CatalogError(f"{label} fields mismatch ({'; '.join(details)})")


def _require_inflect_safe_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or _INFLECT_SAFE_ID_RE.fullmatch(value) is None:
        raise CatalogError(f"{label} is unsafe: {value!r}")
    return value


def _require_inflect_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{label} must be a non-empty string")
    return value


def _require_inflect_language(value: Any, label: str) -> str:
    if not isinstance(value, str) or _INFLECT_LANGUAGE_RE.fullmatch(value) is None:
        raise CatalogError(f"{label} must be a valid language tag")
    return normalize_language_tag(value)


def _inflect_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CatalogError(f"{label} must be a finite real number")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise CatalogError(f"{label} must be a finite real number") from None
    if not math.isfinite(number):
        raise CatalogError(f"{label} must be a finite real number")
    return number


def _parse_inflect(data: Mapping[str, Any]) -> list[CatalogItem]:
    """Parse and validate the pinned schema-1 Inflect v2 model catalog."""
    if not isinstance(data, Mapping):
        raise CatalogError("Inflect catalog must be an object")
    if set(data) != {"schema", "kind", "models"}:
        raise CatalogError("Inflect catalog must contain exactly schema, kind, and models")
    if type(data.get("schema")) is not int or data["schema"] != 1:
        raise CatalogError("Inflect catalog schema must be 1")
    if data.get("kind") != "inflect-onnx-model-catalog":
        raise CatalogError(f"Unexpected Inflect catalog kind: {data.get('kind')!r}")

    models = data.get("models")
    if not isinstance(models, Mapping) or not models:
        raise CatalogError("Inflect catalog models must be a non-empty mapping")
    model_ids: dict[str, str] = {}
    for model_id in models:
        safe_id = _require_inflect_safe_id(model_id, "Inflect model ID")
        folded_id = safe_id.casefold()
        if folded_id in model_ids:
            raise CatalogError(f"Inflect model IDs collide after normalization: {safe_id!r}")
        model_ids[folded_id] = safe_id

    result: list[CatalogItem] = []
    normalized_names = dict(model_ids)
    for model_id, raw_model in models.items():
        if not isinstance(raw_model, Mapping):
            raise CatalogError(f"{model_id}: model entry must be an object")
        _require_inflect_fields(raw_model, _INFLECT_MODEL_FIELDS, f"{model_id} model")
        if raw_model.get("id") != model_id:
            raise CatalogError(f"Inflect model map key {model_id!r} does not match id")

        raw_aliases = raw_model["aliases"]
        if not isinstance(raw_aliases, Sequence) or isinstance(raw_aliases, (str, bytes)):
            raise CatalogError(f"{model_id}: aliases must be a sequence")
        aliases: list[str] = []
        for raw_alias in raw_aliases:
            alias = _require_inflect_safe_id(raw_alias, f"{model_id} alias")
            folded_alias = alias.casefold()
            if folded_alias in normalized_names:
                raise CatalogError(f"{model_id}: duplicate or conflicting alias {alias!r}")
            normalized_names[folded_alias] = alias
            aliases.append(alias)

        name = _require_inflect_text(raw_model["name"], f"{model_id} name")
        version = _require_inflect_text(raw_model["version"], f"{model_id} version")
        language = _require_inflect_language(raw_model["language"], f"{model_id} language")
        sample_rate = raw_model["sample_rate"]
        if type(sample_rate) is not int or sample_rate != 24000:
            raise CatalogError(f"{model_id}: sample_rate must be 24000 for Inflect v2")

        if raw_model["voice_mode"] != "fixed":
            raise CatalogError(f"{model_id}: voice_mode must be 'fixed'")
        default_voice = _require_inflect_safe_id(
            raw_model["default_voice"], f"{model_id} default_voice"
        )
        if default_voice != "default":
            raise CatalogError(f"{model_id}: fixed voice default_voice must be 'default'")
        raw_voices = raw_model["voices"]
        if not isinstance(raw_voices, Mapping) or set(raw_voices) != {default_voice}:
            raise CatalogError(f"{model_id}: fixed voice catalog must contain exactly 'default'")
        raw_voice = raw_voices[default_voice]
        if not isinstance(raw_voice, Mapping):
            raise CatalogError(f"{model_id}: fixed voice entry must be an object")
        _require_inflect_fields(
            raw_voice, {"id", "name", "language", "gender", "synthetic"}, f"{model_id} voice"
        )
        voice_id = _require_inflect_safe_id(raw_voice["id"], f"{model_id} voice id")
        if voice_id != default_voice:
            raise CatalogError(f"{model_id}: fixed voice id must match default_voice")
        voice_name = _require_inflect_text(raw_voice["name"], f"{model_id} voice name")
        voice_language = _require_inflect_language(
            raw_voice["language"], f"{model_id} voice language"
        )
        if voice_language != language:
            raise CatalogError(f"{model_id}: fixed voice language must match model language")
        gender = raw_voice["gender"]
        if not isinstance(gender, str) or gender not in VALID_GENDERS:
            raise CatalogError(f"{model_id}: voice gender is not a supported descriptive value")
        synthetic = raw_voice["synthetic"]
        if not isinstance(synthetic, bool):
            raise CatalogError(f"{model_id}: voice synthetic flag must be boolean")
        voice_details = {
            default_voice: {
                "id": voice_id,
                "name": voice_name,
                "language": language_base(voice_language),
                "locale": voice_language,
                "gender": gender,
                "synthetic": synthetic,
            }
        }

        controls = raw_model["controls"]
        if not isinstance(controls, Mapping):
            raise CatalogError(f"{model_id}: controls must be an object")
        _require_inflect_fields(
            controls, {"speed", "variation", "seed_default"}, f"{model_id} controls"
        )
        normalized_controls: dict[str, Any] = {}
        for control_name, lower_limit, upper_limit in (
            ("speed", 0.5, 2.0),
            ("variation", 0.0, 1.0),
        ):
            raw_control = controls[control_name]
            if not isinstance(raw_control, Mapping):
                raise CatalogError(f"{model_id}: {control_name} control must be an object")
            _require_inflect_fields(
                raw_control,
                {"default", "minimum", "maximum"},
                f"{model_id} {control_name} control",
            )
            control_values = {
                field: _inflect_number(
                    raw_control[field], f"{model_id} {control_name} control {field}"
                )
                for field in ("default", "minimum", "maximum")
            }
            minimum = control_values["minimum"]
            maximum = control_values["maximum"]
            if (
                minimum > control_values["default"]
                or control_values["default"] > maximum
                or minimum < lower_limit
                or maximum > upper_limit
            ):
                raise CatalogError(f"{model_id}: {control_name} control has incoherent bounds")
            normalized_controls[control_name] = control_values
        seed_default = controls["seed_default"]
        if isinstance(seed_default, bool) or not isinstance(seed_default, int):
            raise CatalogError(f"{model_id}: seed_default must be an integer, not bool")
        normalized_controls["seed_default"] = seed_default

        runtime = raw_model["runtime"]
        if not isinstance(runtime, Mapping):
            raise CatalogError(f"{model_id}: runtime must be an object")
        _require_inflect_fields(
            runtime, {"profile", "precision", "onnx_opset"}, f"{model_id} runtime"
        )
        if runtime["profile"] != "inflect-v2-split-v1":
            raise CatalogError(f"{model_id}: unsupported runtime profile {runtime['profile']!r}")
        if runtime["precision"] != "fp32":
            raise CatalogError(f"{model_id}: Inflect v2 runtime precision must be 'fp32'")
        if type(runtime["onnx_opset"]) is not int or runtime["onnx_opset"] <= 0:
            raise CatalogError(f"{model_id}: runtime onnx_opset must be a positive integer")
        normalized_runtime = {**runtime, "layout": "split"}

        upstream = raw_model["upstream"]
        if not isinstance(upstream, Mapping):
            raise CatalogError(f"{model_id}: upstream must be an object")
        _require_inflect_fields(
            upstream,
            {
                "provider",
                "repository",
                "revision",
                "license",
                "source_repository",
                "source_revision",
            },
            f"{model_id} upstream",
        )
        if upstream["provider"] != "huggingface":
            raise CatalogError(f"{model_id}: upstream provider must be huggingface")
        repository = upstream["repository"]
        if (
            not isinstance(repository, str)
            or _INFLECT_HF_REPOSITORY_RE.fullmatch(repository) is None
        ):
            raise CatalogError(f"{model_id}: upstream repository must have owner/name form")
        revision = upstream["revision"]
        if not isinstance(revision, str) or _INFLECT_HF_REVISION_RE.fullmatch(revision) is None:
            raise CatalogError(
                f"{model_id}: upstream revision must be a lowercase 40-character SHA"
            )
        source_repository = upstream["source_repository"]
        if (
            not isinstance(source_repository, str)
            or _INFLECT_HF_REPOSITORY_RE.fullmatch(source_repository) is None
        ):
            raise CatalogError(f"{model_id}: source_repository must have owner/name form")
        source_revision = upstream["source_revision"]
        if (
            not isinstance(source_revision, str)
            or _INFLECT_HF_REVISION_RE.fullmatch(source_revision) is None
        ):
            raise CatalogError(f"{model_id}: source_revision must be a lowercase 40-character SHA")
        license_name = _require_inflect_text(upstream["license"], f"{model_id} upstream license")

        raw_artifacts = raw_model["artifacts"]
        if not isinstance(raw_artifacts, Sequence) or isinstance(raw_artifacts, (str, bytes)):
            raise CatalogError(f"{model_id}: artifacts must be a sequence")
        if len(raw_artifacts) != 2:
            raise CatalogError(f"{model_id}: artifacts must contain exactly duration and decode")
        artifacts: list[Artifact] = []
        seen_roles: set[str] = set()
        for raw_artifact in raw_artifacts:
            if not isinstance(raw_artifact, Mapping):
                raise CatalogError(f"{model_id}: artifact must be an object")
            _require_inflect_fields(
                raw_artifact,
                {"role", "format", "filename", "url", "size", "sha256"},
                f"{model_id} artifact",
            )
            role = raw_artifact["role"]
            if not isinstance(role, str) or role not in _INFLECT_ARTIFACT_FILENAMES:
                raise CatalogError(f"{model_id}: unknown Inflect artifact role {role!r}")
            if role in seen_roles:
                raise CatalogError(f"{model_id}: duplicate {role!r} artifact")
            seen_roles.add(role)
            if raw_artifact["format"] != "onnx":
                raise CatalogError(f"{model_id}/{role}: format must be 'onnx'")
            filename = _require_inflect_safe_id(
                raw_artifact["filename"], f"{model_id}/{role} filename"
            )
            if filename != _INFLECT_ARTIFACT_FILENAMES[role]:
                raise CatalogError(f"{model_id}/{role}: filename must be {role}.onnx")
            expected_url = f"https://huggingface.co/{repository}/resolve/{revision}/onnx/{filename}"
            url = raw_artifact["url"]
            if not isinstance(url, str) or url != expected_url:
                raise CatalogError(
                    f"{model_id}/{role}: URL is not pinned to upstream repository/revision"
                )
            size = raw_artifact["size"]
            if type(size) is not int or size <= 0:
                raise CatalogError(f"{model_id}/{role}: size must be a positive integer")
            sha256 = raw_artifact["sha256"]
            if not isinstance(sha256, str) or _INFLECT_SHA256_RE.fullmatch(sha256) is None:
                raise CatalogError(f"{model_id}/{role}: sha256 must be lowercase 64-character hex")
            source_path = f"onnx/{filename}"
            artifacts.append(
                Artifact(
                    role=role,
                    filename=filename,
                    url=url,
                    size=size,
                    sha256=sha256,
                    format="onnx",
                    metadata={
                        "path": source_path,
                        "source": {
                            "provider": "huggingface",
                            "repository": repository,
                            "revision": revision,
                            "path": source_path,
                        },
                    },
                )
            )
        if seen_roles != set(_INFLECT_ARTIFACT_FILENAMES):
            raise CatalogError(f"{model_id}: artifacts must contain exactly duration and decode")

        raw_metadata = raw_model["metadata"]
        if not isinstance(raw_metadata, Mapping):
            raise CatalogError(f"{model_id}: metadata must be an object")
        metadata = {
            **raw_metadata,
            "name": name,
            "version": version,
            "language": language,
            "language_codes": (language,),
            "voice_mode": "fixed",
            "controls": normalized_controls,
            "runtime": normalized_runtime,
            "upstream": dict(upstream),
            "source_repository": source_repository,
            "source_revision": source_revision,
            "license": license_name,
            "voice_details": voice_details,
        }
        result.append(
            CatalogItem(
                system="inflect",
                id=model_id,
                kind="model",
                artifacts=tuple(artifacts),
                aliases=tuple(aliases),
                sample_rate=sample_rate,
                voices=(default_voice,),
                default_voice=default_voice,
                metadata=metadata,
            )
        )
    return result


def _parse_pocket(data: dict[str, Any]) -> list[CatalogItem]:

    schema = data.get("schema")
    if schema is not None and (type(schema) is not int or schema not in {1, 2}):
        raise CatalogError("Pocket catalog schema must be 1 or 2")
    if "kind" in data and data["kind"] != "pocket-onnx-bundle-catalog":
        raise CatalogError(f"Unexpected Pocket catalog kind: {data['kind']!r}")
    bundles = data.get("bundles")
    if not isinstance(bundles, (dict, list)):
        raise CatalogError("Pocket catalog is missing the 'bundles' list or mapping")
    canonical = data.get("kind") == "pocket-onnx-bundle-catalog"
    if canonical:
        if not isinstance(bundles, dict):
            raise CatalogError("Canonical Pocket catalog bundles must be a mapping")
        expected_keys = {"schema", "kind", "source", "bundles"}
        if schema == 2:
            expected_keys.add("voice_sources")
        if set(data) != expected_keys:
            raise CatalogError(
                f"Canonical Pocket catalog must contain exactly {sorted(expected_keys)}"
            )
    source = data.get("source") or {}
    if not isinstance(source, Mapping):
        raise CatalogError("Pocket catalog source metadata must be an object")
    kokoro_voice_source: Mapping[str, Any] | None = None
    if schema == 2:
        raw_voice_sources = data.get("voice_sources")
        if not isinstance(raw_voice_sources, Mapping) or set(raw_voice_sources) != {"kokoro"}:
            raise CatalogError("Schema 2 Pocket catalog requires one Kokoro voice source")
        candidate = raw_voice_sources["kokoro"]
        required_voice_fields = {
            "provider",
            "repository",
            "requested_revision",
            "revision",
            "license",
            "voicepack_license",
            "voice_count",
            "bundle_count",
            "artifact_count",
        }
        if not isinstance(candidate, Mapping) or set(candidate) != required_voice_fields:
            raise CatalogError("Kokoro voice source has invalid fields")
        if (
            candidate.get("provider") != "huggingface"
            or candidate.get("repository") != "lineofflight/pocket-tts-kokoro-voices"
            or not isinstance(candidate.get("requested_revision"), str)
            or not candidate["requested_revision"]
            or not isinstance(candidate.get("revision"), str)
            or _POCKET_HF_REVISION_RE.fullmatch(candidate["revision"]) is None
            or candidate.get("license") != "cc-by-4.0"
            or candidate.get("voicepack_license") != "apache-2.0"
        ):
            raise CatalogError("Kokoro voice source metadata is invalid")
        for count_field in ("voice_count", "bundle_count", "artifact_count"):
            count = candidate.get(count_field)
            if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                raise CatalogError(f"Kokoro {count_field} must be positive")
        if candidate["bundle_count"] != len(bundles):
            raise CatalogError("Kokoro bundle count does not match Pocket bundle catalog")
        if candidate["artifact_count"] != candidate["voice_count"] * len(bundles):
            raise CatalogError("Kokoro artifact count does not match voice and bundle counts")
        kokoro_voice_source = candidate
    result: list[CatalogItem] = []
    expected_kokoro_ids: tuple[str, ...] | None = None
    source_repository = source.get("repository")
    if source_repository != POCKET_SOURCE_REPOSITORY:
        raise CatalogError(
            f"Pocket catalog source must be {POCKET_SOURCE_REPOSITORY!r}, got {source_repository!r}"
        )
    source_revision = source.get("revision")
    if (
        not isinstance(source_revision, str)
        or _POCKET_HF_REVISION_RE.fullmatch(source_revision) is None
    ):
        raise CatalogError("Pocket catalog source revision must be a 40-character SHA")
    entries = bundles.items() if isinstance(bundles, dict) else ((None, entry) for entry in bundles)
    for map_id, raw_entry in entries:
        if not isinstance(raw_entry, Mapping):
            raise CatalogError("Pocket bundle entry must be an object")
        entry = raw_entry
        bundle_id = entry.get("id") if map_id is None else map_id
        if not isinstance(bundle_id, str) or not bundle_id:
            raise CatalogError("Pocket bundle entry is missing 'id'")
        _require_pocket_safe_id(bundle_id, "Pocket bundle id")
        if map_id is not None and entry.get("id") != map_id:
            raise CatalogError(
                f"Pocket bundle map key {map_id!r} does not match entry id {entry.get('id')!r}"
            )
        aliases = entry.get("aliases") or []
        if not isinstance(aliases, Sequence) or isinstance(aliases, (str, bytes)):
            raise CatalogError(f"{bundle_id}: aliases must be a sequence")
        for alias in aliases:
            if not isinstance(alias, str):
                raise CatalogError(f"{bundle_id}: aliases must be strings")
            _require_pocket_safe_id(alias, f"{bundle_id} alias")
        raw_artifacts = entry.get("artifacts", ())
        if isinstance(raw_artifacts, Mapping):
            raw_artifacts = raw_artifacts.values()
        if not isinstance(raw_artifacts, Sequence) or isinstance(raw_artifacts, (str, bytes)):
            raise CatalogError(f"{bundle_id}: artifacts must be a sequence")
        artifacts: list[Artifact] = []
        for raw in raw_artifacts:
            if not isinstance(raw, Mapping):
                raise CatalogError(f"{bundle_id}: artifact must be an object")
            role = raw.get("role")
            if role not in POCKET_ARTIFACT_ROLES:
                raise CatalogError(f"Unknown Pocket artifact role: {role!r}")
            _validate_canonical_pocket_integrity(raw, bundle_id, str(role), canonical=canonical)
            raw_path = raw.get("path")
            filename = raw.get("filename") or (Path(str(raw_path)).name if raw_path else None)
            if not isinstance(filename, str) or not filename:
                raise CatalogError(f"{bundle_id}/{role}: artifact filename is required")
            _require_pocket_safe_id(filename, f"{bundle_id}/{role} filename")
            metadata = dict(raw.get("metadata") or {})
            if raw_path is not None:
                metadata.setdefault("path", raw_path)
            if source.get("provider") == "huggingface":
                if not isinstance(source.get("repository"), str) or not source["repository"]:
                    raise CatalogError(f"{bundle_id}/{role}: Hugging Face repository is required")
                if not isinstance(source.get("revision"), str) or not source["revision"]:
                    raise CatalogError(f"{bundle_id}/{role}: Hugging Face revision is required")
                if not isinstance(raw_path, str) or not raw_path:
                    raise CatalogError(f"{bundle_id}/{role}: Hugging Face path is required")
                try:
                    validate_relative_path(raw_path, field_name="Hugging Face repository path")
                except ValueError as exc:
                    raise CatalogError(str(exc)) from exc
                metadata["source"] = {
                    "provider": "huggingface",
                    "repository": source["repository"],
                    "revision": source["revision"],
                    "path": raw_path,
                    "gated": False,
                }
            artifacts.append(
                Artifact(
                    role=str(role),
                    filename=filename,
                    url=raw.get("url"),
                    size=raw.get("size"),
                    sha256=raw.get("sha256"),
                    quality=raw.get("quality"),
                    component=raw.get("component"),
                    format=raw.get("format"),
                    metadata=metadata,
                )
            )
        voice_names, voice_states = _parse_pocket_voice_states(entry, bundle_id)
        kokoro_voice_names, kokoro_voice_states = _parse_pocket_kokoro_voice_states(
            entry, bundle_id, kokoro_voice_source
        )
        if kokoro_voice_source is not None:
            if expected_kokoro_ids is None:
                expected_kokoro_ids = kokoro_voice_names
            elif kokoro_voice_names != expected_kokoro_ids:
                raise CatalogError("Kokoro voice inventories differ across Pocket bundles")

        raw_predefined_names = entry.get("predefined_voice_names") or []
        if not isinstance(raw_predefined_names, Sequence) or isinstance(
            raw_predefined_names, (str, bytes)
        ):
            raise CatalogError(f"{bundle_id}: predefined_voice_names must be a sequence")
        predefined_voice_names: list[str] = []
        for name in raw_predefined_names:
            if not isinstance(name, str):
                raise CatalogError(f"{bundle_id}: predefined voice names must be strings")
            _require_pocket_safe_id(name, f"{bundle_id} predefined voice name")
            if name in predefined_voice_names:
                raise CatalogError(f"{bundle_id}: duplicate predefined voice {name!r}")
            predefined_voice_names.append(name)
        declared_voice_names = set(voice_names) | set(predefined_voice_names)
        voice_details = _parse_pocket_voice_details(
            entry.get("voice_details"), bundle_id, declared_voice_names
        )
        metadata = {
            **(entry.get("metadata") or {}),
            "language": entry.get("language"),
            "layers": entry.get("layers"),
            "bundle_schema": entry.get("bundle_schema"),
            "profiles": entry.get("profiles") or {},
            "source_revision": source.get("revision"),
            "source_repository": source.get("repository"),
            "requested_revision": source.get("requested_revision"),
            "max_token_per_chunk": entry.get("max_token_per_chunk"),
            "model_recommended_frames_after_eos": entry.get("model_recommended_frames_after_eos"),
            "remove_semicolons": entry.get("remove_semicolons"),
            "pad_with_spaces_for_short_inputs": entry.get("pad_with_spaces_for_short_inputs"),
            "voice_states": voice_states,
            "kokoro_voice_states": kokoro_voice_states,
            "kokoro_voice_source": dict(kokoro_voice_source) if kokoro_voice_source else None,
            "predefined_voice_names": predefined_voice_names,
            "canonical_catalog": canonical,
        }
        if metadata.get("supports_voice_cloning") is True:
            raise CatalogError(
                f"{bundle_id}: Pocket ONNX v2 does not support reference-audio voice cloning"
            )
        metadata["supports_voice_cloning"] = False
        if "voice_details" in entry:
            metadata["voice_details"] = voice_details
        result.append(
            CatalogItem(
                system="pocket",
                id=bundle_id,
                kind="bundle",
                artifacts=tuple(artifacts),
                aliases=tuple(aliases),
                voices=(*voice_names, *kokoro_voice_names),
                sample_rate=entry.get("sample_rate"),
                metadata=metadata,
            )
        )
    return result


def _require_pocket_safe_id(value: str, label: str) -> None:
    if (
        value in {".", ".."}
        or "/" in value
        or "\\" in value
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)
    ):
        raise CatalogError(f"{label} is unsafe: {value!r}")


_CHATTERBOX_COMPONENTS = frozenset(
    {"speech_encoder", "embed_tokens", "language_model", "conditional_decoder"}
)
_CHATTERBOX_STATIC_ROLES = frozenset(
    {
        "tokenizer",
        "model_config",
        "tokenizer_config",
        "generation_config",
        "preprocessor_config",
        "upstream_manifest",
    }
)
_CHATTERBOX_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_CHATTERBOX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_CHATTERBOX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _parse_chatterbox(data: Mapping[str, Any]) -> list[CatalogItem]:
    """Parse and strictly validate the normalized Chatterbox bundle catalog."""
    if not isinstance(data, Mapping) or set(data) != {"schema", "kind", "bundles"}:
        raise CatalogError("Chatterbox catalog must contain exactly schema, kind, and bundles")
    if type(data.get("schema")) is not int or data["schema"] != 1:
        raise CatalogError("Chatterbox catalog schema must be 1")
    if data.get("kind") != "chatterbox-onnx-bundle-catalog":
        raise CatalogError("Unexpected Chatterbox catalog kind")
    bundles = data.get("bundles")
    if not isinstance(bundles, Mapping) or not bundles:
        raise CatalogError("Chatterbox catalog bundles must be a non-empty mapping")
    ids = set(bundles)
    seen_aliases: set[str] = set()
    result: list[CatalogItem] = []
    for bundle_id, raw in sorted(bundles.items()):
        if not isinstance(bundle_id, str) or _CHATTERBOX_SAFE_ID_RE.fullmatch(bundle_id) is None:
            raise CatalogError(f"Unsafe Chatterbox bundle ID {bundle_id!r}")
        if not isinstance(raw, Mapping) or raw.get("id") != bundle_id:
            raise CatalogError(f"{bundle_id}: bundle must be an object with a matching id")
        if raw.get("system") != "chatterbox":
            raise CatalogError(f"{bundle_id}: system must be chatterbox")
        aliases = raw.get("aliases", ())
        if not isinstance(aliases, Sequence) or isinstance(aliases, (str, bytes)):
            raise CatalogError(f"{bundle_id}: aliases must be a sequence")
        normalized_aliases: list[str] = []
        for alias in aliases:
            if not isinstance(alias, str) or _CHATTERBOX_SAFE_ID_RE.fullmatch(alias) is None:
                raise CatalogError(f"{bundle_id}: unsafe alias {alias!r}")
            if alias == bundle_id or alias in ids or alias in seen_aliases:
                raise CatalogError(f"{bundle_id}: duplicate or conflicting alias {alias!r}")
            seen_aliases.add(alias)
            normalized_aliases.append(alias)
        language = raw.get("language")
        sample_rate = raw.get("sample_rate")
        if not isinstance(language, str) or not language:
            raise CatalogError(f"{bundle_id}: language is required")
        if type(sample_rate) is not int or sample_rate <= 0:
            raise CatalogError(f"{bundle_id}: sample_rate must be a positive integer")
        source = raw.get("source")
        if not isinstance(source, Mapping) or set(source) != {
            "provider",
            "repository",
            "requested_revision",
            "revision",
        }:
            raise CatalogError(f"{bundle_id}: source fields are invalid")
        repository, revision = source.get("repository"), source.get("revision")
        requested = source.get("requested_revision")
        if (
            source.get("provider") != "huggingface"
            or not isinstance(repository, str)
            or re.fullmatch(r"[^/\\\s]+/[^/\\\s]+", repository) is None
        ):
            raise CatalogError(f"{bundle_id}: invalid Hugging Face source")
        if not isinstance(requested, str) or not requested:
            raise CatalogError(f"{bundle_id}: requested source revision is required")
        if not isinstance(revision, str) or _CHATTERBOX_SHA_RE.fullmatch(revision) is None:
            raise CatalogError(f"{bundle_id}: source revision must be a lowercase 40-character SHA")
        frontend = raw.get("frontend")
        if not isinstance(frontend, Mapping) or frontend.get("tokenizer_role") != "tokenizer":
            raise CatalogError(f"{bundle_id}: frontend must identify the tokenizer role")
        tokenizer_contract = frontend.get("tokenizer_contract")
        if not isinstance(tokenizer_contract, str) or not tokenizer_contract:
            raise CatalogError(f"{bundle_id}: tokenizer contract is required")
        runtime = raw.get("runtime")
        if not isinstance(runtime, Mapping):
            raise CatalogError(f"{bundle_id}: runtime metadata must be an object")
        for field in (
            "start_speech_token",
            "stop_speech_token",
            "silence_token",
            "trailing_silence_tokens",
            "default_max_new_tokens",
        ):
            if type(runtime.get(field)) is not int or runtime[field] < 0:
                raise CatalogError(f"{bundle_id}: runtime {field} must be a non-negative integer")
        penalty = runtime.get("default_repetition_penalty")
        if (
            isinstance(penalty, bool)
            or not isinstance(penalty, (int, float))
            or not math.isfinite(penalty)
            or penalty <= 0
        ):
            raise CatalogError(f"{bundle_id}: invalid default repetition penalty")
        profiles = raw.get("profiles")
        if not isinstance(profiles, Mapping) or not profiles:
            raise CatalogError(f"{bundle_id}: profiles must be a non-empty mapping")
        default_profile = raw.get("default_profile")
        if default_profile not in profiles:
            raise CatalogError(f"{bundle_id}: default profile is not declared")
        for profile_name, mapping in profiles.items():
            if not isinstance(profile_name, str) or not _CHATTERBOX_SAFE_ID_RE.fullmatch(
                profile_name
            ):
                raise CatalogError(f"{bundle_id}: unsafe profile {profile_name!r}")
            if not isinstance(mapping, Mapping) or set(mapping) != _CHATTERBOX_COMPONENTS:
                raise CatalogError(
                    f"{bundle_id}/{profile_name}: profile must select four graph components"
                )
            if any(not isinstance(value, str) or not value for value in mapping.values()):
                raise CatalogError(
                    f"{bundle_id}/{profile_name}: component qualities must be strings"
                )
        raw_artifacts = raw.get("artifacts")
        if not isinstance(raw_artifacts, Sequence) or isinstance(raw_artifacts, (str, bytes)):
            raise CatalogError(f"{bundle_id}: artifacts must be a sequence")
        artifacts: list[Artifact] = []
        seen_keys: set[tuple[str, str | None, str | None]] = set()
        seen_paths: set[str] = set()
        for entry in raw_artifacts:
            required = {
                "role",
                "component",
                "quality",
                "filename",
                "source_path",
                "url",
                "size",
                "sha256",
            }
            if not isinstance(entry, Mapping) or set(entry) != required:
                raise CatalogError(f"{bundle_id}: artifact fields are invalid")
            role, component, quality = entry["role"], entry["component"], entry["quality"]
            if role not in {"graph", "external_data", *_CHATTERBOX_STATIC_ROLES}:
                raise CatalogError(f"{bundle_id}: unknown artifact role {role!r}")
            if role in {"graph", "external_data"}:
                if (
                    component not in _CHATTERBOX_COMPONENTS
                    or not isinstance(quality, str)
                    or not quality
                ):
                    raise CatalogError(
                        f"{bundle_id}: graph artifacts require component and quality"
                    )
            elif component is not None or quality is not None:
                raise CatalogError(
                    f"{bundle_id}/{role}: static artifacts cannot select component/quality"
                )
            path, filename = entry["source_path"], entry["filename"]
            if not isinstance(path, str) or not isinstance(filename, str) or not filename:
                raise CatalogError(f"{bundle_id}: artifact path and filename are required")
            try:
                validate_relative_path(path, field_name="Chatterbox source path")
            except ValueError as exc:
                raise CatalogError(str(exc)) from exc
            if Path(path).name != filename or path in seen_paths:
                raise CatalogError(f"{bundle_id}: invalid or duplicate artifact path {path!r}")
            seen_paths.add(path)
            if role == "graph" and not path.endswith(".onnx"):
                raise CatalogError(f"{bundle_id}/{component}: graph path must end in .onnx")
            if role == "external_data" and not (
                path.endswith(".onnx_data") or path.endswith(".onnx.data")
            ):
                raise CatalogError(f"{bundle_id}/{component}: invalid external-data suffix")
            key = (str(role), component, quality)
            if key in seen_keys:
                raise CatalogError(f"{bundle_id}: duplicate role/component/quality {key!r}")
            seen_keys.add(key)
            expected_url = (
                f"https://huggingface.co/{repository}/resolve/{revision}/"
                f"{urllib.parse.quote(path, safe='/')}?download=true"
            )
            if entry["url"] != expected_url:
                raise CatalogError(
                    f"{bundle_id}/{role}: URL is not pinned to the exact source revision"
                )
            size, sha256 = entry["size"], entry["sha256"]
            if type(size) is not int or size <= 0:
                raise CatalogError(f"{bundle_id}/{role}: size must be a positive integer")
            if not isinstance(sha256, str) or _CHATTERBOX_SHA256_RE.fullmatch(sha256) is None:
                raise CatalogError(f"{bundle_id}/{role}: sha256 must be lowercase 64-character hex")
            metadata = {
                "path": path,
                "source": {
                    "provider": "huggingface",
                    "repository": repository,
                    "revision": revision,
                    "path": path,
                },
            }
            artifacts.append(
                Artifact(
                    role=str(role),
                    filename=filename,
                    url=entry["url"],
                    size=size,
                    sha256=sha256,
                    quality=quality,
                    component=component,
                    format="onnx" if role == "graph" else Path(filename).suffix.lstrip("."),
                    metadata=metadata,
                )
            )
        if sum(artifact.role == "tokenizer" for artifact in artifacts) != 1:
            raise CatalogError(f"{bundle_id}: exactly one tokenizer artifact is required")
        required_graph_keys = {
            (component, profile[component])
            for profile in profiles.values()
            for component in _CHATTERBOX_COMPONENTS
        }
        actual_graph_keys = {
            (artifact.component, artifact.quality)
            for artifact in artifacts
            if artifact.role == "graph"
        }
        if actual_graph_keys != required_graph_keys:
            raise CatalogError(
                f"{bundle_id}: catalog contains missing or unselected profile graphs"
            )
        if any(
            (artifact.component, artifact.quality) not in required_graph_keys
            for artifact in artifacts
            if artifact.role == "external_data"
        ):
            raise CatalogError(
                f"{bundle_id}: external data is not associated with a selected profile graph"
            )
        graph_keys = {(a.component, a.quality) for a in artifacts if a.role == "graph"}
        for profile_name, mapping in profiles.items():
            for component, quality in mapping.items():
                if (component, quality) not in graph_keys:
                    raise CatalogError(
                        f"{bundle_id}/{profile_name}: missing {component} graph for {quality}"
                    )
                graph = next(
                    a
                    for a in artifacts
                    if a.role == "graph" and a.component == component and a.quality == quality
                )
                companions = [
                    a
                    for a in artifacts
                    if a.role == "external_data"
                    and a.component == component
                    and a.quality == quality
                ]
                if len(companions) > 1:
                    raise CatalogError(
                        f"{bundle_id}/{profile_name}: duplicate external-data companion"
                    )
                if companions and companions[0].metadata["path"] not in {
                    graph.metadata["path"] + "_data",
                    graph.metadata["path"] + ".data",
                }:
                    raise CatalogError(
                        f"{bundle_id}/{profile_name}: graph/external-data paths do not match"
                    )
        item_metadata = {
            "language": language,
            "profiles": {name: dict(value) for name, value in profiles.items()},
            "default_profile": default_profile,
            "frontend": dict(frontend),
            "runtime": dict(runtime),
            "source": dict(source),
            "source_repository": repository,
            "source_revision": revision,
        }
        result.append(
            CatalogItem(
                system="chatterbox",
                id=bundle_id,
                kind="bundle",
                artifacts=tuple(artifacts),
                aliases=tuple(normalized_aliases),
                sample_rate=sample_rate,
                metadata=item_metadata,
            )
        )
    return result


def _select_chatterbox_profile(item: CatalogItem, quality: str | None) -> CatalogItem:
    profiles = item.metadata.get("profiles")
    if not isinstance(profiles, Mapping):
        raise CatalogError(f"Chatterbox bundle {item.id!r} has invalid profiles")
    selected = quality or item.metadata.get("default_profile")
    profile = profiles.get(selected) if isinstance(selected, str) else None
    if not isinstance(profile, Mapping):
        choices = ", ".join(sorted(str(name) for name in profiles))
        raise AssetNotFoundError(
            f"Unknown Chatterbox profile {selected!r}; available profiles: {choices}"
        )
    selected_artifacts = [
        artifact for artifact in item.artifacts if artifact.role not in {"graph", "external_data"}
    ]
    for component in sorted(_CHATTERBOX_COMPONENTS):
        target_quality = profile[component]
        graph = [
            a
            for a in item.artifacts
            if a.role == "graph" and a.component == component and a.quality == target_quality
        ]
        if len(graph) != 1:
            raise CatalogError(
                f"Profile {selected!r} requires one {component} graph for {target_quality!r}"
            )
        selected_artifacts.extend(graph)
        selected_artifacts.extend(
            a
            for a in item.artifacts
            if a.role == "external_data"
            and a.component == component
            and a.quality == target_quality
        )
    return CatalogItem(
        system=item.system,
        id=item.id,
        kind=item.kind,
        artifacts=tuple(selected_artifacts),
        aliases=item.aliases,
        sample_rate=item.sample_rate,
        voices=item.voices,
        default_voice=item.default_voice,
        metadata={
            **item.metadata,
            "selected_quality": selected,
            "runtime": {**dict(item.metadata.get("runtime") or {}), "profile": selected},
        },
    )


def _select_pocket_profile(item: CatalogItem, quality: str | None) -> CatalogItem:
    """Select exactly one deterministic artifact for each Pocket profile role."""
    profiles = item.metadata.get("profiles") or {}
    if not isinstance(profiles, Mapping) or not profiles:
        raise CatalogError(f"Pocket bundle {item.id!r} has invalid profiles metadata")
    if quality is None:
        if len(profiles) != 1:
            available = ", ".join(sorted(str(name) for name in profiles))
            raise CatalogError(
                f"Pocket profile is required for {item.id!r}; available profiles: {available}"
            )
        selected_quality = next(iter(profiles))
    else:
        selected_quality = quality
    profile = profiles.get(selected_quality)
    if not isinstance(profile, Mapping):
        available = ", ".join(sorted(str(name) for name in profiles)) or "none"
        raise CatalogError(
            f"Unknown Pocket profile {selected_quality!r} for {item.id!r}; available profiles: {available}"
        )
    profile_roles = set(profile)
    expected_roles = POCKET_QUALIFIED_ROLES | (POCKET_OPTIONAL_QUALIFIED_ROLES & profile_roles)
    if profile_roles != expected_roles:
        raise CatalogError(
            f"Profile {selected_quality!r} must select exactly the available Pocket graph roles"
        )
    static: dict[str, list[Artifact]] = {
        role: [] for role in ("bundle_metadata", "tokenizer", "bos_conditioning")
    }
    for artifact in item.artifacts:
        if artifact.role in static:
            static[artifact.role].append(artifact)
    for role, matches in static.items():
        if len(matches) != 1:
            raise CatalogError(
                f"Pocket bundle {item.id!r} must contain exactly one static artifact for {role!r}"
            )
    selected: list[Artifact] = [
        static[role][0] for role in ("bundle_metadata", "tokenizer", "bos_conditioning")
    ]
    for role in (
        "flow_lm_main",
        "flow_lm_flow",
        "mimi_decoder",
        "text_conditioner",
    ):
        if role not in profile:
            continue
        target_quality = profile[role]
        matches = [
            artifact
            for artifact in item.artifacts
            if artifact.role == role and artifact.quality == target_quality
        ]
        if len(matches) != 1:
            raise CatalogError(
                f"Profile {selected_quality!r} requires exactly one {role!r} artifact with "
                f"quality={target_quality!r}; found {len(matches)}"
            )
        selected.append(matches[0])
    return CatalogItem(
        system=item.system,
        id=item.id,
        kind=item.kind,
        artifacts=tuple(selected),
        aliases=item.aliases,
        sample_rate=item.sample_rate,
        voices=item.voices,
        default_voice=item.default_voice,
        metadata={**item.metadata, "selected_quality": selected_quality},
    )


def _item_supports_quality(item: CatalogItem, quality: str) -> bool:
    if item.system in {"pocket", "sopro", "chatterbox", "phonon"}:
        profiles = item.metadata.get("profiles") or {}
        return isinstance(profiles, Mapping) and quality in profiles
    return bool(
        item.metadata.get("quality") == quality
        or any(a.role == "model" and a.quality == quality for a in item.artifacts)
    )


def filter_items(
    items: Iterable[CatalogItem],
    *,
    language: str | None = None,
    quality: str | None = None,
) -> list[CatalogItem]:
    from .inventory import matches_language

    result = list(items)
    if language:
        result = [item for item in result if matches_language(item.metadata, language)]
    if quality:
        result = [item for item in result if _item_supports_quality(item, quality)]
    return result


def _parse_kitten2(data: Any) -> list[CatalogItem]:
    """Parse pinned Kitten2 bundle catalog records without adapting the legacy Kitten schema."""
    if not isinstance(data, Mapping) or set(data) != {"schema", "kind", "bundles"}:
        raise CatalogError("Kitten2 catalog must contain exactly schema, kind, and bundles")
    if type(data.get("schema")) is not int or data.get("schema") != 1:
        raise CatalogError("Kitten2 catalog schema must be 1")
    if data.get("kind") != "kitten2-onnx-bundle-catalog":
        raise CatalogError(f"Unexpected Kitten2 catalog kind: {data.get('kind')!r}")
    bundles = data.get("bundles")
    if not isinstance(bundles, Mapping) or not bundles:
        raise CatalogError("Kitten2 catalog bundles must be a non-empty object")

    all_names = set(bundles)
    result: list[CatalogItem] = []
    for bundle_id in sorted(bundles):
        if not isinstance(bundle_id, str) or _KITTEN2_ID_RE.fullmatch(bundle_id) is None:
            raise CatalogError(f"Unsafe Kitten2 bundle ID: {bundle_id!r}")
        raw = bundles[bundle_id]
        if not isinstance(raw, Mapping):
            raise CatalogError(f"{bundle_id}: bundle entry must be an object")
        required_fields = {
            "id",
            "aliases",
            "name",
            "layout",
            "sample_rate",
            "default_voice",
            "voices",
            "source",
            "runtime",
            "artifacts",
        }
        if not required_fields.issubset(raw) or set(raw) - (required_fields | {"metadata"}):
            raise CatalogError(
                f"{bundle_id}: Kitten2 bundle fields do not match the catalog contract"
            )
        if raw.get("id") != bundle_id:
            raise CatalogError(f"{bundle_id}: bundle map key does not match id")
        layout = raw.get("layout")
        if layout != "kitten2-onnx-bundle-v1":
            raise CatalogError(f"{bundle_id}: unsupported Kitten2 layout {layout!r}")
        sample_rate = raw.get("sample_rate")
        if type(sample_rate) is not int or sample_rate != 24000:
            raise CatalogError(f"{bundle_id}: sample_rate must be 24000")
        name = raw.get("name")
        if not isinstance(name, str) or not name:
            raise CatalogError(f"{bundle_id}: name must be a non-empty string")

        aliases_raw = raw.get("aliases")
        if not isinstance(aliases_raw, list):
            raise CatalogError(f"{bundle_id}: aliases must be a list")
        aliases: list[str] = []
        for alias in aliases_raw:
            if not isinstance(alias, str) or _KITTEN2_ID_RE.fullmatch(alias) is None:
                raise CatalogError(f"{bundle_id}: unsafe alias {alias!r}")
            if alias in all_names:
                raise CatalogError(f"{bundle_id}: duplicate or ambiguous alias {alias!r}")
            all_names.add(alias)
            aliases.append(alias)

        source = raw.get("source")
        if not isinstance(source, Mapping) or set(source) != {
            "provider",
            "repository",
            "revision",
            "license",
        }:
            raise CatalogError(
                f"{bundle_id}: source must contain provider, repository, revision, and license"
            )
        repository = source.get("repository")
        if (
            not isinstance(repository, str)
            or re.fullmatch(r"[^/\\\s]+/[^/\\\s]+", repository) is None
        ):
            raise CatalogError(f"{bundle_id}: invalid Hugging Face repository")
        if source.get("provider") != "huggingface":
            raise CatalogError(f"{bundle_id}: source provider must be huggingface")
        revision = source.get("revision")
        if not isinstance(revision, str) or _KITTEN2_SHA_RE.fullmatch(revision) is None:
            raise CatalogError(
                f"{bundle_id}: source revision must be a lowercase 40-character commit SHA"
            )
        license_name = source.get("license")
        if not isinstance(license_name, str) or not license_name:
            raise CatalogError(f"{bundle_id}: source license is required")

        runtime = raw.get("runtime")
        if not isinstance(runtime, Mapping) or runtime.get("bundle_format") != layout:
            raise CatalogError(f"{bundle_id}: runtime bundle_format must match the Kitten2 layout")
        metadata_raw = raw.get("metadata", {})
        if not isinstance(metadata_raw, Mapping):
            raise CatalogError(f"{bundle_id}: metadata must be an object")
        voices_raw = raw.get("voices")
        if not isinstance(voices_raw, list) or not voices_raw:
            raise CatalogError(f"{bundle_id}: voices must be a non-empty list")
        voices: list[str] = []
        for voice in voices_raw:
            if not isinstance(voice, str) or _KITTEN2_ID_RE.fullmatch(voice) is None:
                raise CatalogError(f"{bundle_id}: unsafe voice name {voice!r}")
            if voice in voices:
                raise CatalogError(f"{bundle_id}: duplicate voice name {voice!r}")
            voices.append(voice)
        default_voice = raw.get("default_voice")
        if not isinstance(default_voice, str) or default_voice not in voices:
            raise CatalogError(f"{bundle_id}: default_voice must name a declared voice")

        raw_artifacts = raw.get("artifacts")
        if not isinstance(raw_artifacts, list) or not raw_artifacts:
            raise CatalogError(f"{bundle_id}: artifacts must be a non-empty list")
        artifacts: list[Artifact] = []
        paths: set[str] = set()
        bundle_count = 0
        for index, item in enumerate(raw_artifacts):
            if not isinstance(item, Mapping) or set(item) != {"role", "path", "sha256"}:
                raise CatalogError(
                    f"{bundle_id}: artifact {index} must contain role, path, and sha256"
                )
            role = item.get("role")
            path = item.get("path")
            sha256 = item.get("sha256")
            if role not in {"bundle", "asset"}:
                raise CatalogError(f"{bundle_id}: unknown artifact role {role!r}")
            if not isinstance(path, str):
                raise CatalogError(f"{bundle_id}: artifact path must be a string")
            try:
                validate_relative_path(path, field_name="Kitten2 artifact path")
            except ValueError as exc:
                raise CatalogError(f"{bundle_id}/{role}: {exc}") from exc
            if role == "asset" and path.split("/", 1)[0] not in _KITTEN2_RUNTIME_NAMESPACES:
                raise CatalogError(
                    f"{bundle_id}: artifact path {path!r} is outside the Kitten2 runtime namespaces; "
                    "upstream bundle manifest must be regenerated cleanly"
                )
            if path in paths:
                raise CatalogError(f"{bundle_id}: duplicate artifact path {path!r}")
            paths.add(path)
            if (role == "bundle") != (path == "bundle.json"):
                raise CatalogError(f"{bundle_id}: bundle role must be used only for bundle.json")
            if role == "bundle":
                bundle_count += 1
            if not isinstance(sha256, str) or _KITTEN2_SHA256_RE.fullmatch(sha256) is None:
                raise CatalogError(f"{bundle_id}/{path}: sha256 must be lowercase 64-character hex")
            repository_url = "/".join(
                urllib.parse.quote(part, safe="") for part in repository.split("/")
            )
            artifact_url = (
                f"https://huggingface.co/{repository_url}/resolve/{revision}/"
                f"{urllib.parse.quote(path, safe='/')}?download=true"
            )
            artifacts.append(
                Artifact(
                    role=role,
                    filename=path,
                    url=artifact_url,
                    sha256=sha256,
                    format=Path(path).suffix.lower().lstrip("."),
                    metadata={
                        "path": path,
                        "source_repository": repository,
                        "source_revision": revision,
                    },
                )
            )
        if bundle_count != 1:
            raise CatalogError(f"{bundle_id}: exactly one bundle.json artifact is required")
        if not all(
            any(path.startswith(prefix) for path in paths)
            for prefix in ("decoder/", "lm/", "speaker/", "tokenizer/", "voices/")
        ):
            raise CatalogError(f"{bundle_id}: incomplete Kitten2 component artifact coverage")
        graph_directories = {str(Path(path).parent) for path in paths if path.endswith(".onnx")}
        for path in paths:
            if path.endswith(".onnx.data") and str(Path(path).parent) not in graph_directories:
                raise CatalogError(f"{bundle_id}: external data is not adjacent to a graph: {path}")

        item_metadata = {
            **dict(metadata_raw),
            "name": name,
            "layout": layout,
            "source_repository": repository,
            "source_revision": revision,
            "license": license_name,
            "runtime": {"layout": layout, "sample_rate": sample_rate},
        }
        result.append(
            CatalogItem(
                system="kitten2",
                id=bundle_id,
                kind="bundle",
                artifacts=tuple(artifacts),
                aliases=tuple(aliases),
                sample_rate=sample_rate,
                voices=tuple(voices),
                default_voice=default_voice,
                metadata=item_metadata,
            )
        )
    return result


_PHONON_QUALITIES = frozenset({"fp32", "q8", "q4", "fp16"})
_PHONON_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PHONON_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_PHONON_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_PHONON_LANGUAGE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")
_PHONON_GRAPHS = {
    "onnx/text_conditioner.onnx": "text_conditioner",
    "onnx/flow_lm_main.onnx": "flow_lm_main",
    "onnx/flow_lm_flow.onnx": "flow_lm_flow",
    "onnx/mimi_decoder.onnx": "mimi_decoder",
}
_PHONON_GENERATION_FIELDS = (
    "temperature_default",
    "eos_threshold_default",
    "duration_delta_default",
    "frames_after_eos",
    "min_frames_before_eos",
    "max_frames",
)


def _require_phonon_safe_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or _PHONON_SAFE_ID_RE.fullmatch(value) is None:
        raise CatalogError(f"{label} is unsafe: {value!r}")
    return value


def _phonon_positive_int(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise CatalogError(f"{label} must be a positive integer")
    return value


def _phonon_optional_int(value: Any, label: str, *, minimum: int) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < minimum:
        raise CatalogError(f"{label} must be an integer >= {minimum} or null")
    return value


def _phonon_optional_number(
    value: Any, label: str, *, minimum: float | None = None
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CatalogError(f"{label} must be a finite number or null")
    number = float(value)
    if not math.isfinite(number) or (minimum is not None and number < minimum):
        raise CatalogError(f"{label} is outside its valid range")
    return number


def _phonon_https_url(value: Any, label: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value:
        raise CatalogError(f"{label} must be a non-empty HTTPS URL")
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme != "https" or not parsed.netloc:
        raise CatalogError(f"{label} must be a non-empty HTTPS URL")
    return value


def _parse_phonon_runtime(raw: Any, bundle_id: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise CatalogError(f"{bundle_id}: runtime metadata must be an object")
    runtime = dict(raw)
    if runtime.get("kind") != "phonon-streaming-onnx-v1":
        raise CatalogError(f"{bundle_id}: unsupported runtime.kind {runtime.get('kind')!r}")
    graphs = runtime.get("graphs")
    if not isinstance(graphs, Sequence) or isinstance(graphs, (str, bytes)):
        raise CatalogError(f"{bundle_id}: runtime.graphs must be a sequence")
    if tuple(graphs) != tuple(_PHONON_GRAPHS):
        raise CatalogError(f"{bundle_id}: runtime.graphs do not match the Phonon ABI")
    _phonon_positive_int(runtime.get("sample_rate"), f"{bundle_id}: runtime.sample_rate")
    _phonon_positive_int(runtime.get("frame_samples"), f"{bundle_id}: runtime.frame_samples")
    frame_rate = runtime.get("frame_rate")
    if isinstance(frame_rate, bool) or not isinstance(frame_rate, (int, float)):
        raise CatalogError(f"{bundle_id}: runtime.frame_rate must be positive")
    if not math.isfinite(float(frame_rate)) or float(frame_rate) <= 0:
        raise CatalogError(f"{bundle_id}: runtime.frame_rate must be positive")
    for field in ("d_model", "latent_dim", "num_layers", "num_heads", "head_dim"):
        _phonon_positive_int(runtime.get(field), f"{bundle_id}: runtime.{field}")
    mimi_state = runtime.get("mimi_state")
    if not isinstance(mimi_state, (Mapping, list, tuple)) or not mimi_state:
        raise CatalogError(f"{bundle_id}: runtime.mimi_state must be a non-empty object or list")
    return runtime


def _parse_phonon_generation(raw: Any, bundle_id: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise CatalogError(f"{bundle_id}: generation metadata must be an object")
    for field in _PHONON_GENERATION_FIELDS:
        if field not in raw:
            raise CatalogError(f"{bundle_id}: generation.{field} must be explicit (or null)")
    result = dict(raw)
    result["temperature_default"] = _phonon_optional_number(
        raw["temperature_default"], f"{bundle_id}: generation.temperature_default", minimum=0.0
    )
    result["eos_threshold_default"] = _phonon_optional_number(
        raw["eos_threshold_default"], f"{bundle_id}: generation.eos_threshold_default"
    )
    result["duration_delta_default"] = _phonon_optional_number(
        raw["duration_delta_default"], f"{bundle_id}: generation.duration_delta_default"
    )
    result["frames_after_eos"] = _phonon_optional_int(
        raw["frames_after_eos"], f"{bundle_id}: generation.frames_after_eos", minimum=0
    )
    result["min_frames_before_eos"] = _phonon_optional_int(
        raw["min_frames_before_eos"], f"{bundle_id}: generation.min_frames_before_eos", minimum=0
    )
    result["max_frames"] = _phonon_optional_int(
        raw["max_frames"], f"{bundle_id}: generation.max_frames", minimum=1
    )
    return result


def _parse_phonon_voices(raw: Any, bundle_id: str) -> tuple[tuple[str, ...], list[dict[str, Any]]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        raise CatalogError(f"{bundle_id}: voices must be a non-empty sequence")
    names: list[str] = []
    details: list[dict[str, Any]] = []
    for index, voice in enumerate(raw):
        if not isinstance(voice, Mapping):
            raise CatalogError(f"{bundle_id}: voice {index} must be an object")
        name = _require_phonon_safe_id(voice.get("name"), f"{bundle_id} voice name")
        if name in names:
            raise CatalogError(f"{bundle_id}: duplicate voice {name!r}")
        names.append(name)
        display_name = voice.get("display_name", name)
        if not isinstance(display_name, str) or not display_name.strip():
            raise CatalogError(f"{bundle_id}/{name}: display_name must be a non-empty string")
        upstream_voice_id = voice.get("voice_id")
        if upstream_voice_id is not None and (
            not isinstance(upstream_voice_id, str) or not upstream_voice_id
        ):
            raise CatalogError(f"{bundle_id}/{name}: voice_id must be a non-empty string")
        source_locale = voice.get("locale")
        if source_locale is not None and not isinstance(source_locale, str):
            raise CatalogError(f"{bundle_id}/{name}: locale must be a string")
        locale = ""
        if isinstance(source_locale, str) and _PHONON_LANGUAGE_RE.fullmatch(
            source_locale.replace("_", "-")
        ):
            locale = normalize_language_tag(source_locale)
        gender_source = voice.get("gender")
        if gender_source is not None and not isinstance(gender_source, str):
            raise CatalogError(f"{bundle_id}/{name}: gender must be a string")
        gender = (
            gender_source.lower()
            if isinstance(gender_source, str) and gender_source.lower() in {"male", "female"}
            else "unknown"
        )
        frames = voice.get("frames")
        if frames is not None:
            frames = _phonon_positive_int(frames, f"{bundle_id}/{name}: frames")
        detail: dict[str, Any] = {
            "id": name,
            "name": display_name,
            "display_name": display_name,
            "language": language_base(locale),
            "locale": locale,
            "language_label": locale or language_base(locale) or "unknown",
            "gender": gender,
        }
        if upstream_voice_id is not None:
            detail["voice_id"] = upstream_voice_id
            detail["upstream_voice_id"] = upstream_voice_id
        if frames is not None:
            detail["frames"] = frames
        if source_locale and not locale:
            detail["source_locale"] = source_locale
        if gender_source is not None and gender == "unknown":
            detail["source_gender"] = gender_source
        details.append(detail)
    return tuple(names), details


def _parse_phonon_license(raw: Any, bundle_id: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise CatalogError(f"{bundle_id}: license metadata must be an object")
    license_info = dict(raw)
    spdx = license_info.get("spdx")
    canonical = {
        "Apache-2.0": ("https://www.apache.org/licenses/LICENSE-2.0", True),
        "CC-BY-NC-4.0": ("https://creativecommons.org/licenses/by-nc/4.0/", False),
    }
    if not isinstance(spdx, str) or spdx not in canonical:
        raise CatalogError(f"{bundle_id}: unsupported license.spdx {spdx!r}")
    expected_uri, expected_commercial_use = canonical[spdx]
    uri = _phonon_https_url(license_info.get("uri"), f"{bundle_id}: license.uri")
    if uri != expected_uri:
        raise CatalogError(f"{bundle_id}: license.uri is not canonical for {spdx}")
    if type(license_info.get("commercial_use")) is not bool:
        raise CatalogError(f"{bundle_id}: license.commercial_use must be boolean")
    if license_info["commercial_use"] is not expected_commercial_use:
        raise CatalogError(f"{bundle_id}: license commercial-use status conflicts with {spdx}")
    restrictions = license_info.get("restrictions")
    if not isinstance(restrictions, Sequence) or isinstance(restrictions, (str, bytes)):
        raise CatalogError(f"{bundle_id}: license.restrictions must be a sequence")
    if any(not isinstance(value, str) for value in restrictions):
        raise CatalogError(f"{bundle_id}: license restrictions must be strings")
    attribution_path = license_info.get("attribution_path")
    if attribution_path != "ATTRIBUTION.md":
        raise CatalogError(f"{bundle_id}: license.attribution_path must be ATTRIBUTION.md")
    if spdx == "CC-BY-NC-4.0":
        legalcode_uri = _phonon_https_url(
            license_info.get("legalcode_uri"), f"{bundle_id}: license.legalcode_uri"
        )
        if legalcode_uri != "https://creativecommons.org/licenses/by-nc/4.0/legalcode.en":
            raise CatalogError(f"{bundle_id}: CC-BY-NC-4.0 legal-code URI is not canonical")
        if license_info.get("warranty_disclaimer_section") != "Section 5":
            raise CatalogError(
                f"{bundle_id}: CC-BY-NC-4.0 warranty disclaimer must refer to Section 5"
            )
        if "non-commercial" not in restrictions:
            raise CatalogError(
                f"{bundle_id}: CC-BY-NC-4.0 must preserve its non-commercial restriction"
            )
    elif "legalcode_uri" in license_info or "warranty_disclaimer_section" in license_info:
        raise CatalogError(f"{bundle_id}: Apache-2.0 metadata must not include CC-specific fields")
    return license_info


def _phonon_artifact(
    raw: Mapping[str, Any],
    *,
    bundle_id: str,
    model_key: str,
    precision: str,
    tag: str,
    release_version: str | None,
    source_revision: str,
    license_info: Mapping[str, Any],
) -> Artifact:
    path = raw.get("path")
    if not isinstance(path, str):
        raise CatalogError(f"{bundle_id}: artifact path must be a string")
    try:
        validate_relative_path(path, field_name=f"{bundle_id} artifact path")
    except ValueError as exc:
        raise CatalogError(str(exc)) from exc
    size = raw.get("bytes")
    _phonon_positive_int(size, f"{bundle_id}/{path}: bytes")
    checksum = raw.get("sha256")
    if not isinstance(checksum, str) or _PHONON_SHA256_RE.fullmatch(checksum) is None:
        raise CatalogError(
            f"{bundle_id}/{path}: sha256 must be 64 lowercase hexadecimal characters"
        )
    url = _phonon_https_url(raw.get("download_url"), f"{bundle_id}/{path}: download_url")
    assert url is not None

    component: str | None = None
    if path in _PHONON_GRAPHS:
        role, component = "model", _PHONON_GRAPHS[path]
    elif path == "config.json":
        role = "config"
    elif path == "tokenizer.json":
        role = "tokenizer"
    elif path == "ATTRIBUTION.md":
        role = "attribution"
    elif path == "export-provenance.json":
        role = "provenance"
    elif path.startswith("voices/"):
        relative = path.removeprefix("voices/")
        if "/" in relative or not relative.endswith(".bin"):
            raise CatalogError(f"{bundle_id}: invalid voice prompt path {path!r}")
        component = _require_phonon_safe_id(relative[:-4], f"{bundle_id} voice prompt name")
        role = "voice_prompt"
    elif path.startswith("third_party/"):
        role = "notice"
        component = path.removeprefix("third_party/")
    else:
        raise CatalogError(f"{bundle_id}: unsupported bundle artifact path {path!r}")

    return Artifact(
        role=role,
        filename=path,
        url=url,
        size=size,
        sha256=checksum,
        quality=precision,
        component=component,
        format=Path(path).suffix.lower().lstrip("."),
        metadata={
            "path": path,
            "release_tag": tag,
            "release_version": release_version,
            "model_key": model_key,
            "precision": precision,
            "source_revision": source_revision,
            "license": dict(license_info),
        },
    )


def _parse_phonon(data: Any) -> list[CatalogItem]:
    """Parse installable Phonon catalog v2 rows into one target per model key."""
    if not isinstance(data, Mapping):
        raise CatalogError("Phonon catalog must be an object")
    if type(data.get("schema_version")) is not int or data["schema_version"] != 2:
        raise CatalogError("Phonon catalog schema_version must be 2")
    catalog_release_version = (
        _require_phonon_safe_id(data["release_version"], "Phonon catalog release_version")
        if "release_version" in data
        else None
    )
    bundles = data.get("bundles")
    if not isinstance(bundles, Sequence) or isinstance(bundles, (str, bytes)):
        raise CatalogError("Phonon catalog bundles must be a sequence")
    declared_release_versions: set[str] = set()
    for index, raw_bundle in enumerate(bundles):
        if not isinstance(raw_bundle, Mapping) or "release_version" not in raw_bundle:
            continue
        release_version = _require_phonon_safe_id(
            raw_bundle["release_version"], f"Phonon bundle {index} release_version"
        )
        if catalog_release_version is not None and release_version != catalog_release_version:
            raise CatalogError(
                f"Phonon bundle {index}: release_version does not match catalog release_version"
            )
        declared_release_versions.add(release_version)
    if len(declared_release_versions) > 1:
        raise CatalogError("Phonon catalog rows contain multiple release_version values")
    active_release_version = catalog_release_version or next(iter(declared_release_versions), None)

    grouped: dict[str, dict[str, Any]] = {}
    seen_variants: set[tuple[str, str]] = set()
    for index, raw_bundle in enumerate(bundles):
        if not isinstance(raw_bundle, Mapping):
            raise CatalogError(f"Phonon bundle {index} must be an object")
        model_key = _require_phonon_safe_id(raw_bundle.get("model_key"), "Phonon model_key")
        precision = raw_bundle.get("precision")
        if not isinstance(precision, str) or precision not in _PHONON_QUALITIES:
            raise CatalogError(f"{model_key}: unsupported precision {precision!r}")
        variant = (model_key, precision)
        if variant in seen_variants:
            raise CatalogError(f"duplicate published Phonon variant {model_key}/{precision}")
        seen_variants.add(variant)
        tag = _require_phonon_safe_id(raw_bundle.get("tag"), f"{model_key} release tag")
        source_revision = raw_bundle.get("source_revision")
        if (
            not isinstance(source_revision, str)
            or _PHONON_REVISION_RE.fullmatch(source_revision) is None
        ):
            raise CatalogError(
                f"{model_key}/{precision}: source_revision must be an immutable 40-character SHA"
            )
        source_uri = _phonon_https_url(
            raw_bundle.get("source_uri"), f"{model_key}/{precision}: source_uri", optional=True
        )
        if source_uri is not None:
            source_path = urllib.parse.urlsplit(source_uri)
            if (
                source_path.query
                or source_path.fragment
                or not source_path.path.endswith(f"/tree/{source_revision}")
            ):
                raise CatalogError(f"{model_key}/{precision}: source_uri must pin source_revision")
        runtime = _parse_phonon_runtime(raw_bundle.get("runtime"), f"{model_key}/{precision}")
        generation = _parse_phonon_generation(
            raw_bundle.get("generation"), f"{model_key}/{precision}"
        )
        license_info = _parse_phonon_license(raw_bundle.get("license"), f"{model_key}/{precision}")
        voices, voice_details = _parse_phonon_voices(
            raw_bundle.get("voices"), f"{model_key}/{precision}"
        )
        default_voice = raw_bundle.get("default_voice")
        if not isinstance(default_voice, str) or default_voice not in voices:
            raise CatalogError(f"{model_key}/{precision}: default_voice must name a bundled voice")
        raw_languages = raw_bundle.get("languages")
        if (
            not isinstance(raw_languages, Sequence)
            or isinstance(raw_languages, (str, bytes))
            or not raw_languages
        ):
            raise CatalogError(f"{model_key}/{precision}: languages must be a non-empty sequence")
        languages: list[str] = []
        for value in raw_languages:
            if (
                not isinstance(value, str)
                or _PHONON_LANGUAGE_RE.fullmatch(value.replace("_", "-")) is None
            ):
                raise CatalogError(f"{model_key}/{precision}: invalid language tag {value!r}")
            normalized = normalize_language_tag(value)
            if normalized not in languages:
                languages.append(normalized)

        raw_artifacts = raw_bundle.get("artifacts")
        if not isinstance(raw_artifacts, Sequence) or isinstance(raw_artifacts, (str, bytes)):
            raise CatalogError(f"{model_key}/{precision}: artifacts must be a sequence")
        artifacts: list[Artifact] = []
        paths: set[str] = set()
        for raw_artifact in raw_artifacts:
            if not isinstance(raw_artifact, Mapping):
                raise CatalogError(f"{model_key}/{precision}: artifact must be an object")
            path = raw_artifact.get("path")
            if not isinstance(path, str):
                raise CatalogError(f"{model_key}/{precision}: artifact path must be a string")
            if path in paths:
                raise CatalogError(f"{model_key}/{precision}: duplicate artifact path {path!r}")
            artifacts.append(
                _phonon_artifact(
                    raw_artifact,
                    bundle_id=f"{model_key}/{precision}",
                    model_key=model_key,
                    precision=precision,
                    tag=tag,
                    release_version=active_release_version,
                    source_revision=source_revision,
                    license_info=license_info,
                )
            )
            paths.add(path)

        required_paths = {
            "config.json",
            "tokenizer.json",
            "ATTRIBUTION.md",
            "export-provenance.json",
            *_PHONON_GRAPHS,
            *(f"voices/{voice}.bin" for voice in voices),
        }
        if license_info["spdx"] == "CC-BY-NC-4.0":
            required_paths.update({"third_party/model/README.md", "third_party/voices/README.md"})
        missing = required_paths - paths
        if missing:
            raise CatalogError(
                f"{model_key}/{precision}: missing required artifacts: {', '.join(sorted(missing))}"
            )
        prompt_names = {
            artifact.component for artifact in artifacts if artifact.role == "voice_prompt"
        }
        if prompt_names != set(voices):
            raise CatalogError(
                f"{model_key}/{precision}: voice prompt inventory does not match voices"
            )
        attribution_path = license_info["attribution_path"]
        if attribution_path not in paths:
            raise CatalogError(f"{model_key}/{precision}: bundled attribution file is missing")

        profile = {
            "quality": precision,
            "release_version": active_release_version,
            "release_tag": tag,
            "source_revision": source_revision,
            "source_uri": source_uri,
            "runtime": runtime,
            "generation": generation,
            "license": license_info,
            "languages": languages,
            "voices": voices,
            "voice_details": voice_details,
            "default_voice": default_voice,
        }
        current = grouped.get(model_key)
        if current is None:
            grouped[model_key] = {
                "profile_signature": {
                    "runtime": runtime,
                    "generation": generation,
                    "license": license_info,
                    "languages": languages,
                    "voices": voices,
                    "voice_details": voice_details,
                    "default_voice": default_voice,
                },
                "profiles": {precision: profile},
                "artifacts": list(artifacts),
            }
        else:
            if current["profile_signature"] != {
                "runtime": runtime,
                "generation": generation,
                "license": license_info,
                "languages": languages,
                "voices": voices,
                "voice_details": voice_details,
                "default_voice": default_voice,
            }:
                raise CatalogError(f"{model_key}: published quality metadata is inconsistent")
            current["profiles"][precision] = profile
            current["artifacts"].extend(artifacts)

    result: list[CatalogItem] = []
    for model_key, group in sorted(grouped.items()):
        profiles = group["profiles"]
        qualities = sorted(profiles)
        base = profiles.get("fp32", profiles[qualities[0]])
        license_info = base["license"]
        metadata = {
            "runtime": base["runtime"],
            "generation": base["generation"],
            "profiles": profiles,
            "release_version": active_release_version,
            "release_versions": {
                quality: profiles[quality]["release_version"] for quality in qualities
            },
            "quality_profiles": qualities,
            "source_revisions": {
                quality: profiles[quality]["source_revision"] for quality in qualities
            },
            "release_tags": {quality: profiles[quality]["release_tag"] for quality in qualities},
            "source_uri": base["source_uri"],
            "source_revision": base["source_revision"],
            "license": license_info,
            "license_spdx": license_info["spdx"],
            "license_uri": license_info["uri"],
            "commercial_use": license_info["commercial_use"],
            "restrictions": list(license_info["restrictions"]),
            "attribution_path": license_info["attribution_path"],
            "languages": list(base["languages"]),
            "language_codes": list(base["languages"]),
            "voice_details": base["voice_details"],
            "voice_cloning": False,
            "streaming": True,
            "named_voices": True,
        }
        result.append(
            CatalogItem(
                system="phonon",
                id=model_key,
                kind="bundle",
                artifacts=tuple(group["artifacts"]),
                sample_rate=base["runtime"]["sample_rate"],
                voices=tuple(base["voices"]),
                default_voice=base["default_voice"],
                metadata=metadata,
            )
        )
    return result


def _select_phonon_profile(item: CatalogItem, quality: str | None) -> CatalogItem:
    profiles = item.metadata.get("profiles")
    if not isinstance(profiles, Mapping) or not profiles:
        raise CatalogError(f"Phonon target {item.id!r} has no quality profiles")
    selected_quality = (
        quality if quality is not None else ("fp32" if "fp32" in profiles else sorted(profiles)[0])
    )
    profile = profiles.get(selected_quality)
    if not isinstance(profile, Mapping):
        available = ", ".join(sorted(str(value) for value in profiles)) or "none"
        raise AssetNotFoundError(
            f"Unknown Phonon quality {selected_quality!r} for {item.id!r}; available: {available}"
        )
    artifacts = tuple(
        artifact for artifact in item.artifacts if artifact.quality == selected_quality
    )
    if not artifacts:
        raise CatalogError(f"Phonon profile {item.id}/{selected_quality} has no artifacts")
    return CatalogItem(
        system=item.system,
        id=item.id,
        kind=item.kind,
        artifacts=artifacts,
        aliases=item.aliases,
        sample_rate=profile["runtime"]["sample_rate"],
        voices=tuple(profile["voices"]),
        default_voice=profile["default_voice"],
        metadata={
            **item.metadata,
            **profile,
            "profiles": profiles,
            "quality_profiles": sorted(profiles),
            "selected_quality": selected_quality,
        },
    )
