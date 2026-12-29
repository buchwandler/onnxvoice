from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pytest

from onnxvoice.catalog import CatalogClient, _parse_kitten
from onnxvoice.catalog_tools import kitten as kitten_catalog_tools
from onnxvoice.catalog_tools import kitten_tts_2_tiny as official_catalog_tools
from onnxvoice.cli import build_parser
from onnxvoice.errors import AssetNotFoundError, CatalogError, VoiceNotFoundError
from onnxvoice.manager import OnnxVoice
from onnxvoice.types import Installation

_FIXTURE = Path(__file__).parent / "fixtures" / "kitten_tts_2_catalog_golden.json"
_LEGACY_REPOSITORY = "KittenML/legacy-test"
_LEGACY_REVISION = "a" * 40


def _npz_bytes(keys: list[str]) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        **{key: np.full((510, 256), 0.25, dtype=np.float32) for key in keys},
    )
    return buffer.getvalue()


def _legacy_seed() -> dict[str, Any]:
    model_id = "legacy-test-int8"
    repository = _LEGACY_REPOSITORY
    revision = _LEGACY_REVISION
    url = f"https://huggingface.co/{repository}/resolve/{revision}"
    return {
        "schema": 1,
        "kind": "kitten-onnx-model-catalog",
        "models": {
            model_id: {
                "id": model_id,
                "aliases": [],
                "name": "Legacy Kitten Test",
                "version": "0.8",
                "language": "en-US",
                "sample_rate": 24000,
                "quality": "int8",
                "runtime": {"profile": "ONNX2"},
                "upstream": {
                    "provider": "huggingface",
                    "repository": repository,
                    "revision": revision,
                    "license": "apache-2.0",
                },
                "artifacts": [
                    {
                        "role": "model",
                        "format": "onnx",
                        "filename": "legacy.onnx",
                        "url": f"{url}/legacy.onnx",
                        "size": 1,
                        "sha256": "0" * 64,
                    },
                    {
                        "role": "voices",
                        "format": "npz",
                        "filename": "voices.npz",
                        "url": f"{url}/voices.npz",
                        "size": 1,
                        "sha256": "0" * 64,
                    },
                ],
                "voice_aliases": {"Bella": "bella"},
                "speed_priors": {},
                "metadata": {"upstream_model": "legacy-test"},
            }
        },
    }


def _fake_sources() -> tuple[
    dict[str, Any], dict[str, dict[str, Any]], dict[tuple[str, str], bytes]
]:
    family_names = ("pico", "nano", "mini")
    families: dict[str, Any] = {}
    trees: dict[str, dict[str, Any]] = {}
    files: dict[tuple[str, str], bytes] = {}
    for index, family in enumerate(family_names, start=1):
        repository = f"KittenML/kitten-tts-2-{family}"
        revision = f"{index:x}" * 40
        family_id = f"kitten-tts-2-{family}"
        families[family_id] = {
            "repository": repository,
            "revision": revision,
            "license": "apache-2.0",
        }
        model_files_by_language: dict[str, dict[str, str]] = {}
        language_entries: dict[str, Any] = {}
        voice_map: dict[str, list[dict[str, str]]] = {}
        for language in ("de", "en"):
            if family == "mini":
                model_files = {"int8": "mini_int8.onnx", "int4": "mini_int4.onnx"}
            else:
                model_files = {
                    "int8": f"{family}_{language}_int8.onnx",
                    "int4": f"{family}_{language}_int4.onnx",
                }
            model_files_by_language[language] = model_files
            language_entries[language] = {
                "model": f"{family}_{language}",
                "model_file": model_files["int8"],
                "model_files": model_files,
                "weights_file": f"{family}_{language}.safetensors",
                "voices": f"voices_{language}.npz",
            }
            voice_map[language] = [
                {"key": "ada", "name": "Ada", "description": f"{language} test voice"}
            ]
            files[(repository, f"voices_{language}.npz")] = _npz_bytes(["ada"])
        config = {
            "name": f"Kitten TTS 2 {family.title()}",
            "version": "2.0",
            "family": family,
            "type": "KITTEN2_TINY",
            "sample_rate": 24000,
            "default_language": "en",
            "default_weights": "int8",
            "phonemizer": "v2" if family == "mini" else "v1",
            "vocab": "vocab.json",
            "g2p_dir": "g2p",
            "languages": language_entries,
            "voices": voice_map,
        }
        files[(repository, "config.json")] = json.dumps(config).encode()
        for model_files in model_files_by_language.values():
            for filename in model_files.values():
                files[(repository, filename)] = f"fake onnx bytes for {filename}".encode()

    legacy_config = {
        "name": "Legacy Kitten Test",
        "version": "0.8",
        "model": "legacy-test",
        "model_file": "legacy.onnx",
        "voices": "voices.npz",
        "type": "ONNX2",
        "voice_aliases": {"Bella": "bella"},
        "speed_priors": {},
    }
    files[(_LEGACY_REPOSITORY, "config.json")] = json.dumps(legacy_config).encode()
    files[(_LEGACY_REPOSITORY, "legacy.onnx")] = b"legacy model bytes"
    files[(_LEGACY_REPOSITORY, "voices.npz")] = b"legacy voice bytes"

    for family_entry in families.values():
        repository = family_entry["repository"]
        entries: dict[str, Any] = {}
        for (file_repository, filename), payload in files.items():
            if file_repository == repository:
                entries[filename] = {
                    "path": filename,
                    "size": len(payload),
                    "lfs": {"oid": hashlib.sha256(payload).hexdigest()},
                }
        trees[repository] = entries
    legacy_tree: dict[str, Any] = {}
    for (repository, filename), payload in files.items():
        if repository == _LEGACY_REPOSITORY:
            legacy_tree[filename] = {
                "path": filename,
                "size": len(payload),
                "lfs": {"oid": hashlib.sha256(payload).hexdigest()},
            }
    trees[_LEGACY_REPOSITORY] = legacy_tree
    seed = {"schema": 1, "kind": official_catalog_tools.SEED_KIND, "families": families}
    return seed, trees, files


def _install_fake_sources(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seed, trees, files = _fake_sources()

    def repository_tree(repository: str, revision: str) -> dict[str, Any]:
        assert repository in trees
        return trees[repository]

    def resolve_revision(repository: str, revision: str) -> str:
        assert repository == _LEGACY_REPOSITORY
        assert revision == "main"
        return _LEGACY_REVISION

    def read_url(url: str) -> bytes:
        path = urlsplit(url).path.split("/")
        repository = "/".join(path[1:3])
        filename = path[-1]
        return files[(repository, filename)]

    def artifact_integrity(
        repository: str, revision: str, filename: str, metadata: dict[str, Any]
    ) -> tuple[int, str]:
        payload = files[(repository, filename)]
        return len(payload), hashlib.sha256(payload).hexdigest()

    monkeypatch.setattr(kitten_catalog_tools, "_repository_tree", repository_tree)
    monkeypatch.setattr(kitten_catalog_tools, "resolve_revision", resolve_revision)
    monkeypatch.setattr(kitten_catalog_tools, "_read_url", read_url)
    monkeypatch.setattr(kitten_catalog_tools, "_artifact_integrity", artifact_integrity)
    return seed


def _summary(model: dict[str, Any]) -> dict[str, Any]:
    metadata = model["metadata"]
    model_artifacts = sorted(
        (
            {
                "quality": artifact["quality"],
                "component": artifact["component"],
                "filename": artifact["filename"],
            }
            for artifact in model["artifacts"]
            if artifact["role"] == "model"
        ),
        key=lambda artifact: (artifact["quality"], artifact["component"]),
    )
    voice_artifacts = sorted(
        (
            {"component": artifact["component"], "filename": artifact["filename"]}
            for artifact in model["artifacts"]
            if artifact["role"] == "voices"
        ),
        key=lambda artifact: artifact["component"],
    )
    return {
        "language_codes": metadata["language_codes"],
        "voice_ids": sorted(model["voice_aliases"]),
        "model_artifacts": model_artifacts,
        "voice_artifacts": voice_artifacts,
    }


def test_build_catalog_merges_official_families_deterministically_and_keeps_legacy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    official_seed = _install_fake_sources(monkeypatch)
    legacy_seed = _legacy_seed()

    catalog = kitten_catalog_tools.build_catalog(legacy_seed, official_seed=official_seed)
    repeated = kitten_catalog_tools.build_catalog(legacy_seed, official_seed=official_seed)
    assert catalog == repeated
    assert set(catalog["models"]) == {
        "legacy-test-int8",
        "kitten-tts-2-pico",
        "kitten-tts-2-nano",
        "kitten-tts-2-mini",
    }

    golden = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    for family_id, expected in golden.items():
        assert _summary(catalog["models"][family_id]) == expected

    source = kitten_catalog_tools.build_source(catalog)
    kitten_catalog_tools.verify_catalog(catalog, source)
    assert len(source["repositories"]) == 4
    assert _parse_kitten(catalog)[0].id == "legacy-test-int8"
    parsed = _parse_kitten(catalog)
    assert parsed[0].id == "legacy-test-int8"

    profiles = {item.id: item.metadata["runtime"]["profile"] for item in parsed}
    assert profiles["legacy-test-int8"] == "ONNX2"
    assert {
        profiles[family_id]
        for family_id in (
            "kitten-tts-2-pico",
            "kitten-tts-2-nano",
            "kitten-tts-2-mini",
        )
    } == {"KITTEN2_TINY"}


def test_parser_rejects_unsafe_or_invalid_official_artifact_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    official_seed = _install_fake_sources(monkeypatch)
    models = official_catalog_tools.build_models(official_seed)
    catalog = {"schema": 1, "kind": "kitten-onnx-model-catalog", "models": models}

    unsafe = copy.deepcopy(catalog)
    unsafe["models"]["kitten-tts-2-pico"]["artifacts"][0]["filename"] = "../escape.onnx"
    with pytest.raises(CatalogError, match="filename is unsafe"):
        _parse_kitten(unsafe)

    invalid_quality = copy.deepcopy(catalog)
    invalid_quality["models"]["kitten-tts-2-pico"]["artifacts"][0]["quality"] = "int3"
    with pytest.raises(CatalogError, match="quality must be int8 or int4"):
        _parse_kitten(invalid_quality)

    invalid_checksum = copy.deepcopy(catalog)
    invalid_checksum["models"]["kitten-tts-2-mini"]["artifacts"][0]["sha256"] = "invalid"
    with pytest.raises(CatalogError, match="sha256 must be lowercase"):
        _parse_kitten(invalid_checksum)


def test_catalog_cli_accepts_an_official_seed_path() -> None:
    args = build_parser().parse_args(
        [
            "catalog",
            "kitten",
            "build",
            "--seed-catalog",
            "legacy.json",
            "--official-seed",
            "official.json",
            "--output",
            "models.json",
        ]
    )
    assert args.official_seed == Path("official.json")
    install_args = build_parser().parse_args(
        ["install", "kitten:kitten-tts-2-pico", "--lang", "de", "--quality", "int4"]
    )
    assert install_args.language == "de"
    assert install_args.quality == "int4"


def test_catalog_client_selects_language_quality_and_concrete_variant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    official_seed = _install_fake_sources(monkeypatch)
    models = official_catalog_tools.build_models(official_seed)
    catalog_path = tmp_path / "official.json"
    catalog_path.write_text(
        json.dumps({"schema": 1, "kind": "kitten-onnx-model-catalog", "models": models}),
        encoding="utf-8",
    )
    client = CatalogClient(
        cache_dir=tmp_path / "cache",
        sources={"kitten": str(catalog_path)},
        offline=True,
    )

    selected = client.resolve("kitten:kitten-tts-2-pico", language="de", quality="int4")
    assert selected.id == "kitten-tts-2-pico"
    assert selected.metadata["variant_id"] == "kitten-tts-2-pico-de-int4"
    assert selected.metadata["selected_language"] == "de"
    assert selected.metadata["selected_quality"] == "int4"
    assert selected.default_voice == "de-ada"
    assert [
        (artifact.role, artifact.component, artifact.quality) for artifact in selected.artifacts
    ] == [
        ("model", "de", "int4"),
        ("voices", "de", None),
    ]
    direct = client.resolve("kitten:kitten-tts-2-mini-de-int4")
    assert direct.metadata["requested_variant_id"] == "kitten-tts-2-mini-de-int4"
    assert direct.metadata["selected_language"] == "de"
    assert direct.metadata["selected_quality"] == "int4"

    default = client.resolve("kitten:kitten-tts-2-mini")
    assert default.metadata["selected_language"] == "en"
    assert default.metadata["selected_quality"] == "int8"
    assert [artifact.component for artifact in default.artifacts] == ["shared", "en"]

    with pytest.raises(AssetNotFoundError, match="no language"):
        client.resolve("kitten:kitten-tts-2-pico", language="xx")
    with pytest.raises(AssetNotFoundError, match="conflicts with language"):
        client.resolve("kitten:kitten-tts-2-mini-en-int8", language="de")


def test_kitten_voice_references_preserve_language_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    official_seed = _install_fake_sources(monkeypatch)
    models = official_catalog_tools.build_models(official_seed)
    catalog_path = tmp_path / "official.json"
    catalog_path.write_text(
        json.dumps({"schema": 1, "kind": "kitten-onnx-model-catalog", "models": models}),
        encoding="utf-8",
    )
    manager = OnnxVoice(
        cache_dir=tmp_path / "manager-cache",
        catalog_sources={"kitten": str(catalog_path)},
        offline=True,
    )

    record = manager.resolve_voice("kitten:kitten-tts-2-mini/de-ada")
    assert record.voice_id == "de-ada"
    assert record.catalog_item.metadata["selected_language"] == "de"
    assert record.languages == ("de",)
    with pytest.raises(VoiceNotFoundError, match="language-ambiguous"):
        manager.resolve_voice("kitten:kitten-tts-2-mini/Ada")

    listed = manager.list_voices("kitten", asset_id="kitten-tts-2-mini", language="de")
    assert [voice.voice_id for voice in listed] == ["de-ada"]


def test_manager_install_and_resolve_keep_language_quality_variant_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    official_seed = _install_fake_sources(monkeypatch)
    models = official_catalog_tools.build_models(official_seed)
    catalog_path = tmp_path / "official.json"
    catalog_path.write_text(
        json.dumps({"schema": 1, "kind": "kitten-onnx-model-catalog", "models": models}),
        encoding="utf-8",
    )
    manager = OnnxVoice(
        cache_dir=tmp_path / "manager-cache",
        catalog_sources={"kitten": str(catalog_path)},
        offline=True,
    )
    installed: list[Any] = []

    def fake_install(item, *, force: bool, progress):
        installation = Installation(
            system=item.system,
            id=item.id,
            kind=item.kind,
            path=tmp_path,
            artifacts=(),
            sample_rate=item.sample_rate,
            voices=item.voices,
            default_voice=item.default_voice,
            metadata=item.metadata,
        )
        installed.append(installation)
        return installation

    monkeypatch.setattr(manager.store, "install", fake_install)
    monkeypatch.setattr(manager.store, "installed", lambda system=None: installed)
    monkeypatch.setattr(manager.store, "verify", lambda installation: None)

    default = manager.install("kitten:kitten-tts-2-pico")
    assert default.id == "kitten-tts-2-pico"
    assert "cache_id" not in default.metadata
    selected = manager.install("kitten:kitten-tts-2-pico", language="de", quality="int4")
    assert selected.id == "kitten-tts-2-pico"
    assert selected.metadata["cache_id"] == "kitten-tts-2-pico-de-int4"
    resolved = manager.resolve("kitten:kitten-tts-2-pico", language="de", quality="int4")
    assert resolved.metadata["selected_language"] == "de"
    assert resolved.metadata["selected_quality"] == "int4"
