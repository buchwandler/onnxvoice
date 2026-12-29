"""Tests for the canonical Pocket catalog builder and verifier."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from onnxvoice.catalog_tools.pocket import (
    KOKORO_VOICE_REPOSITORY,
    OPTIONAL_ONNX_ROLES,
    REQUIRED_ONNX_ROLES,
    STATIC_ROLES,
    VALID_ROLES,
    CatalogError,
    _extract_bundle_id,
    _profiles_for_artifacts,
    _safe_name,
    build_catalog,
    huggingface_resolve_url,
    load_catalog,
    verify_catalog,
)

REVISION = "a" * 40
REPOSITORY = "theoracleguy/pocket-tts-onnx-v2"
BASE = "onnx/english_2026-10"


def _artifact(role: str, filename: str, quality: str | None = None) -> dict[str, Any]:
    path = f"{BASE}/{filename}"
    return {
        "role": role,
        "quality": quality,
        "format": Path(filename).suffix.removeprefix(".") or "binary",
        "filename": filename,
        "path": path,
        "url": huggingface_resolve_url(REPOSITORY, REVISION, path),
        "size": 100,
        "sha256": "a" * 64,
    }


def _artifacts() -> list[dict[str, Any]]:
    return [
        _artifact("bundle_metadata", "bundle.json"),
        _artifact("tokenizer", "tokenizer.model"),
        _artifact("bos_conditioning", "bos_before_voice.npy"),
        _artifact("flow_lm_main", "flow_lm_main_int8.onnx", "int8"),
        _artifact("flow_lm_flow", "flow_lm_flow.onnx", "fp32"),
        _artifact("mimi_decoder", "mimi_decoder.onnx", "fp32"),
        _artifact("text_conditioner", "text_conditioner.onnx", "fp32"),
    ]


def _profiles() -> dict[str, dict[str, str]]:
    return {
        "int8": {
            "flow_lm_main": "int8",
            "flow_lm_flow": "fp32",
            "mimi_decoder": "fp32",
            "text_conditioner": "fp32",
        }
    }


def _catalog() -> dict[str, Any]:
    entry = {
        "id": "english_2026-10",
        "aliases": ["english", "en"],
        "language": "en",
        "layers": 6,
        "sample_rate": 24000,
        "bundle_schema": 2,
        "metadata": {"supports_voice_cloning": False},
        "profiles": _profiles(),
        "artifacts": _artifacts(),
    }
    return {
        "schema": 1,
        "kind": "pocket-onnx-bundle-catalog",
        "source": {
            "provider": "huggingface",
            "repository": REPOSITORY,
            "requested_revision": "main",
            "revision": REVISION,
            "bundle_root": "onnx",
            "bundle_count": 1,
            "license": "cc-by-4.0",
            "snapshot_note": None,
        },
        "bundles": {entry["id"]: entry},
    }


def _upstream_bundle() -> dict[str, Any]:
    data = _catalog()["bundles"]["english_2026-10"]
    return {
        "language": data["language"],
        "sample_rate": data["sample_rate"],
        "layers": data["layers"],
        "schema_version": data["bundle_schema"],
        "aliases": data["aliases"],
        "profiles": data["profiles"],
        "artifacts": data["artifacts"],
    }


def _repository_tree_fixture(
    repository: str, model_tree: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if repository == KOKORO_VOICE_REPOSITORY:
        return [
            {
                "path": "english_2026-10/af_heart.safetensors",
                "size": 123,
                "lfs": {"oid": "c" * 64},
            }
        ]
    return model_tree


def _build_catalog_from_upstream(
    upstream: dict[str, Any], extra_files: tuple[dict[str, Any], ...] = ()
) -> dict[str, Any]:
    tree = [
        {"path": artifact["path"], "size": artifact["size"], "lfs": {"oid": artifact["sha256"]}}
        for artifact in _artifacts()
    ]
    for name in upstream.get("predefined_voices") or []:
        path = f"languages/{BASE.removeprefix('onnx/')}/embeddings/{name}.safetensors"
        tree.append({"path": path, "size": 123, "lfs": {"oid": "c" * 64}})
    tree.extend(extra_files)
    with (
        patch(
            "onnxvoice.catalog_tools.pocket._list_bundle_paths",
            return_value=[f"{BASE}/bundle.json"],
        ),
        patch(
            "onnxvoice.catalog_tools.pocket._fetch_bundle_json",
            return_value=(upstream, "b" * 64),
        ),
        patch(
            "onnxvoice.catalog_tools.pocket._repository_tree",
            side_effect=lambda repository, _revision: _repository_tree_fixture(repository, tree),
        ),
        patch("onnxvoice.catalog_tools.pocket._authenticated_repository_tree", return_value=tree),
    ):
        return build_catalog(resolved_revision=REVISION, resolved_kokoro_revision=REVISION)


class TestConstants:
    def test_roles(self) -> None:
        assert VALID_ROLES == REQUIRED_ONNX_ROLES | OPTIONAL_ONNX_ROLES | STATIC_ROLES

    def test_mimi_encoder_is_not_a_supported_v2_role(self) -> None:
        assert "mimi_encoder" not in VALID_ROLES
        assert not OPTIONAL_ONNX_ROLES


def test_profiles_reflect_only_available_v2_graphs() -> None:
    assert _profiles_for_artifacts(_artifacts(), "english_2026-10") == _profiles()


def test_profiles_reject_missing_v2_graph() -> None:
    artifacts = [artifact for artifact in _artifacts() if artifact["role"] != "text_conditioner"]
    with pytest.raises(CatalogError, match="missing required graph role"):
        _profiles_for_artifacts(artifacts, "english_2026-10")


def test_profiles_reject_ambiguous_v2_graph_variant() -> None:
    artifacts = [*_artifacts(), _artifact("flow_lm_main", "flow_lm_main.onnx", "fp32")]
    with pytest.raises(CatalogError, match="ambiguous graph variants"):
        _profiles_for_artifacts(artifacts, "english_2026-10")


class TestSafeNames:
    def test_valid_name(self) -> None:
        _safe_name("english_2026-10", "test")

    @pytest.mark.parametrize("value", ["", ".", "..", "test/name", "test name", "_test"])
    def test_unsafe_name_raises(self, value: str) -> None:
        with pytest.raises(CatalogError):
            _safe_name(value, "test")


def test_extract_bundle_id() -> None:
    assert _extract_bundle_id("onnx/english_2026-10/bundle.json") == "english_2026-10"
    with pytest.raises(CatalogError, match="Invalid bundle path"):
        _extract_bundle_id("invalid/path")


class TestVerifyCatalog:
    def test_valid_catalog(self) -> None:
        verify_catalog(_catalog())

    def test_rejects_v1_source(self) -> None:
        bad = _catalog()
        bad["source"]["repository"] = "KevinAHM/pocket-tts-onnx"
        with pytest.raises(CatalogError, match="must be 'theoracleguy/pocket-tts-onnx-v2'"):
            verify_catalog(bad)

    def test_rejects_legacy_kind_and_list(self) -> None:
        bad = _catalog()
        bad["kind"] = "pocket-bundle-catalog"
        bad["bundles"] = list(bad["bundles"].values())
        with pytest.raises(CatalogError, match="Unexpected catalog kind"):
            verify_catalog(bad)

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [("schema", 3, "schema must be 1 or 2"), ("kind", "wrong", "Unexpected catalog kind")],
    )
    def test_invalid_top_level(self, field: str, value: Any, message: str) -> None:
        bad = _catalog()
        bad[field] = value
        with pytest.raises(CatalogError, match=message):
            verify_catalog(bad)

    def test_invalid_source_and_count(self) -> None:
        bad = _catalog()
        bad["source"]["provider"] = "wrong"
        with pytest.raises(CatalogError, match="provider must be huggingface"):
            verify_catalog(bad)
        bad = _catalog()
        bad["source"]["revision"] = "short"
        with pytest.raises(CatalogError, match="40-character SHA"):
            verify_catalog(bad)
        bad = _catalog()
        bad["source"]["bundle_count"] = 99
        with pytest.raises(CatalogError, match="Bundle count mismatch"):
            verify_catalog(bad)

    def test_rejects_map_id_and_alias_collisions(self) -> None:
        bad = _catalog()
        entry = bad["bundles"].pop("english_2026-10")
        bad["bundles"]["other"] = entry
        with pytest.raises(CatalogError, match="does not match"):
            verify_catalog(bad)
        bad = _catalog()
        bad["bundles"]["english_2026-10"]["aliases"] = ["en"]
        other = copy.deepcopy(bad["bundles"]["english_2026-10"])
        other["id"] = "other"
        other["aliases"] = ["en"]
        bad["bundles"]["other"] = other
        bad["source"]["bundle_count"] = 2
        with pytest.raises(CatalogError, match="ambiguous"):
            verify_catalog(bad)

    def test_rejects_missing_roles_profiles_paths_and_integrity(self) -> None:
        bad = _catalog()
        bad["bundles"]["english_2026-10"]["artifacts"] = [
            a for a in bad["bundles"]["english_2026-10"]["artifacts"] if a["role"] != "tokenizer"
        ]
        with pytest.raises(CatalogError, match="missing static role"):
            verify_catalog(bad)
        bad = _catalog()
        bad["bundles"]["english_2026-10"]["profiles"]["int8"]["unknown"] = "fp32"
        with pytest.raises(CatalogError, match="select exactly"):
            verify_catalog(bad)
        bad = _catalog()
        bad["bundles"]["english_2026-10"]["artifacts"][0]["filename"] = "other.json"
        with pytest.raises(CatalogError, match="filename does not match"):
            verify_catalog(bad)
        bad = _catalog()
        bad["bundles"]["english_2026-10"]["artifacts"][0]["size"] = None
        with pytest.raises(CatalogError, match="invalid size"):
            verify_catalog(bad)
        bad = _catalog()
        bad["bundles"]["english_2026-10"]["artifacts"][0]["sha256"] = None
        with pytest.raises(CatalogError, match="invalid sha256"):
            verify_catalog(bad)


class TestLoadCatalog:
    def test_load_valid_catalog(self, tmp_path: Path) -> None:
        path = tmp_path / "catalog.json"
        path.write_text(json.dumps(_catalog()), encoding="utf-8")
        assert load_catalog(path)["schema"] == 1

    @pytest.mark.parametrize("content", ["not json", "{}"])
    def test_load_invalid_catalog(self, tmp_path: Path, content: str) -> None:
        path = tmp_path / "catalog.json"
        path.write_text(content, encoding="utf-8")
        with pytest.raises(CatalogError):
            load_catalog(path)


def test_build_catalog_from_explicit_fixture_is_deterministic() -> None:
    upstream = _upstream_bundle()
    tree = [
        {"path": artifact["path"], "size": artifact["size"], "lfs": {"oid": artifact["sha256"]}}
        for artifact in _artifacts()
    ]
    with (
        patch(
            "onnxvoice.catalog_tools.pocket._list_bundle_paths",
            return_value=[f"{BASE}/bundle.json"],
        ),
        patch(
            "onnxvoice.catalog_tools.pocket._fetch_bundle_json", return_value=(upstream, "b" * 64)
        ),
        patch(
            "onnxvoice.catalog_tools.pocket._repository_tree",
            side_effect=lambda repository, _revision: _repository_tree_fixture(repository, tree),
        ),
    ):
        result1 = build_catalog(resolved_revision=REVISION, resolved_kokoro_revision=REVISION)
        result2 = build_catalog(resolved_revision=REVISION, resolved_kokoro_revision=REVISION)
        assert result1 == result2
    verify_catalog(result1)


def test_build_catalog_normalizes_voice_details():
    upstream = _upstream_bundle()
    upstream["predefined_voices"] = ["alba"]
    upstream["voice_details"] = [
        {
            "id": "alba",
            "language": "en",
            "locale": "en_US",
            "language_label": "English",
            "gender": "female",
        }
    ]

    catalog = _build_catalog_from_upstream(upstream)

    assert catalog["bundles"]["english_2026-10"]["voice_details"] == [
        {
            "id": "alba",
            "language": "en",
            "locale": "en-US",
            "language_label": "English",
            "gender": "female",
        }
    ]


@pytest.mark.parametrize(
    ("details", "message"),
    [
        ([{"id": "unknown", "language": "en"}], "references unknown voice"),
        ([{"id": "alba"}, {"id": "alba"}], "duplicate voice detail"),
        ([{"id": "alba", "gender": "other"}], "invalid gender"),
        ([{"id": "alba", "language": "fr", "locale": "en-US"}], "do not agree"),
        ([{"id": "alba", "locale": "en__US"}], "invalid voice detail locale"),
    ],
)
def test_build_catalog_rejects_invalid_voice_details(details, message):
    upstream = _upstream_bundle()
    upstream["predefined_voices"] = ["alba"]
    upstream["voice_details"] = details

    with pytest.raises(CatalogError, match=message):
        _build_catalog_from_upstream(upstream)


def test_verify_catalog_requires_normalized_voice_details():
    catalog = _catalog()
    entry = catalog["bundles"]["english_2026-10"]
    entry["predefined_voice_names"] = ["alba"]
    entry["voice_states"] = [
        {
            "name": "alba",
            "compatible_bundle": entry["id"],
            "source": {
                "provider": "huggingface",
                "repository": "kyutai/pocket-tts",
                "revision": "db04f0e653473e5c7333c69686ac92b7460b0c1d",
                "path": "languages/english_2026-10/embeddings/alba.safetensors",
            },
            "access": {"gated": True, "distributable": False, "license": "cc-by-4.0"},
            "format": "safetensors",
            "size": 123,
            "sha256": "c" * 64,
            "url": None,
            "resolver": "huggingface_hub",
        }
    ]
    entry["voice_details"] = [
        {
            "id": "alba",
            "language": "en",
            "locale": "en-US",
            "language_label": "English",
            "gender": "female",
        }
    ]
    verify_catalog(catalog)

    invalid = copy.deepcopy(catalog)
    invalid["bundles"]["english_2026-10"]["voice_details"][0]["gender"] = "other"
    with pytest.raises(CatalogError, match="invalid gender"):
        verify_catalog(invalid)


def test_build_catalog_discovers_upstream_files_and_metadata() -> None:
    upstream = _upstream_bundle()
    upstream.pop("artifacts")
    upstream.pop("profiles")
    tree = []
    for artifact in _artifacts():
        tree.append(
            {"path": artifact["path"], "size": artifact["size"], "lfs": {"oid": artifact["sha256"]}}
        )
    with (
        patch(
            "onnxvoice.catalog_tools.pocket._list_bundle_paths",
            return_value=[f"{BASE}/bundle.json"],
        ),
        patch(
            "onnxvoice.catalog_tools.pocket._fetch_bundle_json", return_value=(upstream, "b" * 64)
        ),
        patch(
            "onnxvoice.catalog_tools.pocket._repository_tree",
            side_effect=lambda repository, _revision: _repository_tree_fixture(repository, tree),
        ),
    ):
        result = build_catalog(resolved_revision=REVISION, resolved_kokoro_revision=REVISION)
    verify_catalog(result)
    entry = result["bundles"]["english_2026-10"]
    assert len(entry["artifacts"]) == 7
    assert entry["profiles"]["int8"]["flow_lm_main"] == "int8"


def test_build_catalog_rejects_untracked_external_graph_data() -> None:
    upstream = _upstream_bundle()
    upstream.pop("artifacts")
    upstream.pop("profiles")
    external_data = {
        "path": f"{BASE}/flow_lm_main.onnx_data",
        "size": 123,
        "lfs": {"oid": "c" * 64},
    }

    with pytest.raises(CatalogError, match="unsupported upstream bundle artifact"):
        _build_catalog_from_upstream(upstream, (external_data,))


def test_build_catalog_rejects_mimi_encoder_artifact() -> None:
    upstream = _upstream_bundle()
    upstream.pop("artifacts")
    upstream.pop("profiles")
    encoder = {
        "path": f"{BASE}/mimi_encoder.onnx",
        "size": 123,
        "lfs": {"oid": "c" * 64},
    }

    with pytest.raises(CatalogError, match="unknown artifact role 'mimi_encoder'"):
        _build_catalog_from_upstream(upstream, (encoder,))


def test_build_catalog_normalizes_declared_missing_integrity() -> None:
    upstream = _upstream_bundle()
    for artifact in upstream["artifacts"]:
        artifact["size"] = None
        artifact["sha256"] = None
    tree = [
        {"path": artifact["path"], "size": artifact["size"], "lfs": {"oid": artifact["sha256"]}}
        for artifact in _artifacts()
    ]
    with (
        patch(
            "onnxvoice.catalog_tools.pocket._list_bundle_paths",
            return_value=[f"{BASE}/bundle.json"],
        ),
        patch(
            "onnxvoice.catalog_tools.pocket._fetch_bundle_json", return_value=(upstream, "b" * 64)
        ),
        patch(
            "onnxvoice.catalog_tools.pocket._repository_tree",
            side_effect=lambda repository, _revision: _repository_tree_fixture(repository, tree),
        ),
    ):
        result = build_catalog(resolved_revision=REVISION, resolved_kokoro_revision=REVISION)
    verify_catalog(result)
    artifacts = result["bundles"]["english_2026-10"]["artifacts"]
    assert all(isinstance(artifact["size"], int) and artifact["size"] > 0 for artifact in artifacts)
    assert all(len(artifact["sha256"]) == 64 for artifact in artifacts)


def test_build_catalog_discovers_pinned_native_voice_states() -> None:
    upstream = _upstream_bundle()
    upstream["predefined_voices"] = ["alba"]

    catalog = _build_catalog_from_upstream(upstream)
    state = catalog["bundles"]["english_2026-10"]["voice_states"][0]

    assert state["name"] == "alba"
    assert state["source"]["repository"] == "kyutai/pocket-tts"
    assert state["source"]["revision"] == "db04f0e653473e5c7333c69686ac92b7460b0c1d"
    assert state["source"]["path"] == "languages/english_2026-10/embeddings/alba.safetensors"
    assert state["access"] == {"gated": True, "distributable": False, "license": "cc-by-4.0"}
    assert state["url"] is None
    assert state["resolver"] == "huggingface_hub"


def test_build_catalog_rejects_non_safetensors_voice_state() -> None:
    upstream = _upstream_bundle()
    state_path = "languages/english_2026-10/embeddings/alba.wav"
    upstream["voice_states"] = [
        {
            "name": "alba",
            "compatible_bundle": "english_2026-10",
            "source": {
                "provider": "huggingface",
                "repository": "kyutai/pocket-tts",
                "revision": "d" * 40,
                "path": state_path,
            },
            "access": {"gated": False, "distributable": True, "license": "cc-by-4.0"},
            "format": "wav",
            "size": 123,
            "sha256": "c" * 64,
            "url": huggingface_resolve_url("kyutai/pocket-tts", "d" * 40, state_path),
        }
    ]
    tree = [
        {"path": artifact["path"], "size": artifact["size"], "lfs": {"oid": artifact["sha256"]}}
        for artifact in _artifacts()
    ]
    with (
        patch(
            "onnxvoice.catalog_tools.pocket._list_bundle_paths",
            return_value=[f"{BASE}/bundle.json"],
        ),
        patch(
            "onnxvoice.catalog_tools.pocket._fetch_bundle_json", return_value=(upstream, "b" * 64)
        ),
        patch(
            "onnxvoice.catalog_tools.pocket._repository_tree",
            side_effect=lambda repository, _revision: _repository_tree_fixture(repository, tree),
        ),
        pytest.raises(CatalogError, match="format must be safetensors"),
    ):
        build_catalog(resolved_revision=REVISION, resolved_kokoro_revision=REVISION)


def test_build_catalog_requires_bundles() -> None:
    with (
        patch("onnxvoice.catalog_tools.pocket._list_bundle_paths", return_value=[]),
        pytest.raises(CatalogError, match="No bundles found"),
    ):
        build_catalog(resolved_revision=REVISION)
