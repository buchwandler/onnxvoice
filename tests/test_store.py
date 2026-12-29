from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import onnxvoice.huggingface as huggingface_module
from onnxvoice.errors import IntegrityError, OfflineError
from onnxvoice.store import AssetStore
from onnxvoice.types import Artifact, CatalogItem


def test_canonical_pocket_install_requires_integrity(tmp_path):
    source = tmp_path / "bundle.json"
    source.write_bytes(b"bundle")
    item = CatalogItem(
        system="pocket",
        id="bundle",
        kind="bundle",
        artifacts=(Artifact("bundle_metadata", source.name, source.as_uri()),),
        metadata={"canonical_catalog": True},
    )
    store = AssetStore(tmp_path / "cache")
    with pytest.raises(IntegrityError, match="no positive size"):
        store.install(item)


def test_pocket_generation_update_is_staged_and_not_reused_by_bundle_id(
    tmp_path, monkeypatch
) -> None:
    import onnxvoice.store as store_module

    old_revision = "a" * 40
    new_revision = "b" * 40
    old_payload = b"verified v1 model"
    new_payload = b"verified v2 model"
    corrupt_payload = b"corrupt v2 model"
    old_file = tmp_path / "old.onnx"
    new_file = tmp_path / "new.onnx"
    corrupt_file = tmp_path / "corrupt.onnx"
    old_file.write_bytes(old_payload)
    new_file.write_bytes(new_payload)
    corrupt_file.write_bytes(corrupt_payload)
    downloads = {old_revision: old_file, new_revision: corrupt_file}
    requested_revisions = []

    def download(source, *, local_dir, offline):
        requested_revisions.append(source.revision)
        return downloads[source.revision]

    monkeypatch.setattr(store_module, "download_huggingface_file", download)

    def item(revision: str, payload: bytes) -> CatalogItem:
        return CatalogItem(
            system="pocket",
            id="english_2026-10",
            kind="bundle",
            artifacts=(
                Artifact(
                    "flow_lm_main",
                    "model.onnx",
                    None,
                    len(payload),
                    hashlib.sha256(payload).hexdigest(),
                    quality="int8",
                    metadata={
                        "source": {
                            "provider": "huggingface",
                            "repository": "owner/pocket-v2",
                            "revision": revision,
                            "path": "onnx/english_2026-10/model.onnx",
                        }
                    },
                ),
            ),
            metadata={
                "canonical_catalog": True,
                "source_repository": "owner/pocket-v2",
                "source_revision": revision,
                "selected_quality": "int8",
            },
        )

    store = AssetStore(tmp_path / "cache")
    first = store.install(item(old_revision, old_payload))
    assert first.metadata["source_revision"] == old_revision

    with pytest.raises(IntegrityError):
        store.install(item(new_revision, new_payload))
    preserved = store.get("pocket", "english_2026-10")
    assert preserved.metadata["source_revision"] == old_revision
    assert preserved.artifact("flow_lm_main").path.read_bytes() == old_payload

    downloads[new_revision] = new_file
    activated = store.install(item(new_revision, new_payload))
    assert activated.metadata["source_revision"] == new_revision
    assert activated.artifact("flow_lm_main").path.read_bytes() == new_payload
    assert requested_revisions == [old_revision, new_revision, new_revision]


def test_store_deduplicates_content(tmp_path):
    payload = b"same-model-bytes"
    source_a = tmp_path / "a.onnx"
    source_b = tmp_path / "b.onnx"
    source_a.write_bytes(payload)
    source_b.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()

    store = AssetStore(tmp_path / "cache")
    first = CatalogItem(
        system="test",
        id="one",
        kind="model",
        artifacts=(Artifact("model", "a.onnx", source_a.as_uri(), len(payload), sha),),
    )
    second = CatalogItem(
        system="test",
        id="two",
        kind="model",
        artifacts=(Artifact("model", "b.onnx", source_b.as_uri(), len(payload), sha),),
    )

    store.install(first)
    store.install(second)

    blobs = [p for p in store.blobs.glob("*/*") if p.is_file()]
    assert len(blobs) == 1
    assert store.get("test", "one").artifact("model").path.read_bytes() == payload
    assert store.get("test", "two").artifact("model").path.read_bytes() == payload


def test_remove_then_gc(tmp_path):
    payload = b"model"
    source = tmp_path / "voice.onnx"
    source.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    item = CatalogItem(
        system="test",
        id="one",
        kind="model",
        artifacts=(Artifact("model", source.name, source.as_uri(), len(payload), sha),),
    )
    store = AssetStore(tmp_path / "cache")
    store.install(item)
    store.remove("test", "one")
    report = store.gc()
    assert report.removed_blobs == 1


def test_pocket_state_gc_respects_references_from_all_installed_variants(tmp_path):
    state_payload = b"pinned voice state"
    state_sha = hashlib.sha256(state_payload).hexdigest()
    source_record = {
        "name": "alba",
        "source": {
            "provider": "huggingface",
            "repository": "kyutai/pocket-tts",
            "revision": "d" * 40,
            "path": "languages/english_2026-04/embeddings/alba.safetensors",
        },
        "size": len(state_payload),
        "sha256": state_sha,
    }
    bundle_payload = b"bundle metadata"
    bundle_file = tmp_path / "bundle.json"
    bundle_file.write_bytes(bundle_payload)
    bundle_artifact = Artifact(
        "bundle_metadata",
        "bundle.json",
        bundle_file.as_uri(),
        len(bundle_payload),
        hashlib.sha256(bundle_payload).hexdigest(),
    )
    store = AssetStore(tmp_path / "cache")

    def item(cache_id: str) -> CatalogItem:
        return CatalogItem(
            system="pocket",
            id="english_2026-04",
            kind="bundle",
            artifacts=(bundle_artifact,),
            metadata={
                "cache_id": cache_id,
                "canonical_catalog": True,
                "predefined_voice_names": ["alba"],
                "voice_states": [source_record],
            },
        )

    store.install(item("english-profile-a"))
    store.install(item("english-profile-b"))
    key = {
        "system": "pocket",
        "asset_kind": "predefined_voice_state",
        "model_repo": "kyutai/pocket-tts",
        "model_revision": "d" * 40,
        "asset_path": "languages/english_2026-04/embeddings/alba.safetensors",
        "bundle_id": "english_2026-04",
        "voice_name": "alba",
        "expected_size": len(state_payload),
        "expected_sha256": state_sha,
    }
    digest = hashlib.sha256(
        json.dumps(key, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cache_dir = store.root / "pocket-voice-states" / digest[:2] / digest
    cache_dir.mkdir(parents=True)
    state_path = cache_dir / "alba.safetensors"
    state_path.write_bytes(state_payload)
    (cache_dir / "alba.json").write_text(
        json.dumps({"key": key, "size": len(state_payload), "sha256": state_sha}),
        encoding="utf-8",
    )

    assert store.gc().removed_auxiliary_count == 0
    store.remove("pocket", "english-profile-a")
    assert store.gc().removed_auxiliary_count == 0
    store.remove("pocket", "english-profile-b")
    report = store.gc()
    assert report.removed_auxiliary_count == 1
    assert report.removed_bytes == len(bundle_payload)
    assert report.removed_auxiliary_bytes >= len(state_payload)
    assert not state_path.exists()


def test_install_falls_back_to_copy_when_os_link_is_unavailable(tmp_path, monkeypatch):
    payload = b"model"
    source = tmp_path / "voice.onnx"
    source.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    item = CatalogItem(
        system="test",
        id="copy-fallback",
        kind="model",
        artifacts=(Artifact("model", source.name, source.as_uri(), len(payload), sha),),
    )
    store = AssetStore(tmp_path / "cache")

    monkeypatch.delattr(os, "link", raising=False)

    installation = store.install(item)

    assert installation.artifact("model").path.read_bytes() == payload
    store.verify(installation)


@pytest.mark.parametrize(
    "error",
    [
        OSError("hard links unavailable"),
        NotImplementedError("hard links unavailable"),
    ],
)
def test_install_falls_back_when_hard_link_operation_is_unsupported(
    tmp_path,
    monkeypatch,
    error,
):
    payload = b"model"
    source = tmp_path / "voice.onnx"
    source.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    item = CatalogItem(
        system="test",
        id="copy-fallback-error",
        kind="model",
        artifacts=(Artifact("model", source.name, source.as_uri(), len(payload), sha),),
    )
    store = AssetStore(tmp_path / "cache")

    def fail_link(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(os, "link", fail_link, raising=False)

    installation = store.install(item)

    assert installation.artifact("model").path.read_bytes() == payload
    store.verify(installation)


def test_new_install_persists_timing_metadata(tmp_path):
    payload = b"model-with-timing"
    source = tmp_path / "timed.onnx"
    source.write_bytes(payload)
    item = CatalogItem(
        system="kokoro",
        id="v1.0",
        kind="model",
        artifacts=(
            Artifact(
                "model",
                source.name,
                source.as_uri(),
                len(payload),
                hashlib.sha256(payload).hexdigest(),
            ),
        ),
        metadata={"runtime": {"timings_output": "durations"}},
    )
    store = AssetStore(tmp_path / "cache")

    store.install(item)
    reloaded = store.get("kokoro", "v1.0")

    assert reloaded.timing_output == "durations"


def _huggingface_artifact(payload: bytes, *, filename: str = "model.onnx") -> Artifact:
    return Artifact(
        role="flow_lm_main",
        filename=filename,
        url="https://huggingface.co/owner/repo/resolve/revision/model.onnx",
        size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        metadata={
            "source": {
                "provider": "huggingface",
                "repository": "owner/repo",
                "revision": "a" * 40,
                "path": "onnx/bundle/model.onnx",
                "gated": False,
            }
        },
    )


def test_pocket_huggingface_artifact_uses_structured_source_and_integrity(
    tmp_path, monkeypatch
) -> None:
    import onnxvoice.store as store_module

    payload = b"expected model bytes"
    calls = []
    store = AssetStore(tmp_path / "cache")
    item = CatalogItem(
        system="pocket",
        id="bundle",
        kind="bundle",
        artifacts=(_huggingface_artifact(payload),),
        metadata={"canonical_catalog": True},
    )

    def download(source, *, local_dir, offline):
        calls.append((source, local_dir, offline))
        path = local_dir / source.path
        path.parent.mkdir(parents=True)
        path.write_bytes(payload)
        return path

    monkeypatch.setattr(store_module, "download_huggingface_file", download)
    monkeypatch.setattr(store, "_download", lambda *_args, **_kwargs: pytest.fail("used urllib"))
    events: list[Any] = []
    installed = store.install(item, progress=events.append)

    assert installed.artifact("flow_lm_main").path.read_bytes() == payload
    source, local_dir, offline = calls[0]
    assert source.repository == "owner/repo"
    assert source.revision == "a" * 40
    assert source.path == "onnx/bundle/model.onnx"
    assert local_dir.name.startswith("onnxvoice-download-")
    assert not local_dir.exists()
    assert offline is False
    assert [event.phase for event in events if event.phase.startswith("download_")] == [
        "download_started",
        "download_completed",
    ]


def test_pocket_huggingface_download_still_checks_checksum(tmp_path, monkeypatch) -> None:
    import onnxvoice.store as store_module

    store = AssetStore(tmp_path / "cache")
    payload = b"expected model bytes"
    item = CatalogItem(
        system="pocket",
        id="bad-digest",
        kind="bundle",
        artifacts=(_huggingface_artifact(payload[:-1] + b"!"),),
        metadata={"canonical_catalog": True},
    )

    def download(source, *, local_dir, offline):
        assert offline is False
        path = local_dir / source.path
        path.parent.mkdir(parents=True)
        path.write_bytes(payload)
        return path

    monkeypatch.setattr(store_module, "download_huggingface_file", download)
    with pytest.raises(IntegrityError):
        store.install(item)
    assert not store.is_installed("pocket", "bad-digest")
    assert not store.manifest_path("pocket", "bad-digest").exists()


def test_offline_pocket_cache_miss_does_not_invoke_huggingface(tmp_path, monkeypatch) -> None:
    import onnxvoice.store as store_module

    store = AssetStore(tmp_path / "cache", offline=True)
    payload = b"expected model bytes"
    item = CatalogItem(
        system="pocket",
        id="offline-miss",
        kind="bundle",
        artifacts=(_huggingface_artifact(payload),),
        metadata={"canonical_catalog": True},
    )
    monkeypatch.setattr(
        store_module,
        "download_huggingface_file",
        lambda *_args, **_kwargs: pytest.fail("offline cache miss attempted a Hub download"),
    )

    with pytest.raises(OfflineError):
        store.install(item)


@pytest.mark.parametrize("fallback_payload", [b"expected model byte!", b"short"])
def test_xet_fallback_bytes_fail_integrity_without_install_manifest(
    tmp_path, monkeypatch, fallback_payload: bytes
) -> None:
    import onnxvoice.store as store_module

    expected_payload = b"expected model bytes"
    item = CatalogItem(
        system="pocket",
        id="bad-xet-fallback",
        kind="bundle",
        artifacts=(_huggingface_artifact(expected_payload),),
        metadata={"canonical_catalog": True},
    )
    store = AssetStore(tmp_path / "cache")
    hub = ModuleType("huggingface_hub")

    def fail_hub_download(**_kwargs):
        raise ValueError(
            "Xet storage is enabled, but the hf_xet package is not installed. "
            "Please install hf_xet."
        )

    hub.__dict__["hf_hub_download"] = fail_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    def open_url(request, *, timeout):
        assert request.full_url == (
            f"https://huggingface.co/owner/repo/resolve/{'a' * 40}/onnx/bundle/model.onnx"
        )
        assert timeout == 30
        return io.BytesIO(fallback_payload)

    monkeypatch.setattr(huggingface_module, "urlopen", open_url)
    monkeypatch.setattr(
        store_module, "download_huggingface_file", huggingface_module.download_huggingface_file
    )

    with pytest.raises(IntegrityError):
        store.install(item)

    assert not store.is_installed("pocket", "bad-xet-fallback")
    assert not store.manifest_path("pocket", "bad-xet-fallback").exists()


@pytest.mark.parametrize("retry_payload", [b"expected model byte!", b"short"])
def test_hub_retry_bytes_fail_integrity_without_install_manifest(
    tmp_path, monkeypatch, retry_payload: bytes
) -> None:
    import onnxvoice.store as store_module

    expected_payload = b"expected model bytes"
    item = CatalogItem(
        system="pocket",
        id="bad-xet-hub-retry",
        kind="bundle",
        artifacts=(_huggingface_artifact(expected_payload),),
        metadata={"canonical_catalog": True},
    )
    store = AssetStore(tmp_path / "cache")
    hub = ModuleType("huggingface_hub")
    hub.__dict__["constants"] = ModuleType("huggingface_hub.constants")
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise ValueError(
                "Xet storage is enabled, but the hf_xet package is not installed. "
                "Please install hf_xet."
            )
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.parent.mkdir(parents=True)
        path.write_bytes(retry_payload)
        return str(path)

    hub.__dict__["hf_hub_download"] = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(
        store_module, "download_huggingface_file", huggingface_module.download_huggingface_file
    )

    with pytest.raises(IntegrityError):
        store.install(item)

    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert not store.is_installed("pocket", "bad-xet-hub-retry")
    assert not store.manifest_path("pocket", "bad-xet-hub-retry").exists()


@pytest.mark.parametrize("recovery_path", ["hub_retry", "https_fallback"])
def test_valid_xet_recovery_download_installs_through_store(
    tmp_path, monkeypatch, recovery_path: str
) -> None:
    import onnxvoice.store as store_module

    payload = b"verified model bytes"
    item = CatalogItem(
        system="pocket",
        id=f"good-xet-{recovery_path}",
        kind="bundle",
        artifacts=(_huggingface_artifact(payload),),
        metadata={"canonical_catalog": True},
    )
    store = AssetStore(tmp_path / "cache")
    hub = ModuleType("huggingface_hub")
    hub.__dict__["constants"] = ModuleType("huggingface_hub.constants")
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise ValueError(
                "Xet storage is enabled, but the hf_xet package is not installed. "
                "Please install hf_xet."
            )
        if recovery_path == "https_fallback":
            raise RuntimeError("Hub HTTP retry failed")
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.parent.mkdir(parents=True)
        path.write_bytes(payload)
        return str(path)

    hub.__dict__["hf_hub_download"] = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(
        store_module, "download_huggingface_file", huggingface_module.download_huggingface_file
    )

    def open_url(request, *, timeout):
        assert recovery_path == "https_fallback"
        assert request.full_url == (
            f"https://huggingface.co/owner/repo/resolve/{'a' * 40}/onnx/bundle/model.onnx"
        )
        assert timeout == 30
        return io.BytesIO(payload)

    monkeypatch.setattr(huggingface_module, "urlopen", open_url)
    installed = store.install(item)

    assert installed.artifact("flow_lm_main").path.read_bytes() == payload
    assert store.is_installed("pocket", f"good-xet-{recovery_path}")
    assert store.manifest_path("pocket", f"good-xet-{recovery_path}").exists()
    assert len(calls) == 2


def test_phonon_github_release_artifacts_use_verified_download_cache_offline(
    tmp_path, monkeypatch
) -> None:
    import onnxvoice.store as store_module

    payload = b"verified Phonon release graph"
    url = "https://github.com/example/phonon/releases/download/v1/graph.onnx"
    sha256 = hashlib.sha256(payload).hexdigest()
    item = CatalogItem(
        system="phonon",
        id="github-release",
        kind="bundle",
        artifacts=(Artifact("model", "graph.onnx", url, len(payload), sha256),),
    )
    calls = []

    class Response(io.BytesIO):
        def __init__(self) -> None:
            super().__init__(payload)
            self.headers = {"Content-Length": str(len(payload))}

    def open_url(request, *, timeout):
        calls.append(request.full_url)
        assert timeout == 60
        return Response()

    monkeypatch.setattr(store_module.urllib.request, "urlopen", open_url)
    monkeypatch.setattr(
        store_module,
        "download_huggingface_file",
        lambda *_args, **_kwargs: pytest.fail("direct GitHub URL used Hugging Face transport"),
    )
    cache_dir = tmp_path / "cache"
    store = AssetStore(cache_dir)
    installed = store.install(item)
    assert installed.artifact("model").path.read_bytes() == payload
    assert calls == [url]

    store.remove("phonon", "github-release")
    offline_store = AssetStore(cache_dir, offline=True)
    offline_store.install(item)
    assert (
        offline_store.get("phonon", "github-release").artifact("model").path.read_bytes() == payload
    )
    assert calls == [url]

    bad_digest = CatalogItem(
        system="phonon",
        id="github-bad-digest",
        kind="bundle",
        artifacts=(Artifact("model", "graph.onnx", url, len(payload), "0" * 64),),
    )
    with pytest.raises(IntegrityError):
        store.install(bad_digest)

    bad_size = CatalogItem(
        system="phonon",
        id="github-bad-size",
        kind="bundle",
        artifacts=(Artifact("model", "graph.onnx", url, len(payload) + 1, sha256),),
    )
    with pytest.raises(IntegrityError):
        store.install(bad_size)
