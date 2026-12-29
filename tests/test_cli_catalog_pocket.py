"""CLI tests for the Pocket catalog builder."""

from __future__ import annotations

import json
from pathlib import Path

from onnxvoice import cli
from onnxvoice.catalog_tools import pocket as pocket_tools


def test_pocket_build_passes_requested_and_resolved_revisions(tmp_path: Path, monkeypatch) -> None:
    catalog = {
        "schema": 1,
        "kind": "pocket-onnx-bundle-catalog",
        "source": {
            "provider": "huggingface",
            "repository": pocket_tools.DEFAULT_REPOSITORY,
            "requested_revision": "main",
            "revision": "a" * 40,
            "bundle_count": 1,
        },
        "bundles": {"english_2026-10": {}},
    }
    calls = []

    def build_catalog(
        *,
        repository: str,
        revision: str,
        resolved_revision: str | None,
        kokoro_revision: str,
        resolved_kokoro_revision: str | None,
    ):
        calls.append(
            (repository, revision, resolved_revision, kokoro_revision, resolved_kokoro_revision)
        )
        return catalog

    monkeypatch.setattr(cli.pocket_catalog_tools, "build_catalog", build_catalog)
    monkeypatch.setattr(cli.pocket_catalog_tools, "verify_catalog", lambda value: None)
    output = tmp_path / "catalog.json"
    source_output = tmp_path / "source.json"

    result = cli.main(
        [
            "catalog",
            "pocket",
            "build",
            "--output",
            str(output),
            "--source-output",
            str(source_output),
            "--repository",
            pocket_tools.DEFAULT_REPOSITORY,
            "--revision",
            "main",
            "--resolved-revision",
            "a" * 40,
            "--kokoro-revision",
            "main",
            "--resolved-kokoro-revision",
            "b" * 40,
        ]
    )

    assert result == 0
    assert calls == [(pocket_tools.DEFAULT_REPOSITORY, "main", "a" * 40, "main", "b" * 40)]
    assert json.loads(output.read_text(encoding="utf-8")) == catalog
    assert json.loads(source_output.read_text(encoding="utf-8")) == {
        "schema": 1,
        **catalog["source"],
    }


def test_pocket_build_resolved_revision_is_optional() -> None:
    args = cli.build_parser().parse_args(["catalog", "pocket", "build", "--output", "catalog.json"])

    assert args.resolved_revision is None
    assert args.kokoro_revision == pocket_tools.KOKORO_VOICE_REVISION
    assert args.resolved_kokoro_revision is None
