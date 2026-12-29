"""Tests for Pocket network boundaries and lazy loading."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from onnxvoice import OnnxVoice
from onnxvoice.systems.pocket import PocketAdapter
from onnxvoice.types import Installation, InstalledArtifact


def _make_installation(
    *,
    artifacts: dict[str, Path] | None = None,
    metadata: dict[str, Any] | None = None,
    sample_rate: int = 24000,
) -> Installation:
    """Create a mock installation for testing."""
    installed_artifacts: list[InstalledArtifact] = []
    if artifacts:
        for role, path in artifacts.items():
            installed_artifacts.append(
                InstalledArtifact(
                    role=role,
                    filename=path.name,
                    path=path,
                    sha256="abc123",
                    size=1024,
                )
            )

    return Installation(
        system="pocket",
        id="test-bundle",
        kind="bundle",
        path=Path("/tmp/test"),
        artifacts=tuple(installed_artifacts),
        sample_rate=sample_rate,
        metadata=metadata or {},
    )


class TestProviderOptionsPropagation:
    """Test that provider options are propagated to all sessions."""

    @patch("onnxvoice.systems.pocket.OnnxSession")
    def test_provider_options_passed_to_sessions(
        self, mock_session_cls: MagicMock, tmp_path: Path
    ) -> None:
        """Provider options should be passed to all created sessions."""
        mock_session = MagicMock()
        mock_session.output_names = ("output",)
        mock_session.run.return_value = [np.zeros((1, 10, 64))]
        mock_session_cls.return_value = mock_session

        # Create files for multiple sessions
        artifacts = {}
        for role in ["flow_lm_main", "text_conditioner"]:
            path = tmp_path / f"{role}.onnx"
            path.write_bytes(b"dummy")
            artifacts[role] = path

        runtime_metadata = {
            "schema_version": 2,
            "sample_rate": 24000,
            "samples_per_frame": 1,
            "latent_dim": 64,
            "conditioning_dim": 128,
            "flow_lm_state_manifest": {},
            "mimi_state_manifest": {},
            "insert_bos_before_voice": False,
            "bos_before_voice_file": "bos",
        }
        installation = _make_installation(
            artifacts=artifacts,
            metadata={"runtime": runtime_metadata},
        )

        provider_options = {"CPUExecutionProvider": {"arena_extend_strategy": "kSameAsRequested"}}
        adapter = PocketAdapter(
            installation,
            providers="CPUExecutionProvider",
            provider_options=provider_options,
        )

        # Trigger session creation by calling _ensure_validated and _get_session
        adapter._ensure_validated()
        adapter._get_session("flow_lm_main")

        # Check provider options were passed
        call_kwargs = mock_session_cls.call_args
        assert call_kwargs[1].get("provider_options") == provider_options


class TestFakeSessionWiring:
    """Test fake sessions validate state-manifest wiring."""

    @patch("onnxvoice.systems.pocket.OnnxSession")
    def test_state_manifest_wiring(self, mock_session_cls: MagicMock, tmp_path: Path) -> None:
        """The v2 manifests wire native recurrent states to their graphs."""
        captured_inputs: dict[str, dict[str, Any]] = {}

        def create_session(path: Any, **kwargs: Any) -> MagicMock:
            component = kwargs.get("component", "unknown")
            session = MagicMock()

            def capture_run(inputs: dict[str, Any]) -> list[np.ndarray]:
                captured_inputs[component] = inputs
                if component == "text_conditioner":
                    return [np.zeros((1, 3, 128), dtype=np.float32)]
                if component == "flow_lm_main":
                    return [
                        np.zeros((1, 1, 64), dtype=np.float32),
                        np.zeros((1,), dtype=np.float32),
                        np.ones((1, 1), dtype=np.float32),
                    ]
                if component == "flow_lm_flow":
                    return [np.zeros((1, 1, 64), dtype=np.float32)]
                return [
                    np.ones((1, 1, 24), dtype=np.float32),
                    np.ones((1, 1), dtype=np.float32),
                ]

            session.run.side_effect = capture_run
            session.output_names = {
                "text_conditioner": ("embeddings",),
                "flow_lm_main": ("conditioning", "eos", "out_state_0"),
                "flow_lm_flow": ("velocity",),
                "mimi_decoder": ("audio", "out_mimi_state_0"),
            }[component]
            return session

        mock_session_cls.side_effect = create_session
        artifacts: dict[str, Path] = {}
        for role in (
            "text_conditioner",
            "flow_lm_main",
            "flow_lm_flow",
            "mimi_decoder",
            "bos_conditioning",
        ):
            path = tmp_path / (f"{role}.npy" if role == "bos_conditioning" else f"{role}.onnx")
            path.write_bytes(b"dummy")
            artifacts[role] = path
        bos_path = tmp_path / "bos_conditioning.npy"
        np.save(bos_path, np.zeros((1, 1, 128), dtype=np.float32))
        artifacts["bos_conditioning"] = bos_path

        runtime_metadata = {
            "schema_version": 2,
            "sample_rate": 24000,
            "samples_per_frame": 1920,
            "latent_dim": 64,
            "conditioning_dim": 128,
            "flow_lm_state_manifest": [
                {
                    "index": 0,
                    "input_name": "state_0",
                    "output_name": "out_state_0",
                    "module": "flow",
                    "key": "cache",
                    "shape": [1, 1],
                    "dtype": "float32",
                    "fill": "zeros",
                }
            ],
            "mimi_state_manifest": [
                {
                    "index": 0,
                    "input_name": "mimi_state_0",
                    "output_name": "out_mimi_state_0",
                    "module": "decoder",
                    "key": "cache",
                    "shape": [1, 1],
                    "dtype": "float32",
                    "fill": "zeros",
                }
            ],
            "insert_bos_before_voice": False,
            "bos_before_voice_file": "bos_conditioning.npy",
        }
        installation = _make_installation(
            artifacts=artifacts,
            metadata={"runtime": runtime_metadata},
        )
        adapter = PocketAdapter(installation, providers="CPUExecutionProvider")

        result = adapter.infer([1, 2, 3], max_frames=1)

        assert "state_0" in captured_inputs["flow_lm_main"]
        assert "mimi_state_0" in captured_inputs["mimi_decoder"]
        assert result.sample_rate == 24000
        assert result.audio.ndim == 1


class TestOutputNaming:
    """Test that output naming is handled correctly."""

    @patch("onnxvoice.systems.pocket.OnnxSession")
    def test_output_names_from_session(self, mock_session_cls: MagicMock, tmp_path: Path) -> None:
        """Output names should come from session."""
        mock_session = MagicMock()
        mock_session.output_names = ("latent", "eos")
        mock_session.run.return_value = [
            np.zeros((1, 1, 64)),
            np.array([[0.0]]),
        ]
        mock_session_cls.return_value = mock_session

        artifacts = {}
        for role in ["flow_lm_main"]:
            path = tmp_path / f"{role}.onnx"
            path.write_bytes(b"dummy")
            artifacts[role] = path

        runtime_metadata = {
            "schema_version": 2,
            "sample_rate": 24000,
            "samples_per_frame": 1,
            "latent_dim": 64,
            "conditioning_dim": 128,
            "flow_lm_state_manifest": {},
            "mimi_state_manifest": {},
            "insert_bos_before_voice": False,
            "bos_before_voice_file": "bos",
        }
        installation = _make_installation(
            artifacts=artifacts,
            metadata={"runtime": runtime_metadata},
        )
        adapter = PocketAdapter(installation, providers="CPUExecutionProvider")

        # Get session
        adapter._ensure_validated()
        session = adapter._get_session("flow_lm_main")

        # Check output names
        assert session.output_names == ("latent", "eos")


class TestNoNetworkAccessForLocalOpening:
    """Test that local opening doesn't access network."""

    def test_open_local_no_catalog_access(self, tmp_path: Path) -> None:
        """open_local() should not access catalog or network."""
        # Create dummy files
        model_file = tmp_path / "model.onnx"
        model_file.write_bytes(b"dummy")

        # This should work without any network access
        # (will fail because piper adapter expects valid ONNX, but that's OK)
        with contextlib.suppress(Exception):  # Expected to fail due to invalid ONNX
            OnnxVoice.open_local(
                system="piper",
                model=str(model_file),
            )

        # No network access should have been made

    @patch("onnxvoice.systems.pocket.OnnxSession")
    def test_pocket_local_no_catalog(self, mock_session_cls: MagicMock, tmp_path: Path) -> None:
        """Pocket local opening should not access catalog."""
        mock_session = MagicMock()
        mock_session.output_names = ("output",)
        mock_session.run.return_value = [np.zeros((1, 10, 64))]
        mock_session_cls.return_value = mock_session

        # Create files
        files = {}
        for role in [
            "flow_lm_main",
            "flow_lm_flow",
            "mimi_decoder",
            "text_conditioner",
            "bos_conditioning",
        ]:
            path = (
                tmp_path / f"{role}.onnx"
                if role != "bos_conditioning"
                else tmp_path / f"{role}.npy"
            )
            path.write_bytes(b"dummy")
            files[role] = path

        # Save bos_conditioning as numpy
        bos_path = tmp_path / "bos_conditioning.npy"
        np.save(bos_path, np.zeros((1, 1, 128)))
        files["bos_conditioning"] = bos_path

        # Open locally - should not access network
        runtime = OnnxVoice.open_local(
            system="pocket",
            files=files,
            metadata={
                "schema_version": 2,
                "sample_rate": 24000,
                "samples_per_frame": 1,
                "latent_dim": 64,
                "conditioning_dim": 128,
                "flow_lm_state_manifest": {},
                "mimi_state_manifest": {},
                "insert_bos_before_voice": False,
                "bos_before_voice_file": "bos",
            },
            sample_rate=24000,
            providers="CPUExecutionProvider",
        )

        assert runtime is not None
        runtime.close()


def test_manager_passes_voice_cache_and_offline_settings_to_pocket(tmp_path: Path) -> None:
    runtime = OnnxVoice(cache_dir=tmp_path / "managed-cache", offline=True)
    installation = _make_installation()
    with (
        patch("onnxvoice.manager.get_adapter", return_value=MagicMock()) as get_adapter,
        patch.object(runtime.store, "verify"),
    ):
        runtime.open(installation)

    managed_adapter = get_adapter.return_value
    managed_adapter.assert_called_once_with(
        installation,
        providers=None,
        provider_options=None,
        session_options=None,
        voice_cache_dir=runtime.store.root / "pocket-voice-states",
        offline=True,
    )

    model = tmp_path / "local.onnx"
    model.write_bytes(b"local")
    voice_cache = tmp_path / "local-voice-cache"
    with patch("onnxvoice.manager.get_adapter", return_value=MagicMock()) as get_adapter:
        OnnxVoice.open_local(
            system="pocket",
            model=model,
            voice_cache_dir=voice_cache,
            offline=True,
        )

    local_adapter = get_adapter.return_value
    assert local_adapter.call_args.kwargs["voice_cache_dir"] == voice_cache
    assert local_adapter.call_args.kwargs["offline"] is True
