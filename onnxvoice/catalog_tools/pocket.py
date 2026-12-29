"""Fetch, normalize, and validate the upstream Pocket ONNX bundle inventory."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, cast

from ..inventory import VALID_GENDERS, language_base, normalize_language_tag

DEFAULT_REPOSITORY = "theoracleguy/pocket-tts-onnx-v2"
DEFAULT_REVISION = "main"
VOICE_STATE_REPOSITORY = "kyutai/pocket-tts"
VOICE_STATE_REVISIONS = {
    "dutch": "3e82814a68665eec246ff649b14c71331f955c06",
    "english_2026-10": "db04f0e653473e5c7333c69686ac92b7460b0c1d",
    "french": "3e82814a68665eec246ff649b14c71331f955c06",
    "german": "3e82814a68665eec246ff649b14c71331f955c06",
    "italian": "3e82814a68665eec246ff649b14c71331f955c06",
    "portuguese": "3e82814a68665eec246ff649b14c71331f955c06",
    "spanish": "3e82814a68665eec246ff649b14c71331f955c06",
}

KOKORO_VOICE_REPOSITORY = "lineofflight/pocket-tts-kokoro-voices"
KOKORO_VOICE_REVISION = "main"
KOKORO_STATE_LICENSE = "cc-by-4.0"
KOKORO_VOICEPACK_LICENSE = "apache-2.0"
KOKORO_BUNDLES = (
    "dutch",
    "english_2026-10",
    "french",
    "german",
    "italian",
    "portuguese",
    "spanish",
)
_KOKORO_PROVIDER_ID_RE = re.compile(r"^kokoro:[A-Za-z0-9][A-Za-z0-9_.-]*$")
USER_AGENT = "onnxvoice/0.1.0"
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

REQUIRED_ONNX_ROLES = frozenset(
    {"flow_lm_main", "flow_lm_flow", "mimi_decoder", "text_conditioner"}
)
OPTIONAL_ONNX_ROLES: frozenset[str] = frozenset()
STATIC_ROLES = frozenset({"bundle_metadata", "tokenizer", "bos_conditioning"})
VALID_ROLES = REQUIRED_ONNX_ROLES | OPTIONAL_ONNX_ROLES | STATIC_ROLES
_ARTIFACT_ORDER = (
    "bundle_metadata",
    "tokenizer",
    "bos_conditioning",
    "flow_lm_main",
    "flow_lm_flow",
    "mimi_decoder",
    "text_conditioner",
)


class CatalogError(ValueError):
    """Raised when upstream or normalized catalog data is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CatalogError(message)


def _safe_name(value: Any, label: str) -> None:
    if not isinstance(value, str) or not value:
        raise CatalogError(f"{label}: must be a non-empty string")
    _require("/" not in value and "\\" not in value, f"{label}: path separators are forbidden")
    _require(value not in {".", ".."}, f"{label}: dot segments are forbidden")
    _require(not any(char.isspace() for char in value), f"{label}: whitespace is forbidden")
    _require(_SAFE_NAME_RE.fullmatch(value) is not None, f"{label}: unsafe name")


def _safe_relative_path(value: Any, label: str) -> str:
    _require(isinstance(value, str) and bool(value), f"{label}: path is required")
    _require(not value.startswith("/"), f"{label}: absolute paths are forbidden")
    _require(
        "\\" not in value and all(part not in {"", ".", ".."} for part in value.split("/")),
        f"{label}: unsafe path",
    )
    _require(not re.match(r"^[A-Za-z]:", value), f"{label}: absolute paths are forbidden")
    return value


def _canonical_json(data: Any) -> bytes:
    return (
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def huggingface_resolve_url(repository: str, revision: str, path: str) -> str:
    repo = "/".join(urllib.parse.quote(part, safe="") for part in repository.split("/"))
    rev = urllib.parse.quote(revision, safe="")
    asset = urllib.parse.quote(path, safe="/")
    return f"https://huggingface.co/{repo}/resolve/{rev}/{asset}?download=true"


def huggingface_api_url(repository: str, revision: str) -> str:
    repo = "/".join(urllib.parse.quote(part, safe="") for part in repository.split("/"))
    rev = urllib.parse.quote(revision, safe="")
    return f"https://huggingface.co/api/models/{repo}/revision/{rev}"


def _read_url(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()
    except (OSError, urllib.error.URLError) as exc:
        raise CatalogError(f"Unable to fetch {url}") from exc


def resolve_revision(repository: str, revision: str = DEFAULT_REVISION) -> str:
    """Resolve a Hub branch or tag to an exact lowercase commit SHA."""
    payload = _read_url(huggingface_api_url(repository, revision))
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CatalogError("Hugging Face repository metadata is not valid UTF-8 JSON") from exc
    resolved = data.get("sha") if isinstance(data, dict) else None
    if not isinstance(resolved, str) or _SHA_RE.fullmatch(resolved.lower()) is None:
        raise CatalogError("Unable to resolve an exact 40-character commit SHA")
    return resolved.lower()


def _fetch_bundle_json(
    repository: str, revision: str, bundle_path: str
) -> tuple[dict[str, Any], str]:
    """Fetch a single bundle.json and return data plus its SHA-256."""
    url = huggingface_resolve_url(repository, revision, bundle_path)
    payload = _read_url(url)
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CatalogError(f"Bundle {bundle_path} is not valid UTF-8 JSON") from exc
    _require(isinstance(data, dict), f"Bundle {bundle_path} must be a JSON object")
    return data, hashlib.sha256(payload).hexdigest()


def _tree_url(repository: str, revision: str) -> str:
    repo = "/".join(urllib.parse.quote(part, safe="") for part in repository.split("/"))
    rev = urllib.parse.quote(revision, safe="")
    return f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true&expand=true"


def _repository_tree(repository: str, revision: str) -> list[dict[str, Any]]:
    url = _tree_url(repository, revision)
    entries: list[dict[str, Any]] = []
    while url:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read()
                next_link = response.headers.get("Link")
        except (OSError, urllib.error.URLError) as exc:
            raise CatalogError(f"Unable to fetch repository tree for {revision}") from exc
        try:
            tree = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CatalogError("Unable to parse repository tree") from exc
        _require(isinstance(tree, list), "Repository tree must be a list")
        entries.extend(item for item in tree if isinstance(item, dict))
        match = re.search(r"<([^>]+)>;\s*rel=\"next\"", next_link or "")
        url = match.group(1) if match else ""
    return entries


def _authenticated_repository_tree(repository: str, revision: str) -> list[dict[str, Any]]:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise CatalogError("Pocket voice-state metadata requires onnxvoice[pocket]") from exc

    try:
        files = HfApi().list_repo_tree(
            repo_id=repository,
            revision=revision,
            recursive=True,
            expand=True,
        )
        entries: list[dict[str, Any]] = []
        for file in files:
            item: dict[str, Any] = {"path": file.path}
            size = getattr(file, "size", None)
            if isinstance(size, int):
                item["size"] = size
            lfs = getattr(file, "lfs", None)
            sha256 = getattr(lfs, "sha256", None)
            if isinstance(sha256, str) and _SHA256_RE.fullmatch(sha256):
                item["lfs"] = {"oid": sha256, "size": getattr(lfs, "size", size)}
            entries.append(item)
    except Exception as exc:
        raise CatalogError(
            f"Unable to fetch authenticated repository tree for {repository}@{revision}"
        ) from exc
    return entries


def _list_bundle_paths(repository: str, revision: str) -> list[str]:
    """List all bundle.json paths in the repository at the exact revision."""
    bundle_paths = [
        item["path"]
        for item in _repository_tree(repository, revision)
        if isinstance(item.get("path"), str)
        and item["path"].startswith("onnx/")
        and item["path"].endswith("/bundle.json")
    ]
    return sorted(bundle_paths)


def _file_integrity(
    repository: str,
    revision: str,
    path: str,
    metadata: dict[str, Any],
    known_sha256: str | None = None,
) -> tuple[int, str]:
    """Return positive size and SHA-256 for one pinned repository-tree item."""
    payload: bytes | None = None
    size = metadata.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        payload = _read_url(huggingface_resolve_url(repository, revision, path))
        size = len(payload)
    _require(
        isinstance(size, int) and not isinstance(size, bool) and size > 0,
        f"{path}: upstream metadata has no positive size",
    )
    assert isinstance(size, int)
    sha256 = known_sha256 or (metadata.get("lfs") or {}).get("oid")
    if not isinstance(sha256, str) or _SHA256_RE.fullmatch(sha256.lower()) is None:
        if payload is None:
            payload = _read_url(huggingface_resolve_url(repository, revision, path))
        sha256 = hashlib.sha256(payload).hexdigest()
    _require(
        _SHA256_RE.fullmatch(sha256.lower()) is not None, f"{path}: unable to determine SHA-256"
    )
    return size, sha256.lower()


def _discover_artifacts(
    repository: str,
    revision: str,
    bundle_id: str,
    bundle_data: dict[str, Any],
    bundle_sha256: str,
    tree: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Derive stable role/quality entries from one upstream bundle directory."""
    base = f"onnx/{bundle_id}/"
    files = {
        item["path"]: item
        for item in tree
        if isinstance(item.get("path"), str) and item["path"].startswith(base)
    }
    static_files = {
        "bundle_metadata": "bundle.json",
        "tokenizer": str(bundle_data.get("tokenizer_file") or "tokenizer.model"),
        "bos_conditioning": str(bundle_data.get("bos_before_voice_file") or "bos_before_voice.npy"),
    }
    artifacts: dict[str, dict[str, Any]] = {}
    for role, filename in static_files.items():
        path = f"{base}{filename}"
        _require(path in files, f"{bundle_id}: missing upstream artifact {path}")
        size, sha256 = _file_integrity(
            repository,
            revision,
            path,
            files[path],
            bundle_sha256 if role == "bundle_metadata" else None,
        )
        artifacts[role] = {
            "role": role,
            "filename": filename,
            "path": path,
            "format": _infer_format(filename, None),
            "size": size,
            "sha256": sha256,
        }
    onnx_pattern = re.compile(
        r"^(flow_lm_main|flow_lm_flow|mimi_decoder|mimi_encoder|text_conditioner)(?:_(int8))?\.onnx$"
    )
    for path, metadata in sorted(files.items()):
        filename = path.removeprefix(base)
        match = onnx_pattern.fullmatch(filename)
        if match is None:
            _require(
                filename in static_files.values(),
                f"{bundle_id}: unsupported upstream bundle artifact {filename!r}",
            )
            continue
        role, quantized = match.groups()
        quality = "int8" if quantized else "fp32"
        key = f"{role}:{quality}"
        _require(key not in artifacts, f"{bundle_id}: duplicate graph variant {key}")
        size, sha256 = _file_integrity(repository, revision, path, metadata)
        artifacts[key] = {
            "role": role,
            "filename": filename,
            "path": path,
            "format": "onnx",
            "quality": quality,
            "size": size,
            "sha256": sha256,
        }
    return list(artifacts.values())


def _profiles_for_artifacts(
    artifacts: list[dict[str, Any]], bundle_id: str
) -> dict[str, dict[str, str]]:
    available: dict[str, set[str]] = {}
    for artifact in artifacts:
        role = artifact.get("role")
        quality = artifact.get("quality")
        if not isinstance(role, str) or role not in REQUIRED_ONNX_ROLES | OPTIONAL_ONNX_ROLES:
            continue
        _require(
            isinstance(quality, str) and quality in {"fp32", "int8"},
            f"{bundle_id}: invalid quality for {role!r}",
        )
        assert isinstance(quality, str)
        available.setdefault(role, set()).add(quality)

    roles = REQUIRED_ONNX_ROLES | (OPTIONAL_ONNX_ROLES & available.keys())
    profile: dict[str, str] = {}
    for role in sorted(roles):
        qualities = available.get(role, set())
        _require(bool(qualities), f"{bundle_id}: missing required graph role {role!r}")
        _require(
            len(qualities) == 1,
            f"{bundle_id}: ambiguous graph variants for {role!r}: {sorted(qualities)}",
        )
        profile[role] = next(iter(qualities))

    profile_qualities = set(profile.values())
    if profile.get("flow_lm_main") == "int8":
        profile_name = "int8"
    elif len(profile_qualities) == 1:
        profile_name = next(iter(profile_qualities))
    else:
        profile_name = "mixed"
    return {profile_name: profile}


def _discover_predefined_voice_states(
    bundle_id: str, names: list[str], tree: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if not names:
        return []
    revision = VOICE_STATE_REVISIONS.get(bundle_id)
    if revision is None:
        raise CatalogError(f"{bundle_id}: no pinned native voice-state source revision")
    by_path = {item["path"]: item for item in tree if isinstance(item.get("path"), str)}
    states: list[dict[str, Any]] = []
    for name in names:
        _safe_name(name, f"{bundle_id} predefined voice name")
        path = f"languages/{bundle_id}/embeddings/{name}.safetensors"
        metadata = by_path.get(path)
        _require(isinstance(metadata, dict), f"{bundle_id}: missing pinned voice state {path}")
        assert isinstance(metadata, dict)
        lfs = metadata.get("lfs")
        _require(
            isinstance(lfs, dict)
            and isinstance(lfs.get("oid"), str)
            and _SHA256_RE.fullmatch(lfs["oid"]) is not None,
            f"{bundle_id}: authenticated LFS metadata is required for voice state {path}",
        )
        size, sha256 = _file_integrity(VOICE_STATE_REPOSITORY, revision, path, metadata)
        states.append(
            {
                "name": name,
                "compatible_bundle": bundle_id,
                "source": {
                    "provider": "huggingface",
                    "repository": VOICE_STATE_REPOSITORY,
                    "revision": revision,
                    "path": path,
                },
                "access": {
                    "gated": True,
                    "distributable": False,
                    "license": "cc-by-4.0",
                },
                "format": "safetensors",
                "size": size,
                "sha256": sha256,
                "url": None,
                "resolver": "huggingface_hub",
            }
        )
    return states


def _discover_kokoro_voice_states(
    bundle_ids: list[str],
    revision: str = KOKORO_VOICE_REVISION,
    resolved_revision: str | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Build provider-qualified Pocket states from one immutable public Hub snapshot."""
    _require(
        bool(bundle_ids) and set(bundle_ids) <= set(KOKORO_BUNDLES),
        "Unsupported Pocket bundle folders",
    )
    resolved_revision = (
        resolved_revision or resolve_revision(KOKORO_VOICE_REPOSITORY, revision)
    ).lower()
    _require(
        _SHA_RE.fullmatch(resolved_revision) is not None,
        "Kokoro revision must be a 40-character SHA",
    )
    tree = _repository_tree(KOKORO_VOICE_REPOSITORY, resolved_revision)
    by_path = {item["path"]: item for item in tree if isinstance(item.get("path"), str)}
    voice_names_by_bundle: dict[str, set[str]] = {}
    states_by_bundle: dict[str, list[dict[str, Any]]] = {}
    for bundle_id in sorted(bundle_ids):
        prefix = f"{bundle_id}/"
        candidates = [
            (path, metadata)
            for path, metadata in by_path.items()
            if path.startswith(prefix) and path.endswith(".safetensors")
        ]
        names: set[str] = set()
        states: list[dict[str, Any]] = []
        for path, metadata in candidates:
            parts = path.split("/")
            _require(len(parts) == 2, f"{bundle_id}: unexpected nested Pocket state path {path!r}")
            _require(
                isinstance(metadata, dict) and metadata.get("type", "file") == "file",
                f"{bundle_id}: expected a regular state file at {path!r}",
            )
            name = Path(path).stem
            _safe_name(name, f"{bundle_id} Kokoro voice id")
            _require(name not in names, f"{bundle_id}: duplicate Kokoro voice id {name!r}")
            lfs = metadata.get("lfs")
            if not isinstance(lfs, dict):
                raise CatalogError(f"{path}: upstream SHA-256 metadata is required")
            size, sha256 = _file_integrity(
                KOKORO_VOICE_REPOSITORY,
                resolved_revision,
                path,
                metadata,
                lfs.get("oid"),
            )
            provider_id = f"kokoro:{name}"
            _require(
                _KOKORO_PROVIDER_ID_RE.fullmatch(provider_id) is not None,
                f"{bundle_id}: invalid Kokoro provider id {provider_id!r}",
            )
            states.append(
                {
                    "id": provider_id,
                    "name": name,
                    "display_name": name,
                    "compatible_bundle": bundle_id,
                    "representation": "pocket-flow-lm-state",
                    "source": {
                        "provider": "huggingface",
                        "repository": KOKORO_VOICE_REPOSITORY,
                        "revision": resolved_revision,
                        "path": path,
                    },
                    "access": {
                        "gated": False,
                        "distribution": "download-from-source",
                        "state_license": KOKORO_STATE_LICENSE,
                        "voicepack_license": KOKORO_VOICEPACK_LICENSE,
                        "additional_license": "cc-by-4.0" if name == "ff_siwis" else None,
                    },
                    "format": "safetensors",
                    "size": size,
                    "sha256": sha256,
                    "url": huggingface_resolve_url(
                        KOKORO_VOICE_REPOSITORY, resolved_revision, path
                    ),
                    "resolver": "huggingface_hub",
                }
            )
            names.add(name)
        _require(bool(names), f"{bundle_id}: Kokoro state snapshot is empty")
        voice_names_by_bundle[bundle_id] = names
        states_by_bundle[bundle_id] = sorted(states, key=lambda state: state["id"])
    expected_names = voice_names_by_bundle[bundle_ids[0]]
    for bundle_id, names in voice_names_by_bundle.items():
        _require(
            names == expected_names,
            f"{bundle_id}: Kokoro voice inventory differs from the other model folders",
        )
    source = {
        "provider": "huggingface",
        "repository": KOKORO_VOICE_REPOSITORY,
        "requested_revision": revision,
        "revision": resolved_revision,
        "license": KOKORO_STATE_LICENSE,
        "voicepack_license": KOKORO_VOICEPACK_LICENSE,
        "voice_count": len(expected_names),
        "bundle_count": len(bundle_ids),
        "artifact_count": len(expected_names) * len(bundle_ids),
    }
    return source, states_by_bundle


def _extract_bundle_id(bundle_path: str) -> str:
    parts = bundle_path.split("/")
    _require(
        len(parts) == 3 and parts[0] == "onnx" and parts[2] == "bundle.json",
        f"Invalid bundle path: {bundle_path}",
    )
    return parts[1]


_LANGUAGE_CODES = {
    "english": "en",
    "dutch": "nl",
    "french": "fr",
    "german": "de",
    "italian": "it",
    "portuguese": "pt",
    "spanish": "es",
}


def _normalize_bundle_metadata(bundle_id: str, bundle_data: dict[str, Any]) -> dict[str, Any]:
    """Add stable consumer metadata absent from the upstream bundle manifest."""
    data = dict(bundle_data)
    language_name = bundle_id.split("_", 1)[0]
    language = _LANGUAGE_CODES.get(language_name, language_name)
    data["language"] = language
    if not data.get("aliases"):
        if bundle_id == "english_2026-10":
            data["aliases"] = ["english", "en", "english_2026_10"]
        elif bundle_id == "french_24l":
            data["aliases"] = ["french", "fr"]
        elif bundle_id.endswith("_24l"):
            data["aliases"] = [f"{language}_24l"]
        elif language_name in _LANGUAGE_CODES:
            data["aliases"] = [language, f"{language_name}_6l"]
        else:
            data["aliases"] = [f"{language_name}_6l"]
    data["predefined_voice_names"] = list(data.get("predefined_voices") or [])
    metadata = dict(data.get("metadata") or {})
    for key in ("conditioning_dim", "frame_rate", "latent_dim", "samples_per_frame"):
        if key in data:
            metadata[key] = data[key]
    metadata.setdefault("predefined_voice_states_bundled", False)
    metadata.setdefault("supports_voice_cloning", False)
    metadata.setdefault("upstream_bundle_dir", f"onnx/{bundle_id}")
    data["metadata"] = metadata
    return data


def _validate_artifact_role(role: str, bundle_id: str) -> None:
    _require(role in VALID_ROLES, f"{bundle_id}: unknown artifact role {role!r}")


def _infer_format(filename: str, value: Any) -> str:
    if isinstance(value, str) and value:
        return value
    suffix = Path(filename).suffix.lower().lstrip(".")
    return suffix or "binary"


def _build_artifact(
    *,
    role: str,
    filename: str,
    repository: str,
    revision: str,
    upstream_path: str,
    format: str | None = None,
    size: int | None = None,
    sha256: str | None = None,
    quality: str | None = None,
) -> dict[str, Any]:
    """Build a normalized artifact entry with an explicit public shape."""
    _safe_name(filename, f"artifact {role} filename")
    _safe_relative_path(upstream_path, f"artifact {role} path")
    if size is not None:
        _require(
            isinstance(size, int) and not isinstance(size, bool) and size > 0,
            f"artifact {role}: invalid size",
        )
    if sha256 is not None:
        _require(
            isinstance(sha256, str) and _SHA256_RE.fullmatch(sha256.lower()) is not None,
            f"artifact {role}: invalid sha256",
        )
        sha256 = sha256.lower()
    return {
        "role": role,
        "quality": quality,
        "format": _infer_format(filename, format),
        "filename": filename,
        "path": upstream_path,
        "url": huggingface_resolve_url(repository, revision, upstream_path),
        "size": size,
        "sha256": sha256,
    }


def _normalize_voice_states(bundle_id: str, raw: Any) -> list[dict[str, Any]]:
    """Normalize explicitly declared predefined voice-state assets."""
    if raw in (None, []):
        return []
    _require(isinstance(raw, list), f"{bundle_id}: voice_states must be a list")
    normalized: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, value in enumerate(raw):
        _require(
            isinstance(value, dict),
            f"{bundle_id}: voice state {index} must be an object",
        )
        name = value.get("name")
        _safe_name(name, f"{bundle_id} voice state name")
        assert isinstance(name, str)
        _require(name not in names, f"{bundle_id}: duplicate voice state {name!r}")
        names.add(name)
        _require(
            value.get("compatible_bundle") == bundle_id,
            f"{bundle_id}/{name}: compatible_bundle must be {bundle_id!r}",
        )
        source = value.get("source")
        _require(isinstance(source, dict), f"{bundle_id}/{name}: source must be an object")
        _require(
            set(source) == {"provider", "repository", "revision", "path"},
            f"{bundle_id}/{name}: source has unexpected fields",
        )
        _require(
            source.get("provider") == "huggingface",
            f"{bundle_id}/{name}: source provider must be huggingface",
        )
        source_repository = source.get("repository")
        _require(
            isinstance(source_repository, str)
            and re.fullmatch(r"[^/\\\s]+/[^/\\\s]+", source_repository) is not None,
            f"{bundle_id}/{name}: invalid source repository",
        )
        source_revision = source.get("revision")
        _require(
            isinstance(source_revision, str) and _SHA_RE.fullmatch(source_revision) is not None,
            f"{bundle_id}/{name}: source revision must be a 40-character SHA",
        )
        source_path = _safe_relative_path(source.get("path"), f"{bundle_id}/{name}: source path")
        access = value.get("access")
        _require(isinstance(access, dict), f"{bundle_id}/{name}: access must be an object")
        _require(
            isinstance(access.get("gated"), bool),
            f"{bundle_id}/{name}: access.gated must be boolean",
        )
        _require(
            isinstance(access.get("distributable"), bool),
            f"{bundle_id}/{name}: access.distributable must be boolean",
        )
        _require(
            isinstance(access.get("license"), str) and bool(access["license"]),
            f"{bundle_id}/{name}: access.license is required",
        )
        format_name = value.get("format")
        _require(
            format_name == "safetensors",
            f"{bundle_id}/{name}: format must be safetensors",
        )
        size = value.get("size")
        _require(
            isinstance(size, int) and not isinstance(size, bool) and size > 0,
            f"{bundle_id}/{name}: size must be positive",
        )
        sha256 = value.get("sha256")
        _require(
            isinstance(sha256, str) and _SHA256_RE.fullmatch(sha256.lower()) is not None,
            f"{bundle_id}/{name}: sha256 must be 64-character hex",
        )
        url = value.get("url")
        if url is not None:
            _require(
                isinstance(url, str)
                and url
                == huggingface_resolve_url(
                    str(source_repository), str(source_revision), source_path
                ),
                f"{bundle_id}/{name}: url is not pinned to source",
            )
        resolver = value.get("resolver")
        if resolver is not None:
            _require(
                isinstance(resolver, str) and bool(resolver),
                f"{bundle_id}/{name}: resolver must be a non-empty string",
            )
        if access["distributable"]:
            _require(
                isinstance(url, str),
                f"{bundle_id}/{name}: distributable state requires a pinned url",
            )
        else:
            _require(
                isinstance(url, str) or isinstance(resolver, str),
                f"{bundle_id}/{name}: gated state requires a pinned resolver or url",
            )
        normalized.append(
            {
                "name": name,
                "compatible_bundle": bundle_id,
                "source": dict(source),
                "access": dict(access),
                "format": format_name,
                "size": size,
                "sha256": sha256.lower(),
                "url": url,
                "resolver": resolver,
            }
        )
    return normalized


def _normalize_kokoro_voice_states(bundle_id: str, raw: Any) -> list[dict[str, Any]]:
    if raw in (None, []):
        return []
    _require(isinstance(raw, list), f"{bundle_id}: kokoro_voice_states must be a list")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, value in enumerate(raw):
        _require(isinstance(value, dict), f"{bundle_id}: Kokoro state {index} must be an object")
        name = value.get("name")
        _safe_name(name, f"{bundle_id} Kokoro voice name")
        assert isinstance(name, str)
        provider_id = value.get("id")
        _require(
            provider_id == f"kokoro:{name}"
            and _KOKORO_PROVIDER_ID_RE.fullmatch(provider_id) is not None,
            f"{bundle_id}/{name}: invalid provider-qualified Kokoro id",
        )
        _require(provider_id not in seen, f"{bundle_id}: duplicate Kokoro voice id {provider_id!r}")
        _require(
            value.get("display_name") == name,
            f"{bundle_id}/{name}: display name must match source id",
        )
        _require(
            value.get("compatible_bundle") == bundle_id,
            f"{bundle_id}/{name}: compatible_bundle does not match bundle",
        )
        _require(
            value.get("representation") == "pocket-flow-lm-state",
            f"{bundle_id}/{name}: unsupported Pocket voice representation",
        )
        source = value.get("source")
        _require(isinstance(source, dict), f"{bundle_id}/{name}: source must be an object")
        expected_path = f"{bundle_id}/{name}.safetensors"
        _require(
            set(source) == {"provider", "repository", "revision", "path"}
            and source.get("provider") == "huggingface"
            and source.get("repository") == KOKORO_VOICE_REPOSITORY
            and isinstance(source.get("revision"), str)
            and _SHA_RE.fullmatch(source["revision"]) is not None
            and source.get("path") == expected_path,
            f"{bundle_id}/{name}: source is not a pinned Kokoro state path",
        )
        access = value.get("access")
        _require(
            isinstance(access, dict)
            and access.get("gated") is False
            and access.get("distribution") == "download-from-source"
            and access.get("state_license") == KOKORO_STATE_LICENSE
            and access.get("voicepack_license") == KOKORO_VOICEPACK_LICENSE
            and access.get("additional_license") == ("cc-by-4.0" if name == "ff_siwis" else None),
            f"{bundle_id}/{name}: invalid access or license metadata",
        )
        _require(
            value.get("format") == "safetensors", f"{bundle_id}/{name}: format must be safetensors"
        )
        size = value.get("size")
        _require(
            isinstance(size, int) and not isinstance(size, bool) and size > 0,
            f"{bundle_id}/{name}: size must be positive",
        )
        sha256 = value.get("sha256")
        _require(
            isinstance(sha256, str) and _SHA256_RE.fullmatch(sha256) is not None,
            f"{bundle_id}/{name}: invalid sha256",
        )
        expected_url = huggingface_resolve_url(
            KOKORO_VOICE_REPOSITORY, source["revision"], expected_path
        )
        _require(
            value.get("url") == expected_url, f"{bundle_id}/{name}: URL is not pinned to source"
        )
        _require(
            value.get("resolver") == "huggingface_hub", f"{bundle_id}/{name}: invalid resolver"
        )
        normalized.append(dict(value))
        seen.add(provider_id)
    _require(bool(normalized), f"{bundle_id}: Kokoro voice snapshot must not be empty")
    _require(
        [entry["id"] for entry in normalized] == sorted(entry["id"] for entry in normalized),
        f"{bundle_id}: Kokoro voices must be sorted by stable id",
    )
    return normalized


def _normalize_voice_detail_tag(value: Any, field: str, bundle_id: str) -> str:
    if value is None or value == "":
        return ""
    _require(isinstance(value, str), f"{bundle_id}: voice detail {field} must be a string")
    normalized = normalize_language_tag(value)
    parts = normalized.split("-")
    _require(
        bool(normalized)
        and parts[0].isalpha()
        and all(part and not any(char.isspace() for char in part) for part in parts),
        f"{bundle_id}: invalid voice detail {field}",
    )
    return normalized


def _normalize_voice_details(
    bundle_id: str, raw: Any, declared_names: set[str]
) -> list[dict[str, str]]:
    if raw is None:
        return []
    _require(isinstance(raw, list), f"{bundle_id}: voice_details must be a list")
    normalized: list[dict[str, str]] = []
    seen: set[str] = set()
    allowed = {"id", "language", "locale", "language_label", "gender"}
    for index, value in enumerate(raw):
        _require(
            isinstance(value, dict),
            f"{bundle_id}: voice detail {index} must be an object",
        )
        _require(
            not (set(value) - allowed),
            f"{bundle_id}: voice detail {index} has unexpected fields",
        )
        voice_id = value.get("id")
        _safe_name(voice_id, f"{bundle_id} voice detail id")
        assert isinstance(voice_id, str)
        _require(
            voice_id in declared_names,
            f"{bundle_id}: voice detail references unknown voice {voice_id!r}",
        )
        _require(voice_id not in seen, f"{bundle_id}: duplicate voice detail {voice_id!r}")
        seen.add(voice_id)

        language_tag = _normalize_voice_detail_tag(value.get("language"), "language", bundle_id)
        locale = _normalize_voice_detail_tag(value.get("locale"), "locale", bundle_id)
        _require(
            not language_tag or not locale or language_base(language_tag) == language_base(locale),
            f"{bundle_id}/{voice_id}: language and locale do not agree",
        )
        locale = locale or language_tag
        language = language_base(locale) if locale else ""

        label = value.get("language_label")
        label = "" if not isinstance(label, str) else label.strip()
        if not label or (len(label) == 2 and label.isalpha() and label.isupper()):
            label = locale or language or "unknown"
        gender = value.get("gender", "unknown")
        _require(
            isinstance(gender, str) and gender in VALID_GENDERS,
            f"{bundle_id}/{voice_id}: invalid gender",
        )
        normalized.append(
            {
                "id": voice_id,
                "language": language,
                "locale": locale,
                "language_label": label,
                "gender": gender,
            }
        )
    return normalized


def _artifact_entries(raw: Any) -> list[tuple[str, Any]]:
    if isinstance(raw, dict):
        return list(raw.items())
    if isinstance(raw, list):
        result: list[tuple[str, Any]] = []
        for entry in raw:
            _require(isinstance(entry, dict), "Artifact list entries must be objects")
            result.append((str(entry.get("role") or ""), entry))
        return result
    raise CatalogError("artifacts must be a mapping or list")


def _parse_bundle_entry(
    bundle_id: str,
    bundle_data: dict[str, Any],
    repository: str,
    revision: str,
    tree: list[dict[str, Any]],
) -> dict[str, Any]:
    """Parse a single upstream bundle.json into a normalized catalog entry."""
    _require(isinstance(bundle_data, dict), f"{bundle_id}: bundle must be a JSON object")
    tree_by_path = {item["path"]: item for item in tree if isinstance(item.get("path"), str)}
    language = bundle_data.get("language")
    _require(isinstance(language, str) and bool(language), f"{bundle_id}: invalid language")
    sample_rate = bundle_data.get("sample_rate")
    _require(isinstance(sample_rate, int) and sample_rate > 0, f"{bundle_id}: invalid sample_rate")
    layers = bundle_data.get("layers")
    if not isinstance(layers, int):
        manifest = bundle_data.get("flow_lm_state_manifest") or []
        layer_numbers = [
            int(match.group(1))
            for item in manifest
            if isinstance(item, dict)
            for match in [re.search(r"transformer\.layers\.(\d+)", str(item.get("module")))]
            if match is not None
        ]
        layers = max(layer_numbers, default=-1) + 1
    _require(isinstance(layers, int) and layers > 0, f"{bundle_id}: invalid layers")
    bundle_schema = bundle_data.get("schema_version")
    _require(
        isinstance(bundle_schema, int) and bundle_schema > 0, f"{bundle_id}: invalid schema_version"
    )

    aliases = bundle_data.get("aliases") or []
    _require(
        isinstance(aliases, list) and all(isinstance(alias, str) for alias in aliases),
        f"{bundle_id}: aliases must be strings",
    )
    for alias in aliases:
        _safe_name(alias, f"{bundle_id} alias")
    profiles = bundle_data.get("profiles") or {}
    _require(isinstance(profiles, dict), f"{bundle_id}: profiles must be a dict")
    artifacts: list[dict[str, Any]] = []
    seen_role_quality: set[tuple[str, str | None]] = set()

    for role, artifact_info in _artifact_entries(bundle_data.get("artifacts") or {}):
        _validate_artifact_role(role, bundle_id)
        if isinstance(artifact_info, dict):
            filename = artifact_info.get("filename")
            raw_path = artifact_info.get("path")
            quality = artifact_info.get("quality")
            format = artifact_info.get("format")
            size = artifact_info.get("size")
            sha256 = artifact_info.get("sha256")
        elif isinstance(artifact_info, str):
            filename = artifact_info
            raw_path = None
            quality = None
            format = None
            size = None
            sha256 = None
        else:
            raise CatalogError(f"{bundle_id}: invalid artifact info for {role!r}")
        if not isinstance(filename, str) or not filename:
            if isinstance(raw_path, str) and raw_path:
                filename = Path(raw_path).name
            else:
                raise CatalogError(f"{bundle_id}: invalid filename for {role!r}")
        upstream_path = raw_path or f"onnx/{bundle_id}/{filename}"
        tree_metadata = tree_by_path.get(upstream_path)
        _require(
            isinstance(tree_metadata, dict),
            f"{bundle_id}/{role}: artifact path is not present in pinned tree: {upstream_path}",
        )
        assert isinstance(tree_metadata, dict)
        size, sha256 = _file_integrity(
            repository,
            revision,
            upstream_path,
            tree_metadata,
        )
        role_quality = (role, quality)
        _require(
            role_quality not in seen_role_quality,
            f"{bundle_id}: duplicate (role, quality) pair: {role_quality}",
        )
        seen_role_quality.add(role_quality)
        artifacts.append(
            _build_artifact(
                role=role,
                filename=filename,
                repository=repository,
                revision=revision,
                upstream_path=upstream_path,
                format=format,
                size=size,
                sha256=sha256,
                quality=quality,
            )
        )

    for role in STATIC_ROLES:
        _require(
            sum(artifact["role"] == role for artifact in artifacts) == 1,
            f"{bundle_id}: missing or duplicate static role {role!r}",
        )
    graph_roles = {role for role, _quality in seen_role_quality}
    for role in REQUIRED_ONNX_ROLES:
        _require(role in graph_roles, f"{bundle_id}: no quality variant for role {role!r}")
    _require(bool(profiles), f"{bundle_id}: profiles must not be empty")
    expected_profile_roles = REQUIRED_ONNX_ROLES | (OPTIONAL_ONNX_ROLES & graph_roles)
    for profile_name, profile_roles in profiles.items():
        _safe_name(profile_name, f"{bundle_id} profile")
        _require(
            isinstance(profile_roles, dict), f"{bundle_id}: profile {profile_name!r} must be a dict"
        )
        _require(
            set(profile_roles) == expected_profile_roles,
            f"{bundle_id}: profile {profile_name!r} must select exactly the available graph roles",
        )
        for role, quality in profile_roles.items():
            _require(
                quality in {"fp32", "int8"},
                f"{bundle_id}: profile {profile_name!r} has invalid quality {quality!r}",
            )
            _require(
                (role, quality) in seen_role_quality,
                f"{bundle_id}: profile {profile_name!r} references missing ({role!r}, {quality!r})",
            )
    voice_states = _normalize_voice_states(bundle_id, bundle_data.get("voice_states"))
    kokoro_voice_states = _normalize_kokoro_voice_states(
        bundle_id, bundle_data.get("kokoro_voice_states")
    )
    raw_predefined_names = bundle_data.get("predefined_voice_names") or []
    _require(
        isinstance(raw_predefined_names, list),
        f"{bundle_id}: predefined_voice_names must be a list",
    )
    predefined_voice_names: list[str] = []
    for name in raw_predefined_names:
        _safe_name(name, f"{bundle_id} predefined voice name")
        assert isinstance(name, str)
        _require(
            name not in predefined_voice_names,
            f"{bundle_id}: duplicate predefined voice {name!r}",
        )
        predefined_voice_names.append(name)
    declared_voice_names = {state["name"] for state in voice_states} | set(predefined_voice_names)
    voice_details = _normalize_voice_details(
        bundle_id, bundle_data.get("voice_details"), declared_voice_names
    )
    entry: dict[str, Any] = {
        "id": bundle_id,
        "aliases": aliases,
        "sample_rate": sample_rate,
        "language": language,
        "layers": layers,
        "bundle_schema": bundle_schema,
        "profiles": profiles,
        "artifacts": sorted(
            artifacts,
            key=lambda artifact: (
                _ARTIFACT_ORDER.index(artifact["role"]),
                artifact["quality"] or "",
            ),
        ),
        "predefined_voice_names": predefined_voice_names,
        "metadata": bundle_data.get("metadata") or {},
    }
    if voice_states:
        entry["voice_states"] = voice_states
    if kokoro_voice_states:
        entry["kokoro_voice_states"] = kokoro_voice_states
    if "voice_details" in bundle_data:
        entry["voice_details"] = voice_details
    for key in (
        "max_token_per_chunk",
        "model_recommended_frames_after_eos",
        "remove_semicolons",
        "pad_with_spaces_for_short_inputs",
    ):
        if key in bundle_data:
            entry[key] = bundle_data[key]
    return entry


def build_catalog(
    *,
    repository: str = DEFAULT_REPOSITORY,
    revision: str = DEFAULT_REVISION,
    resolved_revision: str | None = None,
    kokoro_revision: str = KOKORO_VOICE_REVISION,
    resolved_kokoro_revision: str | None = None,
) -> dict[str, Any]:
    _require(
        repository == DEFAULT_REPOSITORY,
        f"Pocket v2 catalog source must be {DEFAULT_REPOSITORY!r}",
    )
    actual_revision = (resolved_revision or resolve_revision(repository, revision)).lower()
    _require(
        _SHA_RE.fullmatch(actual_revision) is not None,
        "resolved_revision must be a 40-character SHA",
    )
    bundle_paths = _list_bundle_paths(repository, actual_revision)
    _require(len(bundle_paths) > 0, "No bundles found in repository")
    bundles: dict[str, dict[str, Any]] = {}
    kokoro_source, kokoro_states_by_bundle = _discover_kokoro_voice_states(
        [_extract_bundle_id(path) for path in bundle_paths],
        revision=kokoro_revision,
        resolved_revision=resolved_kokoro_revision,
    )
    tree: list[dict[str, Any]] | None = None
    voice_trees: dict[str, list[dict[str, Any]]] = {}
    for bundle_path in bundle_paths:
        bundle_id = _extract_bundle_id(bundle_path)
        _safe_name(bundle_id, "bundle id")
        bundle_data, bundle_sha256 = _fetch_bundle_json(repository, actual_revision, bundle_path)
        bundle_data = _normalize_bundle_metadata(bundle_id, bundle_data)
        if tree is None:
            tree = _repository_tree(repository, actual_revision)
        if not bundle_data.get("artifacts"):
            discovered = _discover_artifacts(
                repository, actual_revision, bundle_id, bundle_data, bundle_sha256, tree
            )
            bundle_data = dict(bundle_data)
            bundle_data["artifacts"] = discovered
            bundle_data["profiles"] = _profiles_for_artifacts(discovered, bundle_id)

        names = bundle_data.get("predefined_voice_names") or []
        voice_revision = VOICE_STATE_REVISIONS.get(bundle_id)
        if names:
            if voice_revision is None:
                raise CatalogError(f"{bundle_id}: no pinned native voice-state source")
            if voice_revision not in voice_trees:
                voice_trees[voice_revision] = _authenticated_repository_tree(
                    VOICE_STATE_REPOSITORY, voice_revision
                )
            bundle_data = dict(bundle_data)
            bundle_data["voice_states"] = _discover_predefined_voice_states(
                bundle_id, names, voice_trees[voice_revision]
            )

        bundle_data = dict(bundle_data)
        bundle_data["kokoro_voice_states"] = kokoro_states_by_bundle[bundle_id]
        metadata = dict(bundle_data.get("metadata") or {})
        metadata["supports_voice_cloning"] = False
        metadata.setdefault("predefined_voice_states_bundled", False)
        bundle_data["metadata"] = metadata
        bundles[bundle_id] = _parse_bundle_entry(
            bundle_id=bundle_id,
            bundle_data=bundle_data,
            repository=repository,
            revision=actual_revision,
            tree=tree,
        )
    sorted_bundles = {bundle_id: bundles[bundle_id] for bundle_id in sorted(bundles)}
    catalog = {
        "schema": 2,
        "kind": "pocket-onnx-bundle-catalog",
        "source": {
            "provider": "huggingface",
            "repository": repository,
            "requested_revision": revision,
            "revision": actual_revision,
            "bundle_root": "onnx",
            "bundle_count": len(sorted_bundles),
            "license": "cc-by-4.0",
            "snapshot_note": (
                "Kyutai's CC BY 4.0 model use restrictions apply. Native voice states are separate, "
                "gated, non-redistributable references pinned per bundle."
            ),
        },
        "bundles": sorted_bundles,
        "voice_sources": {"kokoro": kokoro_source},
    }
    verify_catalog(catalog)
    return catalog


def _verify_voice_states(bundle: dict[str, Any], bundle_id: str) -> None:
    raw = bundle.get("voice_states", [])
    normalized = _normalize_voice_states(bundle_id, raw)
    _require(
        raw == normalized,
        f"{bundle_id}: voice_states must use the normalized record shape",
    )


def _verify_voice_details(bundle: dict[str, Any], bundle_id: str) -> None:
    if "voice_details" not in bundle:
        return
    raw_states = bundle.get("voice_states", [])
    raw_predefined = bundle.get("predefined_voice_names", [])
    _require(isinstance(raw_states, list), f"{bundle_id}: voice_states must be a list")
    _require(
        isinstance(raw_predefined, list),
        f"{bundle_id}: predefined_voice_names must be a list",
    )
    state_names = {state["name"] for state in raw_states}
    predefined_names: set[str] = set()
    for name in raw_predefined:
        _safe_name(name, f"{bundle_id} predefined voice name")
        assert isinstance(name, str)
        _require(name not in predefined_names, f"{bundle_id}: duplicate predefined voice {name!r}")
        predefined_names.add(name)
    normalized = _normalize_voice_details(
        bundle_id, bundle.get("voice_details"), state_names | predefined_names
    )
    _require(
        bundle["voice_details"] == normalized,
        f"{bundle_id}: voice_details must use the normalized record shape",
    )


def _verify_artifact(
    artifact: dict[str, Any], bundle_id: str, repository: str, revision: str
) -> tuple[str, str | None]:
    required = {"role", "quality", "format", "filename", "path", "url", "size", "sha256"}
    _require(set(artifact) == required, f"{bundle_id}: artifact fields must be exactly {required}")
    role = artifact["role"]
    _require(role in VALID_ROLES, f"{bundle_id}: invalid role {role!r}")
    _safe_name(artifact["filename"], f"{bundle_id}/{role}: filename")
    path = _safe_relative_path(artifact["path"], f"{bundle_id}/{role}: path")
    _require(
        path.startswith(f"onnx/{bundle_id}/"),
        f"{bundle_id}/{role}: path is outside the bundle directory",
    )
    _require(
        Path(path).name == artifact["filename"],
        f"{bundle_id}/{role}: filename does not match path",
    )
    quality = artifact["quality"]
    if role in STATIC_ROLES:
        _require(quality is None, f"{bundle_id}/{role}: static artifacts cannot have quality")
    else:
        _require(quality in {"fp32", "int8"}, f"{bundle_id}/{role}: invalid quality")
    _require(
        isinstance(artifact["format"], str) and bool(artifact["format"]),
        f"{bundle_id}/{role}: invalid format",
    )
    url = artifact["url"]
    _require(
        isinstance(url, str) and url == huggingface_resolve_url(repository, revision, path),
        f"{bundle_id}/{role}: URL does not match repository/revision/path",
    )
    size = artifact["size"]
    _require(
        isinstance(size, int) and not isinstance(size, bool) and size > 0,
        f"{bundle_id}/{role}: invalid size",
    )
    sha256 = artifact["sha256"]
    _require(
        isinstance(sha256, str) and _SHA256_RE.fullmatch(sha256) is not None,
        f"{bundle_id}/{role}: invalid sha256",
    )
    return role, quality


def _verify_native_voice_states(bundle: dict[str, Any], bundle_id: str) -> None:
    names = bundle.get("predefined_voice_names", [])
    states = bundle.get("voice_states", [])
    _require(isinstance(names, list), f"{bundle_id}: predefined_voice_names must be a list")
    _require(isinstance(states, list), f"{bundle_id}: voice_states must be a list")
    _require(
        {state.get("name") for state in states if isinstance(state, dict)} == set(names),
        f"{bundle_id}: native voice states must match predefined_voice_names",
    )
    if names:
        expected_revision = VOICE_STATE_REVISIONS.get(bundle_id)
        _require(expected_revision is not None, f"{bundle_id}: no pinned native voice-state source")
        for state in states:
            source = state["source"]
            _require(
                source["repository"] == VOICE_STATE_REPOSITORY
                and source["revision"] == expected_revision
                and source["path"]
                == f"languages/{bundle_id}/embeddings/{state['name']}.safetensors",
                f"{bundle_id}/{state['name']}: voice state source is not the pinned native source",
            )


def _verify_kokoro_voice_states(
    bundle: dict[str, Any], bundle_id: str, source: dict[str, Any] | None
) -> list[str]:
    if source is None:
        _require(
            "kokoro_voice_states" not in bundle,
            f"{bundle_id}: schema 1 cannot contain Kokoro voices",
        )
        return []
    raw = bundle.get("kokoro_voice_states")
    normalized = _normalize_kokoro_voice_states(bundle_id, raw)
    _require(raw == normalized, f"{bundle_id}: Kokoro states must use the normalized record shape")
    _require(
        len(normalized) == source["voice_count"],
        f"{bundle_id}: Kokoro voice count does not match provider source",
    )
    for state in normalized:
        _require(
            state["source"]["revision"] == source["revision"],
            f"{bundle_id}/{state['name']}: Kokoro revision does not match provider source",
        )
    return [state["id"] for state in normalized]


def verify_catalog(catalog: Any) -> None:
    """Verify the canonical Pocket catalog contract."""
    _require(isinstance(catalog, dict), "Catalog must be an object")
    schema = catalog.get("schema")
    _require(schema in {1, 2}, "Catalog schema must be 1 or 2")
    expected_keys = {"schema", "kind", "source", "bundles"}
    if schema == 2:
        expected_keys.add("voice_sources")
    _require(set(catalog) == expected_keys, f"Catalog must have exactly {sorted(expected_keys)}")
    _require(
        catalog.get("kind") == "pocket-onnx-bundle-catalog",
        f"Unexpected catalog kind: {catalog.get('kind')!r}",
    )
    voice_source: dict[str, Any] | None = None
    if schema == 2:
        voice_sources = catalog.get("voice_sources")
        _require(
            isinstance(voice_sources, dict) and set(voice_sources) == {"kokoro"},
            "Schema 2 catalog must contain exactly the Kokoro voice source",
        )
        raw_voice_source = voice_sources["kokoro"]
        _require(isinstance(raw_voice_source, dict), "Kokoro voice source must be an object")
        voice_source = cast(dict[str, Any], raw_voice_source)
        required_voice_source = {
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
        _require(
            set(voice_source) == required_voice_source,
            f"Kokoro voice source must have exactly {required_voice_source}",
        )
        _require(
            voice_source.get("provider") == "huggingface", "Kokoro provider must be huggingface"
        )
        _require(
            voice_source.get("repository") == KOKORO_VOICE_REPOSITORY,
            "Kokoro source repository is invalid",
        )
        _require(
            isinstance(voice_source.get("requested_revision"), str)
            and bool(voice_source["requested_revision"]),
            "Kokoro requested revision is invalid",
        )
        _require(
            isinstance(voice_source.get("revision"), str)
            and _SHA_RE.fullmatch(voice_source["revision"]) is not None,
            "Kokoro source revision must be a 40-character SHA",
        )
        _require(
            voice_source.get("license") == KOKORO_STATE_LICENSE,
            "Kokoro state license must be CC BY 4.0",
        )
        _require(
            voice_source.get("voicepack_license") == KOKORO_VOICEPACK_LICENSE,
            "Kokoro voicepack license must be Apache-2.0",
        )
        for count_name in ("voice_count", "bundle_count", "artifact_count"):
            count = voice_source.get(count_name)
            _require(
                isinstance(count, int) and not isinstance(count, bool) and count > 0,
                f"Kokoro {count_name} must be positive",
            )

    source = catalog.get("source")
    _require(isinstance(source, dict), "Catalog source must be an object")
    source = cast(dict[str, Any], source)
    required_source = {
        "provider",
        "repository",
        "requested_revision",
        "revision",
        "bundle_root",
        "bundle_count",
        "license",
        "snapshot_note",
    }
    _require(set(source) == required_source, f"Catalog source must have exactly {required_source}")
    _require(source.get("provider") == "huggingface", "Catalog source provider must be huggingface")
    repository = source.get("repository")
    _require(
        isinstance(repository, str) and re.fullmatch(r"[^/\\ ]+/[^/\\ ]+", repository) is not None,
        "Invalid source repository",
    )
    assert isinstance(repository, str)
    _require(
        repository == DEFAULT_REPOSITORY,
        f"Pocket catalog source must be {DEFAULT_REPOSITORY!r}",
    )
    requested_revision = source.get("requested_revision")
    _require(
        isinstance(requested_revision, str) and bool(requested_revision),
        "Invalid requested revision",
    )
    revision = source.get("revision")
    _require(
        isinstance(revision, str) and _SHA_RE.fullmatch(revision) is not None,
        "Source revision must be a lowercase 40-character SHA",
    )
    assert isinstance(revision, str)
    _require(source.get("bundle_root") == "onnx", "Catalog bundle_root must be onnx")
    _require(
        isinstance(source.get("license"), str) and bool(source["license"]),
        "Catalog license is required",
    )
    _require(
        source.get("snapshot_note") is None or isinstance(source["snapshot_note"], str),
        "Invalid snapshot_note",
    )

    bundles = catalog.get("bundles")
    _require(isinstance(bundles, dict), "Catalog bundles must be a mapping")
    bundles = cast(dict[str, Any], bundles)
    bundle_count = source.get("bundle_count")
    _require(isinstance(bundle_count, int) and bundle_count > 0, "Invalid bundle count")
    _require(
        len(bundles) == bundle_count,
        f"Bundle count mismatch: expected {bundle_count}, got {len(bundles)}",
    )
    if voice_source is not None:
        _require(
            voice_source["bundle_count"] == len(bundles),
            "Kokoro bundle count does not match model catalog",
        )
        _require(
            voice_source["artifact_count"] == voice_source["voice_count"] * len(bundles),
            "Kokoro artifact count does not match voice and bundle counts",
        )
    _require(list(bundles) == sorted(bundles), "Catalog bundles must be sorted by id")

    kokoro_ids_by_bundle: dict[str, list[str]] = {}
    all_aliases: dict[str, str] = {}
    for map_id, raw_bundle in bundles.items():
        _require(isinstance(raw_bundle, dict), f"{map_id}: bundle must be an object")
        bundle = cast(dict[str, Any], raw_bundle)
        _verify_voice_states(bundle, map_id)
        _verify_native_voice_states(bundle, map_id)
        kokoro_ids_by_bundle[map_id] = _verify_kokoro_voice_states(bundle, map_id, voice_source)
        _verify_voice_details(bundle, map_id)
        for field in ("language", "layers", "bundle_schema", "profiles", "artifacts"):
            _require(field in bundle, f"{map_id}: missing required field {field!r}")
        _require(
            isinstance(bundle.get("language"), str) and bundle["language"],
            f"{map_id}: invalid language",
        )
        _require(
            isinstance(bundle.get("layers"), int) and bundle["layers"] > 0,
            f"{map_id}: invalid layers",
        )
        _require(
            isinstance(bundle.get("bundle_schema"), int) and bundle["bundle_schema"] > 0,
            f"{map_id}: invalid bundle_schema",
        )
        _require(
            bundle.get("id") == map_id,
            f"Bundle map key {map_id!r} does not match id {bundle.get('id')!r}",
        )
        _safe_name(map_id, f"bundle {map_id}")
        aliases = bundle.get("aliases", [])
        _require(
            isinstance(aliases, list) and all(isinstance(alias, str) for alias in aliases),
            f"{map_id}: aliases must be strings",
        )
        for alias in aliases:
            _safe_name(alias, f"{map_id} alias")
            _require(
                alias not in bundles,
                f"Alias {alias!r} conflicts with a bundle id",
            )
            _require(
                alias not in all_aliases or all_aliases[alias] == map_id,
                f"Alias {alias!r} is ambiguous",
            )
            all_aliases[alias] = map_id
        sample_rate = bundle.get("sample_rate")
        _require(isinstance(sample_rate, int) and sample_rate > 0, f"{map_id}: invalid sample_rate")
        artifacts = bundle.get("artifacts")
        _require(isinstance(artifacts, list), f"{map_id}: artifacts must be a list")
        artifacts = cast(list[Any], artifacts)
        seen_static: set[str] = set()
        seen_role_quality: set[tuple[str, str | None]] = set()
        for raw_artifact in artifacts:
            _require(isinstance(raw_artifact, dict), f"{map_id}: artifact must be an object")
            role, quality = _verify_artifact(
                cast(dict[str, Any], raw_artifact), map_id, repository, revision
            )
            pair = (role, quality)
            _require(
                pair not in seen_role_quality, f"{map_id}: duplicate (role, quality) pair: {pair}"
            )
            seen_role_quality.add(pair)
            if role in STATIC_ROLES:
                _require(role not in seen_static, f"{map_id}: duplicate static role {role!r}")
                seen_static.add(role)
        for role in STATIC_ROLES:
            _require(role in seen_static, f"{map_id}: missing static role {role!r}")
        graph_roles = {role for role, _quality in seen_role_quality if role not in STATIC_ROLES}
        for role in REQUIRED_ONNX_ROLES:
            _require(role in graph_roles, f"{map_id}: no quality variant for role {role!r}")
        profiles = bundle.get("profiles", {})
        _require(
            isinstance(profiles, dict) and bool(profiles),
            f"{map_id}: profiles must not be empty",
        )
        expected_profile_roles = REQUIRED_ONNX_ROLES | (OPTIONAL_ONNX_ROLES & graph_roles)
        for profile_name, profile_roles in profiles.items():
            _safe_name(profile_name, f"{map_id} profile")
            _require(
                isinstance(profile_roles, dict),
                f"{map_id}: profile {profile_name!r} must be a dict",
            )
            _require(
                set(profile_roles) == expected_profile_roles,
                f"{map_id}: profile {profile_name!r} must select exactly the available graph roles",
            )
            for role, quality in profile_roles.items():
                _require(
                    quality in {"fp32", "int8"},
                    f"{map_id}: profile {profile_name!r} has invalid quality {quality!r}",
                )
                _require(
                    (role, quality) in seen_role_quality,
                    f"{map_id}: profile {profile_name!r} references missing ({role!r}, {quality!r})",
                )
        metadata = bundle.get("metadata", {})
        _require(isinstance(metadata, dict), f"{map_id}: metadata must be an object")
        _require(
            metadata.get("supports_voice_cloning") is ("mimi_encoder" in graph_roles),
            f"{map_id}: supports_voice_cloning disagrees with encoder availability",
        )
    if voice_source is not None:
        inventories = list(kokoro_ids_by_bundle.values())
        expected_inventory = inventories[0]
        _require(
            all(inventory == expected_inventory for inventory in inventories),
            "Kokoro voice inventories must be identical across Pocket bundles",
        )


def load_catalog(path: Path) -> dict[str, Any]:
    """Load and verify a Pocket catalog from disk."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CatalogError(f"Unable to load catalog: {path}") from exc
    verify_catalog(data)
    return data
