[![PyPI - Version](https://img.shields.io/pypi/v/onnxvoice)](https://pypi.org/project/onnxvoice/)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/onnxvoice)
[![codecov](https://codecov.io/gh/buchwandler/onnxvoice/graph/badge.svg?token=qKZyL4Zidh)](https://codecov.io/gh/buchwandler/onnxvoice)

# onnxvoice

`onnxvoice` manages, verifies, stores, and executes ONNX voice-model assets through shared catalogs, a content-addressed cache, and a common Python API.

It is a model asset and runtime layer, not a complete text-to-speech frontend. Text normalization, G2P/phonemization, sentence planning, and higher-level voice policy belong to producer packages.

## Install

The base package does not install ONNX Runtime. Install the provider extra for the target system:

```bash
python -m pip install onnxvoice
python -m pip install "onnxvoice[cpu]"
python -m pip install "onnxvoice[gpu]"
python -m pip install "onnxvoice[directml]"
python -m pip install "onnxvoice[openvino]"
```

ONNX Runtime distributions (the Python build providing `onnxruntime`) are separate from execution providers (such as CUDA or CPU). Inspect the current build and select ONNXVoice's default policy with:

```bash
onnxvoice runtime
onnxvoice runtime list
onnxvoice runtime use auto
```

`runtime use` changes only future ONNXVoice sessions; it does not install or switch runtime packages. See [provider setup](docs/providers.md) for precedence and Python API controls.
The separate native autoregressive KittenTTS 2 runtime uses `onnxvoice[kitten2]` for tokenization, optionally with a runtime extra such as `onnxvoice[kitten2,cpu]`. It does not depend on the separate `kitten2-onnx` package. Official Pico, Nano, and Mini ONNX text synthesis uses the independent optional frontend extras below.

### Official Kitten TTS 2 text synthesis

Pico, Nano, and Mini use a separate optional text frontend. Install it with an ONNX Runtime provider, for example:

```bash
python -m pip install "onnxvoice[cpu,kitten2-text]"
python -m spacy download en_core_web_sm
```

Mini Japanese also needs the Japanese G2P dependencies:

```bash
python -m pip install "onnxvoice[cpu,kitten2-text,kitten2-text-ja]"
```

The spaCy model download is needed for English text synthesis; it is not included in the extra. The frontend extras do not install PyTorch or the aggregate `kittenml` package. The official family records are opt-in, so the configured `kitten` catalog must contain them before installation. See the [official Kitten TTS 2 guide](docs/systems/kitten-tts-2-official.md) for supported languages and the English fallback limitation.

```python
from onnxvoice import OnnxVoice

voice = OnnxVoice()
voice.install("kitten:kitten-tts-2-mini", language="de", quality="int8")
tts = voice.open("kitten:kitten-tts-2-mini", language="de", quality="int8")
result = tts.synthesize("Guten Morgen.", voice="de-ada", speed=1.0)

print(result.sample_rate)  # 24000
print(result.audio.shape)
```

The selected installation fixes the language; pass a voice from that language, such as `de-ada`. `synthesize` returns mono 24 kHz audio in an `InferenceResult`. Existing token-level `infer` behavior is unchanged. The native autoregressive KittenTTS 2 runtime remains separate.

Hugging Face is an optional **download transport**, separate from runtime selection: use `onnxvoice[huggingface]` for transport only, or `onnxvoice[cpu,huggingface]` for CPU inference plus Hub downloads. Pocket users can continue using the compatible `onnxvoice[pocket]` extra (and add a runtime provider, e.g. `onnxvoice[pocket,cpu]`). See [Pocket download setup](docs/pocket-downloads.md).

Voicefolio owns cataloging, discovery, and download of reference WAVs. OnnxVoice's Pocket support is for ONNX bundles and predefined runtime voice states. See [Pocket download setup](docs/pocket-downloads.md).

## Quick start

### CLI

```bash
onnxvoice list --kind voice --lang en-US
onnxvoice install piper:en_US-lessac-medium
onnxvoice installed
onnxvoice cache info
```

### Reclaim cache space

```bash
onnxvoice cache info --details
onnxvoice cache gc --dry-run
onnxvoice installed --sort size --desc
onnxvoice remove REF --dry-run --gc
onnxvoice remove REF --gc
```

`blobs/sha256` is ONNXVoice's verified content-addressed artifact store. Installation views normally hard-link to shared blobs, with copies used when hard links are unavailable, so blob size and installation logical size must not be added to estimate disk usage. Use ONNXVoice's cache and removal commands rather than deleting `blobs/` manually; unknown cache paths are reported but are never garbage-collected. The retired `pocket-voice-prompts/` path can be previewed or removed only with `onnxvoice cache gc --include-legacy`.

ONNXVoice provides the shared asset-management CLI for Qwen3-TTS and other supported systems:

```bash
onnxvoice list --system qwen3
onnxvoice install qwen3:base-0.6b --quality int4
onnxvoice install qwen3:voice-design-1.7b --quality int4
onnxvoice info qwen3:base-0.6b --quality int4
onnxvoice path qwen3:base-0.6b --quality int4
onnxvoice verify qwen3:base-0.6b --quality int4
onnxvoice installed
onnxvoice cache info
```

Install progress is written to stderr. Successful install stdout contains only the installed path; use `--no-progress` to disable progress output. `ONNXVOICE_CACHE_DIR` selects the shared model and catalog cache root, and the global `--cache-dir` option overrides it. Ctrl+C prints `Cancelled.` to stderr and exits with status 130 after cleaning staging data; an existing usable installation is preserved.

### Python

```python
from onnxvoice import OnnxVoice

voice = OnnxVoice()
installation = voice.install("piper:en_US-lessac-medium")
runtime = voice.open(installation, provider="cpu")
try:
    # Supply model-ready token IDs from your frontend.
    result = runtime.infer([1, 20, 14, 5, 2])
    print(result.audio.shape, result.sample_rate)
finally:
    runtime.close()
```

`install()` acquires catalog assets. `open()` uses an existing managed installation and does not download assets. `open_local()` opens explicit files without copying or registering them.

## Supported systems

| System      | Built-in adapter | Catalog | Named voices                       |
| ----------- | ---------------- | ------- | ---------------------------------- |
| Piper       | Yes              | Yes     | Yes                                |
| Kokoro      | Yes              | Yes     | Yes                                |
| Pocket      | Yes              | Yes     | Catalog-dependent                  |
| Supertonic  | Yes              | Yes     | Yes                                |
| Kitten      | Yes              | Yes     | Yes                                |
| KittenTTS 2 | Yes              | Yes     | Catalog child voices               |
| Inflect     | Yes              | Yes     | Fixed `default` voice              |
| Sopro       | Yes (partial)    | Yes     | Zero-shot reference audio          |
| Qwen3-TTS   | Yes              | Yes     | No; VoiceDesign/Base bundles       |
| Chatterbox  | Yes              | Yes     | Zero-shot reference audio          |
| Phonon      | Yes              | Yes     | Catalog-declared projected prompts |

Sopro currently provides bundle management, graph inspection, tokenization, and reference preparation only. End-to-end Python synthesis remains capability-gated pending the real native-runtime and parity gate; see [Sopro support](docs/systems/sopro.md).
Catalog contents determine which named voices are available. Discovery does not depend on a separate capability list. Adapters execute system-specific model contracts and do not imply text normalization or phonemization support.

Phonon targets, qualities, voices, synthesis languages, and license metadata are discovered dynamically from the configured bundle catalog. Availability can evolve independently of ONNXVoice; use the CLI/API discovery commands to inspect the current catalog. See the [Phonon runtime guide](docs/systems/phonon.md) for the low-level token-ID-to-streaming-PCM contract and licensing details.

## Documentation

The [full documentation](docs/index.md) includes task-oriented CLI and Python guides, storage and update behavior, provider setup, local-model workflows, per-system runtime contracts, and the API reference.

See [Qwen3-TTS WaveKat](docs/systems/qwen3.md) for the model-specific API and bundle contract.

See [Chatterbox](docs/systems/chatterbox.md) for its supported bundles, profiles, and runtime boundary.

See [Phonon](docs/systems/phonon.md) for its token-ID/PCM boundary, catalog-driven availability, local opening, and model-license distinctions.

## Development

```bash
python -m pip install -e ".[dev,cpu]"
pytest -q
python docs/make.py html
```

## License

The source code is Apache-2.0. Downloaded models, voices, and model cards retain their own licenses and terms. Installing an asset through `onnxvoice` does not relicense it.
