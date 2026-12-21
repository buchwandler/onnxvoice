# Official Kitten TTS 2 Pico, Nano, and Mini

This note records inspected upstream evidence for the official small ONNX models. It is separate from both legacy Kitten 0.8 and OnnxVoice's native autoregressive Kitten2 bundle runtime.

## Pinned sources

| Source                                                    | Immutable revision                         |
| --------------------------------------------------------- | ------------------------------------------ |
| `KittenML/kitten-tts-2-pico`                              | `a5632deac7d92f6178db814d933eba746a97f2dc` |
| `KittenML/kitten-tts-2-nano`                              | `0843ae614780b04e4260c91b601e374c4b81250d` |
| `KittenML/kitten-tts-2-mini`                              | `8e89ae2a718ee4bb893c67d67657e520e6112faf` |
| `KittenML/KittenTTS` upstream inference and frontend code | `7dbd28f8d5183a2c1657675977813c91fb6d2c0c` |

The three model repositories are Hugging Face repositories. Their immutable revisions were resolved from `git ls-remote https://huggingface.co/KittenML/kitten-tts-2-{pico,nano,mini} HEAD`. The upstream Python implementation was separately pinned from `KittenML/KittenTTS` on GitHub.

## Verified inventory and layout

All three `config.json` files declare `type: KITTEN2_TINY`, sample rate 24,000 Hz, default weights `int8`, and `int8` plus `int4` ONNX variants. The configs and corresponding NPZ packs agree on every voice key.

| Family | Languages                                                                                      | Voice entries | Graph layout                                                                          | ONNX sizes from pinned repository metadata                            |
| ------ | ---------------------------------------------------------------------------------------------- | ------------: | ------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| Pico   | `en`, `de`, `es`, `it`, `pt`, `ru`, `hi`, `fr`                                                 |            30 | One int8 and one int4 graph per language, plus one NPZ voice pack per language        | int8 7,953,526 bytes per language; int4 3,967,605 to 3,969,655 bytes  |
| Nano   | `en`, `de`, `es`, `it`, `pt`, `ru`, `hi`, `fr`                                                 |            37 | One int8 and one int4 graph per language, plus one NPZ voice pack per language        | int8 17,364,795 bytes per language; int4 8,829,593 to 8,832,919 bytes |
| Mini   | `en`, `de`, `es`, `it`, `pt`, `ru`, `hi`, `da`, `fi`, `fr`, `ja`, `ko`, `nl`, `sv`, `sw`, `tr` |           118 | One shared int8 graph and one shared int4 graph, plus one NPZ voice pack per language | int8 82,711,386 bytes; int4 47,468,831 bytes                          |

Voice counts by language are:

- Pico: `en` 4, `de` 4, `es` 4, `it` 4, `pt` 4, `ru` 4, `hi` 2, `fr` 4.
- Nano: `en` 10, `de` 4, `es` 4, `it` 4, `pt` 4, `ru` 4, `hi` 4, `fr` 3.
- Mini: `en` 11, `de` 13, `es` 13, `it` 13, `pt` 13, `ru` 13, `hi` 4, `da` 3, `fi` 5, `fr` 8, `ja` 5, `ko` 3, `nl` 5, `sv` 3, `sw` 4, `tr` 2.

These counts match the expected model-card inventories. Mini repeats nine voice keys across `en`, `de`, `es`, `it`, `pt`, and `ru`; voice identity must therefore remain scoped by family, language, and upstream voice key. Its `config.json` maps all 16 language entries to the same graph filenames.

Every inspected voice-pack entry is a finite `float32` array of shape `[510, 256]`. NPZ keys exactly match the `key` values in `config.json`. Packs were opened with `numpy.load(..., allow_pickle=False)`.

## Verified ONNX contract

ONNX Runtime 1.32.0 successfully created CPU sessions for the int8 and int4 graphs for each family. All six inspected graphs expose the same contract:

| Direction | Name        | Type      | Shape         |
| --------- | ----------- | --------- | ------------- |
| input     | `input_ids` | `int64`   | `[1, tokens]` |
| input     | `style`     | `float32` | `[1, 256]`    |
| input     | `speed`     | `float32` | `[1]`         |
| output    | `waveform`  | `float32` | `[samples]`   |
| output    | `durations` | `int64`   | `[tokens]`    |

The upstream implementation frames phoneme token IDs with token `0` at the start and tokens `10`, `0` at the end. It selects a voice-pack row using the framed token count, capped at row 509, and passes that row as `[1, 256]`. The int4 graphs are documented as drop-in replacements with the same graph interface and require ONNX Runtime 1.20 or newer. The inspected runtime was 1.32.0.

Pinned upstream `_chunk` derives samples per duration frame from `round(len(waveform) / max(sum(durations), 1))`. It keeps the first chunk's leading pause, trims later chunks' leading pause, trims end-token frames, clips audio to `[-1, 1]`, and applies edge fades of `min(120, len(audio) // 8)` samples. The text wrapper joins chunks with 0.15 seconds of silence. The pinned frontend chunks at most 350 phonemes; Pico and Nano use phonemizer v1, Mini uses phonemizer v2. `KittenTTS2TinyAdapter.infer` implements one token-level chunk, including the optional `keep_start` policy; text normalization, phonemization, chunking, and inter-chunk joining remain caller responsibilities.

## Runtime implementation and synthesis verification

`KittenTTS2TinyAdapter` is selected by the `KITTEN2_TINY` runtime profile under the existing `kitten` system. The adapter verifies the ONNX tensor contract and the selected language's NPZ inventory, loads NPZ data with `allow_pickle=False`, and returns mono float32 audio at 24 kHz. First- and later-chunk token-level inference was run for all three families using pinned int8 English model and voice assets, text `Hello world.`, voice `Eleanor`, and speed `1.0`. Both outputs were compared against the upstream KittenML 0.9.9 `KittenTTS2Tiny` wrapper. `numpy.testing.assert_allclose` passed with `rtol=0`, `atol=1e-6`; the observed maximum absolute error was zero for all six outputs.

| Family | Repository revision                        | First-chunk samples | Later-chunk samples | Result |
| ------ | ------------------------------------------ | ------------------: | ------------------: | ------ |
| Pico   | `a5632deac7d92f6178db814d933eba746a97f2dc` |              27,600 |              20,400 | passed |
| Nano   | `0843ae614780b04e4260c91b601e374c4b81250d` |              31,800 |              23,400 | passed |
| Mini   | `8e89ae2a718ee4bb893c67d67657e520e6112faf` |              32,400 |              24,000 | passed |

Environment: Python 3.13.17, ONNX Runtime 1.32.0 with CPUExecutionProvider, NumPy 2.5.5, and `kittenml` 0.9.9. The `cpu` and `gpu` extras require ONNX Runtime 1.20 or newer for int4 support, and the adapter rejects int4 on older runtimes. The project does not add `kittenml` or PyTorch as a dependency.
Reproduce these runs with `python -m tools.smoke_kitten_tts_2`; it downloads pinned English artifacts into a temporary OnnxVoice cache and compares first- and later-chunk output against the upstream wrapper.

## Frontend and dependency observations

The pinned upstream frontend uses English normalization, misaki, CMUdict, and a BART grapheme-to-phoneme fallback for English. Other languages use espeak-ng through `espeakng_loader`, with misaki's Japanese G2P used for Japanese. The upstream Python package declares frontend dependencies including `kitten-text-processing`, `misaki`, `spacy`, `num2words`, `phonemizer`, and `espeakng_loader`; Japanese support additionally uses `fugashi`, `unidic-lite`, `pyopenjtalk`, `jaconv`, and `mojimoji`.

The ONNX assets themselves do not require PyTorch. The upstream `kittenml` default package installation does declare PyTorch and other unrelated dependencies, so OnnxVoice must not depend on installing that package wholesale. The project currently has no Kitten-specific frontend dependency group, and this note does not add one.

## Compatibility boundaries

- Official families use the `KITTEN2_TINY` profile in the existing `kitten` system; legacy Kitten 0.8 continues to use `KittenAdapter`.
- Native autoregressive Kitten2 remains on its separate repository and LM/decoder/speaker/tokenizer bundle path.
- Official family records are opt-in through `catalog kitten build --official-seed`; default legacy catalog generation is unchanged.
- The adapter is token-level. Text frontend, normalization, chunk scheduling, and inter-chunk joining are caller responsibilities. No PyTorch dependency is added.

## Proposed OnnxVoice catalog extension for stage 03

The stage-03 handoff confirms the canonical family IDs and language and quantization dimensions, but it does not yet define the runtime profile or artifact fields. OnnxVoice implements the following compatibility-preserving proposal. Stage 03 schema and profile agreement remains pending.

- Keep one family record per canonical ID: `kitten-tts-2-pico`, `kitten-tts-2-nano`, and `kitten-tts-2-mini`.
- Set `runtime.profile` to the upstream configuration value `KITTEN2_TINY` and the family-level `quality` to `null`.
- Add `component` and `quality` to official artifact records. Model artifacts use `component` equal to a language code or `shared`, with `quality` equal to `int8` or `int4`. Voice artifacts use the language code as `component` and omit `quality`.
- Keep Mini's two shared graphs as two artifacts, not one duplicate per language. Pico and Nano retain one graph per language and quantization.
- Record `language_codes`, `default_language`, `default_quality`, `variant_ids`, `model_files`, `voices_by_language`, `voice_details`, and the frontend profile in `metadata`. Variant IDs use `<family-id>-<language>-<quality>`.
- Build the official records only when `catalog kitten build` is passed `--official-seed`. This leaves legacy Kitten 0.8 catalog generation unchanged.

The pinned seed is `onnxvoice/catalog_tools/kitten_tts_2_seed.json`. The build validates each downloaded voice pack against its config inventory using `allow_pickle=False`, then checks finite `float32 [510, 256]` arrays and repository size and SHA-256 metadata. A stage-03 schema update is required before publishing these records through the shared catalog.

The pinned family build and the local parser were exercised with all three upstream repositories. The resulting catalog records contain 8, 8, and 16 languages, 30, 37, and 118 voice aliases, and 24, 24, and 18 model plus voice artifacts for Pico, Nano, and Mini respectively. Mini's int8 and int4 graph components are each `shared`.

- `onnxvoice/systems/kitten.py` implements the legacy v0.8 graph path and fixed 5,000-sample tail trim. Its output policy is not valid for the official graphs, even though the three input names are shared.
- `onnxvoice/catalog.py::_parse_kitten` accepts only `int8` and `fp32` quality values and requires exactly one model artifact and one voices artifact per entry. It cannot directly represent these explicit `int4` variants, per-language packs, or a graph shared across Mini languages without a backwards-compatible design.
- `onnxvoice/catalog_tools/kitten2.py` and the native Kitten2 runtime use a different repository and autoregressive LM/decoder/speaker/tokenizer bundle. They remain separate.
- The proposed canonical family IDs are `kitten-tts-2-pico`, `kitten-tts-2-nano`, and `kitten-tts-2-mini`. Catalog schema and runtime profile naming still require stage 03 agreement; this evidence note does not declare that agreement complete.

## Verification performed

- Resolved all four immutable repository revisions and inspected pinned model configs, model cards, repository file metadata, upstream model inference code, frontend code, and dependency declarations.
- Loaded all advertised language voice packs without pickle and checked key equality, array dtype, shape, and finiteness.
- Created ONNX Runtime CPU sessions for one graph of each quantization in each family and inspected every input and output name, type, and shape.
- Ran the focused Kitten and native Kitten2 catalog/runtime regression suite: 208 passed and 1 environment-dependent native bundle test skipped.
- Ran `python -m pytest --override-ini addopts= -q -rN`: 1,179 passed, 19 skipped, and 3 deprecation warnings.
- Ruff lint and format checks passed for all changed Python files.
- Built wheel and sdist; verified the wheel contains the pinned Kitten TTS 2 seed and the sdist contains the smoke tool and official evidence note.

The dedicated `python -m tools.smoke_kitten_tts_2` run passed for Pico, Nano, and Mini. First- and later-chunk output matched the upstream wrapper exactly at 24 kHz with the pinned int8 English assets. Stage 03 schema/profile agreement remains pending; the proposed catalog must not be published through the shared catalog until that agreement is confirmed.
