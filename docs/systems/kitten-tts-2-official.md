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

`KittenTTS2TinyAdapter` is selected by the `KITTEN2_TINY` runtime profile under the existing `kitten` system. The adapter verifies the ONNX tensor contract and selected language NPZ inventory, loads NPZ data with `allow_pickle=False`, and returns mono float32 audio at 24 kHz. The expanded `python -m tools.smoke_kitten_tts_2` run exercised first- and later-chunk token-level inference against the pinned KittenML 0.9.9 wrapper for 18 combinations: all three families, int8 and int4, and English, German, and French. All 36 outputs passed `numpy.testing.assert_allclose(rtol=0, atol=1e-6)` with zero maximum absolute error.

| Family | Repository revision                        | Qualities  | Languages  | Synthesis chunks | Result |
| ------ | ------------------------------------------ | ---------- | ---------- | ---------------: | ------ |
| Pico   | `a5632deac7d92f6178db814d933eba746a97f2dc` | int8, int4 | en, de, fr |               12 | passed |
| Nano   | `0843ae614780b04e4260c91b601e374c4b81250d` | int8, int4 | en, de, fr |               12 | passed |
| Mini   | `8e89ae2a718ee4bb893c67d67657e520e6112faf` | int8, int4 | en, de, fr |               12 | passed |

Environment: Python 3.13.17, ONNX Runtime 1.32.0 with CPUExecutionProvider, NumPy 2.5.5, and `kittenml` 0.9.9. The smoke command tested int8 and int4 for English, German, and French. The `cpu` and `gpu` extras require ONNX Runtime 1.20 or newer for int4 support, and the adapter rejects int4 on older runtimes. The project does not add `kittenml` or PyTorch as a dependency.
Reproduce these runs with `python -m tools.smoke_kitten_tts_2`; it installs pinned en, de, and fr artifacts at both qualities into a temporary OnnxVoice cache and compares first- and later-chunk output against the upstream wrapper.

## Frontend, text synthesis, and dependencies

Pinned configs select phonemizer v1 for Pico and Nano and v2 for Mini. The frontend caps chunks at 350 phonemes, splits at sentence boundaries and then spaces, and `synthesize` joins inferred chunks with 0.15 seconds of silence. The bundled vocabularies come from the pinned frontend contract; they are package data and are not downloaded at runtime.

| Family        | Verified text languages                                                                        |
| ------------- | ---------------------------------------------------------------------------------------------- |
| Pico and Nano | `en`, `de`, `es`, `it`, `pt`, `ru`, `hi`, `fr`                                                 |
| Mini          | `en`, `de`, `es`, `it`, `pt`, `ru`, `hi`, `da`, `fi`, `fr`, `ja`, `ko`, `nl`, `sv`, `sw`, `tr` |

Non-English languages other than Japanese use espeak-ng through `phonemizer` and `espeakng_loader`. Mini Japanese uses Misaki's Japanese G2P and additionally needs `fugashi`, `unidic-lite`, `pyopenjtalk`, `jaconv`, and `mojimoji`. Mini v2 routes Korean through espeak and applies the configured language IPA folds. The installed model language scopes the voice selection and frontend.

Text APIs are optional and do not change the token-level contract. `KittenTTS2TinyAdapter.phonemize(text, ...)` returns a list of token chunks. `synthesize(text, voice=..., language=..., speed=...)` runs those chunks through the existing `infer` path and returns mono float32 audio at 24 kHz. A supplied language must match the installed language. Voice aliases are language-scoped, for example `de-ada`. Mini graph sessions are shared only when graph identity and provider options match, and the shared session is closed after its last adapter closes.

Install the frontend and a runtime provider with `pip install "onnxvoice[cpu,kitten2-text]"`. For English, separately install the spaCy model with `python -m spacy download en_core_web_sm`. Add `kitten2-text-ja` for Japanese: `pip install "onnxvoice[cpu,kitten2-text,kitten2-text-ja]"`. The `kitten2-text` extra provides `misaki>=0.9.4`, `spacy>=3.8,<3.9`, `num2words`, `phonemizer>=3.4`, and `espeakng_loader`. The Japanese extra provides the five packages listed above. Do not install `misaki[en]`, because that extra pulls `phonemizer-fork`, which conflicts with the pinned `phonemizer` backend. Neither extra installs PyTorch or aggregate `kittenml`; the separate native autoregressive Kitten2 runtime uses its own `kitten2` extra.

English is supported, but its frontend is not exact upstream text-normalization/G2P parity. OnnxVoice applies Unicode NFKC and expands integer numerals with `num2words`, then uses Misaki G2P with its transformer disabled and an espeak fallback. The pinned upstream normalizer also handles dates, times, and other forms; its English G2P has CMUdict and a PyTorch/Transformers BART fallback. OnnxVoice does not use those `g2p/` assets or the BART model, so pronunciation of out-of-lexicon words and normalization of dates or times may differ. The spaCy English model must be installed separately before first use.

Selected model and voice assets remain managed by OnnxVoice. `open` verifies installed artifact size and SHA-256 before creating the adapter; offline reopening does not fetch assets. The frontend vocabulary is bundled, and the optional frontend does not add model-specific download requirements.

## Compatibility boundaries

- Official families use the `KITTEN2_TINY` profile in the existing `kitten` system; legacy Kitten 0.8 continues to use `KittenAdapter`.
- Native autoregressive Kitten2 remains on its separate repository and LM/decoder/speaker/tokenizer bundle path.
- Official family records are opt-in through the official seed; default legacy Kitten 0.8 catalog generation is unchanged.
- The existing token-level `infer` contract is unchanged. Text synthesis is an optional official-profile capability.
- No PyTorch dependency is added to the base project or the text frontend extras.

## Agreed OnnxVoice catalog contract

Stage 03 confirmed this contract in `../kitten-onnx-bundles/docs/onnxvoice-integration.md`, against OnnxVoice revision `3571b258808b4be484a5c87d2f8c4c814aab8d50`:

- Keep official Pico, Nano, and Mini records in the existing `kitten` catalog, with canonical family IDs and `runtime.profile: KITTEN2_TINY`.
- Keep family-level `quality` null. Model artifacts declare language or `shared` components and `int8` or `int4` quality. Voice artifacts declare language components and no quality.
- Represent Mini's shared int8 and int4 graphs once each. Keep Pico and Nano graphs language-specific.
- Preserve language-scoped voice IDs and all verified per-language voice inventories. Use `<family-id>-<language>-<quality>` variant IDs.
- Build official records only with `catalog kitten build --official-seed`; default legacy Kitten 0.8 catalog generation remains unchanged.
- Keep native autoregressive Kitten2 on its separate repository and bundle schema.

The pinned seed is `onnxvoice/catalog_tools/kitten_tts_2_seed.json`. The builder derives entries from each pinned upstream config, verifies every voice-pack inventory with `allow_pickle=False`, checks finite `float32 [510, 256]` arrays and size and SHA-256 metadata, and emits deterministic model and voice artifact records. The shared parser validates official components, quantization, shared graphs, per-language voice packs, and canonical language/quality variant IDs while retaining the legacy artifact contract.

The stage-03 catalog contains the verified inventories: Pico 8 languages and 30 voices, Nano 8 languages and 37 voices, and Mini 16 languages and 118 voices. Its offline verification uses the shared OnnxVoice parser and checks source provenance against the catalog. It does not re-download or re-hash graph bytes, inspect ONNX signatures, create runtime sessions, or prove synthesis parity.

## Verification performed

- Resolved all four immutable repository revisions and inspected pinned model configs, model cards, repository file metadata, upstream model inference code, frontend code, and dependency declarations.
- Loaded all advertised language voice packs without pickle and checked key equality, array dtype, shape, and finiteness.
- Created ONNX Runtime CPU sessions for one graph of each quantization in each family and inspected every input and output name, type, and shape.
- The focused official and legacy Kitten, CLI catalog, and native Kitten2 catalog/runtime regressions passed after the final runtime change.
- Ran the full suite with `python -m pytest --override-ini addopts= -q -rN`: 1,197 passed, 19 skipped, and 3 existing deprecation warnings.
- `ruff check` and `ruff format --check` passed repository-wide.
- `python -m build` produced wheel and sdist. The wheel contains the bundled Kitten TTS 2 vocabulary and session pool, and its frontend extras contain no PyTorch requirement.
- Offline asset integrity, language selection, frontend, session-lifecycle, legacy Kitten, native Kitten2, and catalog regression tests passed.

The extended `python -m tools.smoke_kitten_tts_2` run covered Pico, Nano, and Mini at int8 and int4 for English, German, and French. Token-level first/later-chunk parity and full text-synthesis output matched the pinned upstream wrapper exactly at 24 kHz for all 18 combinations, with zero maximum absolute error. These English examples verify the covered sentences, not full upstream date/time normalization or BART OOV parity. Stage 03 schema/profile agreement is confirmed by `../kitten-onnx-bundles/docs/onnxvoice-integration.md`; this agreement does not imply a release commit, tag, or remote publication.
