---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0002
release_version: v0.2.19
kind: changed
summary:
  Changed Pocket to v2 ONNX bundles and pinned native voices; reference-audio
  voice cloning is no longer supported
status: accepted
audience: null
scopes: []
source_refs:
  - git:ce0aac8e8093e566413674195f428a8f543f56f5
paths:
  - docs/concepts.md
  - docs/pocket-downloads.md
  - docs/systems/pocket.md
  - docs/voices.md
  - onnxvoice/catalog.py
  - onnxvoice/catalog_tools/pocket.py
  - onnxvoice/cli.py
  - onnxvoice/store.py
  - onnxvoice/systems/pocket.py
  - tests/test_cli_catalog_pocket.py
  - tests/test_kitten_tts_2_catalog.py
  - tests/test_pocket_adapter.py
  - tests/test_pocket_catalog.py
  - tests/test_pocket_catalog_tools.py
  - tests/test_pocket_contract.py
  - tests/test_pocket_network_boundaries.py
  - tests/test_pocket_real_bundle.py
  - tests/test_pocket_real_managed.py
  - tests/test_store.py
issues: []
prs: []
sources:
  - git:ce0aac8e8093e566413674195f428a8f543f56f5
contributors:
  - "@holgern"
breaking: true
internal: false
order: 2
---
