# 22731 review: the startup fingerprint covers the draft model (draft patch, not committed)

Patches (next to this file): `22731-review-fingerprint-draft.E.patch` (against `refs/worker/E-review-fix` 2ad740a27f,
also applies to F faceedddd4) and `22731-review-fingerprint-draft.H.patch` (against `refs/worker/H-review-fix`
03eb525766, also applies to G e6eb2c93c5). Nothing was committed, staged or edited in the checkout.

## What changed

`tensorrt_llm/_torch/distributed/membership/startup.py` (E, F, G, H alike)
- `startup_fingerprint` digests the version, then every checkpoint directory the rank loads: the model
  (`worker_main_args["hf_model_dir"]`) and the draft model
  (`llm_args.speculative_config.speculative_model`), in that order, each under its role (`model`, `draft_model`).
- New helper `_checkpoint_digest(role, checkpoint_dir) -> bytes`: the sha256 of the role label, the directory's
  top-level JSON files by their bytes, and each SafeTensors file by name, size, first and last
  `_FINGERPRINT_SAMPLE_BYTES`. The old loop body moved there unchanged. The role label starts each part, so a
  checkpoint as the draft model and the same checkpoint as the model do not digest alike.
- `llm_args` and `speculative_config` are read with `getattr(..., None)`, so `llm_args=None` (tests), another
  backend, an `llm_args` without `speculative_config`, a config without `speculative_model` (MTP) and an unset
  `speculative_model` all leave the digest to the model. A missing `hf_model_dir` no longer returns early, so a draft model is
  still digested.
- Docstring updated.

`tests/unittest/_torch/distributed/test_startup_group.py` (E, F, G, H alike)
- `_LlmArgs` keeps an optional `speculative_config` through `model_copy` and `__eq__`.
- `test_mismatched_replacement_refuses_to_start` keeps its cases; its body that starts the replacement moved to the
  helper `_start_replacement_after(monkeypatch, args, change)`, which the new test shares.
- New: `test_replacement_with_another_draft_model_refuses_to_start`, ids `draft_config`,
  `draft_shard_first_mib`, `draft_shard_last_mib`. The draft's first shard is 3 MiB of zeros so that its first and last MiB are
  apart; the cases change the draft's `config.json`, byte 0 of that shard, or its last byte.
- New: `test_replacement_with_the_same_draft_model_starts` (the same model and draft on both sides reach `worker_main`
  and `end_process` is not called).
- New: `test_fingerprint_labels_each_checkpoint_with_its_role`, and
  `test_fingerprint_without_a_draft_model` (5 `llm_args` shapes, see above).

`docs/source/features/wide-ep-fault-tolerance.md` (G, H): the checkpoint bullet of the requirements now names the
drafter checkpoint of DSpark and says each checkpoint is compared. 
`tensorrt_llm/_torch/distributed/membership/FAULT_TOLERANCE_DEVELOPER_GUIDE.md` (G, H): step 2 of "Rejoin" lists the model's and
the draft model's checkpoints in the fingerprint. E and F have neither doc.

## Why each new test fails on the current code

Current code reads only `hf_model_dir` and ignores `llm_args`, so the draft directory never reaches the digest.
- `draft_config`, `draft_shard_first_mib`, `draft_shard_last_mib`: the change touches only the draft directory, the
  fingerprint that rank 0 published equals the replacement's, no `ReplacementCannotStart` is raised, the replacement
  reaches `_start_alone` and `worker_main`, and `ended == []` fails the `[REPLACEMENT_CANNOT_START]` assertion. Checked
  at digest level with `harness.py` (scratch): current code "NOT detected" for all three, patched "MISMATCH detected".
- `test_fingerprint_labels_each_checkpoint_with_its_role`: the second assertion (`{model, draft}` differs from
  `{model}` alone) fails on the current code (equal digests). The first assertion (draft alone differs from model
  alone) passes on the current code (version-only digest versus model digest); it fails if a later change drops the role labels.
- Guards that pass on the current code and must keep passing: `test_replacement_with_the_same_draft_model_starts`, the five
  `test_fingerprint_without_a_draft_model` cases (they fail if the new code assumes `speculative_config` exists).

## Checks

- `git apply --cached --check` with a temporary index (`GIT_INDEX_FILE`, `git read-tree <ref>`): E.patch on E ok and
  on F ok; H.patch on G ok and on H ok.
- Files are not in `legacy-files.txt` on E, F, G, H, so ruff 0.9.4: `check --no-fix` and `format --check` pass on startup.py and
  the test on copies of E, F, G (patched) and H; `python3 -m py_compile` passes on them.
- Torch-free harness (scratch copy of the two functions, current vs patched): results above, plus a same-draft case (equal),
  `llm_args` shapes without a draft (equal to model-only), and `hf_model_dir=None` (returns a string).

## Not verified

- pytest was not run (no torch, mpi4py or GPU on the login node): the new tests and the `_LlmArgs` change are checked by
  ruff, py_compile and by reasoning from `_start_rank_2` and the original mismatch test. Run
  `pytest tests/unittest/_torch/distributed/test_startup_group.py -k "fingerprint or refuses_to_start or draft"`
  in a small job, then the whole file, before using the patch.
- A real DSpark deployment with a different drafter was not run.
- `speculative_model` is assumed local by the time workers start (as in the brief); a Hugging Face id that no directory
  matches digests as an empty part, equal on both sides.
