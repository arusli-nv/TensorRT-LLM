# PR #22731, chienchunhung on `startup.py:287` (checkpoint identity of a replacement)

2026-12-03 14:25 PT. PR head 85d4949f4c; stack top (#23193) 02f968d367.

## Verdict

The gap is real. A replacement is compared against rank 0 on `sha256(__version__ + config.json bytes)` only. So a
checkpoint with the same `config.json` but a different `hf_quant_config.json`, a missing, renamed or truncated
shard, or a requantized shard set passes the check and loads. I confirmed this by running the 85d4949f4c function on
fake checkpoints (results below).

Recommendation: a small fix plus a scoped reply. The fingerprint should cover the bytes of every top-level JSON file
in the checkpoint directory and the name and size of each SafeTensors file. It should not include content hashes or
modification times. The fix is one function in `startup.py`, a parametrized test that fails without it, and two doc
lines. The case it still misses is shards overwritten with different files of the same names and sizes, for example
a same-architecture fine-tune copied over the deployment's path. That case stays an operator contract, which the
feature page now states. For Hugging Face Hub models the revision is already pinned, because the replacement loads
rank 0's snapshot path, and that path names the commit.

GPU not needed: the test module is `pytestmark = pytest.mark.cpu_only`. It does need the TRT-LLM container, because it
imports `tensorrt_llm`. The patch applies with `git apply` to both 85d4949f4c and 02f968d367. `startup.py` and the
test file are byte-identical at the two commits, and the feature-page hunk lands at offset +2 on 02f968d367.

## Trace (85d4949f4c)

- `tensorrt_llm/_torch/distributed/membership/startup.py:283-289` `startup_fingerprint` hashes `__version__`, then
  the bytes of `<hf_model_dir>/config.json` if that file exists (line 287 is the commented line). Nothing else.
- `startup.py:298` `start_rank` computes `_state.fingerprint` on every rank. Only rank 0's copy is published.
- `startup.py:567-570` `publish_startup_record` stores `{**record.published(), "fingerprint": _state.fingerprint}`
  under `AGREED_STARTUP_KEY`. It is called from `tensorrt_llm/_torch/pyexecutor/rank_failure_recovery.py:300-302`.
- `startup.py:305` and `startup.py:315-324` rank 0 publishes its worker arguments under `WORKER_ARGS_KEY`, including its
  resolved `hf_model_dir`.
- `startup.py:342-349` a replacement unpickles rank 0's worker arguments and recomputes the fingerprint on its own
  node's files at rank 0's `hf_model_dir`. A mismatch raises `ReplacementCannotStart`, which ends the process with
  `REPLACEMENT_CANNOT_START` (78) at `startup.py:354-359`, before `_start_alone` and before any weight load. Original
  non-zero ranks are never checked (`if identity.replacement:`). So no node's copy is ever cross-checked at the first
  startup, which is also how main works.
- `tensorrt_llm/executor/base_worker.py:219-221` the worker loads from `checkpoint_dir = self._hf_model_dir`, which is
  the same path.
- What the worker reads from that directory:
  - weights: `HfWeightLoader._load_weights_native` globs top-level `*.safetensors`
    (`tensorrt_llm/_torch/models/checkpoints/hf/weight_loader.py:1047`, also lines 468 and 673), falling back to
    `*.bin`, then `*.pth` (1082-1084). It does not read the SafeTensors index.
  - metadata: `ModelConfig` reads `config.json`, `hf_quant_config.json`, `quant_cfg.json` and `dtypes.json` from
    `checkpoint_dir` (`tensorrt_llm/_torch/model_config.py:1051`, `2123`, `2187`).
- Hub models: `tensorrt_llm/llmapi/utils.py:246-271` `download_hf_model` returns `snapshot_download(...)`, which is
  `<cache>/models--org--name/snapshots/<commit>` (plus an optional subfolder). It is resolved at
  `tensorrt_llm/llmapi/llm_utils.py:388-408` before the workers start. A replacement loads exactly that path, so the
  commit is pinned. The snapshot files are symlinks to content-addressed blobs, and a node whose cache lacks a file
  fails the check.
- Main's precedent: `weight_loader.py:274-281` `_weight_files_cache_key` keys the in-process weight cache by
  `(abspath, size, mtime_ns)`. There mtime is valid, because the comparison stays on one node and in one process. The
  FT comparison crosses nodes, from node 0 to the replacement's node.
- Nothing else in the stack checks weight content. The EPLB host-weights fingerprint
  (`tensorrt_llm/_torch/moe/fused_moe/eplb_expert_restore.py:467-481`) hashes layout only (names, dtypes, shapes). No
  code under `_torch`, `llmapi` or `executor` writes into the model directory, so a JSON file that appears after
  rank 0's fingerprint cannot cause a false rejection.

## Recommended answer and why

Identity = `__version__` + the bytes of each top-level `*.json` file (framed by name and length) + the name and size of
each top-level `*.safetensors` file. There is still one source of truth: rank 0 records it at startup, and every
replacement compares against it through the same `AGREED_STARTUP_KEY` path as before.

- Content hash of every shard: rejected as too slow. One SHA-256 stream measured 1.58 GB/s on this cluster's aarch64
  login node (AmpereOne). DeepSeek-R1 is about 0.4 TB in NVFP4 (my estimate from the parameter count) and 1.3 TB in
  BF16, which comes to 4 to 14 min per pass. Hashing in parallel at an assumed 10 GB/s of storage per node still takes
  40 to 130 s. That cost lands at the first startup and on every replacement's recovery path, and each replacement
  reads the whole checkpoint rather than only what it loads.
- Modification times: rejected. The record is rank 0's and the comparison crosses nodes. Faithful node-local copies
  (`cp` without `-p`, separate `hf download` runs, object-store staging) get different mtimes. With mtimes in the
  identity, every replacement on those nodes would be rejected, and nobody would find out until the first failure.
- SafeTensors headers: not added. They would catch dtype or tensor-name changes that keep the same sizes. They cannot
  see a same-layout fine-tune either, and they cost one open per shard (160+ for DeepSeek). Name and size already
  catch the realistic mistakes: partial copies, truncation and requantization.
- The safetensors index: its bytes are covered as one of the JSON files. Covering it on its own would add nothing,
  because the loader globs shards rather than reading the index.
- All top-level JSON files rather than a list: a fixed list such as `config.json`, `hf_quant_config.json`,
  `quant_cfg.json`, `dtypes.json` drifts when the loader starts reading another file. The cost is a false rejection
  when node copies differ in a JSON file the worker does not read, such as tokenizer files skipped by an include
  pattern. That is a copy that does not match, and the new Requirements bullet covers it.
- `.bin` and `.pth` are not covered. The loader falls back to them only when a checkpoint has no SafeTensors files,
  and every supported architecture (DeepSeek-V3/R1, Qwen3-235B-A22B, MiniMax-M3) ships SafeTensors. Mirroring the
  loader's precedence would add a branch that no test exercises.
- Robustness: `is_file()` skips broken symlinks, such as a Hub cache blob missing on the replacement's node, and
  `glob` tolerates a missing directory. Either case becomes a clean mismatch, exit 78, rather than an exception and
  a restart loop.
- Cost: every rank computes the fingerprint in `start_rank`. It now reads the top-level JSON files (tens of MB at
  most: index plus tokenizer, shared through each node's page cache) and stats each shard (163 for DeepSeek). That is
  well under a second, small next to the load.

An alternative that I did not pick, worth offering only if the reviewer insists on catching same-size overwrites:
record each rank's identity including mtimes under a per-rank key, like `tuned_tactics/{rank}`. The replacement
would then compare against its predecessor on the same node, which is valid because replacements restart on the
same GPU. That catches overwrites at the same path, and copies on other nodes cannot falsely reject it. It costs a
new per-rank store key and changes the comparison target from rank 0 to the predecessor. It still falsely rejects an
identical re-copy that does not preserve mtimes. That is a design change beyond this comment.

## Patch (against 85d4949f4c; also at `logs/pr-threads/22731-human-startup-287.patch`)

Blob ids in the `index` lines match 85d4949f4c, so `git apply --3way` also works.

```diff
diff --git a/docs/source/features/wide-ep-fault-tolerance.md b/docs/source/features/wide-ep-fault-tolerance.md
index b93016b..3710bd0 100644
--- a/docs/source/features/wide-ep-fault-tolerance.md
+++ b/docs/source/features/wide-ep-fault-tolerance.md
@@ -45,6 +45,9 @@ reason, but not all of them: see [Limitations](#limitations) for what it checks
 - Each node's GPUs given to one deployment. A restarted node supervisor starts a rank's replacement only once NVML
   lists no compute process on that rank's GPU. A GPU that NVML cannot check counts as a replacement that could not
   start.
+- The same checkpoint on every node, unchanged while the deployment runs. A replacement loads it again from rank 0's
+  model path and starts only if the checkpoint's JSON files and the names and sizes of its SafeTensors files match
+  rank 0's, so it does not detect weight files replaced by others of the same names and sizes.
 - Room in each rank's KV cache pool for its share of a lost node's experts, which startup checks: a refusal names the
   GiB a rank needs and, when a `free_gpu_memory_fraction` of at most 1 would give it, that fraction; otherwise it
   asks for more ranks. For DeepSeek-R1 NVFP4 with `num_slots: 256`
diff --git a/tensorrt_llm/_torch/distributed/membership/FAULT_TOLERANCE_DEVELOPER_GUIDE.md b/tensorrt_llm/_torch/distributed/membership/FAULT_TOLERANCE_DEVELOPER_GUIDE.md
index d2e71a1..fe28760 100644
--- a/tensorrt_llm/_torch/distributed/membership/FAULT_TOLERANCE_DEVELOPER_GUIDE.md
+++ b/tensorrt_llm/_torch/distributed/membership/FAULT_TOLERANCE_DEVELOPER_GUIDE.md
@@ -233,9 +233,9 @@ poll of free device memory, at most once a second, finds it free.
    loads, so the survivors have released the memory they imported from its predecessor. The authority assigns the
    next incarnation at the hello.
 2. Isolated startup: the replacement starts with membership {itself}, replays the startup record (see below), checks
-   the fingerprint (version and checkpoint `config.json`), adopts its predecessor's tuned tactics (each rank publishes
-   its own under `tuned_tactics/<rank>`, because some MoE cache keys hold the rank's expert offset), and reattaches
-   the host weights its rank wrote.
+   the fingerprint (the version, the checkpoint's JSON files, and the names and sizes of its SafeTensors files),
+   adopts its predecessor's tuned tactics (each rank publishes its own under `tuned_tactics/<rank>`, because some MoE
+   cache keys hold the rank's expert offset), and reattaches the host weights its rank wrote.
 3. It reports `joining_ready`. The authority proposes adding it; admission uses the same INSTALL path as a failover.
 4. A replacement that fails before it served 600 s, counted from its first `COMMITTED` listing, is restarted after a
    backoff (1 s, doubling). A replacement with no startup progress for 1800 s, or not connected 1800 s after it
diff --git a/tensorrt_llm/_torch/distributed/membership/startup.py b/tensorrt_llm/_torch/distributed/membership/startup.py
index bea4017..e22448f 100644
--- a/tensorrt_llm/_torch/distributed/membership/startup.py
+++ b/tensorrt_llm/_torch/distributed/membership/startup.py
@@ -281,11 +281,25 @@ def _peers_to_wait_for(ranks_without_host_weights: Callable[[], list[int]]) -> l
 
 
 def startup_fingerprint(worker_main_args: dict) -> str:
-    """Return a digest of the TensorRT-LLM version and the checkpoint's ``config.json``."""
+    """Return a digest of the TensorRT-LLM version and the checkpoint's files.
+
+    The digest covers the checkpoint's JSON files (``config.json``, the quantization configuration,
+    the SafeTensors index) by their bytes and its SafeTensors files by their names and sizes. It
+    leaves out the weights' bytes, which take minutes to read, and modification times, which differ
+    between copies of the checkpoint on different nodes.
+    """
     digest = hashlib.sha256(__version__.encode())
     model_dir = worker_main_args.get("hf_model_dir")
-    if model_dir is not None and Path(model_dir, "config.json").is_file():
-        digest.update(Path(model_dir, "config.json").read_bytes())
+    if model_dir is None:
+        return digest.hexdigest()
+    for path in sorted(Path(model_dir).glob("*.json")):
+        if path.is_file():
+            data = path.read_bytes()
+            digest.update(f"{path.name}\0{len(data)}\0".encode())
+            digest.update(data)
+    for path in sorted(Path(model_dir).glob("*.safetensors")):
+        if path.is_file():
+            digest.update(f"{path.name}\0{path.stat().st_size}\0".encode())
     return digest.hexdigest()
 
 
diff --git a/tests/unittest/_torch/distributed/test_startup_group.py b/tests/unittest/_torch/distributed/test_startup_group.py
index 5db4a17..2640155 100644
--- a/tests/unittest/_torch/distributed/test_startup_group.py
+++ b/tests/unittest/_torch/distributed/test_startup_group.py
@@ -964,8 +964,30 @@ def test_replacement_reports_replayed_collectives_as_progress(store, launched, m
     ]
 
 
-def test_mismatched_replacement_refuses_to_start(store, launched, monkeypatch, tmp_path):
-    (tmp_path / "config.json").write_text('{"num_hidden_layers": 2}')
+def _write_checkpoint(model_dir):
+    """Write a checkpoint of two SafeTensors shards, their index and the model's configuration."""
+    (model_dir / "config.json").write_text('{"num_hidden_layers": 2}')
+    (model_dir / "model.safetensors.index.json").write_text(
+        '{"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}'
+    )
+    (model_dir / "model-1.safetensors").write_bytes(b"1" * 8)
+    (model_dir / "model-2.safetensors").write_bytes(b"2" * 8)
+
+
+@pytest.mark.parametrize(
+    "change",
+    [
+        lambda model_dir: (model_dir / "config.json").write_text('{"num_hidden_layers": 3}'),
+        lambda model_dir: (model_dir / "hf_quant_config.json").write_text('{"quantization": {}}'),
+        lambda model_dir: (model_dir / "model-2.safetensors").write_bytes(b"2" * 4),
+        lambda model_dir: (model_dir / "model-2.safetensors").rename(
+            model_dir / "model-3.safetensors"
+        ),
+    ],
+    ids=["config", "quantization_config", "shard_size", "shard_name"],
+)
+def test_mismatched_replacement_refuses_to_start(store, launched, monkeypatch, tmp_path, change):
+    _write_checkpoint(tmp_path)
     # The configuration comes from rank 0, so only the version and the checkpoint can differ.
     args = {"hf_model_dir": str(tmp_path), "llm_args": SimpleNamespace(max_batch_size=8)}
     fingerprint = startup_fingerprint(args)
@@ -973,7 +995,7 @@ def test_mismatched_replacement_refuses_to_start(store, launched, monkeypatch, t
     startup_module._startup_store().set(
         AGREED_STARTUP_KEY, pickle.dumps({"fingerprint": fingerprint})
     )
-    (tmp_path / "config.json").write_text('{"num_hidden_layers": 3}')
+    change(tmp_path)
     _rank_0_args(**args)
     monkeypatch.setenv(FAULT_TOLERANCE_RANK_ENV, "2,4,4,1")
     ended = []
@@ -986,6 +1008,22 @@ def test_mismatched_replacement_refuses_to_start(store, launched, monkeypatch, t
     assert "TensorRT-LLM version or checkpoint" in ended[0][1]
 
 
+def test_fingerprint_matches_copies_of_the_checkpoint(tmp_path):
+    """Check that the fingerprint ignores what copies of a checkpoint on other nodes can differ in.
+
+    Those are modification times and files that the checkpoint loader does not read, but not the
+    sizes of the SafeTensors files.
+    """
+    _write_checkpoint(tmp_path)
+    args = {"hf_model_dir": str(tmp_path)}
+    fingerprint = startup_fingerprint(args)
+    os.utime(tmp_path / "model-1.safetensors", ns=(0, 0))
+    (tmp_path / "README.md").write_text("A copy of the checkpoint")
+    assert startup_fingerprint(args) == fingerprint
+    (tmp_path / "model-1.safetensors").write_bytes(b"1" * 4)
+    assert startup_fingerprint(args) != fingerprint
+
+
 def test_rank0_publishes_args_without_ipc_keys(store, launched, monkeypatch):
     """Check that rank 0 starts the authority, publishes arguments without IPC keys, and joins."""
     from tensorrt_llm.executor.utils import WorkerCommIpcAddrs
```

## Checks done (on copies under `$TMPDIR`, no checkout touched)

- `git apply --check` passes on plain copies of 85d4949f4c and of 02f968d367. The feature-page hunk lands at offset
  +2 on 02f968d367. `startup.py` and `test_startup_group.py` have no diff between the two commits.
- `python3 -m py_compile` passes on both changed Python files. ruff 0.9.4 (the pinned pre-commit rev), `check` and
  `format --check` with the repo's `pyproject.toml`, reports all checks passed and both files already formatted.
- I ran the test scenarios in plain Python against both functions, extracted from the files. The login node cannot
  import `tensorrt_llm`, so this is a component check, not the pytest run:

  | scenario | 85d4949f4c | patched |
  |---|---|---|
  | `config.json` changed: refused | yes | yes |
  | `hf_quant_config.json` added: refused | no | yes |
  | shard size changed: refused | no | yes |
  | shard renamed: refused | no | yes |
  | mtime changed and README added: still matches | yes | yes |
  | missing directory or broken symlink: no exception | yes | yes |
  | Hub-style snapshot of symlinks to blobs equals a real copy | yes | yes |

- The tests fail without the fix. With the old `startup_fingerprint`, the `quantization_config`, `shard_size` and
  `shard_name` cases pass the fingerprint, then fail fast in `StartupRecord.replay` with `KeyError: 'values'`
  (`startup_record.py:144`), so there is no store wait. `test_fingerprint_matches_copies_of_the_checkpoint` fails on
  its last assert. The `config` case passes both before and after the fix.

## Pytest (in the TRT-LLM container, no GPU; for example the dev pack with `SKIP_BUILD=1`)

```bash
pytest -v -m cpu_only tests/unittest/_torch/distributed/test_startup_group.py \
  -k "mismatched_replacement_refuses_to_start or fingerprint_matches_copies_of_the_checkpoint"
```

Expected: 5 passed. Then run the whole module (`pytest -v tests/unittest/_torch/distributed/test_startup_group.py`).
The other fingerprint users in the file pass `hf_model_dir: None`, and the new code returns the same version-only
digest for that.

## Reply the PR author could post

Agreed. The fingerprint now covers every JSON file in the checkpoint directory and the name and size of each
SafeTensors file, so a missing, truncated or requantized shard or a changed `hf_quant_config.json` stops the
replacement with status 78 before it loads. We left out content hashes, since a single SHA-256 stream over a 0.4 to
1.3 TB DeepSeek-R1 checkpoint takes 4 to 14 minutes, and modification times, since faithful copies on different nodes
differ in them. For a Hub model, rank 0's model path is the snapshot directory of one commit, which every replacement
loads, and shards overwritten with files of the same names and sizes remain an operator error that the feature page's
Requirements now state.

## For the lead

- If the patch lands, update `DESIGN.md:418`, which says "Fingerprint (version, checkpoint `config.json`)".
- Files touched: `tensorrt_llm/_torch/distributed/membership/startup.py`,
  `tests/unittest/_torch/distributed/test_startup_group.py`,
  `tensorrt_llm/_torch/distributed/membership/FAULT_TOLERANCE_DEVELOPER_GUIDE.md`,
  `docs/source/features/wide-ep-fault-tolerance.md`. 64 insertions, 9 deletions.
- The 0.4 TB NVFP4 size is an estimate from the parameter count. The 1.58 GB/s is measured on the login node, not on
  a GB200 Grace core.

## Worker's change (14:29 PT) and the reply it needs

The worker kept this patch and added each shard's first and last MiB to the digest, because names and sizes miss
the reviewer's case: an identical `config.json`, as another release or a full fine-tune of the same architecture
has, comes with the same shard names and sizes. The cost is 2 MiB read per shard. A new parametrized case
(`shard_content`: same name and size, other bytes) fails without the sampling, and
`test_fingerprint_reads_the_end_of_each_shard` changes only the last byte of a 3 MiB shard. Both docs say what is
read. Commit 6868f91916 on refs/worker/G-review-fix, dffbd60f53 on H-review-fix. The fingerprint first appears in
E (#22729), so E and F need a variant with only the code and the test, since their tree has neither doc file;
that variant is not written yet.

Reply the PR author could post (replaces the one above):

Agreed. The fingerprint now covers every JSON file in the checkpoint directory, and the name, size, first MiB
and last MiB of each SafeTensors file. A changed `hf_quant_config.json`, or a missing, truncated, requantized or
different shard, now stops the replacement with status 78 before it loads, including a checkpoint of the same
architecture with an identical `config.json`. Hashing the whole weights would take minutes per replacement on a
DeepSeek-R1 checkpoint, and modification times differ between faithful copies on different nodes, so both stay
out. A change confined to the middle of a shard is still not detected; the feature page states it.

Reply for the round-2 heads (replaces both above; updated 17:20 PT for the final code: E 72deb6fa2d, proven
by job 9578084; G c3b914dd7c, proven by job 9579661 (gpu-queue.md RESULT 18:28). Post after G is pushed. The last sentence but two
holds on G and H, which refuse other loaders; drop it if you decide against that restriction, item R):

Agreed. The fingerprint now covers the bytes of every top-level JSON file in the checkpoint directory that is
not hidden, and the name, size, first MiB and last MiB of each weight file that the built-in HF checkpoint
loader reads: its SafeTensors files (the consolidated one only if no other exists), or without them its `.bin`
files, or else its `.pth` files. It asks the loader for that list, so the two cannot drift apart. It covers
the model and the draft model that the speculative decoding configuration names, each under its role. A
changed `hf_quant_config.json`, a missing, truncated, requantized or different shard, or a different draft
model now stops the replacement with status 78 before it loads, including a checkpoint of the same
architecture with an identical `config.json`. Weight files that the loader ignores and hidden files, which it
does not read, do not refuse a faithful copy. Fault tolerance refuses a checkpoint loader other than the
built-in HF one, since the fingerprint follows that loader's files. Hashing the whole weights would take
minutes per replacement on a DeepSeek-R1 checkpoint, and modification times differ between faithful copies on
different nodes, so both stay out. A change confined to the middle of a weight file is still not detected; the
feature page states it.
