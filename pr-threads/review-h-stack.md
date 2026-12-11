# Review of `02f968d367..03eb525766`

Line references are at `03eb525766`. Reviewed statically and used a torch-free harness for the fingerprint, GPU UUID parsing, and pre-fix request snapshot. No GPU tests were run.

## 1. `3f7378c47a` — no defect found

## 2. `bd95240bfa` — no defect found

## 3. `dffbd60f53` — P1

- **A separate DSpark drafter checkpoint is never compared.** `tensorrt_llm/_torch/distributed/membership/startup.py:296–310,368` checks only `hf_model_dir`, but `tensorrt_llm/_torch/pyexecutor/model_loader.py:1054–1062` loads the drafter separately from `spec_config.speculative_model`. This configuration is documented at `docs/source/features/wide-ep-fault-tolerance.md:36–39`. If the target is identical but the replacement node has a different drafter shard at the same path, even changing its sampled bytes leaves the fingerprint identical. It passes the startup check and loads different draft weights from the surviving ranks. **Fix:** fingerprint the resolved drafter checkpoint alongside the target, with a separate digest entry for each. Add a mismatch case that changes only the drafter.
- **An unrelated JSON file can disqualify an otherwise identical checkpoint.** The wildcard at `tensorrt_llm/_torch/distributed/membership/startup.py:299–303` includes every top-level JSON file, and the check at `:368` rejects any mismatch. If the byte-identical model copies have different local `export_metadata.json` sidecars, the replacement is rejected even though these files do not feed the loader. The harness confirmed this; the existing copy test at `tests/unittest/_torch/distributed/test_startup_group.py:1012–1024` varies only a Markdown sidecar. **Fix:** use the model loader's checkpoint inputs to select JSON files; test that an unrelated JSON sidecar does not change the digest.

## 4. `a3a8870ba8` — P1

- **The stream cannot attribute an error to a prompt.** Successful chunks identify their choices (`tensorrt_llm/serve/postprocess_handlers.py:920–924`), but the error at `tensorrt_llm/serve/openai_server.py:338–346,3440–3447` has no prompt index, and the merger discards producer identity at `:3453–3456`. If two prompts both fail with different errors, neither producing a chunk, the two errors can arrive in either order and the client cannot tell which prompt to retry for which error. The new test at `tests/unittest/disaggregated/test_openai_server_stream_errors.py:154–172` has only one failure and the survivor is known. **Fix:** pass the prompt index separately to the per-prompt generator (including with a postprocessing worker) and include it on list-prompt errors; test two distinguishable errors in reverse completion order.

## 5. `76a83674a3` — P1

- **The new hook can invoke an unrelated user method with the wrong signature, even with fault tolerance off.** `tensorrt_llm/sampling_params.py:122–139` allows any callable with the documented `__call__` signature; it imposes no `reset_request` contract. A compliant processor can also have a `reset_request(self)` method for the caller to use. Its first prefill now calls that method with a request ID and raises `TypeError` at `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py:1276–1282`; the same applies when it is inside the thinking-budget chain (`tensorrt_llm/llmapi/thinking_budget.py:153–157`). The chunked-prefill correction for the built-in thinking-budget processor can apply with fault tolerance off; invoking arbitrary user methods is a separate regression. **Fix:** use an explicit internal opt-in for the built-in processor and chain, without dispatching to unrelated user attributes.

## 6. `7783595d6c` — P1

- **The regression test does not reliably establish that the reader reached the wait.** `tests/unittest/executor/test_base_worker.py:1513–1527` sets `reading` *before* `outstanding()`, and the enqueue proceeds after a 100 ms join timeout. If the reader is descheduled after `reading.set()` until the ID is stored, the successful cases can pass on the old code. The two failed-enqueue cases at `:1541–1543` pass on the old code regardless of that ordering: it already returns an empty map for a first enqueue that never returns an ID and the old ID for a failed resubmit. **Fix:** signal from inside the condition wait (or instrument its predicate), assert that the reader is blocked before releasing the enqueue, and verify it unblocks after both return and raise.

## 7. `03eb525766` — P1

- **Incidental stdout changes the GPU ordinal mapping.** `tensorrt_llm/llmapi/_llmapi_node_supervisor.py:1044–1061` treats every whitespace-separated stdout token as a UUID, and `:641–644` selects by its index. If `sitecustomize` prints a one-word banner and CUDA lists `[free_gpu, held_gpu]`, rank 7 on a two-rank node should use CUDA ordinal `7 % 2 = 1` (held). Instead, it selects `7 % 3 = 1` from `[banner, free_gpu, held_gpu]`, and can start on the held GPU. The harness confirmed that a banner is accepted as part of the list. **Fix:** frame the result with a dedicated channel or tagged record, validate all UUIDs, and fail closed on malformed output. Test startup chatter before a two-GPU list.
- **The synchronous probe can defer shutdown and start a rank after SIGTERM.** `tensorrt_llm/llmapi/_llmapi_node_supervisor.py:338–345,370–373` checks `_signum` before supervising ranks. A SIGTERM arriving during the probe sets `_signum` and wakes the loop (`:195–209`), but `_replace` can still call `_start` (`:615–620`) once the probe returns; `subprocess.run` can block the loop for ten seconds (`:1045–1054`; timeout at `:63`). This is longer than the launcher window noted at `:198–199`. **Fix:** let the selector watch the probe child and its deadline, and make replacement decisions only after processing pending shutdown events.

## Worker's verdicts (15:08 PT, each checked in the code at 03eb525766)

- 3, drafter: fixed. The docs list DSpark with a drafter checkpoint of its own as supported
  (wide-ep-fault-tolerance.md:36-39), and model_loader.py:1054-1062 loads it from
  spec_config.speculative_model, which startup_fingerprint (startup.py:285-311) never reads. worker_main_args
  carries llm_args (executor.py:629-633). Patch: 22731-review-fingerprint-draft.*.
- 3, unrelated JSON: kept. A differing sidecar refuses the replacement with the mismatch error, which fails
  closed. Any top-level JSON can feed loading (config, quantization, generation, tokenizer, the SafeTensors
  index), so an allowlist would drift from the loader. The operator contract is identical top-level JSON files.
- 4, error attribution: kept. The error event is main's _stream_error_event format, which #22507 (d8811de8a1)
  uses too. Naming the prompt in it is an API change outside this thread; noted for the user in item R.
- 5, reset_request by name: fixed. Any callable may be a processor (sampling_params.py:122-139), so the
  getattr at runner.py:1276-1282 can call an unrelated user method with FT off. Now an explicit opt-in class.
  Patch: 22730-review-processor-optin.*.
- 6, enqueue test: tightened, not a defect in practice. A false pass on the old code needs the reader
  descheduled for over 100 ms between reading.set() and the read. The test will assert that the reader is still
  blocked when the enqueue returns. The failed-enqueue cases test the fix's own failure path (no hang).
- 7, stdout: fixed. The listing fails closed on any line that is not a GPU UUID.
- 7, SIGTERM during the probe: fixed. on_signal (:195-207) only sets _signum, and _replace (:614-621) starts the
  replacement without checking it. _replace now returns when a signal is pending, and the next step stops the
  node. The probe still blocks the loop for its duration; the H job's smoke measures that time.
  Patch: 22731-review-supervisor-probe.*.
