# 22731 review fix: supervisor GPU probe (patch, not committed)

Patch: `22731-review-supervisor-probe.patch`, against `refs/worker/H-review-fix` (03eb525766).
Files: `tensorrt_llm/llmapi/_llmapi_node_supervisor.py`, `tests/unittest/llmapi/test_node_supervisor.py`.

## What changed

1. `_cuda_gpu_uuids` split stdout on whitespace, so any other output of the listing child (a
   `sitecustomize` banner, a library's print) shifted the list and the supervisor checked another
   GPU. It now splits by line and accepts the listing only if every line passes the new
   `_is_gpu_uuid`: `GPU-` plus `str(uuid.UUID(...))` of the rest, i.e. the 8-4-4-4-12 lowercase hex
   form that `_print_gpu_uuids` prints (uppercase, braces, `urn:uuid:`, no dashes, blank lines,
   surrounding spaces are rejected). Otherwise it raises `RuntimeError` with the repr of stdout.
   `_waits_for_gpu` already counts a `RuntimeError` as a replacement that could not start.
2. `_replace` returned to the caller only when `_waits_for_gpu` said wait. A SIGTERM during the
   probe (up to `_GPU_UUIDS_TIMEOUT_S`) only set `_signum`, and the replacement still started.
   `_replace` now also returns without starting when `self._signum is not None`; the next `_step`
   stops the node.

## Tests

- `test_restarted_supervisor_starts_nothing_on_unexpected_gpu_listing`: the fake `cuda.bindings.driver`
  prints `cuda ready` on import (`FAKE_CUDA_STDOUT`), so the child's stdout is `cuda ready`, then
  the two UUIDs. Asserts no start, one failed replacement for each of ranks 2 and 3, and that
  `_cuda_gpu_uuids` raises `RuntimeError` naming the output. Fails on 03eb525766: the four tokens
  `cuda`, `ready`, free, held become the list, rank 2 (`2 % 4`) is checked on the free GPU,
  and starts, so `started == []` fails (`[2]`).
- `test_restarted_supervisor_starts_no_replacement_after_signal_during_gpu_check`: the fake
  `_gpu_compute_processes` calls `supervisor.on_signal(SIGTERM)` and reports the GPU free. Asserts
  no start, no failed replacement, and that the next `_step` returns `128 + SIGTERM`. Fails on
  03eb525766: `_replace` starts rank 3 right after the check, so `started == []` fails (`[3]`).
- Shared setup moved from the existing UUID test into `_fake_cuda_environ`; that test is unchanged
  in behavior.

## Checks (scratch copies, torch-free)

- Harness: pytest, torch and tensorrt_llm stubbed, the three UUID-probe tests run as plain
  functions on copies. New code: 3 pass (the existing UUID test and both new). Old code
  (03eb525766 source + new tests): the existing test passes, both new tests fail at
  `assert started == []`. The listing child ran for real with the fake driver. `_is_gpu_uuid`
  checked on 12 forms.
- Apply: `git apply --cached --check` passes on `refs/worker/H-review-fix` (03eb525766) and on
  `refs/worker/G-review-fix` (e6eb2c93c5), each in a throwaway index.
- Format: neither file is in the ref's legacy list (`pyproject.toml` has no entry for either), so
  ruff 0.9.4 `format --check` and `check` in a scratch root with H's `pyproject.toml`: clean.
  `python3 -m py_compile` on both files: clean.

## Not verified

- Real pytest (no pytest or torch on the login node): the harness replaces fixtures and the
  `_timings` fixture, and the module's other tests were not run.
- G's `pyproject.toml` and files were checked for the legacy list and patch applicability only;
  ruff was not rerun with G's `pyproject.toml`.
