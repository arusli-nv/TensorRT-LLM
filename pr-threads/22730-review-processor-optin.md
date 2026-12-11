# 22730 review fix: explicit opt-in for `reset_request`

Patch: `22730-review-processor-optin.patch` (against `refs/worker/H-review-fix` 03eb525766; not committed).

## What changed

- `tensorrt_llm/llmapi/thinking_budget.py`: new internal abstract class `RequestStatefulLogitsProcessor(LogitsProcessor)`
  with abstract `reset_request(self, req_id: int) -> None`. Its docstring states the contract: the PyTorch backend calls it
  before each context step of the request, whose `token_ids` hold every token the request kept, so the processor derives
  its state from that view again. Not exported from `tensorrt_llm/llmapi/__init__.py`.
- `ThinkingBudgetLogitsProcessor` and `_ChainedLogitsProcessor` subclass it. The chain forwards `reset_request` only to
  instances of it (isinstance, no `getattr`). Behavior for the built-in processors is unchanged.
- `tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py`: the context-step loop calls `reset_request` only on
  `isinstance(lp, RequestStatefulLogitsProcessor)`; the "why" comment stays.
- `tests/unittest/llmapi/test_sampling_params.py`: `test_runner_does_not_call_unrelated_reset_request_on_user_processor`,
  next to `..._recompute_rebuilds_end_progress`, reusing `_decoder_runner` and `_token_forced_by_runner`. 4 cases:
  {alone, chained with a `ThinkingBudgetLogitsProcessor`} x {plain callable, `LogitsProcessor` subclass}. The user
  processor has an unrelated `reset_request(self)` and counts its `__call__`s. The test runs the runner's context step and
  asserts the method was not called (`resets == 0`), `__call__` ran once, and, chained, the thinking-budget processor still
  forces its end token (2).

## Why the new test fails on the current code

The runner (and the chain) does `getattr(lp, "reset_request", None)` and calls the result with the request id. The user's
`reset_request(self)` takes no argument, so the call raises `TypeError: ... takes 1 positional argument but 2 were given`
inside `_execute_logit_post_processors`, before the processor's `__call__` runs. With the patch the user processor is not an
instance of the opt-in class, so it is skipped.

Torch-free harness (stub `torch` and `tensorrt_llm.sampling_params`, real `thinking_budget.py` from the old and new copies,
the runner's loop reproduced for each): old code raises that `TypeError` alone and chained; new code: `resets=0`, no error.
A thinking-budget processor inside a chain still has its progress dropped; the base class and a subclass without
`reset_request` cannot be instantiated.

## Import cycle

None added. `thinking_budget.py` imports only `torch`, `abc`, `typing` and `tensorrt_llm.sampling_params` (which imports
`tensorrt_llm.bindings` and `tensorrt_llm.logger`); `.reasoning_parser` is imported inside a function. The runner already
imports `tensorrt_llm.llmapi.llm_args`, which runs `tensorrt_llm/llmapi/__init__.py`, which already imports `thinking_budget`.

## Checks

- Apply (`git read-tree <ref>; git apply --cached --check`, temporary index): H-review-fix (03eb525766) OK, G-review-fix
  (e6eb2c93c5) OK, F-review-fix (faceedddd4) OK.
- Format: none of the three files is in the ref's legacy list, so ruff 0.9.4 in a scratch root with the ref's
  `pyproject.toml`: `check --no-fix` passed, `format --check` passed. `python3 -m py_compile` passed on all three.
- Not run: pytest (no torch/GPU on the login node), so the new test and the existing 8 cases of the recompute test
  (2 x 2 x 2) have not been executed.
