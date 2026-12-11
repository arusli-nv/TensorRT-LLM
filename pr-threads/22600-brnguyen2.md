# #22600 (A): brnguyen2's two optional nits, Dec 4 13:42 PT (review: APPROVED, models-devs)

Verified by the PR worker at A's head 102cac8c16. Neither nit is a bug. Both threads belong to a human
reviewer, so the user answers them; nothing was posted.

## Thread 1, modeling_speculative.py:2134 (a shared helper for settings the drafter inherits)
Verdict: a fair follow-up, no change needed here.
- Four draft-config load sites now pass `enable_wide_ep_fault_tolerance`: :1846, :2133, :2157 and :2181. All
  four also go through `_draft_loader_moe_kwargs` (:1598). That helper also feeds the quant-config load in
  `_replacement_mtp_model_config` (:92), so it cannot carry engine settings as it is.
- The reviewer's side remark holds on origin/main too. `use_low_precision_moe_combine` reaches one draft site
  only (main :1819, A :1842); the Eagle3 and external-drafter sites do not pass it. That is main's gap, outside
  this PR and outside fault tolerance.

Reply draft (PR author):
> Thanks. I'd keep this PR to the fault-tolerance flag. A shared helper for the engine settings a drafter
> inherits is the right follow-up, and it should cover `use_low_precision_moe_combine` too, since that one only
> reaches the replacement-MTP site today. I'll open an issue for it.

## Thread 2, test_modeling_speculative.py:211 (assert the resulting draft_config, not the loader kwarg)
Verdict: no bug; the suggested assertion is optional.
- The Mistral path replaces the loaded config with `_copy_model_config_with_moe_selection(...)` (:2144) only when
  `draft_moe_selection` is set. That helper ends in `ModelConfig.copy_with(**changes)` (model_config.py:586), a
  shallow copy that changes only `moe_backend`, `moe_tactic` and, when given, `quant_config_dict`. So the flag
  survives the copy.
- The suggested assertion covers the copy only if the test also sets a draft MoE selection. The test's target
  config has none, so no copy runs.

Reply draft (PR author), if you keep the test as it is:
> Thanks. `_copy_model_config_with_moe_selection` goes through `ModelConfig.copy_with`, a shallow copy that
> changes only the MoE selection fields, so the flag survives it. I'll keep the test minimal here.

If you want the stronger test instead, the worker can prepare it as one commit on A's head. The fake loader would
pass the flag through, the test would assert `model.draft_config.enable_wide_ep_fault_tolerance == enabled`, and a
case with a draft MoE selection would cover the copy. The push would ask for re-approval.
