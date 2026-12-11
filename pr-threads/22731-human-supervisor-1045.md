# PR #22731 human thread: `tensorrt_llm/llmapi/_llmapi_node_supervisor.py:1045` (chienchunhung)

**Verdict: real, fix below.** At 85d4949f4c a restarted node supervisor looks up the GPU of a rank it did not
start with `nvmlDeviceGetHandleByIndex(int(gpu))`, where `gpu` is an index in CUDA's numbering. By default CUDA
numbers the GPUs fastest first, while NVML numbers them its own way, by PCI bus id in practice. So the check can
read a different GPU from the one the replacement then uses. The patch lists the UUIDs of the ranks' GPUs once
through the CUDA driver, in a child process with the replacement's environment, and queries NVML only by UUID. It
touches two files, and its unit test needs no GPU. The same code is at the stack top 02f968d367, where both files
are byte-identical, and the patch applies there unchanged.

Round 2 (worker, 17:05 PT). The patch and checks below are round 1's. The round-2 supervisor commit is G's bfb1aad6fa
and H's 46e54e6ee6, each the parent of its head (G c3b914dd7c, H 16176bf851, refs/worker/{G,H}-review-fix; blind
reviews 22969c7f and e7a56764, 0 open P0 or P1; at 17:30 its test fixture's fake listing gained the node's GPUS
GPUs, after the first heads failed 3 tests on a GPU host, gpu-queue.md RESULT 17:30). The child writes the UUIDs as ASCII records to a pipe passed to it, not to stdout, so
output at its startup cannot change the listing, and it ends with the supervisor, as a rank's exec does. The
supervisor refuses a listing with any other record, an empty one, or one that gives two of the node's ranks the
same GPU. A signal that arrives during a check stops the node before that replacement starts, and no further GPU
is checked. `check_llm_args` refuses `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` in `env_overrides`, and the
feature page's Requirements bullet asks for them, if set, in the launch environment, the same for every rank of a
node. The `--gpu-uuids` mode and the GPU smoke command below are gone: H's job runs
`tools/gpu_uuids_smoke.sh`, which calls `_cuda_gpu_uuids` directly. H is proven by job 9579662 (18:19): its
fix arm passed 839 tests, and the smoke listed the 4 GPUs in 0.895 s and printed "PASS NVML indices 3 and 1"
and "PASS abbreviated UUID" (gpu-queue.md RESULT 18:21). G is proven by job 9579661 (18:27): the fix arm
passed 826 tests; control-supervisor (round 1's CUDA-index pick and NVML lookup by index) failed exactly the 5
tests review e7a56764 named, test_restarted_supervisor_checks_gpu_by_its_cuda_uuid among them, and
control-gpu-checks (round 1's supervisor, without these checks) failed exactly its 9 (gpu-queue.md RESULT 18:28).

The comment: "If CUDA and NVML enumerate devices differently, the numeric index here can check a different GPU from
the one the replacement will use. Please resolve the CUDA device to a UUID in the replacement's environment and query
NVML by that UUID."

## Trace at 85d4949f4c

Lines are in `tensorrt_llm/llmapi/_llmapi_node_supervisor.py` unless noted.

- `:607-609` `_replace` calls `_waits_for_gpu(rank, now_s)` before it starts a replacement.
- `:617-627` the check covers a rank whose last process a previous supervisor started, as after a node supervisor
  restart or `--rejoin`. `:628` returns early for a rank this supervisor started, since reaping proves its end.
- `:630-634` the GPU list is the replacement's `CUDA_VISIBLE_DEVICES` entries. When the variable is unset, it is
  `"0"` to `"N-1"`, with N from `_local_gpu_count` (`:1024-1028`, the count of `/dev/nvidia[0-9]*`).
- `:637-638` `gpu = gpus[rank % len(gpus)]`, commented "as BaseWorker._configure_device does".
  `tensorrt_llm/executor/base_worker.py:183-190` picks `self.global_rank % torch.cuda.device_count()` and calls
  `torch.cuda.set_device`, so the worker's GPU is an ordinal in CUDA's numbering.
- `:640` calls `_gpu_compute_processes(gpu)`. `:1044-1047` sends a digit string to
  `pynvml.nvmlDeviceGetHandleByIndex(int(gpu))` (`:1045`, the commented line) and anything else to
  `nvmlDeviceGetHandleByUUID(gpu)`.
- `:134` and `:585` give the replacement `{**membership.rank_env(environ), TLLM_FAULT_TOLERANCE_RANK: ...}`.
  `tensorrt_llm/_torch/distributed/membership/records.py:70,82-88,103-118` drops only the `OMPI_`, `PMIX_`, `PMI_`,
  `PRTE_` and `SLURM_` variables, so the ranks' `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` reach the
  replacement unchanged. Nothing in `trtllm-llmapi-launch`, `_wide_ep_fault_tolerance.py`, `mpi_session.py`,
  `_mpirun_job.py`, `executor/worker.py` or `executor/base_worker.py` sets either variable.
- `:1170-1172` `main()` sets `CUDA_VISIBLE_DEVICES=""` for the supervisor's own process, so the supervisor cannot
  ask CUDA itself.

So NVML's index lookup gets a CUDA index. It is either a `CUDA_VISIBLE_DEVICES` entry, which CUDA reads in
`CUDA_DEVICE_ORDER` order, or a CUDA ordinal. The modulus also uses the entry count, while CUDA stops at the first
invalid entry, so `len(gpus)` can differ from the worker's `device_count`.

## Facts checked against the CUDA, NVML, Slurm and cuda-python sources

- CUDA Programming Guide, environment variables, 5.2.1.2: `CUDA_DEVICE_ORDER` defaults to `FASTEST_FIRST`, "enumerated
  from fastest to slowest using a simple heuristic", and `PCI_BUS_ID` orders by PCI bus id. `CUDA_VISIBLE_DEVICES`
  takes indices in that order, GPU UUIDs, for which "abbreviated forms are allowed", and MIG ids.
- `nvml.h` (NVIDIA/go-nvml `gen/nvml/nvml.h:5195-5199`, `nvmlDeviceGetHandleByIndex_v2`): "The order in which NVML
  enumerates devices has no guarantees of consistency between reboots. For that reason it is recommended that devices
  be looked up by their PCI ids or UUID." and "Note: The NVML index may not correlate with other APIs, such as the
  CUDA device index." Its device count also includes devices whose lookup returns `NVML_ERROR_NO_PERMISSION`.
- Slurm `gres.html`: "NVML (which powers the nvidia-smi tool) numbers GPUs in order by their PCI bus IDs. For this
  numbering to match the numbering reported by CUDA, the CUDA_DEVICE_ORDER environmental variable must be set to
  CUDA_DEVICE_ORDER=PCI_BUS_ID." Under cgroup device constraints, a job allocated `/dev/nvidia1` gets
  `CUDA_VISIBLE_DEVICES=0`.
- cuda-python 13, `cuda_bindings_13/cuda/bindings/driver.pyx`: `cuInit` returns `(CUresult,)`. `cuDeviceGetCount`
  and `cuDeviceGet` return `(CUresult, value)`. `cuDeviceGetUuid` returns `(CUresult, CUuuid)`, and `CUuuid.bytes`
  is `PyBytes_FromStringAndSize(..., 16)`, the MIG UUID for a MIG device. `requirements.txt:10,24` require
  `cuda-python>=13` and `nvidia-ml-py>=13`.
- `git grep` finds `CUDA_DEVICE_ORDER` nowhere in `tensorrt_llm/` at 85d4949f4c or at main 678cdbf0ee.

## When it bites

| Ranks' configuration | At 85d4949f4c | With the patch |
|---|---|---|
| `CUDA_DEVICE_ORDER` unset, index entries or none, identical GPUs per node such as GB200 NVL72 | usually right, since identical GPUs give the heuristic nothing to reorder, but neither CUDA nor NVML promises it | right by construction |
| `CUDA_DEVICE_ORDER` unset, mixed GPU models on a node | wrong GPU: the replacement can start beside the old process, or wait on a GPU that another rank's replacement holds and be given up after 1800 s | right |
| `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and NVML sees the same GPUs as CUDA | right | right |
| cgroup-limited GPUs without a container, with relative `CUDA_VISIBLE_DEVICES` | NVML's index 0 can be a GPU outside the job, so `NO_PERMISSION` gives the rank up after 3 checks, or the check reads a wrong GPU | right |
| full UUID entries | right, `:1047` | right |
| abbreviated UUID entries, which CUDA accepts | NVML finds no such UUID, so the rank is given up after 3 checks | right, CUDA returns the full UUID |
| MIG entries | out of scope for Wide-EP | out of scope, fails closed |

The cgroup row follows from the Slurm and NVML statements above. I did not reproduce it on a machine.

## The fix

- Resolve once, lazily. A supervisor's first GPU check runs `python _llmapi_node_supervisor.py --gpu-uuids` with the
  ranks' environment, `self._environ`, which the replacement gets plus its rank variable. The child calls `cuInit`,
  `cuDeviceGetCount`, `cuDeviceGet` and `cuDeviceGetUuid` and prints `GPU-<uuid>` per CUDA ordinal. That is the
  string NVML uses, and main's `get_device_uuid` (`tensorrt_llm/_torch/utils.py:613-618`) builds the same one. None
  of these calls creates a context, so the child adds no compute process and uses no GPU memory. The supervisor
  caches the list, since the ranks' environment and the node's GPUs do not change while it runs. A failed listing
  is not cached.
- Select the GPU as the worker does: `uuids[rank % len(uuids)]`, now with CUDA's own device count.
- Query NVML only by UUID: `_gpu_compute_processes` drops its index branch. Main also looks GPUs up by UUID in
  `tensorrt_llm/_torch/memory/monitor/capability.py:198-202` ("By UUID, not by index"). It maps a CUDA device
  through the CUDA driver in `tensorrt_llm/_torch/pyexecutor/kv_cache/remote_donor.py:80-95`, with
  `cuDeviceGetPCIBusId` and then `nvmlDeviceGetHandleByPciBusId`.
- Failures keep the current contract. A child error, a CUDA error or the 10 s timeout raises `RuntimeError`. That
  counts as a replacement that could not start, exactly like an NVML failure, with the same backoff and the same
  give-up after `_MAX_FAILED_REPLACEMENTS`. A ranks' environment without a GPU keeps the early return.
- Cost: at most one child per supervisor lifetime, and only on a restarted supervisor that replaces a rank it did not
  start. A fresh deployment never runs it. The loop blocks for the child's start, the cuda-python import and
  `cuInit`, which I expect to take well under a second with persistence mode. It is bounded at 10 s, below
  `DEAD_TIMEOUT_S` (60 s). It is not measured on a GPU yet; the GPU smoke below measures it.

Rejected alternatives:
- Mapping through NVML alone is right only with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and NVML seeing exactly the ranks'
  GPUs. It cannot model fastest-first.
- Setting `CUDA_DEVICE_ORDER=PCI_BUS_ID` for the ranks would change which GPU a rank uses compared with fault
  tolerance off.
- Main's torch-based `get_device_uuid` in the child would import torch and TensorRT-LLM, about 10 s.
- The PCI bus id, as `remote_donor.py` uses, would work equally well. The UUID follows the reviewer and the lookup
  this function already has.

Limitation: `cuDeviceGetUuid` gives a MIG device its MIG UUID, and the `GPU-` prefix does not match NVML's `MIG-`
UUIDs. So a MIG GPU fails closed and counts as a replacement that could not start. Wide-EP runs on whole GPUs, so
supported deployments do not change.

## Patch against 85d4949f4c

The same patch, byte-identical, is in `.wideep-ft-runs/claude/logs/pr-threads/22731-human-supervisor-1045.patch`.
Files: `tensorrt_llm/llmapi/_llmapi_node_supervisor.py` and `tests/unittest/llmapi/test_node_supervisor.py`.

```diff
diff --git a/tensorrt_llm/llmapi/_llmapi_node_supervisor.py b/tensorrt_llm/llmapi/_llmapi_node_supervisor.py
--- a/tensorrt_llm/llmapi/_llmapi_node_supervisor.py
+++ b/tensorrt_llm/llmapi/_llmapi_node_supervisor.py
@@ -33,6 +33,7 @@
 import sys
 import threading
 import time
+import uuid
 from dataclasses import dataclass
 from types import FrameType
 from typing import TYPE_CHECKING, Callable, NoReturn
@@ -56,6 +57,10 @@
 _HEALTHY_SERVING_S = 600.0
 # Run as ``_SCRIPT --exec-rank <supervisor PID> <command>``, this script execs a rank's command.
 _EXEC_RANK = "--exec-rank"
+# Run as ``_SCRIPT --gpu-uuids``, this script prints the UUIDs of the GPUs in CUDA's numbering.
+_GPU_UUIDS = "--gpu-uuids"
+# How long the CUDA driver may take to list the GPUs, while the supervisor's loop waits.
+_GPU_UUIDS_TIMEOUT_S = 10.0
 _SCRIPT = os.path.abspath(__file__)
 
 
@@ -164,6 +169,9 @@
         self._replacement_due_s: dict[int, float] = {}
         # Per rank this supervisor has not started, since when a process runs on its GPU.
         self._gpu_in_use_since_s: dict[int, float] = {}
+        # The UUIDs of the GPUs in CUDA's numbering in the ranks' environment, listed at the first
+        # check of a GPU.
+        self._gpu_uuids: list[str] | None = None
         self._first_failure: int | None = None
         self._signum: int | None = None
         self._signal_handled = False
@@ -622,30 +630,24 @@
         wait for the GPU, up to the rendezvous timeout. Then give the rank up.
 
         Any process on the GPU counts. Each rank holds a context only on its own GPU, and NVML may
-        report the PIDs of another PID namespace. A GPU that NVML cannot check counts as a
-        replacement that could not start.
+        report the PIDs of another PID namespace. NVML finds the GPU by the UUID that CUDA gives it
+        in the ranks' environment, since NVML may number the GPUs differently. A GPU that CUDA
+        cannot list or NVML cannot check counts as a replacement that could not start.
         """
-        if rank in self._processes:
+        if rank in self._processes or not _local_gpu_count(self._environ):
             return False
-        visible = self._environ.get("CUDA_VISIBLE_DEVICES")
-        if visible is None:
-            gpus = [str(index) for index in range(_local_gpu_count(self._environ))]
-        else:
-            gpus = [device for device in visible.split(",") if device]
-        if not gpus:
-            return False
-        # The GPU that the rank's worker selects, as BaseWorker._configure_device does.
-        gpu = gpus[rank % len(gpus)]
         try:
+            if self._gpu_uuids is None:
+                self._gpu_uuids = _cuda_gpu_uuids(self._environ)
+            # The GPU that the rank's worker selects, as BaseWorker._configure_device does.
+            gpu = self._gpu_uuids[rank % len(self._gpu_uuids)]
             pids = _gpu_compute_processes(gpu)
         except RuntimeError as error:
             self._logger.error(
                 f"Cannot start a replacement of rank {rank}: cannot check that no process runs on "
-                f"its GPU {gpu}: {error}"
-            )
-            self._count_failed_replacement(
-                rank, f"its GPU {gpu} could not be checked: {error}", now_s
+                f"its GPU: {error}"
             )
+            self._count_failed_replacement(rank, f"its GPU could not be checked: {error}", now_s)
             return True
         if not pids:
             return False
@@ -1028,8 +1030,39 @@
     return len(glob.glob("/dev/nvidia[0-9]*"))
 
 
+def _cuda_gpu_uuids(environ: dict[str, str]) -> list[str]:
+    """Return the UUIDs of the GPUs that CUDA numbers 0, 1, ... in a process with ``environ``.
+
+    NVML numbers the GPUs its own way. CUDA numbers them fastest first unless CUDA_DEVICE_ORDER is
+    PCI_BUS_ID, and then as CUDA_VISIBLE_DEVICES lists them, by index in that order or by UUID,
+    possibly abbreviated. The supervisor uses no GPU, so a child process with ``environ`` asks the
+    CUDA driver, which needs no context on a GPU to answer.
+
+    Raises:
+        RuntimeError: The CUDA driver cannot list them.
+    """
+    try:
+        listed = subprocess.run(  # nosec B603
+            [sys.executable, _SCRIPT, _GPU_UUIDS],
+            env=environ,
+            stdin=subprocess.DEVNULL,
+            capture_output=True,
+            text=True,
+            timeout=_GPU_UUIDS_TIMEOUT_S,
+        )
+    except (OSError, subprocess.SubprocessError) as error:
+        raise RuntimeError(f"the CUDA driver cannot list the GPUs: {error}") from error
+    uuids = listed.stdout.split()
+    if listed.returncode != 0 or not uuids:
+        raise RuntimeError(
+            f"the CUDA driver cannot list the GPUs (exit status "
+            f"{_exit_status(listed.returncode)}): {listed.stderr.strip()}"
+        )
+    return uuids
+
+
 def _gpu_compute_processes(gpu: str) -> list[int]:
-    """Return the PIDs of the compute processes on ``gpu``, an index or a UUID.
+    """Return the PIDs of the compute processes on the GPU with UUID ``gpu``.
 
     Raises:
         RuntimeError: NVML cannot list them.
@@ -1041,10 +1074,7 @@
     try:
         pynvml.nvmlInit()
         try:
-            if gpu.isdigit():
-                handle = pynvml.nvmlDeviceGetHandleByIndex(int(gpu))
-            else:
-                handle = pynvml.nvmlDeviceGetHandleByUUID(gpu)
+            handle = pynvml.nvmlDeviceGetHandleByUUID(gpu)
             return [process.pid for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)]
         finally:
             pynvml.nvmlShutdown()
@@ -1117,6 +1147,22 @@
     os.execvp(command[0], command)  # nosec B606
 
 
+def _print_gpu_uuids() -> None:
+    """Print the UUID of each GPU that CUDA numbers 0, 1, ... in this process, one per line."""
+    from cuda.bindings import driver
+
+    def checked(result: tuple):
+        error, *values = result
+        if error != driver.CUresult.CUDA_SUCCESS:
+            sys.exit(repr(error))
+        return values[0] if values else None
+
+    checked(driver.cuInit(0))
+    for ordinal in range(checked(driver.cuDeviceGetCount())):
+        device_uuid = checked(driver.cuDeviceGetUuid(checked(driver.cuDeviceGet(ordinal))))
+        print(f"GPU-{uuid.UUID(bytes=device_uuid.bytes)}")
+
+
 def main(argv: list[str] | None = None) -> NoReturn:
     # Before the imports below, which take seconds, so that a parent ending meanwhile is noticed.
     parent = os.getppid()
@@ -1235,4 +1281,7 @@
         _exec_rank(int(sys.argv[2]), sys.argv[3:])
     # The script's directory must not shadow the modules TensorRT-LLM imports.
     del sys.path[0]
-    main()
+    if sys.argv[1:] == [_GPU_UUIDS]:
+        _print_gpu_uuids()
+    else:
+        main()
diff --git a/tests/unittest/llmapi/test_node_supervisor.py b/tests/unittest/llmapi/test_node_supervisor.py
--- a/tests/unittest/llmapi/test_node_supervisor.py
+++ b/tests/unittest/llmapi/test_node_supervisor.py
@@ -64,7 +64,8 @@
 _spec = importlib.util.spec_from_file_location("_llmapi_node_supervisor", _SUPERVISOR)
 supervisor_module = importlib.util.module_from_spec(_spec)
 _spec.loader.exec_module(supervisor_module)
-# The NVML query that the autouse fixture _free_gpus replaces.
+# The CUDA and NVML queries that the autouse fixture _free_gpus replaces.
+_cuda_gpu_uuids = supervisor_module._cuda_gpu_uuids
 _gpu_compute_processes = supervisor_module._gpu_compute_processes
 
 NODE, NODES, GPUS = 1, 2, 2  # node 1 runs ranks 2 and 3 of 4
@@ -85,7 +86,15 @@
 
 @pytest.fixture(autouse=True)
 def _free_gpus(monkeypatch):
-    """Report every GPU free, since the fake ranks use none."""
+    """Report every GPU free, since the fake ranks use none.
+
+    Each GPU's UUID is its CUDA_VISIBLE_DEVICES entry.
+    """
+    monkeypatch.setattr(
+        supervisor_module,
+        "_cuda_gpu_uuids",
+        lambda environ: environ.get("CUDA_VISIBLE_DEVICES", "0").split(","),
+    )
     monkeypatch.setattr(supervisor_module, "_gpu_compute_processes", lambda gpu: [])
 
 
@@ -1115,6 +1124,76 @@
     assert supervisor._given_up == {3}
 
 
+# A fake cuda.bindings.driver for the process that lists the ranks' GPUs. CUDA numbers the GPUs
+# whose UUIDs FAKE_CUDA_GPUS lists, in that order.
+_FAKE_CUDA_DRIVER = r"""
+import os, uuid
+from types import SimpleNamespace
+
+CUresult = SimpleNamespace(CUDA_SUCCESS=0)
+_uuids = [uuid.UUID(gpu.removeprefix("GPU-")) for gpu in os.environ["FAKE_CUDA_GPUS"].split(",")]
+
+
+def cuInit(flags):
+    return (0,)
+
+
+def cuDeviceGetCount():
+    return 0, len(_uuids)
+
+
+def cuDeviceGet(ordinal):
+    return 0, ordinal
+
+
+def cuDeviceGetUuid(device):
+    return 0, SimpleNamespace(bytes=_uuids[device].bytes)
+"""
+
+
+def test_restarted_supervisor_checks_gpu_by_its_cuda_uuid(tmp_path, monkeypatch):
+    """Check the GPU that CUDA gives the rank in the ranks' environment, found in NVML by its UUID.
+
+    By default CUDA numbers the GPUs fastest first and NVML by PCI bus id, so one index can name
+    different GPUs to the two.
+    """
+    held = "GPU-8932f937-d72c-4106-c12f-20bd9faed9f6"
+    free = "GPU-3a5c1f2e-7b4d-4e6f-9a8b-0c1d2e3f4a5b"
+    package = tmp_path / "cuda" / "bindings"
+    package.mkdir(parents=True)
+    (package.parent / "__init__.py").write_text("")
+    (package / "__init__.py").write_text("")
+    (package / "driver.py").write_text(_FAKE_CUDA_DRIVER)
+    monkeypatch.setenv(SHARED_SECRET_ENV, secrets.token_hex(32))
+    environ = {
+        **os.environ,
+        "PYTHONPATH": os.pathsep.join(filter(None, (str(tmp_path), os.environ.get("PYTHONPATH")))),
+        "CUDA_VISIBLE_DEVICES": "0,1",
+        # CUDA numbers the held GPU 1, the GPU of rank 3, and NVML numbers it 0.
+        "FAKE_CUDA_GPUS": f"{free},{held}",
+    }
+    processes = {held: [SimpleNamespace(pid=4242)], free: []}
+    nvml = SimpleNamespace(
+        NVMLError=_NVMLError,
+        nvmlInit=lambda: None,
+        nvmlShutdown=lambda: None,
+        nvmlDeviceGetHandleByIndex=lambda index: [held, free][index],
+        nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
+        nvmlDeviceGetComputeRunningProcesses=lambda handle: processes[handle],
+    )
+    monkeypatch.setitem(sys.modules, "pynvml", nvml)
+    monkeypatch.setattr(supervisor_module, "_cuda_gpu_uuids", _cuda_gpu_uuids)
+    monkeypatch.setattr(supervisor_module, "_gpu_compute_processes", _gpu_compute_processes)
+    supervisor = supervisor_module.NodeSupervisor(NODE, NODES, GPUS, [], environ)
+    started = []
+    monkeypatch.setattr(supervisor, "_start", lambda rank, replacement: started.append(rank))
+    record = _record(active_mask=0b0011)
+    for rank in RANKS:
+        supervisor._replace_when_due(rank, record, 0.0)
+    assert started == [2]
+    assert supervisor._failed_replacements == {}
+
+
 def test_rank_runs_only_with_parent_death_signal(tmp_path):
     """Run no rank's command without the parent-death signal that ends it with its supervisor."""
     marker = tmp_path / "ran"
```

## Checks run here

- `git apply --check` and `git apply` on copies of both files at 85d4949f4c and at 02f968d367, which are identical:
  the patch applies, and the result is byte-identical to the edited copies.
- `python3 -m py_compile` on both changed files passes, at both commits after `git apply`.
- ruff 0.9.4, the pre-commit pin, with the repo's `pyproject.toml`: `ruff check` and `ruff format --check` pass on
  both files.
- The login node has no torch, so pytest cannot import the test module here. A scratch harness stubbed the three
  TensorRT-LLM imports and ran the new test's scenario with the test's own fake driver, through the real child:
  - 85d4949f4c: NVML lookups by index 0 and 1, and `started=[3]`. Rank 3's replacement starts on the GPU that
    process 4242 still holds, and rank 2 waits on a GPU it does not use. The new test's assertion fails.
  - Patched: lookups by the two UUIDs, `started=[2]`, rank 3 waits on its own GPU, no failed replacement, and one
    child for both ranks.
  - Patched, failure paths: a failing child counts 3 failed replacements and gives the rank up, with nothing
    cached. A CUDA error from `cuInit` counts one failed replacement, with the message "the CUDA driver cannot list
    the GPUs (exit status 1): 100".
  - Patched, autouse fake: the existing free-or-held test still checks GPUs "6" and "7". With `{}` as the
    environment and no `/dev/nvidia*`, the check is skipped as before.
  - Patched, child mode: `python _llmapi_node_supervisor.py --gpu-uuids` prints the two UUIDs in CUDA's order.
- In pytest at 85d4949f4c with only the test hunk applied, the module fails at import, since
  `supervisor_module._cuda_gpu_uuids` does not exist. The harness shows the behavioral failure behind it.
- Callers: at 02f968d367 only the supervisor and its test reference `_gpu_compute_processes` or `_waits_for_gpu`,
  and nothing in `.wideep-ft-runs/claude/tools` does.
- The sibling `22731-human-startup-287.patch` edits `docs/source/features/wide-ep-fault-tolerance.md:45`, the
  developer guide, `startup.py` and `test_startup_group.py`. This patch touches none of them, so the two stack. The
  docs' "NVML lists no compute process on that rank's GPU" stays true, so this patch leaves the docs alone.

## Pytest, CPU only

```
pytest tests/unittest/llmapi/test_node_supervisor.py -v -k "restarted_supervisor or failed_replacements_back_off or unwatched_replacement"
pytest tests/unittest/llmapi/test_node_supervisor.py -v
```

The first command runs the new test and the tests that the fixture change reaches. The second runs the whole
module, which is `cpu_only` with a 120 s timeout per test. In the dev pack:
`SKIP_BUILD=1 bash .wideep-ft-runs/claude/tools/dev_build_test.sh tests/unittest/llmapi/test_node_supervisor.py -v`.

An optional GPU smoke covers the real cuda-python path and the UUID format. Run it from the patched checkout on a
GPU node, in the dev image:

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3,1 /usr/bin/time -f %es python3 tensorrt_llm/llmapi/_llmapi_node_supervisor.py --gpu-uuids
nvidia-smi --query-gpu=index,uuid --format=csv,noheader
```

It should print the UUIDs of NVML indices 3 and 1, in that order, well under a second. With `CUDA_VISIBLE_DEVICES`
set to the first 12 characters of GPU 2's UUID, it should print GPU 2's full UUID.

## Reply for the PR author

Agreed, the index came from `CUDA_VISIBLE_DEVICES` or `rank % count`, which is CUDA's numbering, and NVML may number
the same GPUs differently. The supervisor now lists the UUID of each GPU once through the CUDA driver, in a child
process with the environment the replacement gets, and queries NVML only by the UUID of the rank's GPU. The child
creates no CUDA context, and a failed listing counts as a replacement that could not start, as an NVML failure does.
`test_restarted_supervisor_checks_gpu_by_its_cuda_uuid` gives CUDA and NVML opposite orders, and without the change
the supervisor starts rank 3's replacement on the GPU that rank 3's old process still holds.

Reply for the round-2 heads (replaces the one above; updated 17:05 PT, post only after round 2 passes,
gpu-queue.md 16:57):

Agreed, the index came from `CUDA_VISIBLE_DEVICES` or `rank % count`, which is CUDA's numbering, and NVML may number
the same GPUs differently. The supervisor now lists the UUID of each GPU once through the CUDA driver, in a child
process with the ranks' environment, and queries NVML only by the UUID of the rank's GPU. The child writes the
UUIDs to a pipe of their own, so output at its startup, such as a sitecustomize banner, cannot change the listing.
The check fails closed: a listing with any other record, an empty one, or one that would give two of the node's
ranks the same GPU counts as a replacement that could not start, as an NVML failure does. The child creates no CUDA
context and ends with the supervisor, and a signal that arrives during the check stops the node before that
replacement starts. The worker applies `env_overrides` before it selects its GPU, and the supervisor lists the GPUs
in the launch environment, so fault tolerance now refuses `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` in
`env_overrides` and asks for them, if set, in the launch environment, the same for every rank of a node.
`test_restarted_supervisor_checks_gpu_by_its_cuda_uuid` gives CUDA and NVML opposite orders, and without the change
the supervisor starts rank 3's replacement on the GPU that rank 3's old process still holds.
