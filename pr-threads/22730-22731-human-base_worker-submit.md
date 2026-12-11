# PR #22730 and #22731, human threads at tensorrt_llm/executor/base_worker.py:364 (F) and :369 (G) (chienchunhung)

Verified 2026-12-03 14:45 PT against dcb2851826 (F head), 85d4949f4c (G head), 02f968d367 (H, stack top) and 678cdbf0ee (main).

Round 2 (worker, 16:12 PT). The lead's 15:22 audit found round 1's window too wide. The context wrapped all of
`_enqueue_request`, so a submit that was loading a LoRA adapter from disk held up the recovery. Round 2 enters
the context right before `engine.enqueue_request`, where the executor can first take the prepared request.
`submit()` and `resubmit()` pass in an optional `until_id_stored` exit stack for this, and storing the id still
ends the context. Ray (`ray/gpu_worker.py:327`) and the direct calls pass none and keep their behavior. Two
tests replace round 1's:
- `test_outstanding_requests_do_not_wait_for_a_request_in_preparation` blocks a submit or resubmit in its LoRA
  load, and the read must return at once. It fails with round 1's commit.
- `test_outstanding_requests_wait_for_an_enqueue_in_progress` blocks a submit or resubmit inside the engine
  enqueue, and the read must wait for the id. It fails with no window.
Both run the worker's real `_enqueue_request` against a fake engine. The patches, test commands and table below
are round 1's. The round-2 commits are on refs/worker/{F,G,H}-review-fix (F 48370173f5, G c3b914dd7c, H
16176bf851; blind review 66f14b6f: 0 P0, 0 P1). Proven on F by job 9578411: control-submit, with no wait,
failed both enqueue-in-progress cases at `assert reader.is_alive()` (gpu-queue.md RESULT 17:42). Proven on H by
job 9579662: control-submit failed its 4 enqueue-in-progress cases the same way, and control-submit-wide, with
round 1's wait over the whole submit, failed both request-in-preparation cases at `assert not
reader.is_alive()` (RESULT 18:21). G's fix arm (job 9579661) passed both tests.

## Verdict

Real on F, G and H, with a narrow window. `submit()` makes a request visible to the executor before it
stores the request id, and nothing orders that store before the rank failure recovery's first read of the
outstanding requests. If the executor takes the request and routes it to an attention-DP rank, and that rank
fails before the store, the read misses the request. No active rank knows it either, so it never enters the
lost set and never gets a final response. G adds a second case in `resubmit()`. During its enqueue the read
still maps the client to the old request id, so a resubmitted request lost on a failed rank gets no error
either.

The submit code is main's (main 678cdbf0ee base_worker.py:630-664 is identical to F's 647-685). Main has no
bug here because nothing in main reads the map against the executor's state. The recovery read is what F
adds.

Fix: `submit()` and G's `resubmit()` enqueue and store the id inside a new `_enqueue_in_progress()` context,
and `outstanding_requests()` waits for the enqueues in progress when it starts. Files touched:
`tensorrt_llm/executor/base_worker.py` and `tests/unittest/executor/test_base_worker.py`. No GPU is needed.
The new test is `cpu_only`, but like the rest of the file it imports torch and the TRT-LLM build, so it runs
in the devel image. The F patch does not apply to G or H. The G variant below applies to both 85d4949f4c and
02f968d367.

Files next to this one:
- `22730-22731-human-base_worker-submit.patch`: the fix and test, against dcb2851826 (F).
- `22730-22731-human-base_worker-submit.G.patch`: the G and H variant, against 85d4949f4c, also applies to
  02f968d367.
- `22730-22731-human-base_worker-submit.test-only.patch` and `.G.test-only.patch`: the test hunks only, for
  the fails-without-the-change run.

## Trace at dcb2851826

Paths are under `tensorrt_llm/`. `base_worker` means `executor/base_worker.py`, `queue` means
`_torch/pyexecutor/executor_request_queue.py`, `py_executor` means `_torch/pyexecutor/py_executor.py` and
`recovery` means `_torch/pyexecutor/rank_failure_recovery.py`.

The submit, on the worker's submit thread:
1. base_worker:671 registers the result, `self._results[client_id] = result`.
2. base_worker:675 calls `self._enqueue_request(request)`, which ends in `self.engine.enqueue_request(...)`
   (base_worker:639-642), and py_executor:3341 passes the request to `executor_request_queue.enqueue_request`.
3. queue:274-298 `_enqueue_impl` takes `enqueue_lock` (276), assigns the id (`_get_request_id`, 284) and puts
   the item on `request_queue` (296). From here the executor can take the request. The id comes back only
   after this.
4. base_worker:681 stores `self._client_id_to_request_id[client_id] = request_id`. No lock covers steps 3
   and 4.

The executor thread, meanwhile:
- queue:416-507 `get_from_request_queue` takes items with `request_queue.get` and `get_nowait` (445, 452,
  478, 507) without `enqueue_lock` or any worker lock. py_executor calls it at 9492 and 9639.
- With attention DP, `_pop_from_waiting_queue` (py_executor:10159-10203) routes each request to one rank, "the
  ranks the router planned for them (request id -> rank)" (10167-10168). Only that rank holds it once it is
  active.
- The recovery runs on the same loop thread. py_executor:8568 calls `rank_failure_recovery.before_iteration()`,
  which calls `_change_membership()` (recovery:687) and then `_finish_install` (recovery:690-716).

The recovery's use of the read:
- base_worker:226-228 hands `outstanding_requests` to `set_outstanding_requests` (recovery:322-327).
  base_worker:355-366 `outstanding_requests` lists only ids already in `_client_id_to_request_id`.
- recovery:743 `_prepare_install` reads `outstanding = self._outstanding()` before the gather. Its docstring
  (724-726) explains the order: a request enqueued after the read does not count as lost.
- recovery:763 `_gather_rank_state` gathers `known_request_ids()` of the active ranks (py_executor:7798-7807,
  which covers active requests, the waiting queue, accumulated requests and queued items). A joining rank knows
  no request (recovery:753-754, 763).
- recovery:818-820 `_resume_serving` reads again, computes
  `lost = {r: c for r, c in outstanding.items() if r not in known and r in still_outstanding}` and calls
  `fail_requests_by_id(lost, RankFailureError())`.

So a request that the executor took before step 4, and whose rank then failed, is missing from `outstanding`
at recovery:743. It is also missing from `known` at recovery:763, because its only holder is gone. It never
enters `lost`. `fail_unservable_requests` (recovery:1100-1137) covers only waiting-queue items, so nothing else
ends it, and the client waits forever. A later membership change would catch it because the id is in the map
by then, but nothing guarantees one.

G and H: in 85d4949f4c the same submit is at base_worker:697 (result), 703 (enqueue) and 711 (store), and
`outstanding_requests` is at 363-374. G adds `resubmit` (376-392), which the response thread calls from
`RankFailureRequests.withhold_error` (rank_failure_requests.py:101). It enqueues at 387 and stores the new id
at 391. A read in between maps the client to the old id, which no rank holds. If the new id is stored before
the second read (recovery:818), the old id is missing from `still_outstanding`. The new id was never in
`outstanding`, so the resubmitted request is not failed either. H's base_worker.py differs from G's only at
1930 (`_send_rsp`), and its submit and resubmit are at the same lines.

## Is the window reachable

Yes, but only while the submit thread stalls. The submit runs on the worker's submit thread, for example the
RPC server's thread pool or the MPI worker's main loop. The executor loop and the recovery run on PyExecutor's
thread. Between steps 3 and 4 the submit thread runs a few bytecodes with no lock held, and the GIL can switch
threads at any of them. To miss the request, the submit thread must stay descheduled from the put until rank
0's read at recovery:743. That spans an executor iteration that takes and routes the request, the rank
failure, its detection and the start of the install. All of that takes far longer than the 5 ms GIL switch
interval, so it needs OS-level descheduling or heavy GIL contention on rank 0. The race is rare, but no lock
or ordering rules it out, and when it happens the request hangs with no error.

## The fix

`submit()` cannot store the id before the queue exposes the request. `_enqueue_impl` creates the id and queues
the request in one locked step and returns the id afterwards. Changing that would need a new executor API, a
reserved id or a callback, on every engine. Instead, the read waits for the enqueues that may have exposed a
request without storing its id yet:
- `submit()`, and on G `resubmit()`, enqueue and store the id inside `_enqueue_in_progress()`. The context
  adds a token to `_enqueues_in_progress` before `_enqueue_request` and removes it after the store or the
  failure. Both steps run under the condition `_enqueue_ended`, and the removal notifies it.
- `outstanding_requests()` takes the condition, copies the set of enqueues in progress, waits until every one
  of them has ended and then copies the map.

Why this is enough. If the executor took a request before the read started, the request was put before that,
so its enqueue had begun. Either the id was already stored, or the enqueue's token is in the copied set and
the read waits for the store. The read does not wait for an enqueue that starts after it. The executor thread
is then inside the recovery, so that request stays queued on rank 0 and counts as known at the gather
(queue:342-348, py_executor:7806).

An enqueue failure skips the store, but the context still removes the token. `submit()` then pops the result
as main does, so a waiting read goes on and finds no entry.

No deadlock. The read releases the condition while it waits, and an enqueue in progress never waits for the
executor thread. `_enqueue_impl` holds `enqueue_lock` briefly and puts on an unbounded queue, and neither
`rank_failure_recovery.py` nor `py_executor.py` takes `enqueue_lock`. The read runs only in the recovery on the
executor thread, never inside an enqueue, so it never waits for its own thread.

Cost. With fault tolerance off nothing calls `outstanding_requests()`. A submit adds two uncontended condition
acquisitions and a set add and discard, and the store still follows the enqueue at once, as in main. Submits
never wait for each other. With fault tolerance on, the read waits at most for the enqueues in progress at its
start, normally well under a millisecond. In round 1, a submit that was loading a LoRA adapter from disk
delayed the recovery by that load. Round 2 prepares the request before the context starts, so it does not.

Alternatives considered and rejected:
- One lock held by `submit()` across `_enqueue_request()` and the store, also taken by the read. This is fewer
  lines, but it serializes concurrent submits, including LoRA adapter loads that main runs in parallel
  (per-adapter locks, base_worker:161-164). The RPC server runs `submit()` on a thread pool
  (executor/rpc/rpc_server.py:69-70 and 490, with 32 threads by default per executor/rpc_worker.py:44). The
  lock would change main's behavior with fault tolerance off.
- Storing the id inside `_enqueue_request()` under a narrow lock. The Ray `enqueue_request` path also calls
  `_enqueue_request` (executor/ray/gpu_worker.py:324-327) and routes responses through the executor's
  response channel instead of the worker's results (py_executor:3342-3343). That path would gain map entries
  that nothing removes. It would also break every test that mocks `_enqueue_request` and expects `submit()` to
  store the id.

## Patch for F (against dcb2851826)

Apply with `git apply .wideep-ft-runs/claude/logs/pr-threads/22730-22731-human-base_worker-submit.patch`.

```diff
diff --git a/tensorrt_llm/executor/base_worker.py b/tensorrt_llm/executor/base_worker.py
index 96e9e44..ae90542 100644
--- a/tensorrt_llm/executor/base_worker.py
+++ b/tensorrt_llm/executor/base_worker.py
@@ -21,11 +21,12 @@ import time
 import traceback
 import uuid
 import weakref
+from contextlib import contextmanager
 from pathlib import Path
 from queue import Empty, Queue
-from threading import Lock
-from typing import (TYPE_CHECKING, Dict, List, Literal, Optional, Set, Tuple,
-                    Union)
+from threading import Condition, Lock
+from typing import (TYPE_CHECKING, Dict, Iterator, List, Literal, Optional, Set,
+                    Tuple, Union)
 
 import torch
 
@@ -150,6 +151,11 @@ class BaseWorker(GenerationExecutor):
         self._results: Dict[int, GenerationResult] = {}
         # mapping: client_id from Proxy -> request_id returned from runtime backend
         self._client_id_to_request_id: Dict[int, int] = {}
+        # The executor may take a request before its enqueue returns the
+        # request id, so outstanding_requests waits for the enqueues in
+        # progress.
+        self._enqueues_in_progress: Set[object] = set()
+        self._enqueue_ended = Condition()
         # Requests already answered with an error by _maybe_wrap_response and
         # aborted; their remaining engine responses are dropped.
         self._refused_client_ids: Set[int] = set()
@@ -356,15 +362,35 @@ class BaseWorker(GenerationExecutor):
         """Map request id to client id for every request without a final response.
 
         A request has a result until its final response. The submit may store
-        the request id after that response, so the result decides.
+        the request id after that response, so the result decides. The
+        executor may already hold the request of an enqueue in progress, so
+        the map waits until those enqueues store their request ids.
         """
+        with self._enqueue_ended:
+            in_progress = set(self._enqueues_in_progress)
+            self._enqueue_ended.wait_for(
+                lambda: in_progress.isdisjoint(self._enqueues_in_progress))
+            request_ids = dict(self._client_id_to_request_id)
         return {
             request_id: client_id
-            for client_id, request_id in dict(
-                self._client_id_to_request_id).items()
+            for client_id, request_id in request_ids.items()
             if client_id in self._results
         }
 
+    @contextmanager
+    def _enqueue_in_progress(self) -> Iterator[None]:
+        """Have outstanding_requests wait for this context, which enqueues a
+        request and stores its request id."""
+        enqueue = object()
+        with self._enqueue_ended:
+            self._enqueues_in_progress.add(enqueue)
+        try:
+            yield
+        finally:
+            with self._enqueue_ended:
+                self._enqueues_in_progress.discard(enqueue)
+                self._enqueue_ended.notify_all()
+
     def _has_background_error(self) -> bool:
         return not self._error_queue.empty()
 
@@ -672,13 +698,15 @@ class BaseWorker(GenerationExecutor):
 
         enqueued = False
         try:
-            request_id = self._enqueue_request(request)
+            with self._enqueue_in_progress():
+                request_id = self._enqueue_request(request)
+                # request_id returned from backend is necessary for the
+                # abort_request method.
+                self._client_id_to_request_id[client_id] = request_id
             enqueued = True
         finally:
             if not enqueued:
                 self._results.pop(client_id, None)
-        # request_id returned from backend is necessary for the abort_request method.
-        self._client_id_to_request_id[client_id] = request_id
 
         self._handle_background_error()
 
diff --git a/tests/unittest/executor/test_base_worker.py b/tests/unittest/executor/test_base_worker.py
index 7f003e6..5e558fa 100644
--- a/tests/unittest/executor/test_base_worker.py
+++ b/tests/unittest/executor/test_base_worker.py
@@ -9,7 +9,7 @@ from concurrent.futures import ThreadPoolExecutor
 from copy import deepcopy
 from pathlib import Path
 from queue import Queue
-from threading import Event, Lock
+from threading import Event, Lock, Thread
 from types import MethodType, ModuleType, SimpleNamespace
 from unittest.mock import MagicMock, Mock, patch
 
@@ -1129,6 +1129,52 @@ def test_worker_gives_engine_its_outstanding_requests(monkeypatch,
         assert outstanding() == {100: 7}
 
 
+@pytest.mark.cpu_only
+@pytest.mark.parametrize("enqueued", [True, False])
+def test_outstanding_requests_wait_for_an_enqueue_in_progress(
+        monkeypatch, enqueued):
+    """Check that the outstanding requests include an enqueue in progress.
+
+    The executor may take a request, and the request's rank may fail, before
+    the submit stores the request id. The rank failure recovery then reads the
+    outstanding requests on the executor thread and must find the request, so
+    that it ends the request with a rank failure error. A failed enqueue
+    stores no request id and does not keep the recovery waiting.
+    """
+    worker, _ = _ipc_worker(monkeypatch)
+    recovery = Mock()
+    _set_up_engine(monkeypatch, worker, recovery)
+    outstanding, = recovery.set_outstanding_requests.call_args.args
+    reading = Event()
+    read = []
+
+    def read_outstanding_requests():
+        reading.set()
+        read.append(outstanding())
+
+    executor_thread = Thread(target=read_outstanding_requests, daemon=True)
+
+    def enqueue(request):
+        # The executor takes the request at once. The recovery reads the
+        # outstanding requests before the enqueue returns the request id.
+        executor_thread.start()
+        reading.wait()
+        executor_thread.join(timeout=0.1)
+        if not enqueued:
+            raise RequestError("enqueue failed")
+        return 100
+
+    worker._enqueue_request.side_effect = enqueue
+    if enqueued:
+        _submit(worker, 7)
+    else:
+        with pytest.raises(RequestError, match="enqueue failed"):
+            _submit(worker, 7)
+    executor_thread.join(timeout=5)
+    assert not executor_thread.is_alive()
+    assert read == [{100: 7} if enqueued else {}]
+
+
 @pytest.mark.cpu_only
 @pytest.mark.parametrize("route",
                          ["error_queue", "postprocessing", "in_process"])
```

## Variant for G and H (against 85d4949f4c, applies to 02f968d367)

The F patch fails on G and H at the `outstanding_requests` hunk (G adds `resubmit` after it) and at the
`submit` hunk (G adds the `_rank_failure_requests` lines). This variant makes the same change, also moves
`resubmit`'s store into the context, and adds the resubmit cases to the test. After F is fixed and G is
restacked on it, the only G-specific parts left are the `resubmit` hunk and the test's `resubmit` parameter.

Apply with `git apply .wideep-ft-runs/claude/logs/pr-threads/22730-22731-human-base_worker-submit.G.patch`.

```diff
diff --git a/tensorrt_llm/executor/base_worker.py b/tensorrt_llm/executor/base_worker.py
index 4ffc355..9a8ab4e 100644
--- a/tensorrt_llm/executor/base_worker.py
+++ b/tensorrt_llm/executor/base_worker.py
@@ -21,11 +21,12 @@ import time
 import traceback
 import uuid
 import weakref
+from contextlib import contextmanager
 from pathlib import Path
 from queue import Empty, Queue
-from threading import Lock
-from typing import (TYPE_CHECKING, Dict, List, Literal, Optional, Set, Tuple,
-                    Union)
+from threading import Condition, Lock
+from typing import (TYPE_CHECKING, Dict, Iterator, List, Literal, Optional, Set,
+                    Tuple, Union)
 
 import torch
 
@@ -153,6 +154,11 @@ class BaseWorker(GenerationExecutor):
         self._results: Dict[int, GenerationResult] = {}
         # mapping: client_id from Proxy -> request_id returned from runtime backend
         self._client_id_to_request_id: Dict[int, int] = {}
+        # The executor may take a request before its enqueue returns the
+        # request id, so outstanding_requests waits for the enqueues in
+        # progress.
+        self._enqueues_in_progress: Set[object] = set()
+        self._enqueue_ended = Condition()
         # Requests already answered with an error by _maybe_wrap_response and
         # aborted; their remaining engine responses are dropped.
         self._refused_client_ids: Set[int] = set()
@@ -364,15 +370,35 @@ class BaseWorker(GenerationExecutor):
         """Map request id to client id for every request without a final response.
 
         A request has a result until its final response. The submit may store
-        the request id after that response, so the result decides.
+        the request id after that response, so the result decides. The
+        executor may already hold the request of an enqueue in progress, so
+        the map waits until those enqueues store their request ids.
         """
+        with self._enqueue_ended:
+            in_progress = set(self._enqueues_in_progress)
+            self._enqueue_ended.wait_for(
+                lambda: in_progress.isdisjoint(self._enqueues_in_progress))
+            request_ids = dict(self._client_id_to_request_id)
         return {
             request_id: client_id
-            for client_id, request_id in dict(
-                self._client_id_to_request_id).items()
+            for client_id, request_id in request_ids.items()
             if client_id in self._results
         }
 
+    @contextmanager
+    def _enqueue_in_progress(self) -> Iterator[None]:
+        """Have outstanding_requests wait for this context, which enqueues a
+        request and stores its request id."""
+        enqueue = object()
+        with self._enqueue_ended:
+            self._enqueues_in_progress.add(enqueue)
+        try:
+            yield
+        finally:
+            with self._enqueue_ended:
+                self._enqueues_in_progress.discard(enqueue)
+                self._enqueue_ended.notify_all()
+
     def resubmit(self, client_id: int, request: GenerationRequest) -> bool:
         """Enqueue ``request`` again for ``client_id``, whose result is pending.
 
@@ -384,11 +410,12 @@ class BaseWorker(GenerationExecutor):
                 or client_id not in self._client_id_to_request_id):
             return False
         try:
-            request_id = self._enqueue_request(request)
+            with self._enqueue_in_progress():
+                request_id = self._enqueue_request(request)
+                self._client_id_to_request_id[client_id] = request_id
         except RequestError as error:
             logger.warning(f"Could not resubmit request {client_id}: {error}")
             return False
-        self._client_id_to_request_id[client_id] = request_id
         return True
 
     def _has_background_error(self) -> bool:
@@ -700,15 +727,17 @@ class BaseWorker(GenerationExecutor):
 
         enqueued = False
         try:
-            request_id = self._enqueue_request(request)
+            with self._enqueue_in_progress():
+                request_id = self._enqueue_request(request)
+                # request_id returned from backend is necessary for the
+                # abort_request method.
+                self._client_id_to_request_id[client_id] = request_id
             enqueued = True
         finally:
             if not enqueued:
                 self._results.pop(client_id, None)
                 if self._rank_failure_requests is not None:
                     self._rank_failure_requests.stop_tracking(client_id)
-        # request_id returned from backend is necessary for the abort_request method.
-        self._client_id_to_request_id[client_id] = request_id
 
         self._handle_background_error()
 
diff --git a/tests/unittest/executor/test_base_worker.py b/tests/unittest/executor/test_base_worker.py
index 1c3e523..3446ab9 100644
--- a/tests/unittest/executor/test_base_worker.py
+++ b/tests/unittest/executor/test_base_worker.py
@@ -9,7 +9,7 @@ from concurrent.futures import ThreadPoolExecutor
 from copy import deepcopy
 from pathlib import Path
 from queue import Queue
-from threading import Event, Lock
+from threading import Event, Lock, Thread
 from types import MethodType, ModuleType, SimpleNamespace
 from unittest.mock import MagicMock, Mock, patch
 
@@ -1299,6 +1299,62 @@ def test_worker_gives_engine_its_outstanding_requests(monkeypatch,
         assert outstanding() == {100: 7}
 
 
+@pytest.mark.cpu_only
+@pytest.mark.parametrize("enqueued", [True, False])
+@pytest.mark.parametrize("resubmit", [False, True])
+def test_outstanding_requests_wait_for_an_enqueue_in_progress(
+        monkeypatch, resubmit, enqueued):
+    """Check that the outstanding requests include an enqueue in progress.
+
+    The executor may take a request, and the request's rank may fail, before
+    the submit or resubmit stores the request id. The rank failure recovery
+    then reads the outstanding requests on the executor thread and must find
+    the request under that id, so that it ends the request with a rank failure
+    error. A failed enqueue stores no request id and does not keep the
+    recovery waiting.
+    """
+    worker, _ = _ipc_worker(monkeypatch)
+    recovery = Mock()
+    _set_up_engine(monkeypatch, worker, recovery)
+    outstanding, = recovery.set_outstanding_requests.call_args.args
+    if resubmit:
+        request = _submit(worker, 7)
+    reading = Event()
+    read = []
+
+    def read_outstanding_requests():
+        reading.set()
+        read.append(outstanding())
+
+    executor_thread = Thread(target=read_outstanding_requests, daemon=True)
+
+    def enqueue(request):
+        # The executor takes the request at once. The recovery reads the
+        # outstanding requests before the enqueue returns the request id.
+        executor_thread.start()
+        reading.wait()
+        executor_thread.join(timeout=0.1)
+        if not enqueued:
+            raise RequestError("enqueue failed")
+        return 101
+
+    worker._enqueue_request.side_effect = enqueue
+    if resubmit:
+        assert worker.resubmit(7, request) == enqueued
+    elif enqueued:
+        _submit(worker, 7)
+    else:
+        with pytest.raises(RequestError, match="enqueue failed"):
+            _submit(worker, 7)
+    executor_thread.join(timeout=5)
+    assert not executor_thread.is_alive()
+    if enqueued:
+        assert read == [{101: 7}]
+    else:
+        # A failed resubmit keeps the request id of the first enqueue.
+        assert read == [{100: 7} if resubmit else {}]
+
+
 @pytest.mark.cpu_only
 @pytest.mark.parametrize("route",
                          ["error_queue", "postprocessing", "in_process"])
```

## Checks run here (no GPU, checkout untouched, all on copies under /tmp)

- `git apply --check`: the F patch applies to dcb2851826 and fails on 85d4949f4c and 02f968d367. The G variant
  applies to 85d4949f4c and 02f968d367. Each test-only patch applies to the heads of its full patch.
- Formatting: isort 5.12.0 and yapf 0.43.0 from the pre-commit cache, with the repo's `pyproject.toml`
  (both files are in the yapf and isort file list). The only change was isort's wrap of the `typing` import,
  which the patches include.
- `python3 -m py_compile` passes for both changed files on F, on G, and on H with the G variant applied.
- A torch-free interleaving check ran the new test's scenario 20 times. The scenario ran against `submit`,
  `resubmit`, `outstanding_requests` and `_enqueue_in_progress`, compiled from each head's own
  `base_worker.py` source, with stubs for the rest of the worker. The results were the same in every run:

| Code | submit, enqueued | submit, enqueue fails | resubmit, enqueued | resubmit, enqueue fails |
|---|---|---|---|---|
| F original | fails, the read misses the request | passes | none on F | none on F |
| F patched | passes | passes | none on F | none on F |
| G original | fails, the read misses the request | passes | fails, the read has the old id | passes |
| G patched | passes | passes | passes | passes |
| H original | fails | passes | fails | passes |
| H with the G variant | passes | passes | passes | passes |

Not run here: pytest itself. The login node has neither torch nor a TRT-LLM build. No fresh reviewer has
checked this result yet.

## Test commands

The tests need no GPU. They need the devel image with the TRT-LLM build. From the repo root:

```bash
python -m pytest -v -m cpu_only tests/unittest/executor/test_base_worker.py
```

This runs the new `test_outstanding_requests_wait_for_an_enqueue_in_progress`, 2 cases on F and 4 on G and H.
It also runs every existing test of `submit`, `resubmit` and `outstanding_requests` in the file:
`test_prompt_adapter_rejected_before_loading_or_changing_tokens`, `test_submit_cleans_up_failed_enqueue`,
`test_worker_gives_engine_its_outstanding_requests`, `test_rank_failure_error_after_final_response_is_dropped`,
and on G and H `test_resubmit_stores_the_new_request_id` and the other rank failure resubmit tests. With the
standard job, in the devel image:

```bash
SKIP_BUILD=1 bash .wideep-ft-runs/claude/tools/dev_build_test.sh -m cpu_only tests/unittest/executor/test_base_worker.py
```

To show the test fails without the change, apply only the test-only patch to the unpatched head, or pass it as
`OVERLAY` with `LOCAL_COPY=1`. On F, `test_outstanding_requests_wait_for_an_enqueue_in_progress[True]` fails.
On G and H, the two enqueued cases `[False-True]` (submit) and `[True-True]` (resubmit) fail. The
failed-enqueue cases pass either way, since they check that the new wait ends after a failed enqueue.

## Replies

(Draft for the round-2 heads, 16:12 PT. Post only after round 2 passes, and only with your signoff.)

On #22730, `tensorrt_llm/executor/base_worker.py:364`:

> Confirmed. The executor queue assigns the request id and queues the request in one locked step, so the
> executor can take a request before `submit()` stores its id, and a rank failure snapshot in that window
> misses it. We can't store the id before the queue exposes the request without a new executor API. So
> `submit()` now marks the span from the engine enqueue to the id store as in progress, and
> `outstanding_requests()` waits for the spans in progress when it starts. Preparing the request, such as
> loading a LoRA adapter, happens before the span, so it never delays the recovery. Submits never wait for each
> other, and nothing waits with fault tolerance off. Two new tests check both sides:
> `test_outstanding_requests_wait_for_an_enqueue_in_progress` fails without the change, and
> `test_outstanding_requests_do_not_wait_for_a_request_in_preparation` fails if the span covers the
> preparation.

On #22731, `tensorrt_llm/executor/base_worker.py:369`:

> Confirmed, and `resubmit()` had the same gap. During its enqueue the snapshot still mapped the client to the
> old request id, so a resubmitted request lost on a failed rank got no error either. Both `submit()` and
> `resubmit()` now mark the span from the engine enqueue to the id store as in progress
> (`_enqueue_in_progress()`), which `outstanding_requests()` waits for. Preparing the request stays outside
> the span. The new tests run the worker's real `_enqueue_request` against a fake engine. They read the
> outstanding requests from a second thread, through the callable the worker gives the recovery, while a
> submit or resubmit is blocked inside the engine enqueue or in its LoRA load.
> `test_resume_recomputes_interrupted_fails_lost` already checks that the recovery fails an outstanding request
> that no active rank holds.
