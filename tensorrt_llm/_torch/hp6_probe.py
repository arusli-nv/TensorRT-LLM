# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Probe-only instrumentation of a post-failover decode stall. Not for merge.

``TRTLLM_HP6_PROBE=1`` logs, with the prefix ``HP6``: the requests whose KV cache did not resume
after a KV pool change, every scheduled generation request whose KV cache is not active or whose
host page-index row is incomplete right before its forward, and the forward steps within
``WINDOW_S`` of an empty-spare-slot release on its worker thread. ``TRTLLM_HP6_FIX=1`` pauses a
request whose KV cache did not resume for recompute.
"""

import collections
import functools
import os
import threading
import time
import traceback

import numpy as np

from tensorrt_llm.logger import logger

ENABLED = os.environ.get("TRTLLM_HP6_PROBE") == "1"
FIX = os.environ.get("TRTLLM_HP6_FIX") == "1"
WINDOW_S = 5.0
_VIOLATION_LINES = 300
_SUMMARY_EVERY = 1000
_LISTED = 32

_lock = threading.Lock()
_rank = -1
_release_start = None
_release_end = None
_forwards = collections.deque(maxlen=512)
_failed_resume_ids = set()
_violations = 0
_probe_errors = 0


def log(msg: str) -> None:
    logger.warning(f"HP6 t={time.time():.3f} rank={_rank} {msg}")


def _guarded(fn):
    """A probe error is logged, never raised into the executor."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        global _probe_errors
        try:
            return fn(*args, **kwargs)
        except Exception:  # noqa: BLE001 - probe only, must not change the run
            _probe_errors += 1
            if _probe_errors <= 20:
                log(f"probe error in {fn.__name__}: {traceback.format_exc()}")
            return None

    return wrapper


@_guarded
def resume_done(rank, iteration, paused, failed, mgr) -> None:
    """Log one KV pool change's resume results; remember the requests left suspended."""
    global _rank
    _rank = rank
    caches = [(r.py_request_id, mgr.kv_cache_map.get(r.py_request_id)) for r in failed]
    blocks = sum(kv.num_blocks for _, kv in caches if kv is not None)
    levels = [(rid, list(kv.cached_tokens_by_level)) for rid, kv in caches[:8] if kv is not None]
    _failed_resume_ids.update(rid for rid, _ in caches)
    log(f"resume iter={iteration} paused={len(paused)} failed={len(failed)} "
        f"failed_ids={[rid for rid, _ in caches[:_LISTED]]} suspended_blocks={blocks} "
        f"gpu_quota={mgr.gpu_quota} cached_tokens_by_level={levels} fix={FIX}")


@_guarded
def check_batch(rank, iteration, generation_requests, mgr) -> None:
    """Log every generation request about to run without a live KV cache and page-index row."""
    global _rank, _violations
    _rank = rank
    if not generation_requests:
        return
    from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX
    rows, blocks, checked, found = [], [], [], []
    for req in generation_requests:
        rid = req.py_request_id
        kv = mgr.kv_cache_map.get(rid)
        active = kv is not None and kv.is_active
        if rid in _failed_resume_ids:
            _failed_resume_ids.discard(rid)
            log(f"scheduled_after_failed_resume iter={iteration} req={rid} is_active={active} "
                f"seq_len={req.get_num_tokens(0)}")
        if not active:
            found.append(f"req={rid} is_active={active} seq_len={req.get_num_tokens(0)}")
            continue
        if kv.batch_row is not None:
            continue
        rows.append(mgr.index_mapper.get_index(rid) * mgr.max_beam_width)
        blocks.append(kv.num_blocks)
        checked.append(req)
    if rows:
        table = mgr.host_kv_cache_block_offsets[0, rows, 0].numpy()
        nb = np.asarray(blocks)
        held = np.arange(table.shape[1]) < nb[:, None]
        bad = ((table == BAD_PAGE_INDEX) & held).sum(axis=1)
        zero = ((table == 0) & held).sum(axis=1)
        for i, req in enumerate(checked):
            need = -(-req.get_num_tokens(0) // mgr.tokens_per_block)
            # One page may legitimately be page 0; unwritten entries stay 0.
            if bad[i] or zero[i] > 1 or nb[i] < need:
                found.append(
                    f"req={req.py_request_id} is_active=True seq_len={req.get_num_tokens(0)} "
                    f"blocks={nb[i]} need={need} nonzero={nb[i] - zero[i]} bad={bad[i]}")
    for line in found:
        _violations += 1
        if _violations <= _VIOLATION_LINES:
            log(f"VIOLATION iter={iteration} {line}")
        elif _violations % _SUMMARY_EVERY == 0:
            log(f"VIOLATION iter={iteration} {_violations} violations so far, last: {line}")


def _in_window(now: float) -> bool:
    return _release_start is not None and (_release_end is None or now - _release_end <= WINDOW_S)


def forward_started() -> float:
    return time.time()


@_guarded
def forward_ended(iteration, start: float) -> None:
    end = time.time()
    with _lock:
        _forwards.append((iteration, start, end))
        live = _in_window(end)
    if live:
        log(f"forward iter={iteration} start={start:.3f} end={end:.3f}")


@_guarded
def release_started(num_layers: int) -> None:
    global _release_start, _release_end
    now = time.time()
    with _lock:
        _release_start, _release_end = now, None
        recent = [f for f in _forwards if f[2] >= now - WINDOW_S]
    log(f"release_spare_slots start layers={num_layers} thread={threading.current_thread().name}")
    for iteration, start, end in recent:
        log(f"forward iter={iteration} start={start:.3f} end={end:.3f} (before release)")


@_guarded
def release_ended(released: int) -> None:
    global _release_end
    with _lock:
        _release_end = time.time()
    log(f"release_spare_slots end released={released} took={_release_end - _release_start:.3f}s")
