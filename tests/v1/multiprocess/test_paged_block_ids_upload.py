# SPDX-License-Identifier: Apache-2.0
"""paged_block_ids_tensor uploads without waiting for queued device work."""

# Standard
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.multiprocess.transfer_context import paged_kv
from lmcache.v1.multiprocess.transfer_context.paged_kv import paged_block_ids_tensor

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()), reason="needs an XPU"
)


def _queue_busy_work(device: torch.device) -> None:
    a = torch.randn(2048, 2048, device=device, dtype=torch.float16)
    for _ in range(40):
        a = a @ a
        a = a / a.abs().amax()


def test_upload_does_not_wait_for_queued_work() -> None:
    device = torch.device("xpu")
    paged_block_ids_tensor([1, 2], device)  # warm the pinned pool
    torch.xpu.synchronize()
    _queue_busy_work(device)
    start = time.perf_counter()
    ids = paged_block_ids_tensor([900_001, 900_002, 900_003], device)
    returned_after = time.perf_counter() - start
    torch.xpu.synchronize()
    busy_total = time.perf_counter() - start
    assert ids.tolist() == [900_001, 900_002, 900_003]
    # The call itself must not wait for the queued matmuls.
    assert returned_after < busy_total / 2


def test_cached_ids_reused_on_another_stream_wait_for_the_upload() -> None:
    device = torch.device("xpu")
    paged_kv._block_ids_cache.clear()
    other = torch.xpu.Stream(device)
    _queue_busy_work(device)
    first = paged_block_ids_tensor([7, 8, 9], device)
    with torch.xpu.stream(other):
        again = paged_block_ids_tensor([7, 8, 9], device)
        assert again is first
        # Enqueued on `other` after the cache hit: must see the uploaded values.
        doubled = again * 2
    other.synchronize()
    assert doubled.tolist() == [14, 16, 18]
