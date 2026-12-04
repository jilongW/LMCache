# SPDX-License-Identifier: Apache-2.0
"""Register-time warmup of the in-place (paged) KVWeave kernels."""

# Standard
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

from lmcache.v1.client import worker_transfer
from lmcache.v1.client.transfer_context.kvweave_route import (
    RetrieveRoute,
    StoreRoute,
)
from lmcache.v1.client.worker_transfer import (
    EngineDrivenTransferContext,
)

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc


def _context(
    monkeypatch: pytest.MonkeyPatch,
    routes: list[tuple[bool, StoreRoute, RetrieveRoute]],
    fail_gid: int | None = None,
) -> tuple[EngineDrivenTransferContext, list[Any]]:
    """Context with one group per (quantized, store_route, retrieve_route)."""
    ctx = EngineDrivenTransferContext(1, MagicMock())
    layout = MemoryLayoutDesc(shapes=[torch.Size([8])], dtypes=[torch.uint8])
    ctx._group_states = [
        worker_transfer._GroupState(
            layer_names=[f"layer_{gid}"],
            engine_kv_format=MagicMock(),
            blocks_in_chunk=2,
            blocks_per_window=2,
            layout_desc=layout,
            plan=SimpleNamespace(
                quantized=quantized, quant_layout_desc=layout, mamba_options=None
            ),
            store_route=store,
            retrieve_route=retrieve,
        )
        for gid, (quantized, store, retrieve) in enumerate(routes)
    ]
    ctx._kvweave_codec = MagicMock()
    ctx._null_block_id = 0
    calls: list[Any] = []

    def _encode(
        plan: Any, _kv: object, ids: list[int], nonblocking: bool = False
    ) -> None:
        if plan.gid == fail_gid:
            raise RuntimeError("boom")
        calls.append(("encode", plan.gid, list(ids), plan.out[0].shape))
        plan.out[0].fill_(7)

    def _decode(
        _kv: object,
        gid: int,
        ids: list[int],
        chunks: list[torch.Tensor],
        first: int,
        skip: int,
    ) -> None:
        calls.append(("decode", gid, list(ids), int(chunks[0][0]), first, skip))

    monkeypatch.setattr(ctx, "_encode_paged_group", _encode)
    monkeypatch.setattr(ctx, "_decode_paged_group", _decode)
    monkeypatch.setattr(worker_transfer, "synchronize_device", lambda _d: None)
    monkeypatch.setattr(worker_transfer, "_get_kv_device", lambda _kv: "xpu")
    return ctx, calls


def test_warmup_round_trips_each_paged_group_through_the_null_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx, calls = _context(
        monkeypatch,
        [
            (True, StoreRoute.PAGED, RetrieveRoute.PAGED),
            (False, StoreRoute.DIRECT, RetrieveRoute.SCATTER),  # raw: skipped
            (True, StoreRoute.PAGED, RetrieveRoute.PAGED),
        ],
    )
    ctx._warmup_paged_kvweave({})
    assert calls == [
        ("encode", 0, [0, 0], torch.Size([8])),
        ("decode", 0, [0, 0], 7, 0, 0),  # decodes what it just encoded
        ("encode", 2, [0, 0], torch.Size([8])),
        ("decode", 2, [0, 0], 7, 0, 0),
    ]


def test_warmup_is_skipped_by_env(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, calls = _context(monkeypatch, [(True, StoreRoute.PAGED, RetrieveRoute.PAGED)])
    monkeypatch.setenv("LMCACHE_MP_KVWEAVE_WARMUP", "0")
    ctx._warmup_paged_kvweave({})
    assert calls == []


def test_warmup_failure_of_one_group_does_not_stop_the_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx, calls = _context(
        monkeypatch,
        [
            (True, StoreRoute.PAGED, RetrieveRoute.PAGED),
            (True, StoreRoute.PAGED, RetrieveRoute.PAGED),
        ],
        fail_gid=0,
    )
    ctx._warmup_paged_kvweave({})  # must not raise
    assert [c[:2] for c in calls] == [("encode", 1), ("decode", 1)]
