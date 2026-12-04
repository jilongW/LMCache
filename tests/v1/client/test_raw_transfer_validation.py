# SPDX-License-Identifier: Apache-2.0
"""Raw block transfers reject buffers and block ids that do not fit the layout."""

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.client.transfer_context.base import (
    _validate_raw_transfer,
    gather_paged_kv_to_cpu,
    scatter_cpu_to_paged_kv,
)

HINTS = {"kv_layout": "NHD"}
# 2 layers x (K, V) x 6 blocks x 4 tokens x 2 heads x 8 dims; a chunk is 2 blocks.
NUM_BLOCKS = 6
BLOCKS_PER_CHUNK = 2
CHUNK_NUMEL = 2 * 2 * (BLOCKS_PER_CHUNK * 4) * (2 * 8)


def _kv() -> dict[str, torch.Tensor]:
    return {
        f"layer.{i}": torch.arange(2 * NUM_BLOCKS * 4 * 2 * 8, dtype=torch.float16)
        .reshape(2, NUM_BLOCKS, 4, 2, 8)
        .clone()
        for i in range(2)
    }


def _chunk(**overrides) -> torch.Tensor:
    return torch.zeros(CHUNK_NUMEL, dtype=overrides.get("dtype", torch.float16))


def test_valid_buffers_and_block_ids_pass() -> None:
    _validate_raw_transfer([_chunk()], CHUNK_NUMEL, torch.float16, [0, 5], NUM_BLOCKS)


@pytest.mark.parametrize(
    "buffer",
    [
        torch.zeros(CHUNK_NUMEL - 1, dtype=torch.float16),  # too small
        torch.zeros(CHUNK_NUMEL + 1, dtype=torch.float16),  # too large
        torch.zeros(CHUNK_NUMEL, dtype=torch.float32),  # wrong dtype
        torch.zeros(2 * CHUNK_NUMEL, dtype=torch.float16)[::2],  # not contiguous
        torch.zeros(CHUNK_NUMEL, dtype=torch.float16, device="meta"),  # not CPU
    ],
    ids=["too-small", "too-large", "wrong-dtype", "non-contiguous", "not-cpu"],
)
def test_bad_buffer_is_rejected(buffer: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="Raw transfer buffer 0"):
        _validate_raw_transfer([buffer], CHUNK_NUMEL, torch.float16, [0], NUM_BLOCKS)


@pytest.mark.parametrize("block_id", [-1, NUM_BLOCKS, NUM_BLOCKS + 3])
def test_out_of_range_block_id_is_rejected(block_id: int) -> None:
    with pytest.raises(ValueError, match="outside"):
        _validate_raw_transfer(
            [_chunk()], CHUNK_NUMEL, torch.float16, [1, block_id], NUM_BLOCKS
        )


def test_gather_rejects_a_too_small_output_buffer() -> None:
    small = torch.zeros(CHUNK_NUMEL // 2, dtype=torch.float16)
    with pytest.raises(ValueError, match="Raw transfer buffer 0"):
        gather_paged_kv_to_cpu(
            _kv(), [1, 3], BLOCKS_PER_CHUNK, layout_hints=HINTS, out=[small]
        )


def test_gather_rejects_an_out_of_range_block_id() -> None:
    with pytest.raises(ValueError, match="outside"):
        gather_paged_kv_to_cpu(
            _kv(), [1, NUM_BLOCKS], BLOCKS_PER_CHUNK, layout_hints=HINTS
        )


def test_scatter_rejects_a_too_small_chunk() -> None:
    small = torch.zeros(CHUNK_NUMEL // 2, dtype=torch.float16)
    with pytest.raises(ValueError, match="Raw transfer buffer 0"):
        scatter_cpu_to_paged_kv(
            _kv(), [1, 3], [small], BLOCKS_PER_CHUNK, layout_hints=HINTS
        )


def test_scatter_rejects_an_out_of_range_block_id() -> None:
    with pytest.raises(ValueError, match="outside"):
        scatter_cpu_to_paged_kv(
            _kv(), [1, NUM_BLOCKS], [_chunk()], BLOCKS_PER_CHUNK, layout_hints=HINTS
        )


def test_a_valid_gather_scatter_round_trip_still_works() -> None:
    source = _kv()
    chunks = gather_paged_kv_to_cpu(
        source, [1, 3], BLOCKS_PER_CHUNK, layout_hints=HINTS
    )
    assert chunks[0].numel() == CHUNK_NUMEL
    destination = {name: torch.zeros_like(t) for name, t in source.items()}
    scatter_cpu_to_paged_kv(
        destination, [2, 4], chunks, BLOCKS_PER_CHUNK, layout_hints=HINTS
    )
    for name, tensor in destination.items():
        assert torch.equal(tensor[:, [2, 4]], source[name][:, [1, 3]])
