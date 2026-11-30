# SPDX-License-Identifier: Apache-2.0
"""Transfer context abstractions for LMCache multiprocess worker adapters."""

# Standard
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Protocol, cast
import os
import re
import threading

# Third Party
import msgspec
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.utils import EngineType, init_logger
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.distributed.serde.kvweave.kvweave_config import (
    AttentionPlaneLayout,
    KVWeaveCodecConfig,
    KVWeaveRuntimeConfig,
    MambaCodecOptions,
    model_layer_types,
)
from lmcache.v1.distributed.serde.kvweave.kvweave_serde import (
    KVWeaveCodec,
    MambaChunkSplit,
)
from lmcache.v1.gpu_connector.kv_format.specs.registry import get_spec_class
from lmcache.v1.gpu_connector.utils import LayoutHints, get_device
from lmcache.v1.multiprocess.custom_types import (
    RegisterEngineDrivenContextPayload,
    SerializedMemoryLayoutDesc,
    serialize_memory_layout_desc,
)
from lmcache.v1.multiprocess.futures import MessagingFuture
from lmcache.v1.multiprocess.group_view import (
    EngineGroupInfo,
    MambaSubStateWireLayout,
)
from lmcache.v1.multiprocess.protocols.engine import RegisterEngineDrivenContextResponse
from lmcache.v1.multiprocess.scratch_allocator import ScratchAllocation
from lmcache.v1.multiprocess.transfer_context.kvweave_route import (
    GroupKind,
    QuantDevice,
    RetrieveRoute,
    StoreRoute,
    decide_retrieve_route,
    decide_store_route,
    group_kind,
)
from lmcache.v1.multiprocess.transfer_context.shm import EngineDrivenContextShm
from lmcache.v1.multiprocess.transfer_context.base import (
    PagedFusedSource,
    PagedMambaSource,
    paged_block_ids_tensor,
    paged_fused_rejection_reason,
    prepare_paged_fused_source,
    prepare_paged_mamba_source,
    EngineDrivenContext,
    EngineDrivenContextMetadata,
    compute_kv_layout,
    create_engine_driven_context,
    gather_paged_kv_to_cpu,
    scatter_cpu_to_paged_kv,
)
from lmcache.v1.multiprocess.transport.base import RequestClient
from lmcache.v1.platform import get_device_spec, resolve_kv_wrapper_factory
from lmcache.v1.platform.base.event_ipc import (
    EventIPCBackend,
    get_event_ipc_backend,
)
from lmcache.v1.platform.kv_wrap import wrap_kv_caches

logger = init_logger(__name__)

# Environment variable that lets the user override the default routing
# performed by :func:`create_transfer_context`. Accepted values match the
# string values of :class:`MPTransferMode` (``auto`` / ``engine_driven`` /
# ``lmcache_driven``); ``auto`` reproduces the historical device-type-based
# dispatch.
ENV_MP_TRANSFER_MODE = "LMCACHE_MP_TRANSFER_MODE"


# Helper functions
def _supports_async_primitives() -> bool:
    """Probe whether the worker device supports the async store primitives.

    The async engine-driven store path needs a stream and an event exposing
    ``record``/``synchronize``/``wait``. It does not require pinned host
    memory; the device runtime decides whether pageable transfers overlap.
    When the stream/event primitives are unavailable, the factory falls back to
    synchronous :class:`EngineDrivenTransferContext`.

    Returns:
        True if the async stream/event primitives are available, else False.
    """
    if not hasattr(torch_dev, "Stream") or not hasattr(torch_dev, "Event"):
        return False
    # CPU-only stub exposes Stream/Event but has no real async capability.
    if hasattr(torch_dev, "is_available") and not torch_dev.is_available():
        return False
    try:
        stream = torch_dev.Stream()
        event = torch_dev.Event()
    except Exception:
        return False
    for attr in ("record", "synchronize", "wait"):
        if not callable(getattr(event, attr, None)):
            del stream, event
            return False
    del stream, event
    return True


def _build_engine_driven_context() -> "TransferContext":
    """Build the engine-driven context, async when device-capable else sync.

    Routes the ``ENGINE_DRIVEN`` and AUTO branches through a single capability
    check. ``AsyncEngineDrivenTransferContext`` is imported lazily to avoid an
    import cycle and to keep the synchronous path free of stream/event
    dependencies.

    Returns:
        ``AsyncEngineDrivenTransferContext`` when async primitives are
        available, otherwise ``EngineDrivenTransferContext``.
    """
    if _supports_async_primitives():
        # First Party
        from lmcache.v1.multiprocess.transfer_context.async_engine_driven import (
            AsyncEngineDrivenTransferContext,
        )

        logger.info("Using AsyncEngineDrivenTransferContext for store path")
        return AsyncEngineDrivenTransferContext()

    logger.info("Using EngineDrivenTransferContext (sync) for store path")
    return EngineDrivenTransferContext()


class MPTransferMode(str, Enum):
    """Routing mode used by :func:`create_transfer_context`.

    * ``AUTO``: dispatch by ``tensor.device.type`` (CUDA -> lmcache-driven,
      others -> engine-driven). Preserves the historical behaviour.
    * ``ENGINE_DRIVEN``: force :class:`EngineDrivenTransferContext`
      (worker-side gather / scatter copy path).
    * ``LMCACHE_DRIVEN``: force :class:`LMCacheDrivenTransferContext`
      (IPC / SHM zero-copy path). Requires a registered KV-wrapper factory
      for the device.
    """

    AUTO = "auto"
    ENGINE_DRIVEN = "engine_driven"
    LMCACHE_DRIVEN = "lmcache_driven"


def _resolve_mode(mode: "str | MPTransferMode | None") -> MPTransferMode:
    """Coerce ``mode`` into :class:`MPTransferMode`, falling back to env."""
    raw = (
        mode
        if mode is not None
        else os.environ.get(ENV_MP_TRANSFER_MODE, MPTransferMode.AUTO.value)
    )
    if isinstance(raw, MPTransferMode):
        return raw
    try:
        return MPTransferMode(str(raw).lower())
    except ValueError as exc:
        valid = ", ".join(m.value for m in MPTransferMode)
        raise ValueError(
            "Invalid MP transfer mode %r (valid: %s)" % (raw, valid)
        ) from exc


def _build_lmcache_driven_context(device_type: str) -> "TransferContext":
    """Build a :class:`LMCacheDrivenTransferContext` after capability check."""
    try:
        resolve_kv_wrapper_factory(device_type)
    except ValueError as exc:
        raise ValueError(
            "MP transfer mode 'lmcache_driven' is not supported for device type "
            "%r: no KV-cache wrapper factory is registered. "
            "Use mode 'engine_driven' or 'auto' instead." % device_type
        ) from exc
    device_spec = get_device_spec(device_type)
    if device_spec and not device_spec.is_handle_transfer_available():
        raise ValueError(
            "MP transfer mode 'lmcache_driven' is not available for device type "
            "%r: required platform capability checks failed. "
            "Use mode 'engine_driven' or 'auto' instead." % device_type
        )
    return LMCacheDrivenTransferContext()


class IPCEvent(Protocol):
    """Protocol for device events used by transport operations."""

    def wait(self, stream: object | None = None) -> None:
        """Make ``stream`` wait for this event (async ordering primitive)."""


def _single_group_block_ids(block_ids: list[list[int]]) -> list[int]:
    """Return the flat block-id list for transports without HMA support."""
    if len(block_ids) != 1:
        raise RuntimeError(
            "engine-driven transfer does not support hybrid KV cache groups"
        )
    return block_ids[0]


def _select_kv_caches_by_index(
    kv_caches: dict[str, torch.Tensor],
    layer_indices: frozenset[int],
) -> dict[str, torch.Tensor]:
    """Return the subset of ``kv_caches`` at positions in ``layer_indices``.

    Args:
        kv_caches: Worker KV-cache tensors keyed by layer name, in
            registration order.
        layer_indices: Registered KV tensor positions to keep. Empty selects
            every layer (the single-group fallback).

    Returns:
        Only the layers at positions in ``layer_indices``, or ``kv_caches``
        itself when ``layer_indices`` is empty.
    """
    if not layer_indices:
        return kv_caches
    return {
        name: tensor
        for idx, (name, tensor) in enumerate(kv_caches.items())
        if idx in layer_indices
    }


def _kv_caches_for_group(
    kv_caches: dict[str, torch.Tensor],
    group_info: EngineGroupInfo | None,
) -> dict[str, torch.Tensor]:
    """Return the subset of ``kv_caches`` registered for one LMCache group.

    Args:
        kv_caches: Worker KV-cache tensors keyed by layer name, in
            registration order.
        group_info: The LMCache group to filter for, or ``None`` for the
            single-group (non-hybrid) fallback, which returns ``kv_caches``
            unchanged.

    Returns:
        A dict containing only the layers in ``group_info.layer_indices``,
        or all of ``kv_caches`` when ``group_info`` is ``None``.
    """
    if group_info is None:
        return kv_caches
    return _select_kv_caches_by_index(kv_caches, frozenset(group_info.layer_indices))


def _blocks_per_chunk_for_group(
    group_info: EngineGroupInfo | None,
    default_blocks_in_chunk: int,
    default_block_size: int,
) -> int:
    """Return one LMCache chunk's block count for a group's own block size.

    Args:
        group_info: The LMCache group, or ``None`` for the single-group
            fallback, which returns ``default_blocks_in_chunk`` unchanged.
        default_blocks_in_chunk: Blocks per LMCache chunk for the default
            (single-group) block size.
        default_block_size: Tokens per paged block for the default
            (single-group) layout, used to recover the LMCache chunk size in
            tokens (``default_blocks_in_chunk * default_block_size``).

    Returns:
        ``default_blocks_in_chunk`` when ``group_info`` is ``None`` or does
        not report ``tokens_per_block``; otherwise the number of this
        group's own paged blocks needed to cover one LMCache chunk.

    Raises:
        ValueError: If the LMCache chunk size in tokens is not a multiple of
            the group's ``tokens_per_block``.
    """
    if group_info is None or group_info.tokens_per_block <= 0:
        return default_blocks_in_chunk
    chunk_size_tokens = default_blocks_in_chunk * default_block_size
    if chunk_size_tokens % group_info.tokens_per_block != 0:
        raise ValueError(
            f"LMCache chunk size {chunk_size_tokens} must be a multiple of "
            f"group tokens_per_block {group_info.tokens_per_block}"
        )
    return chunk_size_tokens // group_info.tokens_per_block


def _group_chunk_shape(
    group_info: EngineGroupInfo | None,
    default_layout_desc: MemoryLayoutDesc,
    default_num_layers: int,
    default_hidden_dim_size: int,
    group_kv_caches: dict[str, torch.Tensor],
    layout_hints: LayoutHints | None,
) -> tuple[torch.Size, bool | None]:
    """Return one chunk's tensor shape and single-plane flag for a group's
    own layer count and hidden dimension.

    Groups with registered tensors get their own recomputed ``hidden_dim_size``
    and ``kv_size``, since hybrid groups can pack K/V differently and reusing
    the default group's width (or worker-wide single-plane flag) can mis-size
    this group's SHM chunk buffer or wrongly exclude it from quantization --
    a worker mixing MLA-shaped mamba state tensors with regular dual-plane
    attention tensors can otherwise have its overall ``kv_size`` skewed by the
    mamba tensors alone. ``chunk_shape``'s rank is rebuilt from this group's
    own ``kv_size`` rather than borrowed from ``default_layout_desc``'s rank,
    since a hybrid worker's whole-model default detection can disagree with
    an individual group's own plane count. A recurrent group's synthetic
    addressing view still defines the physical bytes copied by gather, even
    though its head dimensions have no model-level attention semantics.

    Args:
        group_info: The LMCache group, or ``None`` for the single-group
            fallback, which returns ``default_layout_desc.shapes[0]`` unchanged.
        default_layout_desc: The default (single-group) layout descriptor
            computed at ``register()`` time.
        default_num_layers: The default (single-group) layer count that
            ``default_layout_desc.shapes[0]`` was built from.
        default_hidden_dim_size: The default (single-group) hidden dimension
            that ``default_layout_desc.shapes[0]`` was built from.
        group_kv_caches: This group's own KV-cache tensor subset.
        layout_hints: Optional engine layout hints.

    Returns:
        A ``(chunk_shape, group_use_mla_flag)`` tuple. ``chunk_shape`` has
        this group's own layer count and hidden
        dimension substituted in. ``group_use_mla_flag`` is this group's own
        single-plane flag (``kv_size == 1``), or ``None`` for the
        single-group fallback or a recurrent group without registered
        tensors, in which case callers should fall back to the worker-wide flag.
    """
    default_shape = default_layout_desc.shapes[0]
    if group_info is None or not group_info.layer_indices:
        return default_shape, None
    num_layers = len(group_info.layer_indices)
    if group_info.recurrent_state and not group_kv_caches:
        if num_layers == default_num_layers:
            return default_shape, None
        layer_dim = 0 if len(default_shape) == 3 else 1
        dims = list(default_shape)
        dims[layer_dim] = num_layers
        return torch.Size(dims), None
    group_block_size, _, hidden_dim_size, _, _, kv_size = compute_kv_layout(
        group_kv_caches, layout_hints=layout_hints
    )
    group_use_mla_flag = kv_size == 1
    # Rank must come from this group's own kv_size, not from default_shape's
    # rank: a hybrid worker's default (whole-model) detection can disagree
    # with an individual group's own plane count, which previously left
    # chunk_shape at the wrong rank for that group's real layout (e.g. a
    # single-plane group stuck with the default's dual-plane leading "2").
    tokens = int(default_shape[-2])
    if group_info.recurrent_state and group_info.tokens_per_block:
        tokens = tokens // group_info.tokens_per_block * group_block_size
    if (
        num_layers == default_num_layers
        and hidden_dim_size == default_hidden_dim_size
        and (len(default_shape) == 3) == group_use_mla_flag
        and tokens == default_shape[-2]
    ):
        return default_shape, group_use_mla_flag
    dims = (
        [num_layers, tokens, hidden_dim_size]
        if group_use_mla_flag
        else [2, num_layers, tokens, hidden_dim_size]
    )
    return torch.Size(dims), group_use_mla_flag


@dataclass(frozen=True)
class GroupTransferPlan:
    """One LMCache group's registration-time constants for gather / scatter.

    Resolved once at ``register`` time instead of recomputed per transfer,
    which was ``O(num_groups * num_layers^2)`` plus a format-detection call
    per group. KV tensors are deliberately not cached here, since retrieve
    may scatter into a different mapping than the one registered --
    :meth:`select_kv_caches` applies the cached layer selection to whatever
    mapping the caller passes.

    Attributes:
        group_info: The LMCache group this plan describes, or ``None`` for
            the single-group (non-hybrid) fallback.
        layer_indices: Registered KV tensor positions this group owns, as a
            set for O(1) membership. Empty selects every layer (the
            single-group fallback).
        blocks_per_chunk: Paged blocks of this group's own block size needed
            to cover one LMCache chunk.
        chunk_shape: One chunk's tensor shape for this group's layer count.
        engine_kv_format: This group's pre-detected KV format, passed to
            gather / scatter so they skip re-detection. ``None`` when it
            could not be resolved up front, which makes them detect it per
            transfer as before.
        attention_plane_layout: Classified attention K/V object-plane layout
            for this group, or ``None`` for non-attention groups.
        quantized: Whether ``register()`` decided to KVWeave-quantize this
            group's chunks on store and decode them on retrieve. ``False``
            for every group when quantization is disabled or was not
            worthwhile for this group (see ``_build_group_transfer_plans``).
        raw_layout_desc: This group's un-quantized chunk layout (matches
            ``chunk_shape``/the KV cache dtype). Always populated -- used as
            the ``decode_chunk`` target shape/dtype regardless of whether
            this group is quantized, and sent to the server to size SHM
            slots when this group is not quantized.
        quant_layout_desc: This group's quantized wire layout (``uint8``,
            sized by ``estimate_serialized_size``/``estimate_mamba_serialized_size``).
            ``None`` unless ``quantized`` is ``True``. Sent to the server as
            this group's ``group_layout_descs`` override so its SHM chunks
            are allocated for the quantized payload instead of the raw KV
            tensor.
        mamba_options: This group's resolved Mamba conv/ssm quantization
            options, when ``quantized`` is ``True`` and the group's
            ``cache_category`` is ``"mamba"``. ``None`` otherwise.
        attention_layer_ids: Decoder layer index of each layer of a quantized
            attention group, in chunk order. Only set when a kvbundle
            (``LMCACHE_MP_KVWEAVE_PRECOND_PATH``) selects per-layer D&P
            tables; ``None`` otherwise.
    """

    group_info: EngineGroupInfo | None
    layer_indices: frozenset[int]
    blocks_per_chunk: int
    chunk_shape: torch.Size
    engine_kv_format: Any
    attention_plane_layout: AttentionPlaneLayout | None = None
    quantized: bool = False
    raw_layout_desc: MemoryLayoutDesc | None = None
    quant_layout_desc: MemoryLayoutDesc | None = None
    mamba_options: MambaCodecOptions | None = None
    attention_layer_ids: tuple[int, ...] | None = None

    def codec_layer_kwargs(self) -> dict[str, tuple[int, ...]]:
        """Extra codec kwargs: the attention layer ids, only with a kvbundle."""
        if self.attention_layer_ids is None:
            return {}
        return {"attention_layer_ids": self.attention_layer_ids}

    def select_kv_caches(
        self, kv_caches: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Return this group's subset of ``kv_caches``.

        Args:
            kv_caches: Worker KV-cache tensors keyed by layer name, in the
                same registration order the plan was built from. Retrieve
                may pass a different mapping than ``register`` did, so the
                selection is applied to the argument rather than to a cached
                subset.

        Returns:
            Only the layers this group owns, or ``kv_caches`` itself for the
            single-group fallback.
        """
        return _select_kv_caches_by_index(kv_caches, self.layer_indices)


def _paged_encode_into(
    codec: KVWeaveCodec,
    plan: GroupTransferPlan,
    source: PagedFusedSource | PagedMambaSource,
    block_ids: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Quantize one chunk straight from paged KV into ``out`` (uint8, host)."""
    if isinstance(source, PagedMambaSource):
        codec.serialize_mamba_paged_into(
            source.layer_ptrs,
            block_ids,
            source.num_blocks,
            source.page_stride_bytes,
            plan.group_info.mamba_real_layout,  # type: ignore[union-attr]
            plan.mamba_options,  # type: ignore[arg-type]
            out,
        )
    else:
        codec.serialize_fused_paged(
            source.layer_ptrs,
            block_ids,
            source.block_size,
            source.block_stride_elems,
            source.num_blocks,
            source.dtype,
            source.hidden,
            out,
            **plan.codec_layer_kwargs(),
        )


def _paged_decode_from(
    codec: KVWeaveCodec,
    plan: GroupTransferPlan,
    source: PagedFusedSource | PagedMambaSource,
    block_ids: torch.Tensor,
    payload: torch.Tensor,
    skip_blocks: int,
) -> None:
    """Dequantize one chunk's ``payload`` straight into paged KV blocks.

    The leading ``skip_blocks`` blocks of the chunk are left untouched.
    """
    if isinstance(source, PagedMambaSource):
        codec.deserialize_mamba_paged(
            payload,
            source.layer_ptrs,
            block_ids,
            source.num_blocks,
            source.page_stride_bytes,
            plan.group_info.mamba_real_layout,  # type: ignore[union-attr, arg-type]
            skip_blocks,
        )
    else:
        codec.deserialize_fused_paged(
            payload,
            source.layer_ptrs,
            block_ids,
            source.block_size,
            source.block_stride_elems,
            source.num_blocks,
            skip_blocks,
            source.dtype,
            source.hidden,
            **plan.codec_layer_kwargs(),
        )


def _raw_gather_shape(plan: GroupTransferPlan) -> torch.Size:
    """Return the tensor shape emitted by gather for one transfer plan."""
    if len(plan.chunk_shape) == 4 and plan.chunk_shape[0] == 2:
        # The plan already describes split K/V storage as [2, L, T, H].
        return plan.chunk_shape
    if plan.engine_kv_format is not None and "TWO" in str(plan.engine_kv_format):
        return torch.Size([2, *plan.chunk_shape[:-1], plan.chunk_shape[-1] // 2])
    return plan.chunk_shape


@dataclass(frozen=True)
class GroupChunkSelection:
    """One LMCache group's slice of a flat, group-major chunk sequence.

    Rebases the server's flat, group-major ``chunk_indices`` (and, on the SHM
    path, ``out_buffers``) to be relative to one group.

    Attributes:
        num_group_chunks: Total chunks this group spans, selected or not.
            Advances the caller's group offset even when nothing is selected.
        chunk_indices: This group's selected chunk indices, rebased to be
            group-local. ``None`` when the server selected nothing explicitly
            (store every chunk of every group).
        out_indices: Positions in the flat ``out_buffers`` / output sequence
            that ``chunk_indices`` correspond to, in the same order.
    """

    num_group_chunks: int
    chunk_indices: list[int] | None
    out_indices: list[int]

    @property
    def is_empty(self) -> bool:
        """Whether this group has no chunks to gather and can be skipped."""
        return self.chunk_indices is not None and not self.chunk_indices


@dataclass(frozen=True)
class _BoundedStoreBatch:
    """One scratch-staged SHM chunk's work, flattened out of its group.

    ``EngineDrivenTransferContext._run_bounded_store_pipeline`` processes a
    list spanning quantized and raw Mamba SHM groups in one ``submit_store``
    call, so group/kv-cache/block-id/slot fields repeat across every batch
    belonging to the same group (cheap: these are references, not copies).
    """

    plan: "GroupTransferPlan"
    group_kv_caches: dict[str, torch.Tensor]
    group_block_ids: list[int]
    group_slots: list[torch.Tensor]
    group_id: int
    start: int
    batch_index: int


@dataclass
class _GroupScratchRing:
    """Pre-reserved scratch slots for one staged SHM group, reused across
    every chunk of that group within one ``_run_bounded_store_pipeline`` run.

    Built once per group (on its first batch) instead of allocating/freeing
    per chunk from the shared ``ScratchAllocator``, while preserving the
    pipeline's existing live-memory bound:

    * ``raw_slots`` has depth 2, matching the pipeline's at-most-2-
      concurrent-chunks invariant -- one chunk's split+encode runs on the
      calling thread while the next chunk's D2H gather runs on the
      background executor thread (see ``_run_bounded_store_pipeline``).
    * The Mamba split scratch (``mamba_split``) has depth 1:
      ``_bounded_encode_stage`` calls for one group never overlap each
      other (both run sequentially on the calling thread), so the same
      buffer is safe to reuse for every chunk.

    ``close()`` is the only way either allocation is released; callers must
    not free ``raw_allocation``/``split_allocation`` directly.
    """

    raw_slots: list[torch.Tensor]
    raw_allocation: ScratchAllocation
    mamba_split: MambaChunkSplit | None
    split_allocation: ScratchAllocation | None
    _raw_counter: int = 0

    def next_raw_slot(self) -> torch.Tensor:
        """Return this ring's next raw-gather slot, round-robin over depth 2."""
        slot = self.raw_slots[self._raw_counter % len(self.raw_slots)]
        self._raw_counter += 1
        return slot

    def close(self, context: EngineDrivenContextShm) -> None:
        """Release both scratch allocations backing this ring."""
        context.free_scratch(self.raw_allocation)
        if self.split_allocation is not None:
            context.free_scratch(self.split_allocation)


def null_chunk_mask_from_groups(
    transfer_groups: Sequence[tuple["GroupTransferPlan", Any, list[int]]],
) -> tuple[tuple[bool, ...], ...]:
    """Compute each group's per-chunk null-block mask for a store.

    vLLM nulls out-of-window block-table entries (id ``0``) for recurrent
    and sliding-window groups; those chunks carry no valid KV and must not
    be stored. Every group is checked the same way, so full-attention
    groups (never nulled) just yield an all-``False`` mask.

    Args:
        transfer_groups: This store's per-group plans paired with their flat
            block-id lists, as yielded by
            :meth:`EngineDrivenTransferContext.iter_transfer_groups`.

    Returns:
        One tuple of per-chunk flags per group, in the same (protocol)
        order as ``transfer_groups``.
    """
    mask: list[tuple[bool, ...]] = []
    for plan, _group_kv_caches, group_block_ids in transfer_groups:
        bpc = plan.blocks_per_chunk
        num_chunks = len(group_block_ids) // bpc
        mask.append(
            tuple(
                not any(group_block_ids[i * bpc : (i + 1) * bpc])
                for i in range(num_chunks)
            )
        )
    return tuple(mask)


def _select_group_chunks(
    flat_chunk_indices: list[int] | None,
    group_offset: int,
    num_group_chunks: int,
) -> GroupChunkSelection:
    """Rebase a flat, group-major chunk selection onto one group.

    Args:
        flat_chunk_indices: The server's chunk selection, flat over every
            group's chunks group-major, or ``None`` to select all of them.
        group_offset: Number of chunks belonging to earlier groups, i.e. the
            flat index at which this group's chunks start.
        num_group_chunks: Number of chunks this group spans.

    Returns:
        The selection restricted and rebased to this group.
    """
    if flat_chunk_indices is None:
        return GroupChunkSelection(
            num_group_chunks=num_group_chunks,
            chunk_indices=None,
            out_indices=list(range(num_group_chunks)),
        )
    group_end = group_offset + num_group_chunks
    selected = [
        (out_idx, chunk_idx - group_offset)
        for out_idx, chunk_idx in enumerate(flat_chunk_indices)
        if group_offset <= chunk_idx < group_end
    ]
    return GroupChunkSelection(
        num_group_chunks=num_group_chunks,
        chunk_indices=[chunk_idx for _, chunk_idx in selected],
        out_indices=[out_idx for out_idx, _ in selected],
    )


def _select_live_scatter_chunks(
    group_block_ids: list[int],
    blocks_per_chunk: int,
    group_mask: tuple[bool, ...] | None,
) -> tuple[list[int], int]:
    """Drop a group's null-masked chunks from its block IDs before scatter.

    Args:
        group_block_ids: This group's flat block IDs for the request.
        blocks_per_chunk: Paged blocks of this group's own block size needed
            to cover one LMCache chunk.
        group_mask: This group's null-chunk mask (``True`` = drop), or falsy
            (``None`` or empty) to keep every block ID.

    Returns:
        ``(scatter_block_ids, num_live_chunks)``: the block IDs with masked
        chunks' blocks removed, and the resulting chunk count -- both needed
        to line up positionally with the server's already-shortened
        ``group_chunks`` (it never queried the masked chunks' keys).
    """
    num_group_chunks = len(group_block_ids) // blocks_per_chunk
    if not group_mask:
        return group_block_ids, num_group_chunks
    scatter_block_ids = [
        block_id
        for idx, block_id in enumerate(group_block_ids)
        if not (
            idx // blocks_per_chunk < len(group_mask)
            and group_mask[idx // blocks_per_chunk]
        )
    ]
    return scatter_block_ids, num_group_chunks - sum(group_mask)


def _detect_group_kv_format(
    group_kv_caches: dict[str, torch.Tensor],
    layout_hints: LayoutHints | None,
) -> tuple[Any, torch.dtype | None]:
    """Detect one group's KV format and raw dtype, or ``(None, None)`` if it fails.

    Hybrid models may mix per-group KV formats and dtypes -- e.g. a Mamba
    group's raw tensor stays the unified cache pool's byte dtype (no
    per-layer ``spec.dtype`` view is applied for ``MambaSpec``) while an
    attention group's tensor is viewed as its real float dtype -- so each
    group's format/dtype is discovered from its own tensor subset rather
    than reusing the model-wide value.

    Args:
        group_kv_caches: This group's KV-cache subset, keyed by layer name.
        layout_hints: Optional engine layout hints.

    Returns:
        ``(engine_kv_format, dtype)``, or ``(None, None)`` when detection
        fails up front.
    """
    # First Party
    from lmcache.v1.gpu_connector.utils import get_dtype, normalize_kv_and_discover_format

    if not group_kv_caches:
        return None, None
    try:
        engine_kv_format, normalized = normalize_kv_and_discover_format(
            list(group_kv_caches.values()), EngineType.VLLM, layout_hints=layout_hints
        )
        dtype = get_dtype(normalized, engine_kv_format)
    except (ValueError, RuntimeError, TypeError, IndexError):
        logger.warning(
            "Could not pre-detect the KV format for a group of %d layer(s); "
            "gather / scatter will detect it per transfer.",
            len(group_kv_caches),
            exc_info=True,
        )
        return None, None
    return engine_kv_format, dtype


def _attention_plane_layout_for_group(
    group_info: EngineGroupInfo | None,
    engine_kv_format: Any,
) -> AttentionPlaneLayout | None:
    """Classify an attention group's physical K/V plane layout.

    Returns ``None`` for non-attention groups. Attention groups with an
    undetected or unknown format are classified as ``UNKNOWN`` so quantized
    dispatch never guesses from tensor shape.
    """
    if group_info is None or group_info.cache_category != "attention":
        return None
    if engine_kv_format is None:
        return AttentionPlaneLayout.UNKNOWN
    try:
        spec = get_spec_class(engine_kv_format)
    except ValueError:
        logger.warning(
            "Could not classify attention plane layout for KV format %s; "
            "falling back to unquantized transfer for this group",
            engine_kv_format,
            exc_info=True,
        )
        return AttentionPlaneLayout.UNKNOWN
    if spec.is_mla:
        return AttentionPlaneLayout.MLA
    if spec.is_fused_packed:
        return AttentionPlaneLayout.FUSED_KV
    return AttentionPlaneLayout.SPLIT_KV


def _raw_chunk_byte_size(shape: torch.Size, dtype: torch.dtype) -> int:
    """Return the byte size of one un-quantized chunk tensor.

    Args:
        shape: The chunk's tensor shape.
        dtype: The chunk's tensor dtype.

    Returns:
        ``numel(shape) * itemsize(dtype)``.
    """
    numel = 1
    for dim in shape:
        numel *= int(dim)
    return numel * torch.empty((), dtype=dtype).element_size()


def _mamba_rh_transform_length(
    substate: str,
    sub_layout: MambaSubStateWireLayout,
    layers: int,
    blocks: int,
    scaling_method: str,
) -> int:
    """Compute the RH (randomized Hadamard) transform length for one Mamba
    sub-state, without needing the real tensor's data.

    Mirrors ``_KVWeaveCodec._quantize_mamba_substate_payload``'s
    ``max(cpu.numel() // shape[0] // chunks, 1)``: ``cpu.numel() // shape[0]``
    is ``blocks * prod(sub_layout.shape)`` (one layer's worth of elements),
    and ``chunks`` comes from the same ``mamba_layout()`` grouping the actual
    quantization call uses -- computable purely from shape/scaling_method,
    which is already known at registration time.

    Args:
        substate: ``"conv"`` or ``"ssm"``.
        sub_layout: This sub-state's real per-block byte layout.
        layers: Number of layers in this group.
        blocks: Number of paged blocks in one chunk.
        scaling_method: This sub-state's configured scaling method.

    Returns:
        The transform length ``mamba_precond_tensors()`` would be called
        with for this sub-state.
    """
    numel_per_layer = blocks
    for dim in sub_layout.shape:
        numel_per_layer *= int(dim)
    shape = (layers, blocks, *sub_layout.shape)
    _, _, _, chunks = KVWeaveCodecConfig.mamba_layout(substate, shape, scaling_method)
    return chunks if scaling_method == "per_channel" else max(numel_per_layer // chunks, 1)


def _resolve_mamba_options_for_group(
    group_info: EngineGroupInfo,
    chunk_shape: torch.Size,
    block_size: int,
    mamba_options: MambaCodecOptions,
) -> MambaCodecOptions:
    """Downgrade ``conv_rh``/``ssm_rh`` to ``False`` when this group's real
    shape can't satisfy RH's power-of-2 transform-length requirement.

    ``mamba_precond_tensors()`` hard-``raise``s on a non-power-of-2 length
    (see ``KVWeaveCodecConfig.mamba_precond_tensors``); with ``rh`` now
    defaulting to ``True`` (see ``env_vars.md``), a model whose conv/ssm
    shapes don't happen to produce a power-of-2 transform length would fail
    every store. Checking here, once at registration time when the real
    ``mamba_real_layout`` is known, turns that into a safe per-group,
    per-substate downgrade with a log line instead of a runtime crash.

    Args:
        group_info: The Mamba group being decided (must have
            ``mamba_real_layout`` set by the caller).
        chunk_shape: This group's raw chunk shape (``[2,L,T,H]`` or ``[L,T,H]``).
        block_size: This group's tokens-per-block.
        mamba_options: The environment-resolved options to downgrade from.

    Returns:
        ``mamba_options``, or a copy with ``conv_rh``/``ssm_rh`` cleared for
        whichever sub-state(s) fail the power-of-2 check.
    """
    assert group_info.mamba_real_layout is not None
    conv_layout, ssm_layout = group_info.mamba_real_layout
    tokens = int(chunk_shape[-2])
    layers = int(chunk_shape[1]) if len(chunk_shape) == 4 else int(chunk_shape[0])
    blocks = max(tokens // block_size, 1)

    updates: dict[str, bool] = {}

    if mamba_options.conv_rh:
        # conv_state is quantized as three independent query/key/value
        # sub-tensors (see kvweave_serde.py's _split_conv_qkv), each with
        # its own RH transform length -- check all three, since encode_chunk
        # applies the same conv_rh flag to every sub-tensor and any one of
        # them failing the power-of-2 check would crash that sub-tensor's
        # quantize call.
        split = mamba_options.conv_qkv_split
        conv_dim = conv_layout.shape[-1]
        expected_conv_dim = split.key_dim * 2 + split.value_dim
        if conv_dim != expected_conv_dim:
            raise ValueError(
                f"conv_state last dim ({conv_dim}) does not match "
                f"conv_qkv_split's key_dim*2 + value_dim ({expected_conv_dim}) "
                f"for group (engine_group_id={group_info.engine_group_id}); "
                "MODEL_PATH/MODEL's config.json disagrees with the real "
                "registered conv_state layout"
            )
        for sub_name, sub_dim in (
            ("conv.query", split.key_dim),
            ("conv.key", split.key_dim),
            ("conv.value", split.value_dim),
        ):
            sub_layout = msgspec.structs.replace(
                conv_layout, shape=(*conv_layout.shape[:-1], sub_dim)
            )
            length = _mamba_rh_transform_length(
                "conv", sub_layout, layers, blocks, mamba_options.conv_scaling_method
            )
            if length <= 0 or length & (length - 1):
                logger.info(
                    "Disabling conv RH for group (engine_group_id=%s): %s "
                    "transform length %d is not a power of 2 "
                    "(scaling_method=%s, conv_dim=%d)",
                    group_info.engine_group_id,
                    sub_name,
                    length,
                    mamba_options.conv_scaling_method,
                    conv_dim,
                )
                updates["conv_rh"] = False
                break

    if mamba_options.ssm_rh:
        length = _mamba_rh_transform_length(
            "ssm", ssm_layout, layers, blocks, mamba_options.ssm_scaling_method
        )
        if length <= 0 or length & (length - 1):
            logger.info(
                "Disabling ssm RH for group (engine_group_id=%s): transform "
                "length %d is not a power of 2 (scaling_method=%s)",
                group_info.engine_group_id,
                length,
                mamba_options.ssm_scaling_method,
            )
            updates["ssm_rh"] = False

    if not updates:
        return mamba_options
    return replace(mamba_options, **updates)


def _decide_group_quantization(
    group_info: EngineGroupInfo | None,
    chunk_shape: torch.Size,
    dtype: torch.dtype,
    block_size: int,
    attention_plane_layout: AttentionPlaneLayout | None,
    kvweave_config: KVWeaveRuntimeConfig,
    codec: KVWeaveCodec,
) -> tuple[bool, MemoryLayoutDesc | None, MambaCodecOptions | None]:
    """Decide whether to KVWeave-quantize one group's chunks.

    Attention groups are quantized when
    ``full_attention_quant_enabled`` is set and the codec's conservative size
    estimate is smaller than the raw chunk; MLA is excluded (single-plane
    formats are not supported by the attention codec's fused K/V layout).
    Mamba groups are quantized when the estimate does not exceed
    ``linear_max_size_ratio`` times the raw size; a group missing
    ``mamba_real_layout`` safely falls back to unquantized transfer rather
    than failing registration. Groups with ``cache_category == "unknown"``
    are never quantized (see MIGRATION_PLAN.md R1/R6).

    Args:
        group_info: The LMCache group being decided, or ``None`` for the
            single-group fallback (treated as an unclassified attention
            group -- never quantized, since it predates ``cache_category``).
        chunk_shape: This group's raw (un-quantized) chunk shape.
        dtype: This group's raw chunk dtype.
        block_size: This group's tokens-per-block, for Mamba size estimation.
        attention_plane_layout: This group's classified attention K/V plane
            layout. ``FUSED_KV`` uses the fused single-tensor codec;
            ``SPLIT_KV`` uses the standard split K/V codec; ``MLA`` and
            ``UNKNOWN`` are never quantized.
        kvweave_config: Resolved runtime configuration (call
            ``KVWeaveRuntimeConfig.from_env()`` once per registration, not
            per group).
        codec: A ``KVWeaveCodec`` instance used only for size estimation
            here; the same instance is reused by ``submit_store``/
            ``submit_retrieve`` for the actual encode/decode.

    Returns:
        ``(quantized, quant_layout_desc, mamba_options)``. ``quant_layout_desc``
        and ``mamba_options`` are ``None`` when ``quantized`` is ``False``.
    """
    if not kvweave_config.enabled:
        return False, None, None
    category = group_info.cache_category if group_info is not None else "unknown"
    raw_layout_desc = MemoryLayoutDesc(shapes=[chunk_shape], dtypes=[dtype])
    raw_size = _raw_chunk_byte_size(chunk_shape, dtype)

    if category == "attention":
        if not kvweave_config.full_attention_quant_enabled:
            return False, None, None
        if dtype == torch.uint8 and not (
            codec.supports_fp8_attention()
            and attention_plane_layout == AttentionPlaneLayout.FUSED_KV
        ):
            # An fp8 KV cache reaches LMCache as uint8 bytes. Only the XPU fused-K/V
            # kernels understand fp8, and they need to know the format
            # (LMCACHE_MP_KVWEAVE_KV_CACHE_DTYPE); quantizing the bytes as numbers
            # would corrupt the cache, so this group is transferred raw instead.
            logger.warning(
                "KVWeave cannot quantize this uint8 (fp8) attention group "
                "(engine_group_id=%s, plane_layout=%s, device=%s, fp8 format=%s); "
                "falling back to unquantized transfer for this group",
                group_info.engine_group_id if group_info is not None else None,
                attention_plane_layout,
                codec.device,
                codec.kv_fp8_dtype,
            )
            return False, None, None
        try:
            if attention_plane_layout == AttentionPlaneLayout.SPLIT_KV:
                if not kvweave_config.split_attention_quant_enabled:
                    return False, None, None
                quant_size = codec.estimate_serialized_size(raw_layout_desc)
            elif attention_plane_layout == AttentionPlaneLayout.FUSED_KV:
                if not kvweave_config.fused_attention_quant_enabled:
                    return False, None, None
                quant_size = codec.estimate_fused_serialized_size(raw_layout_desc)
            else:
                return False, None, None
        except ValueError:
            # The group's classified plane layout (SPLIT_KV/FUSED_KV) does not
            # match the actual chunk_shape rank -- a KV-format misdetection
            # for this model/attention backend. Fall back to unquantized
            # transfer for this group instead of failing engine startup.
            logger.warning(
                "KVWeave size estimate rejected chunk_shape=%s for "
                "attention_plane_layout=%s (engine_group_id=%s); falling "
                "back to unquantized transfer for this group",
                tuple(chunk_shape),
                attention_plane_layout,
                group_info.engine_group_id if group_info is not None else None,
                exc_info=True,
            )
            return False, None, None
        if quant_size < raw_size:
            quant_layout_desc = MemoryLayoutDesc(
                shapes=[torch.Size([quant_size])], dtypes=[torch.uint8]
            )
            return True, quant_layout_desc, None
        return False, None, None

    if category == "mamba" and kvweave_config.linear_quant_enabled:
        mamba_layout = group_info.mamba_real_layout if group_info is not None else None
        if mamba_layout is None:
            logger.warning(
                "Mamba group (engine_group_id=%s) has no mamba_real_layout; "
                "falling back to unquantized transfer for this group",
                group_info.engine_group_id if group_info is not None else None,
            )
            return False, None, None
        try:
            mamba_options = _resolve_mamba_options_for_group(
                cast(EngineGroupInfo, group_info),
                chunk_shape,
                block_size,
                kvweave_config.mamba_options,
            )
            quant_size = KVWeaveCodec.estimate_mamba_serialized_size(
                raw_layout_desc,
                mamba_layout,
                block_size,
                scaling_methods=(
                    mamba_options.conv_scaling_method,
                    mamba_options.ssm_scaling_method,
                ),
                qbits=(mamba_options.conv_qbit, mamba_options.ssm_qbit),
                conv_qkv_split=mamba_options.conv_qkv_split,
                quant_enabled=(
                    mamba_options.conv_quant_enabled,
                    mamba_options.ssm_quant_enabled,
                ),
                ssm_svd=mamba_options.ssm_svd if mamba_options.ssm_codec == "svd" else None,
            )
        except ValueError:
            # The configured conv Q/K/V split does not match the registered
            # conv_state (e.g. config.json disagrees with the real layout, or
            # a TP shard that localized_to_shard could not rescale). Transfer
            # this group raw instead of failing engine startup, like the
            # attention branch above.
            logger.warning(
                "KVWeave Mamba size estimate rejected chunk_shape=%s "
                "(engine_group_id=%s); falling back to unquantized transfer "
                "for this group",
                tuple(chunk_shape),
                group_info.engine_group_id if group_info is not None else None,
                exc_info=True,
            )
            return False, None, None
        if quant_size <= raw_size * kvweave_config.linear_max_size_ratio:
            quant_layout_desc = MemoryLayoutDesc(
                shapes=[torch.Size([quant_size])], dtypes=[torch.uint8]
            )
            return True, quant_layout_desc, mamba_options
        return False, None, None

    # "unknown" (or MLA/unknown attention layout, or "mamba" with linear
    # quantization disabled): never quantized.
    return False, None, None


def _local_kvweave_geometry(
    engine_group_infos: Sequence[EngineGroupInfo],
    kv_caches: dict[str, torch.Tensor],
    layout_desc: MemoryLayoutDesc,
    num_layers: int,
    hidden_dim_size: int,
    layout_hints: LayoutHints | None,
) -> tuple[int, int]:
    """Measure this worker's KV widths for :meth:`KVWeaveRuntimeConfig.localized_to_shard`.

    The registered tensors are the only reliable source of the per-worker head
    shard: ``config.json`` describes the whole model, and the ``world_size``
    passed to ``register`` is the KV world size (it folds in PP, MLA
    replication and the server count), not the tensor-parallel degree.

    Args:
        engine_group_infos: The worker's registered LMCache groups; empty for
            a single collapsed group (attention only).
        kv_caches: Worker KV-cache tensors keyed by layer name.
        layout_desc: The default (single-group) layout descriptor.
        num_layers: The default (single-group) layer count.
        hidden_dim_size: The default (single-group) hidden dimension.
        layout_hints: Optional engine layout hints.

    Returns:
        ``(attention_plane_hidden, conv_dim)``: the width of one K/V plane of
        the first split- or fused-K/V attention group, and the last dimension
        of the first Mamba group's ``conv_state``. Either is ``0`` when no such
        group exists.
    """
    attention_plane_hidden = 0
    conv_dim = 0
    group_infos: Sequence[EngineGroupInfo | None] = engine_group_infos or [None]
    for group_info in group_infos:
        if group_info is not None and group_info.cache_category == "mamba":
            if conv_dim == 0 and group_info.mamba_real_layout is not None:
                conv_dim = int(group_info.mamba_real_layout[0].shape[-1])
            continue
        if attention_plane_hidden:
            continue
        group_kv_caches = _kv_caches_for_group(kv_caches, group_info)
        chunk_shape, _ = _group_chunk_shape(
            group_info,
            layout_desc,
            num_layers,
            hidden_dim_size,
            group_kv_caches,
            layout_hints,
        )
        engine_kv_format, _ = _detect_group_kv_format(group_kv_caches, layout_hints)
        plane_layout = _attention_plane_layout_for_group(group_info, engine_kv_format)
        if plane_layout == AttentionPlaneLayout.SPLIT_KV:
            attention_plane_hidden = int(chunk_shape[-1])
        elif plane_layout == AttentionPlaneLayout.FUSED_KV:
            # Fused chunks pack ``[K|V]`` per head on the trailing axis.
            attention_plane_hidden = int(chunk_shape[-1]) // 2
    return attention_plane_hidden, conv_dim


def _build_group_transfer_plans(
    engine_group_infos: Sequence[EngineGroupInfo],
    kv_caches: dict[str, torch.Tensor],
    blocks_in_chunk: int,
    block_size: int,
    layout_desc: MemoryLayoutDesc,
    num_layers: int,
    hidden_dim_size: int,
    layout_hints: LayoutHints | None,
    _use_mla_flag: bool,
    kvweave_config: KVWeaveRuntimeConfig,
    codec: KVWeaveCodec,
) -> list[GroupTransferPlan]:
    """Precompute every LMCache group's transfer constants once.

    See :class:`GroupTransferPlan` for why these are cached rather than
    derived per transfer.

    Args:
        engine_group_infos: The worker's registered LMCache groups, in
            protocol order. Empty builds a single collapsed plan covering all
            of ``kv_caches``.
        kv_caches: Worker KV-cache tensors keyed by layer name, in
            registration order.
        blocks_in_chunk: Blocks per LMCache chunk for the default
            (single-group) block size.
        block_size: Tokens per paged block for the default (single-group)
            layout.
        layout_desc: The default (single-group) layout descriptor.
        num_layers: The default (single-group) layer count that
            ``layout_desc`` was built from.
        hidden_dim_size: The default (single-group) hidden dimension that
            ``layout_desc`` was built from.
        layout_hints: Optional engine layout hints.
        _use_mla_flag: Legacy caller argument retained for positional
            compatibility. Per-group attention layout classification now
            decides whether attention chunks are split-K/V, fused-K/V, MLA,
            or unknown.
        kvweave_config: Resolved KVWeave runtime configuration, read once by
            the caller via ``KVWeaveRuntimeConfig.from_env()``.
        codec: A ``KVWeaveCodec`` instance used for per-group size
            estimation, and reused by the caller for the actual
            encode/decode.

    Returns:
        One plan per group, in protocol order. A single-element list holding
        the ``group_info=None`` fallback when ``engine_group_infos`` is empty.

    Raises:
        ValueError: If a group's ``tokens_per_block`` does not divide the
            LMCache chunk size (see :func:`_blocks_per_chunk_for_group`).
    """
    group_infos: Sequence[EngineGroupInfo | None] = engine_group_infos or [None]
    plans: list[GroupTransferPlan] = []
    for group_info in group_infos:
        group_kv_caches = _kv_caches_for_group(kv_caches, group_info)
        chunk_shape, _group_use_mla_flag = _group_chunk_shape(
            group_info,
            layout_desc,
            num_layers,
            hidden_dim_size,
            group_kv_caches,
            layout_hints,
        )
        del _group_use_mla_flag
        engine_kv_format, group_dtype = _detect_group_kv_format(
            group_kv_caches, layout_hints
        )
        if group_dtype is None:
            group_dtype = layout_desc.dtypes[0]
        attention_plane_layout = _attention_plane_layout_for_group(
            group_info, engine_kv_format
        )
        quantized, quant_layout_desc, mamba_options = _decide_group_quantization(
            group_info,
            chunk_shape,
            group_dtype,
            group_info.tokens_per_block if group_info is not None else block_size,
            attention_plane_layout,
            kvweave_config,
            codec,
        )
        if mamba_options is not None and mamba_options.ssm_codec == "svd":
            # the spectral codec's weight tables are indexed by the layer's rank among the linear-attention layers
            from kvweave.gdn.layers import linear_layer_ordinals

            mamba_options = replace(
                mamba_options,
                ssm_layer_ids=tuple(
                    linear_layer_ordinals(list(group_kv_caches), model_layer_types())
                ),
            )
        attention_layer_ids = None
        if (
            quantized
            and mamba_options is None
            and kvweave_config.attention_codec_kwargs.get("precond_path")
        ):
            attention_layer_ids = _attention_layer_ids(group_kv_caches)
        plans.append(
            GroupTransferPlan(
                group_info=group_info,
                layer_indices=frozenset(
                    group_info.layer_indices if group_info is not None else ()
                ),
                blocks_per_chunk=_blocks_per_chunk_for_group(
                    group_info, blocks_in_chunk, block_size
                ),
                chunk_shape=chunk_shape,
                engine_kv_format=engine_kv_format,
                attention_plane_layout=attention_plane_layout,
                quantized=quantized,
                raw_layout_desc=MemoryLayoutDesc(
                    shapes=[chunk_shape], dtypes=[group_dtype]
                ),
                quant_layout_desc=quant_layout_desc,
                mamba_options=mamba_options,
                attention_layer_ids=attention_layer_ids,
            )
        )
    return plans


_DECODER_LAYER_NAME = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def _attention_layer_ids(group_kv_caches: dict[str, torch.Tensor]) -> tuple[int, ...]:
    """Decoder layer index of every KV tensor of a group, parsed from its layer name.

    kvbundle tables are indexed by decoder layer; a name that does not carry
    the index (``...layers.<N>...``) cannot be mapped, which is an error
    rather than a guess.
    """
    ids = []
    for name in group_kv_caches:
        match = _DECODER_LAYER_NAME.search(name)
        if match is None:
            raise ValueError(
                f"cannot read the decoder layer index from KV layer name {name!r}; "
                "a kvbundle (LMCACHE_MP_KVWEAVE_PRECOND_PATH) is indexed by decoder layer"
            )
        ids.append(int(match.group(1)))
    return tuple(ids)


def _get_kv_device(kv_caches: dict[str, torch.Tensor]) -> torch.device:
    """Return the device shared by a non-empty KV-cache mapping.

    Args:
        kv_caches: Worker KV-cache tensors keyed by layer name.

    Returns:
        The device of the first KV-cache tensor.

    Raises:
        ValueError: If ``kv_caches`` is empty.
    """
    if not kv_caches:
        raise ValueError("LMCache-driven transfer requires at least one KV cache")
    return get_device(next(iter(kv_caches.values())))


class TransferContext(ABC):
    """Abstract transport layer for worker-side KV transfer.

    Concrete implementations encapsulate how worker-side store/retrieve
    operations are transmitted to the multiprocess server. Device-handle paths
    return event-aware futures backed by MQ requests, while CPU paths may perform
    gather/scatter synchronously and return already-resolved futures.
    """

    @abstractmethod
    def register(
        self,
        instance_id: int,
        _kv_caches: dict[str, torch.Tensor],
        model_name: str,
        world_size: int,
        blocks_in_chunk: int,
        req_client: RequestClient,
        mq_timeout: float,
        layout_hints: LayoutHints | None = None,
        engine_group_infos: Sequence[EngineGroupInfo] = (),
        engine_type: EngineType = EngineType.VLLM,
    ) -> None:
        """Register KV caches with the server and wait for ACK.

        Args:
            instance_id: Worker process instance identifier.
            kv_caches: Worker KV cache tensors keyed by layer name.
            model_name: Model name used by cache keys.
            world_size: KV world size.
            blocks_in_chunk: Number of vLLM blocks per LMCache chunk.
            req_client: Transport-neutral client used for server requests.
            mq_timeout: Timeout in seconds for synchronous request wait.
            layout_hints: Optional inference-engine-provided layout hints.
            engine_group_infos: LMCache-owned engine KV cache group metadata.
            engine_type: Serving engine that produced the caches. Only
                consumed by the handle path; adapters should pass their
                own :class:`EngineType` so this transport stays engine-
                neutral. Defaults to :attr:`EngineType.VLLM` for
                backwards compatibility.

        Raises:
            TimeoutError: If server registration does not complete before
                ``mq_timeout``.
            RuntimeError: If a concrete context cannot initialize.
        """

    def register_q(
        self,
        instance_id: int,
        q_caches: dict[str, torch.Tensor],
        model_name: str,
        world_size: int,
        blocks_in_chunk: int,
        req_client: RequestClient,
        mq_timeout: float,
        layout_hints: LayoutHints | None = None,
        engine_group_infos: Sequence[EngineGroupInfo] = (),
    ) -> None:
        """Register the paged Q ring with the server under the same worker
        instance_id but different model_name (model_name##query).

        Args:
            instance_id: Worker process instance identifier.
            q_caches: Worker Q cache tensors keyed by layer name.
            model_name: Model name used by cache keys (model_name##query).
            world_size: KV world size.
            blocks_in_chunk: Number of Q ring blocks per LMCache chunk.
            req_client: Transport-neutral client used for server requests.
            mq_timeout: Timeout in seconds for synchronous request wait.
            layout_hints: Optional inference-engine-provided layout hints.
            engine_group_infos: LMCache-owned engine KV cache group metadata.

        Raises:
            NotImplementedError: If the concrete transport does not support the
                Q ring (now only lmcache-driven).
            TimeoutError: If server registration does not complete before
                ``mq_timeout``.
            RuntimeError: If a concrete context cannot initialize.
        """
        raise NotImplementedError(
            "Q ring registration is not supported by this transfer context"
        )

    @abstractmethod
    def create_recorded_event(self) -> IPCEvent | None:
        """Create the event needed to order the next transfer.

        Returns:
            A recorded device event when the transfer context needs stream
            ordering, or ``None`` when the context orders transfers
            synchronously without an event.

        Raises:
            RuntimeError: If the context has not been registered or cannot
                create the event required by its transfer protocol.
        """

    def submit_q_store(
        self,
        request_id: str,
        key: Any,
        instance_id: int,
        q_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent,
        blocks_in_chunk: int,
    ) -> MessagingFuture:
        """Submit a Q ring store request and return a completion future.

        Args:
            request_id: External request identifier.
            key: LMCache key for the Q store range (query-specific model_name).
            instance_id: Worker process instance identifier (shared with KV).
            q_caches: Q ring tensors keyed by layer name.
            block_ids: Q ring block IDs to store, indexed by LMCache KV group id.
            event: Synchronization event object.
            blocks_in_chunk: Number of Q ring blocks per LMCache chunk.

        Returns:
            A future compatible with adapter-side ``query()``/``result()`` flow.

        Raises:
            NotImplementedError: If the concrete transport does not support the
                Q ring (only the lmcache-driven path does).
            RuntimeError: If register_q() was not called first.
        """
        raise NotImplementedError(
            "Q ring store is not supported by this transfer context"
        )

    def submit_store(
        self,
        request_id: str,
        key: Any,
        instance_id: int,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent | None,
        blocks_in_chunk: int,
    ) -> MessagingFuture:
        """Submit a store request and return a completion future.

        Args:
            request_id: External request identifier.
            key: LMCache key object for the store range.
            instance_id: Worker process instance identifier.
            kv_caches: Worker KV cache tensors keyed by layer name.
            block_ids: vLLM block IDs to store, indexed by LMCache KV group id.
            event: Synchronization event object, or ``None`` when the concrete
                context does not require one.
            blocks_in_chunk: Number of vLLM blocks per LMCache chunk.

        Returns:
            A future compatible with adapter-side ``query()``/``result()`` flow.

        Raises:
            RuntimeError: If register() was not called first.
        """

    @abstractmethod
    def submit_retrieve(
        self,
        request_id: str,
        key: Any,
        instance_id: int,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent | None,
        blocks_in_chunk: int,
        skip_first_n_tokens: int = 0,
    ) -> MessagingFuture:
        """Submit a retrieve request and return a completion future.

        Args:
            request_id: External request identifier.
            key: LMCache key object for the retrieve range.
            instance_id: Worker process instance identifier.
            kv_caches: Worker KV cache tensors keyed by layer name.
            block_ids: vLLM block IDs to retrieve into, indexed by LMCache KV
                group id.
            event: Synchronization event object, or ``None`` when the concrete
                context does not require one.
            blocks_in_chunk: Number of vLLM blocks per LMCache chunk.
            skip_first_n_tokens: Number of initial tokens to skip when writing.

        Returns:
            A future compatible with adapter-side ``query()``/``result()`` flow.

        Raises:
            RuntimeError: If register() was not called first.
        """

    @abstractmethod
    def close(self) -> None:
        """Release resources held by this context."""

    @abstractmethod
    def flush_inflight_stores(self) -> None:
        """Synchronize any in-flight gather operations.

        Subclasses must implement this method. Contexts with no deferred
        operations should implement it as a no-op. Async contexts that
        defer GPU->CPU gather work must block until all in-flight stores
        have completed, so that vLLM cannot overwrite paged KV blocks
        before they are read.
        """


class LMCacheDrivenTransferContext(TransferContext):
    """LMCache-driven IPC + MQ future transport context.

    In this mode the serving engine provides device handles (accelerator IPC,
    or SHM wrappers for CPU with IPC-like semantics) and the LMCache server
    performs direct device-side data transfer.
    """

    def __init__(self) -> None:
        self._req_client: RequestClient | None = None
        self._device: torch.device | None = None
        self._event_backend: EventIPCBackend | None = None

    def register(
        self,
        instance_id: int,
        kv_caches: dict[str, torch.Tensor],
        model_name: str,
        world_size: int,
        _blocks_in_chunk: int,
        req_client: RequestClient,
        mq_timeout: float,
        layout_hints: LayoutHints | None = None,
        engine_group_infos: Sequence[EngineGroupInfo] = (),
        engine_type: EngineType = EngineType.VLLM,
    ) -> None:
        """Register the worker KV cache with the LMCache server.

        Args:
            instance_id: Worker process instance identifier.
            kv_caches: Worker KV-cache tensors keyed by layer name.
            model_name: Model identifier used by the server.
            world_size: Tensor-parallel world size.
            _blocks_in_chunk: Engine blocks per LMCache chunk.
            req_client: Transport-neutral client used for server requests.
            mq_timeout: Timeout for the registration response.
            layout_hints: Optional KV-layout metadata.
            engine_group_infos: Optional engine KV-group metadata.
            engine_type: Serving engine that produced the caches.

        Raises:
            RuntimeError: If event IPC is unsupported for the KV-cache device.
            ValueError: If ``kv_caches`` is empty.
        """
        device = _get_kv_device(kv_caches)
        event_backend = get_event_ipc_backend(device)
        event_backend.check_event_support(device)

        self._req_client = req_client
        future = req_client.register_kv_cache(
            instance_id,
            wrap_kv_caches(kv_caches),
            model_name,
            world_size,
            engine_type,
            layout_hints,
            list(engine_group_infos),
        )
        future.result(timeout=mq_timeout)
        self._device = device
        self._event_backend = event_backend

    def create_recorded_event(self) -> IPCEvent:
        """Create and record an exportable event for handle-based transfer.

        Returns:
            An interprocess-capable event recorded on the current stream.

        Raises:
            RuntimeError: If :meth:`register` has not completed.
        """
        if self._device is None or self._event_backend is None:
            raise RuntimeError(
                "LMCache-driven transfer context is not registered. "
                "Call register() before creating transfer events."
            )
        event = self._event_backend.create_event(self._device)
        self._event_backend.record_event(event, torch_dev.current_stream())
        return cast(IPCEvent, event)

    def register_q(
        self,
        instance_id: int,
        q_caches: dict[str, torch.Tensor],
        model_name: str,
        world_size: int,
        _blocks_in_chunk: int,
        req_client: RequestClient,
        mq_timeout: float,
        layout_hints: LayoutHints | None = None,
        engine_group_infos: Sequence[EngineGroupInfo] = (),
    ) -> None:
        self._req_client = req_client
        future = req_client.register_q_cache(
            instance_id,
            wrap_kv_caches(q_caches),
            model_name,
            world_size,
            EngineType.VLLM,
            layout_hints,
            list(engine_group_infos),
        )
        future.result(timeout=mq_timeout)

    def submit_store(
        self,
        _request_id: str,
        key: Any,
        instance_id: int,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent | None,
        _blocks_in_chunk: int,
    ) -> MessagingFuture:
        """Submit a handle-based store ordered by ``event``.

        Args:
            _request_id: External request identifier (unused by this transport).
            key: LMCache key for the store range.
            instance_id: Worker process instance identifier.
            _kv_caches: Worker KV-cache tensors accepted for interface
                consistency; the registered device is reused.
            block_ids: Engine block IDs indexed by LMCache KV group.
            event: Producer event that orders reads of the engine KV cache.
            _blocks_in_chunk: Engine blocks per chunk (unused by this transport).

        Returns:
            A device-event-aware future for the server response.

        Raises:
            RuntimeError: If the context is not registered or event IPC is
                unsupported.
        """
        if (
            self._req_client is None
            or self._device is None
            or self._event_backend is None
        ):
            raise RuntimeError(
                "LMCache-driven transfer context is not registered. "
                "Call register() before submit_store()."
            )
        if event is None:
            raise RuntimeError("LMCache-driven transfer requires an IPC event.")
        event_ipc_handle = self._event_backend.export_event(event, self._device)
        return self._req_client.store(
            key, instance_id, block_ids, event_ipc_handle
        ).to_device_future(
            device=self._device,
            event_backend=self._event_backend,
        )

    def submit_q_store(
        self,
        _request_id: str,
        key: Any,
        instance_id: int,
        _q_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent,
        _blocks_in_chunk: int,
    ) -> MessagingFuture:
        if (
            self._req_client is None
            or self._device is None
            or self._event_backend is None
        ):
            raise RuntimeError(
                "LMCache-driven transfer context is not registered. "
                "Call register() before submit_q_store()."
            )
        event_ipc_handle = self._event_backend.export_event(event, self._device)
        return self._req_client.store_q(
            key, instance_id, block_ids, event_ipc_handle
        ).to_device_future(
            device=self._device,
            event_backend=self._event_backend,
        )

    def submit_retrieve(
        self,
        _request_id: str,
        key: Any,
        instance_id: int,
        _kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent | None,
        _blocks_in_chunk: int,
        skip_first_n_tokens: int = 0,
    ) -> MessagingFuture:
        """Submit a handle-based retrieve ordered by ``event``.

        Args:
            _request_id: External request identifier (unused by this transport).
            key: LMCache key for the retrieve range.
            instance_id: Worker process instance identifier.
            _kv_caches: Worker KV-cache tensors accepted for interface
                consistency; the registered device is reused.
            block_ids: Engine block IDs indexed by LMCache KV group.
            event: Producer event that orders writes to the engine KV cache.
            _blocks_in_chunk: Engine blocks per chunk (unused by this transport).
            skip_first_n_tokens: Initial tokens the server must not overwrite.

        Returns:
            A device-event-aware future for the server response.

        Raises:
            RuntimeError: If the context is not registered or event IPC is
                unsupported.
        """
        if (
            self._req_client is None
            or self._device is None
            or self._event_backend is None
        ):
            raise RuntimeError(
                "LMCache-driven transfer context is not registered. "
                "Call register() before submit_retrieve()."
            )
        if event is None:
            raise RuntimeError("LMCache-driven transfer requires an IPC event.")
        event_ipc_handle = self._event_backend.export_event(event, self._device)
        return self._req_client.retrieve(
            key,
            instance_id,
            block_ids,
            event_ipc_handle,
            skip_first_n_tokens,
        ).to_device_future(
            device=self._device,
            event_backend=self._event_backend,
        )

    def close(self) -> None:
        """Release the message queue and cached event-backend state."""
        self._req_client = None
        self._device = None
        self._event_backend = None

    def flush_inflight_stores(self) -> None:
        pass


class EngineDrivenTransferContext(TransferContext):
    """Engine-driven transfer context for non-CUDA workers.

    In this mode the engine (worker side) owns the data movement: the
    worker adapter gathers/packs KV into CPU buffers, commits via
    message-queue, and the server side persists/rehydrates from storage.
    """

    def __init__(self) -> None:
        self._engine_driven_context: EngineDrivenContext | None = None
        self._layout_hints: LayoutHints | None = None
        self._engine_kv_format: Any = None
        self._engine_group_infos: list[EngineGroupInfo] = []
        self._block_size: int = 0
        self._num_layers: int = 0
        # Registration-time per-group constants; see GroupTransferPlan.
        self._group_plans: list[GroupTransferPlan] = []
        # One codec instance per registered context, built in register() and
        # reused by submit_store()/submit_retrieve() so both call the exact
        # same encode_chunk()/decode_chunk() (see MIGRATION_PLAN.md R3).
        self._kvweave_codec: KVWeaveCodec | None = None
        # Master KVWeave switch (``LMCACHE_MP_L1_KVWEAVE_QUANT``), resolved at
        # register(). When off, submit_store/submit_retrieve run the baseline
        # (pre-KVWeave) functions for every group; see kvweave_route.py.
        self._kvweave_enabled = False
        # Quantization device (``LMCACHE_MP_KVWEAVE_QUANT_DEVICE``), resolved at
        # register(); only consulted when the master switch is on.
        self._quant_device = QuantDevice.XPU
        # Resident one-worker executor for _run_bounded_store_pipeline's
        # gather/encode overlap. Creating/tearing down a ThreadPoolExecutor
        # per submit_store call costs ~0.15ms of thread-spawn overhead (one
        # per call, not per batch) -- measurable against the ~1ms per-batch
        # gather this pipeline tries to hide, so it's kept resident instead.
        # ``_bounded_gather_executor_lock`` guards against this becoming a
        # new cross-request serialization point: submit_store only uses the
        # resident executor while holding the lock non-blockingly; a second,
        # truly concurrent submit_store call on this same instance (e.g. from
        # the ATOM integration, which does not guarantee single-threaded
        # dispatch the way the vLLM integration does) finds the lock held and
        # falls back to processing its own batches sequentially on its own
        # calling thread -- matching this pipeline's pre-existing behavior
        # before this optimization, never worse than that.
        self._bounded_gather_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="lmcache_bounded_gather"
        )
        self._bounded_gather_executor_lock = threading.Lock()

    @property
    def engine_driven_context(self) -> EngineDrivenContext:
        """Return the underlying SHM/pickle context created by ``register``.

        Raises:
            RuntimeError: If accessed before ``register`` has run.
        """
        if self._engine_driven_context is None:
            raise RuntimeError(
                "EngineDrivenTransferContext is not registered, call register() first."
            )
        return self._engine_driven_context

    def iter_transfer_groups(
        self,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        blocks_in_chunk: int,
    ) -> Iterator[tuple[GroupTransferPlan, dict[str, torch.Tensor], list[int]]]:
        """Yield this context's registered LMCache groups for one transfer.

        Pairs each cached :class:`GroupTransferPlan` with that group's slice
        of ``kv_caches`` and its block IDs for this request. The plans were
        built once by :meth:`register`, so the only per-call work is the
        block-id validation and applying each group's layer selection.

        Args:
            kv_caches: Worker KV-cache tensors keyed by layer name, in the
                same registration order. Retrieve may pass a different
                mapping than ``register`` did (it scatters into destination
                tensors), so the group subsets are taken from this argument
                rather than cached.
            block_ids: Engine block IDs indexed by LMCache group id.
            blocks_in_chunk: Blocks per LMCache chunk for the default
                (single-group) block size. Accepted for interface stability;
                the per-group value comes from the cached plans.

        Yields:
            For each group, in protocol order: its cached plan, its KV-cache
            subset, and its flat block-id list.

        Raises:
            RuntimeError: If this is a single-group registration and
                ``block_ids`` does not carry exactly one group.
            ValueError: If this is a multi-group registration and
                ``block_ids`` does not carry exactly one entry per group.
        """
        if not self._group_plans:
            # No cached plans: the context was set up without going through
            # register(). Derive the single-group fallback on the fly so the
            # transfer still works, exactly as it did before the plan cache.
            yield (
                GroupTransferPlan(
                    group_info=None,
                    layer_indices=frozenset(),
                    blocks_per_chunk=blocks_in_chunk,
                    chunk_shape=self.engine_driven_context.layout_desc.shapes[0],
                    engine_kv_format=self._engine_kv_format,
                    raw_layout_desc=self.engine_driven_context.layout_desc,
                ),
                kv_caches,
                _single_group_block_ids(block_ids),
            )
            return
        if self._engine_group_infos:
            # Multi-group registration: one block-id entry per group.
            if len(block_ids) != len(self._group_plans):
                raise ValueError(
                    f"Expected {len(self._group_plans)} block-id groups, "
                    f"got {len(block_ids)}"
                )
            for plan, group_block_ids in zip(self._group_plans, block_ids, strict=True):
                yield plan, plan.select_kv_caches(kv_caches), group_block_ids
            return
        # Single-group registration: reject a hybrid block-id payload the
        # same way the pre-cache path did.
        plan = self._group_plans[0]
        yield plan, plan.select_kv_caches(kv_caches), _single_group_block_ids(block_ids)

    def _warmup_paged_kernels(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Run each paged-eligible group's in-place encode and decode once.

        The paged SYCL kernels JIT-compile on first use, which would otherwise land
        on the first store / retrieve. Each eligible group encodes block 0 into a
        throwaway host buffer, then decodes it back into block 0 -- vLLM's null
        block, never read as real KV -- so no real cache entry is touched.
        """
        codec = self._kvweave_codec
        if codec is None or not self._kvweave_enabled:
            return
        if not isinstance(self._engine_driven_context, EngineDrivenContextShm):
            return
        if self._quant_device is not QuantDevice.XPU or torch_device_type != "xpu":
            return
        for plan in self._group_plans:
            group_kv = plan.select_kv_caches(kv_caches)
            encode_source = self._paged_encode_source(plan, group_kv)
            if encode_source is None:
                continue
            decode_source = self._paged_decode_source(plan, group_kv)
            context = self._engine_driven_context
            allocation = None
            try:
                # Pinned scratch, like the SHM slot the real payload lands in.
                scratch = context.allocate_scratch_tensors(  # type: ignore[union-attr]
                    _raw_gather_shape(plan),
                    plan.raw_layout_desc.dtypes[0],  # type: ignore[union-attr]
                    1,
                    wait=True,
                )
                if scratch is None:
                    raise RuntimeError("scratch allocation unavailable")
                scratch_chunks, allocation = scratch
                out = scratch_chunks[0].view(torch.uint8).view(-1)
                # One chunk of this group's own geometry (blocks_per_chunk blocks
                # of the registered block size), so the kernels launched here are
                # the ones real requests launch.
                block_ids = paged_block_ids_tensor(
                    [0] * plan.blocks_per_chunk, encode_source.device
                )
                with torch.inference_mode():
                    _paged_encode_into(codec, plan, encode_source, block_ids, out)
                    if decode_source is not None:
                        _paged_decode_from(
                            codec, plan, decode_source, block_ids, out, 0
                        )
                torch_dev.synchronize()
            except Exception:
                logger.warning(
                    "Paged kernel warmup failed for engine_group_id=%s; the first "
                    "request may pay kernel startup cost",
                    plan.group_info.engine_group_id
                    if plan.group_info is not None
                    else -1,
                    exc_info=True,
                )
            finally:
                if allocation is not None:
                    context.free_scratch(allocation)  # type: ignore[union-attr]

    def _warmup_quantized_engine_transfer(
        self, kv_caches: dict[str, torch.Tensor]
    ) -> None:
        """Warm transfer kernels only for groups enabled for quantization."""
        if not isinstance(self._engine_driven_context, EngineDrivenContextShm):
            return
        if torch_device_type != "xpu":
            return
        for plan in self._group_plans:
            if not plan.quantized:
                continue
            allocation = None
            try:
                scratch = self._engine_driven_context.allocate_scratch_tensors(
                    _raw_gather_shape(plan),
                    plan.raw_layout_desc.dtypes[0],  # type: ignore[union-attr]
                    1,
                    wait=True,
                )
                if scratch is None:
                    raise RuntimeError("scratch allocation unavailable")
                scratch_chunks, allocation = scratch
                gather_paged_kv_to_cpu(
                    plan.select_kv_caches(kv_caches),
                    [0] * plan.blocks_per_chunk,
                    plan.blocks_per_chunk,
                    layout_hints=self._layout_hints,
                    engine_kv_format=plan.engine_kv_format,
                    out=scratch_chunks,
                )
                torch_dev.synchronize()
            except Exception:
                logger.warning(
                    "Quantized transfer warmup failed for engine_group_id=%s; "
                    "the first request may pay kernel startup cost",
                    plan.group_info.engine_group_id
                    if plan.group_info is not None
                    else -1,
                    exc_info=True,
                )
            finally:
                if allocation is not None:
                    self._engine_driven_context.free_scratch(allocation)

    def register(
        self,
        instance_id: int,
        kv_caches: dict[str, torch.Tensor],
        model_name: str,
        world_size: int,
        blocks_in_chunk: int,
        req_client: RequestClient,
        mq_timeout: float,
        layout_hints: LayoutHints | None = None,
        engine_group_infos: Sequence[EngineGroupInfo] = (),
        engine_type: EngineType = EngineType.VLLM,
    ) -> None:
        """Register KV caches with the non-GPU context server.

        ``engine_group_infos`` splits worker-side gather / scatter by LMCache
        group at store / retrieve time; an empty sequence registers a single
        non-hybrid group. Each group's transfer constants are resolved once
        here into :class:`GroupTransferPlan` entries and reused by every
        subsequent transfer. ``engine_type`` is accepted to satisfy the base
        interface but is unused: only the handle path consumes it.
        """
        del engine_type  # unused on the engine-driven path
        (
            block_size,
            num_layers,
            hidden_dim_size,
            dtype_str,
            engine_kv_format,
            kv_size,
        ) = compute_kv_layout(kv_caches, layout_hints=layout_hints)
        self._layout_hints = layout_hints
        self._engine_kv_format = engine_kv_format
        self._engine_group_infos = list(engine_group_infos)
        self._block_size = block_size
        self._num_layers = num_layers

        # The wire field is named use_mla but only drives the object plane
        # count: single-plane (kv_size == 1) covers MLA and fused-K/V formats.
        use_mla_flag = kv_size == 1
        shape = (
            torch.Size([num_layers, blocks_in_chunk * block_size, hidden_dim_size])
            if use_mla_flag
            else torch.Size(
                [2, num_layers, blocks_in_chunk * block_size, hidden_dim_size]
            )
        )
        dtype = getattr(torch, dtype_str)
        layout_desc = MemoryLayoutDesc(shapes=[shape], dtypes=[dtype])

        # Resolved once per registration and reused by every subsequent
        # transfer -- see KVWeaveRuntimeConfig's docstring.
        # The head counts from config.json describe the whole model; rescale
        # them to the shard this worker actually holds (tensor parallelism).
        kvweave_config = KVWeaveRuntimeConfig.from_env(
            len(self._engine_group_infos)
        ).localized_to_shard(
            *_local_kvweave_geometry(
                engine_group_infos,
                kv_caches,
                layout_desc,
                num_layers,
                hidden_dim_size,
                layout_hints,
            )
        )
        self._kvweave_codec = KVWeaveCodec(kvweave_config.attention_codec_kwargs)
        self._kvweave_enabled = kvweave_config.enabled
        self._quant_device = QuantDevice(kvweave_config.attention_codec_kwargs["device"])

        # Precompute each group's tensor subset, blocks-per-chunk, chunk
        # shape, KV format, and quantization decision once, so store /
        # retrieve stay O(num_groups).
        self._group_plans = _build_group_transfer_plans(
            engine_group_infos,
            kv_caches,
            blocks_in_chunk,
            block_size,
            layout_desc,
            num_layers,
            hidden_dim_size,
            layout_hints,
            use_mla_flag,
            kvweave_config,
            self._kvweave_codec,
        )
        for plan in self._group_plans:
            if plan.attention_layer_ids is not None:
                # Fail registration, not the first store, on layer ids the bundle does not cover.
                self._kvweave_codec.bundle_tables_for(plan.attention_layer_ids)
                logger.info(
                    "KVWeave: kvbundle %s for %d attention layers (ids %s...)",
                    kvweave_config.attention_codec_kwargs["precond_path"],
                    len(plan.attention_layer_ids),
                    plan.attention_layer_ids[:4],
                )
        self._warmup_kvweave_quant()
        # chunk_shape already carries this group's own hidden_dim_size, so
        # the server can size each group's SHM buffer instead of reusing
        # the shared one.
        group_hidden_dim_sizes = (
            [int(plan.chunk_shape[-1]) for plan in self._group_plans]
            if engine_group_infos
            else None
        )
        # Raw state layouts must also override the server's attention-shaped
        # fallback, including their own dtype and K/V plane count.
        group_layout_descs: list[SerializedMemoryLayoutDesc | None] | None = None
        if engine_group_infos:
            group_layout_descs = []
            for i, plan in enumerate(self._group_plans):
                group_layout_desc = (
                    plan.quant_layout_desc if plan.quantized else plan.raw_layout_desc
                )
                if group_layout_desc is None:
                    raise ValueError(f"Missing transfer layout for group {i}")
                group_layout_descs.append(
                    serialize_memory_layout_desc(group_layout_desc)
                )
        enable_l1_kvweave_quant = any(plan.quantized for plan in self._group_plans)
        future = req_client.register_kv_cache_engine_driven_context(
            RegisterEngineDrivenContextPayload(
                instance_id=instance_id,
                model_name=model_name,
                world_size=world_size,
                block_size=block_size,
                num_layers=num_layers,
                hidden_dim_size=hidden_dim_size,
                dtype_str=dtype_str,
                use_mla=use_mla_flag,
                num_physical_slots=blocks_in_chunk * block_size,
                engine_group_infos=list(engine_group_infos),
                group_hidden_dim_sizes=group_hidden_dim_sizes,
                group_layout_descs=group_layout_descs,
                enable_l1_kvweave_quant=enable_l1_kvweave_quant,
            )
        )
        response = future.result(timeout=mq_timeout)
        shm_name = ""
        pool_size = 0
        scratch_offset = 0
        scratch_size = 0
        if isinstance(response, RegisterEngineDrivenContextResponse):
            if response.error:
                raise RuntimeError(
                    "Server rejected engine-driven context registration: "
                    f"{response.error}"
                )
            shm_name = response.shm_name
            pool_size = response.pool_size
            scratch_offset = response.scratch_offset
            scratch_size = response.scratch_size

        metadata = EngineDrivenContextMetadata(
            layout_desc=layout_desc,
            block_size=block_size,
            use_mla=use_mla_flag,
        )
        self._engine_driven_context = create_engine_driven_context(
            metadata,
            req_client,
            mq_timeout,
            shm_name=shm_name,
            pool_size=pool_size,
            scratch_offset=scratch_offset,
            scratch_size=scratch_size,
        )
        self._warmup_quantized_engine_transfer(kv_caches)
        self._warmup_paged_kernels(kv_caches)
        supported_transfer_mode = "SHM" if shm_name and pool_size > 0 else "pickle"
        logger.info(
            "Worker non-GPU transfer context registered (instance_id=%d, mode=%s, "
            "num_groups=%d, kv_formats=%s, kvweave_quant=%s)",
            instance_id,
            supported_transfer_mode,
            len(self._group_plans),
            [str(plan.engine_kv_format) for plan in self._group_plans],
            enable_l1_kvweave_quant,
        )
        for group_idx, plan in enumerate(self._group_plans):
            logger.info(
                "KVWeave group %d: engine_group_id=%s category=%s format=%s "
                "attention_layout=%s raw_shape=%s quantized=%s",
                group_idx,
                plan.group_info.engine_group_id
                if plan.group_info is not None
                else None,
                plan.group_info.cache_category
                if plan.group_info is not None
                else "unknown",
                plan.engine_kv_format,
                plan.attention_plane_layout,
                tuple(plan.chunk_shape),
                plan.quantized,
            )
        self._log_kvweave_routes(kv_caches, supported_transfer_mode)

    def _describe_group_quantization(self, plan: GroupTransferPlan) -> str:
        """One-line description of the quantization applied to a quantized group."""
        codec = self._kvweave_codec
        if group_kind(plan) is GroupKind.MAMBA and plan.mamba_options is not None:
            o = plan.mamba_options
            conv = (
                f"q{o.conv_qbit} {o.conv_scaling_method} rh={int(o.conv_rh)} asym={int(o.asym)}"
                if o.conv_quant_enabled
                else "raw"
            )
            if not o.ssm_quant_enabled:
                ssm = "raw"
            elif o.ssm_codec == "svd" and o.ssm_svd is not None:
                svd = o.ssm_svd
                ssm = (
                    f"svd (spectral mixed-precision) budget_bits={svd.budget_bits} "
                    f"r_max={svd.r_max} weights={svd.weights}"
                )
            else:
                ssm = f"q{o.ssm_qbit} {o.ssm_scaling_method} rh={int(o.ssm_rh)} asym={int(o.asym)}"
            return f"conv=[{conv}] ssm=[{ssm}]"
        if codec is not None:
            return (
                f"q{codec.qbit} {codec.scaling_method} rh={int(codec.rh)} "
                f"asym={int(codec.asym)} precond={int(codec.precond)}"
            )
        return "unknown"

    def _log_kvweave_routes(
        self, kv_caches: dict[str, torch.Tensor], transfer_mode: str
    ) -> None:
        """Log the master switch, quant device and each group's expected routes.

        Retrieve routes assume SHM transport and no null-chunk mask, the only
        case in which a paged (in-place) decode is possible.
        """
        if not self._kvweave_enabled:
            logger.info(
                "KVWeave routing: master switch OFF -> every group uses the "
                "baseline direct gather (store) / scatter (retrieve); quant "
                "device and per-type switches are not consulted"
            )
            return
        logger.info(
            "KVWeave routing: master switch ON, quant_device=%s, transfer=%s. "
            "Per group: store/retrieve route = PAGED (kernel reads/writes paged "
            "KV directly, XPU only) | STAGED/STAGED_RAW (raw gather via scratch) "
            "| DIRECT/SCATTER (baseline). Routes below are expected values; a "
            "group falls back automatically when its geometry is unsupported.",
            self._quant_device.value,
            transfer_mode,
        )
        shm = transfer_mode == "SHM"
        for group_idx, plan in enumerate(self._group_plans):
            group_kv = plan.select_kv_caches(kv_caches)
            store_ok = self._paged_encode_source(plan, group_kv) is not None
            retrieve_ok = shm and self._paged_decode_source(plan, group_kv) is not None
            logger.info(
                "KVWeave group %d routing: kind=%s quantized=%s store=%s retrieve=%s",
                group_idx,
                group_kind(plan).value,
                plan.quantized,
                self._store_route(plan, store_ok).value,
                self._retrieve_route(plan, retrieve_ok).value,
            )
            if plan.quantized:
                logger.info(
                    "KVWeave group %d quantization: %s",
                    group_idx,
                    self._describe_group_quantization(plan),
                )
            if (
                self._quant_device is not QuantDevice.XPU
                or not plan.quantized
                or group_kind(plan) is GroupKind.OTHER
            ):
                continue
            for direction, flag, ok, fallback in (
                ("store", "ENCODE", store_ok, "STAGED"),
                ("retrieve", "DECODE", retrieve_ok, "SCATTER/STAGED_RAW"),
            ):
                if ok:
                    continue
                reason = (
                    paged_fused_rejection_reason(group_kv, self._layout_hints)
                    if group_kind(plan) is GroupKind.FUSED_ATTENTION
                    else "see env_vars.md"
                )
                logger.info(
                    "KVWeave group %d: paged direct %s not used, falling back "
                    "to %s. KV layout check: %s. Other possible causes: "
                    "LMCACHE_MP_KVWEAVE_PAGED_DIRECT_%s is off, %sor the codec "
                    "geometry/scaling is unsupported by the paged kernel",
                    group_idx,
                    direction,
                    fallback,
                    reason,
                    flag,
                    "pickle transport (retrieve needs SHM), "
                    if direction == "retrieve" and not shm
                    else "",
                )

    def _warmup_kvweave_quant(self) -> None:
        """Force the native kvweave_quant OpenMP thread pool to spin up now.

        Without this, the first real ``encode_chunk`` call after
        registration pays the OpenMP thread-team creation/wake cost on the
        request's own critical path (observed as an outlier ``encode``
            stage, tens of ms slower than steady-state, in per-group processing
        timing logs). One dummy encode per quantized group's raw shape/
        dtype absorbs that cost here instead, using zero-filled CPU tensors
        that are discarded immediately.
        """
        for plan in self._group_plans:
            if not plan.quantized:
                continue
            assert self._kvweave_codec is not None
            try:
                dummy = torch.zeros(
                    plan.chunk_shape,
                    dtype=plan.raw_layout_desc.dtypes[0]
                    if plan.raw_layout_desc is not None
                    else torch.float16,
                )
                self._encode_group_chunks(plan, [dummy])
            except Exception:
                logger.warning(
                    "KVWeave quant warmup failed for engine_group_id=%s; "
                    "the first real store may pay OpenMP startup cost",
                    plan.group_info.engine_group_id
                    if plan.group_info is not None
                    else None,
                    exc_info=True,
                )

    def create_recorded_event(self) -> IPCEvent | None:
        """Return no event for the synchronous engine-driven transfer path.

        Returns:
            ``None`` because store and retrieve synchronize the active device
            before accessing or releasing KV-cache buffers.

        Raises:
            RuntimeError: If :meth:`register` has not completed.
        """
        if self._engine_driven_context is None:
            raise RuntimeError(
                "Engine-driven transfer context is not registered. "
                "Call register() before creating transfer events."
            )
        return None

    def _has_maskable_group(self) -> bool:
        """Return whether any registered group can produce a null chunk.

        Recurrent-state and sliding-window groups can; full-attention
        groups never do. Gates the null-chunk-mask computation so an
        all-full-attention store/retrieve skips it.
        """
        return any(
            plan.group_info is not None
            and (plan.group_info.recurrent_state or plan.group_info.sw_size_tokens >= 1)
            for plan in self._group_plans
        )

    def _codec_group_args(
        self, plan: GroupTransferPlan
    ) -> tuple[str, tuple[MambaSubStateWireLayout, MambaSubStateWireLayout] | None, int]:
        """The ``(category, mamba_layout, tokens_per_block)`` the codec takes for a group."""
        info = plan.group_info
        if info is None:
            return "", None, self._block_size
        return info.cache_category, info.mamba_real_layout, info.tokens_per_block

    def _encode_group_chunks(
        self,
        plan: GroupTransferPlan,
        gathered: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """KVWeave-encode one group's gathered chunks into host byte tensors.

        Used where there is no server-provided slot (pickle transport). It is the
        same codec call as the SHM path -- :meth:`_encode_group_chunks_into_slots`
        -- only the destination differs: plain host buffers instead of SHM slots,
        so every optimized kernel applies here too. No-op passthrough when
        ``plan.quantized`` is ``False``.

        Args:
            plan: The group's registration-time plan.
            gathered: This group's raw (un-quantized) chunks, in order.

        Returns:
            ``gathered`` unchanged when not quantized, else one exactly-sized
            ``uint8`` payload tensor per chunk.

        Raises:
            RuntimeError: If called before ``register()`` has run, or the
                quantized plan has no ``quant_layout_desc``.
        """
        if not plan.quantized:
            return gathered
        if plan.quant_layout_desc is None:
            raise RuntimeError(
                "GroupTransferPlan.quantized is True but quant_layout_desc is "
                "missing; this should always be set together with quantized."
            )
        slot_bytes = int(plan.quant_layout_desc.shapes[0].numel())
        slots = [torch.empty(slot_bytes, dtype=torch.uint8) for _ in gathered]
        lengths = self._encode_group_chunks_into_slots(plan, gathered, slots)
        # Exact-size copies: pickling a view would serialize its whole storage.
        return [slot[:length].clone() for slot, length in zip(slots, lengths)]

    def _encode_group_for_commit(
        self,
        plan: GroupTransferPlan,
        chunks: list[torch.Tensor],
        quant_slots: list[torch.Tensor] | None,
    ) -> list[torch.Tensor]:
        """Finish one group after gather and return the chunks ``commit_store`` sends.

        ``quant_slots`` is only ever given for quantized groups: those are encoded
        into the server-provided slots (nothing left to send). Otherwise the chunks
        go through :meth:`_encode_group_chunks`, which passes unquantized groups
        straight through and encodes quantized ones into host buffers that the
        transport carries.
        """
        if quant_slots is not None:
            self._encode_group_chunks_into_slots(plan, chunks, quant_slots)
            return []
        return self._encode_group_chunks(plan, chunks)

    def _encode_group_chunks_into_slots(
        self,
        plan: GroupTransferPlan,
        gathered: list[torch.Tensor],
        slots: list[torch.Tensor],
        mamba_splits: list[MambaChunkSplit] | None = None,
    ) -> list[int]:
        """Encode raw chunks into their quantized slots (SHM slot or host buffer).

        Returns:
            The payload length written into each slot.
        """
        if self._kvweave_codec is None:
            raise RuntimeError(
                "No KVWeave codec available; call register() before "
                "submitting a store with a quantized group."
            )
        if len(gathered) != len(slots):
            raise ValueError(
                "gathered chunks and quantized slots must have equal length"
            )
        category, mamba_layout, tokens_per_block = self._codec_group_args(plan)
        if mamba_splits is not None and len(mamba_splits) != len(gathered):
            raise ValueError("mamba_splits must contain one entry per raw chunk")
        written: list[int] = []
        for index, (raw_chunk, slot) in enumerate(zip(gathered, slots, strict=True)):
            if hasattr(self._kvweave_codec, "encode_chunk_into"):
                length = self._kvweave_codec.encode_chunk_into(
                    category,
                    mamba_layout,
                    tokens_per_block,
                    plan.mamba_options,
                    raw_chunk,
                    slot.view(torch.uint8),
                    plan.attention_plane_layout,
                    mamba_splits[index] if mamba_splits is not None else None,
                    **plan.codec_layer_kwargs(),
                )
                written.append(int(length))
            else:
                payload = self._kvweave_codec.encode_chunk(
                    category,
                    mamba_layout,
                    tokens_per_block,
                    plan.mamba_options,
                    raw_chunk,
                    plan.attention_plane_layout,
                    **plan.codec_layer_kwargs(),
                )
                payload_tensor = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
                slot.view(-1)[: payload_tensor.numel()].copy_(payload_tensor)
                written.append(int(payload_tensor.numel()))
        return written

    def _copy_raw_group_chunks_into_slots(
        self,
        gathered: list[torch.Tensor],
        slots: list[torch.Tensor],
    ) -> None:
        """Copy completed raw gathers into SHM without encoding or conversion."""
        if len(gathered) != len(slots):
            raise ValueError("gathered chunks and raw slots must have equal length")
        for raw_chunk, slot in zip(gathered, slots, strict=True):
            if (
                raw_chunk.dtype != slot.dtype
                or raw_chunk.numel() != slot.numel()
                or not raw_chunk.is_contiguous()
                or not slot.is_contiguous()
            ):
                raise ValueError(
                    "Raw SHM slot does not match gathered chunk: "
                    f"slot shape={tuple(slot.shape)}, dtype={slot.dtype}; "
                    f"gather shape={tuple(raw_chunk.shape)}, dtype={raw_chunk.dtype}"
                )
            slot.view(-1).copy_(raw_chunk.view(-1))

    def _mamba_encode_uses_direct(
        self, plan: GroupTransferPlan, raw_chunk: torch.Tensor
    ) -> bool:
        group_info = plan.group_info
        if (
            self._kvweave_codec is None
            or group_info is None
            or group_info.cache_category != "mamba"
            or group_info.mamba_real_layout is None
            or plan.mamba_options is None
        ):
            return False
        direct_paths = self._kvweave_codec.mamba_encode_direct_paths(
            group_info.mamba_real_layout,
            group_info.tokens_per_block,
            plan.mamba_options,
            raw_chunk,
        )
        return all(direct_paths)

    def _allocate_mamba_split_scratch(
        self,
        plan: GroupTransferPlan,
        raw_chunk: torch.Tensor,
        count: int,
        context: EngineDrivenContextShm,
        *,
        wait: bool,
    ) -> tuple[list[MambaChunkSplit], ScratchAllocation] | None:
        """Allocate pool scratch views for a quantized Mamba group's conv/ssm splits.

        Returns ``None`` when no split is needed -- the group is not a quantized
        Mamba group, or the codec encodes ``raw_chunk`` in place -- or the pool
        has no room.
        """
        group_info = plan.group_info
        if (
            not plan.quantized
            or group_info is None
            or group_info.cache_category != "mamba"
            or group_info.mamba_real_layout is None
            or plan.raw_layout_desc is None
            or self._mamba_encode_uses_direct(plan, raw_chunk)
        ):
            return None
        raw_shape = _raw_gather_shape(plan)
        layers = int(raw_shape[1] if len(raw_shape) == 4 else raw_shape[0])
        blocks = max(int(raw_shape[-2]) // group_info.tokens_per_block, 1)
        specs = [
            (
                torch.Size((layers, blocks, *layout.shape)),
                KVWeaveCodecConfig.mamba_dtype(layout.dtype_str),
            )
            for layout in group_info.mamba_real_layout
        ]
        scratch = context.allocate_scratch_tensor_groups(specs, count, wait=wait)
        if scratch is None:
            return None
        groups, allocation = scratch
        return [MambaChunkSplit(group[0], group[1]) for group in groups], allocation

    def _split_mamba_chunks(
        self,
        plan: GroupTransferPlan,
        gathered: list[torch.Tensor],
        mamba_splits: list[MambaChunkSplit] | None,
    ) -> None:
        """Fill the splits from :meth:`_allocate_mamba_split_scratch` for ``gathered``."""
        if mamba_splits is None:
            return
        info = plan.group_info
        for raw_chunk, split in zip(gathered, mamba_splits, strict=True):
            self._kvweave_codec.split_mamba_chunk(  # type: ignore[union-attr]
                raw_chunk, info.mamba_real_layout, info.tokens_per_block, out=split
            )

    def _build_group_scratch_ring(
        self, plan: GroupTransferPlan, context: EngineDrivenContextShm
    ) -> _GroupScratchRing:
        """Reserve one group's raw-gather (depth 2) and split (depth 1)
        scratch once, for reuse across every chunk of that group in one
        ``_run_bounded_store_pipeline`` run. See :class:`_GroupScratchRing`.

        Raises:
            RuntimeError: If the pinned scratch pool is exhausted. The raw
                allocation is freed before re-raising if the subsequent
                split-scratch allocation fails, so a failed build never
                leaks the raw slots.
        """
        raw_shape = _raw_gather_shape(plan)
        raw_dtype = plan.raw_layout_desc.dtypes[0]  # type: ignore[union-attr]
        raw_slots, raw_allocation = context.allocate_scratch_tensors(
            raw_shape, raw_dtype, 2, wait=False
        )
        try:
            split = self._allocate_mamba_split_scratch(
                plan, raw_slots[0], 1, context, wait=False
            )
        except BaseException:
            context.free_scratch(raw_allocation)
            raise
        return _GroupScratchRing(
            raw_slots=raw_slots,
            raw_allocation=raw_allocation,
            mamba_split=split[0][0] if split else None,
            split_allocation=split[1] if split else None,
        )

    def _bounded_gather_stage(
        self, request_id: str, batch: _BoundedStoreBatch, ring: _GroupScratchRing
    ) -> list[torch.Tensor]:
        """Gather one SHM chunk into its ring's raw scratch slot
        (pipeline stage 1).

        Runs on the pipeline's dedicated gather executor thread (see
        ``_run_bounded_store_pipeline``) so this batch's blocking
        ``torch_dev.synchronize()`` overlaps with the *previous* batch's
        split+encode on the calling thread. ``ring`` owns the scratch's
        lifecycle -- ``_run_bounded_store_pipeline`` closes every ring
        exactly once at the end of the call, regardless of whether this
        stage succeeds or raises.
        """
        gathered = gather_paged_kv_to_cpu(
            batch.group_kv_caches,
            batch.group_block_ids,
            batch.plan.blocks_per_chunk,
            layout_hints=self._layout_hints,
            engine_kv_format=batch.plan.engine_kv_format,
            out=[ring.next_raw_slot()],
            chunk_indices=[batch.batch_index],
        )
        torch_dev.synchronize()
        return gathered

    def _bounded_encode_stage(
        self,
        batch: _BoundedStoreBatch,
        gathered: list[torch.Tensor],
        ring: _GroupScratchRing,
    ) -> None:
        """Encode or raw-copy one already-gathered SHM chunk (stage 2).

        Runs on the calling thread, concurrently with the gather executor
        thread's blocking gather of the *next* batch (see
        ``_run_bounded_store_pipeline``). Reuses ``ring``'s single split
        scratch slot -- safe because encode stages for one group never
        overlap each other.
        """
        if not batch.plan.quantized:
            self._copy_raw_group_chunks_into_slots(
                gathered, batch.group_slots[batch.start : batch.start + len(gathered)]
            )
            return
        mamba_splits = [ring.mamba_split] if ring.mamba_split is not None else None
        self._split_mamba_chunks(batch.plan, gathered, mamba_splits)
        self._encode_group_chunks_into_slots(
            batch.plan,
            gathered,
            batch.group_slots[batch.start : batch.start + len(gathered)],
            mamba_splits,
        )

    def _run_bounded_store_pipeline(
        self, request_id: str, batches: list[_BoundedStoreBatch]
    ) -> None:
        """Process quantized and raw Mamba SHM chunks in one store call.

        Normally runs a depth-2 pipeline: batch i+1's gather (on the
        instance's resident background thread, including its
        blocking-but-GIL-releasing ``torch_dev.synchronize()``) overlaps with
        batch i's split+encode (on the calling thread). ``batches`` is
        already flattened across every quantized-SHM group in this
        ``submit_store`` call, in protocol order, so the pipeline window
        spans group boundaries rather than resetting per group.

        Each group's raw-gather and split scratch is reserved once, in a
        :class:`_GroupScratchRing` built on that group's first batch and
        reused for every subsequent batch of the same group (keyed by
        ``id(plan)``, stable for a registered group's lifetime) -- instead of
        the shared ``ScratchAllocator`` taking a lock and scanning/merging
        its free list on every single chunk. A group's chunks are contiguous
        in ``batches`` (built group-by-group in ``submit_store``), so this
        never needs more than one ring per distinct group live at once
        across the handoff between two groups. Every ring is closed exactly
        once, in the ``finally`` below, regardless of which branch below ran
        or whether it raised.

        The background executor is a resident instance field
        (``self._bounded_gather_executor``), reused across calls rather than
        created per call, since creating/tearing down a ``ThreadPoolExecutor``
        costs ~0.15ms of thread-spawn overhead per ``submit_store`` call --
        measurable against the ~1ms per-batch gather this pipeline tries to
        hide. Reusing an instance-level executor without any guard would
        create a new cross-request serialization point if ``submit_store`` is
        ever called concurrently on the same instance (e.g. from the ATOM
        integration, which does not guarantee single-threaded dispatch the
        way the vLLM integration does): a second concurrent call would queue
        behind the first's gathers on the one shared worker thread, which
        doesn't happen today. ``self._bounded_gather_executor_lock``
        (non-blocking) guards against that: if it's already held by another
        concurrent ``submit_store`` call, this call falls back to processing
        its own batches sequentially on its own calling thread (no pipelining,
        but also no new contention) -- the same shape of work this method
        replaced, just without the overlap optimization for that one call.
        """
        if not batches:
            return
        context = self._engine_driven_context
        assert isinstance(context, EngineDrivenContextShm)
        rings: dict[int, _GroupScratchRing] = {}

        def ring_for(batch: _BoundedStoreBatch) -> _GroupScratchRing:
            key = id(batch.plan)
            ring = rings.get(key)
            if ring is None:
                ring = self._build_group_scratch_ring(batch.plan, context)
                rings[key] = ring
            return ring

        try:
            if not self._bounded_gather_executor_lock.acquire(blocking=False):
                for batch in batches:
                    ring = ring_for(batch)
                    gathered = self._bounded_gather_stage(request_id, batch, ring)
                    self._bounded_encode_stage(batch, gathered, ring)
                return
            try:
                executor = self._bounded_gather_executor
                pending_future: Future[list[torch.Tensor]] | None = None
                try:
                    pending_future = executor.submit(
                        self._bounded_gather_stage,
                        request_id,
                        batches[0],
                        ring_for(batches[0]),
                    )
                    for i, batch in enumerate(batches):
                        gathered = pending_future.result()
                        pending_future = None
                        if i + 1 < len(batches):
                            pending_future = executor.submit(
                                self._bounded_gather_stage,
                                request_id,
                                batches[i + 1],
                                ring_for(batches[i + 1]),
                            )
                        self._bounded_encode_stage(batch, gathered, ring_for(batch))
                finally:
                    # An exception above may have left the NEXT batch's
                    # gather already submitted (or finished) on the
                    # background thread, writing into a ring slot that the
                    # loop iteration which would have consumed it will now
                    # never run. Wait for it here before any ring is closed
                    # below, so a close() never races a still-in-flight
                    # background write into one of its slots.
                    if pending_future is not None:
                        try:
                            pending_future.result()
                        except BaseException:
                            pass  # the original exception (if any) takes priority
            finally:
                self._bounded_gather_executor_lock.release()
        finally:
            for ring in rings.values():
                ring.close(context)

    def _store_route(self, plan: GroupTransferPlan, paged_ok: bool) -> StoreRoute:
        """Route one group's store: master switch, then device, then group type."""
        return decide_store_route(
            master_on=self._kvweave_enabled,
            device=self._quant_device,
            plan=plan,
            paged_ok=paged_ok,
        )

    def _retrieve_route(
        self, plan: GroupTransferPlan, paged_ok: bool
    ) -> RetrieveRoute:
        """Route one group's retrieve: master switch, then device, then group type."""
        return decide_retrieve_route(
            master_on=self._kvweave_enabled,
            device=self._quant_device,
            plan=plan,
            paged_ok=paged_ok,
        )

    def _paged_fused_source(
        self,
        plan: GroupTransferPlan,
        group_kv_caches: dict[str, torch.Tensor],
        codec_supports: Callable[[int, int], bool],
    ) -> PagedFusedSource | None:
        """Describe a group's paged KV if the codec can quantize it in place.

        Eligible groups are quantized fused-K/V attention groups for which
        ``codec_supports`` (the codec's paged encode or decode check) accepts the
        fused width, so the dense raw gather/scatter can be skipped.
        """
        if (
            not plan.quantized
            or plan.attention_plane_layout != AttentionPlaneLayout.FUSED_KV
        ):
            return None
        source = prepare_paged_fused_source(group_kv_caches, self._layout_hints)
        # Chunk length in tokens: per_channel quantizes one channel column per chunk.
        if source is None or not codec_supports(
            source.hidden, plan.blocks_per_chunk * source.block_size
        ):
            return None
        return source

    def _paged_fused_decode_source(
        self,
        plan: GroupTransferPlan,
        group_kv_caches: dict[str, torch.Tensor],
    ) -> PagedFusedSource | None:
        """Paged KV description if this group can be decoded in place."""
        if self._kvweave_codec is None:
            return None
        return self._paged_fused_source(
            plan,
            group_kv_caches,
            lambda hidden, tokens: self._kvweave_codec.supports_paged_fused_decode(hidden, tokens),  # type: ignore[union-attr]
        )

    def _paged_mamba_source(
        self,
        plan: GroupTransferPlan,
        group_kv_caches: dict[str, torch.Tensor],
        codec_supports: Callable[[Any, Any, int], bool],
    ) -> PagedMambaSource | None:
        """Describe a Mamba group's paged state pages if the codec can use them in place.

        Needs a quantized Mamba group whose pages are contiguous two-plane pages
        with the real conv/ssm layout inside them, and ``codec_supports`` (the
        codec's paged encode or decode check) to accept that layout.
        """
        info = plan.group_info
        if (
            not plan.quantized
            or info is None
            or info.mamba_real_layout is None
            or plan.mamba_options is None
        ):
            return None
        source = prepare_paged_mamba_source(group_kv_caches, self._layout_hints)
        if (
            source is None
            or info.tokens_per_block != source.block_size
            or any(
                layout.byte_offset + layout.byte_length > source.page_bytes
                for layout in info.mamba_real_layout
            )
            or not codec_supports(
                info.mamba_real_layout, plan.mamba_options, plan.blocks_per_chunk
            )
        ):
            return None
        return source

    def _paged_mamba_encode_source(
        self,
        plan: GroupTransferPlan,
        group_kv_caches: dict[str, torch.Tensor],
    ) -> PagedMambaSource | None:
        """Paged state pages if this Mamba group can be encoded straight from them."""
        if self._kvweave_codec is None:
            return None
        return self._paged_mamba_source(
            plan,
            group_kv_caches,
            lambda *args: self._kvweave_codec.supports_paged_mamba_encode(*args),  # type: ignore[union-attr]
        )

    def _paged_mamba_decode_source(
        self,
        plan: GroupTransferPlan,
        group_kv_caches: dict[str, torch.Tensor],
    ) -> PagedMambaSource | None:
        """Paged state pages if this Mamba group can be decoded straight into them."""
        if self._kvweave_codec is None:
            return None
        return self._paged_mamba_source(
            plan,
            group_kv_caches,
            lambda *args: self._kvweave_codec.supports_paged_mamba_decode(*args),  # type: ignore[union-attr]
        )

    @staticmethod
    def _paged_retrieve_allowed(
        plan: GroupTransferPlan, group_mask: tuple[bool, ...] | None
    ) -> bool:
        """Whether a group's retrieve may be dequantized straight into paged KV.

        Without a null-chunk mask always. With one (hybrid models: every group
        carries a mask tuple, Mamba's drops all but the last chunk) only Mamba
        groups: their live chunks are decoded at their true chunk positions,
        while full-attention groups keep the dense decode + scatter, which is
        faster than the in-place fused kernel on XPU.
        """
        return group_mask is None or group_kind(plan) is GroupKind.MAMBA

    def _paged_decode_source(
        self,
        plan: GroupTransferPlan,
        group_kv_caches: dict[str, torch.Tensor],
    ) -> PagedFusedSource | PagedMambaSource | None:
        """Paged KV description if this group can be decoded straight into it."""
        if group_kind(plan) is GroupKind.MAMBA:
            return self._paged_mamba_decode_source(plan, group_kv_caches)
        return self._paged_fused_decode_source(plan, group_kv_caches)

    def _paged_encode_source(
        self,
        plan: GroupTransferPlan,
        group_kv_caches: dict[str, torch.Tensor],
    ) -> PagedFusedSource | PagedMambaSource | None:
        """Paged KV description if this group can be encoded straight from it."""
        if self._kvweave_codec is None:
            return None
        if group_kind(plan) is GroupKind.MAMBA:
            return self._paged_mamba_encode_source(plan, group_kv_caches)
        return self._paged_fused_source(
            plan,
            group_kv_caches,
            lambda hidden, tokens: self._kvweave_codec.supports_paged_fused_encode(hidden, tokens),  # type: ignore[union-attr]
        )

    def _decode_group_into_paged_kv(
        self,
        plan: GroupTransferPlan,
        source: PagedFusedSource | PagedMambaSource,
        scatter_block_ids: list[int],
        group_chunks: list[torch.Tensor],
        skip_first_n_tokens: int,
        chunk_positions: list[int] | None = None,
    ) -> None:
        """Dequantize each retrieved chunk straight into its paged KV blocks.

        ``skip_first_n_tokens`` is a block-aligned prefix of the group's blocks
        that already holds valid KV; blocks inside it are left untouched. Each
        native call blocks until its kernel has written paged KV.

        ``chunk_positions`` gives each retrieved chunk's index among the group's
        chunks (null-masked chunks are not retrieved, so a live chunk's position
        can exceed its index in ``group_chunks``); the skipped prefix is measured
        against that position. Default: the chunks are consecutive from 0.
        """
        codec = self._kvweave_codec
        if codec is None:
            raise RuntimeError("No KVWeave codec available; call register() first.")
        blocks_per_chunk = plan.blocks_per_chunk
        if len(scatter_block_ids) < len(group_chunks) * blocks_per_chunk:
            raise ValueError("paged decode needs one block list per retrieved chunk")
        if skip_first_n_tokens % source.block_size:
            logger.error(
                "skip_first_n_tokens (%d) is not block-aligned (block_size=%d); "
                "rounding down to %d blocks",
                skip_first_n_tokens,
                source.block_size,
                skip_first_n_tokens // source.block_size,
            )
        if chunk_positions is None:
            chunk_positions = list(range(len(group_chunks)))
        elif len(chunk_positions) != len(group_chunks):
            raise ValueError("paged decode needs one position per retrieved chunk")
        skip_blocks_total = skip_first_n_tokens // source.block_size
        for index, chunk in enumerate(group_chunks):
            chunk_block_ids = scatter_block_ids[
                index * blocks_per_chunk : (index + 1) * blocks_per_chunk
            ]
            if any(b < 0 or b >= source.num_blocks for b in chunk_block_ids):
                raise ValueError(
                    f"paged decode block ids {chunk_block_ids} outside "
                    f"[0, {source.num_blocks})"
                )
            skip_blocks = min(
                max(skip_blocks_total - chunk_positions[index] * blocks_per_chunk, 0),
                blocks_per_chunk,
            )
            if skip_blocks == blocks_per_chunk:
                continue
            block_ids = paged_block_ids_tensor(list(chunk_block_ids), source.device)
            _paged_decode_from(codec, plan, source, block_ids, chunk, skip_blocks)

    def _decode_group_chunks(
        self,
        plan: GroupTransferPlan,
        group_chunks: list[torch.Tensor],
        out: list[torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        """KVWeave-decode one quantized group's retrieved wire chunks.

        No-op passthrough when ``plan.quantized`` is ``False``.

        Args:
            plan: The group's registration-time plan.
            group_chunks: This group's retrieved chunks, in order -- raw
                tensors when not quantized, encoded ``uint8`` bytes
                otherwise.

        Returns:
            ``group_chunks`` unchanged when not quantized, else each chunk
            decoded back to its raw shape/dtype.
            out: Optional caller-owned raw output tensors, one per chunk.

        Raises:
            RuntimeError: If called before ``register()`` has run, or if
                ``plan.quantized`` is ``True`` but ``plan.raw_layout_desc``
                is missing (a ``_build_group_transfer_plans`` invariant
                violation, never expected in practice).
        """
        if not plan.quantized:
            return group_chunks
        if self._kvweave_codec is None:
            raise RuntimeError(
                "No KVWeave codec available; call register() before "
                "submitting a retrieve with a quantized group."
            )
        if plan.raw_layout_desc is None:
            raise RuntimeError(
                "GroupTransferPlan.quantized is True but raw_layout_desc "
                "is missing; this should always be set together with "
                "quantized (see _build_group_transfer_plans)."
            )
        category, mamba_layout, tokens_per_block = self._codec_group_args(plan)
        raw_shape = _raw_gather_shape(plan)
        raw_dtype = plan.raw_layout_desc.dtypes[0]
        if out is not None and len(out) != len(group_chunks):
            raise ValueError("out must contain one tensor per retrieved chunk")
        if out is None:
            return [
                self._kvweave_codec.decode_chunk(
                    category,
                    mamba_layout,
                    tokens_per_block,
                    raw_shape,
                    raw_dtype,
                    encoded_chunk,
                    plan.attention_plane_layout,
                    **plan.codec_layer_kwargs(),
                )
                for encoded_chunk in group_chunks
            ]
        return [
            self._kvweave_codec.decode_chunk(
                category,
                mamba_layout,
                tokens_per_block,
                raw_shape,
                raw_dtype,
                encoded_chunk,
                plan.attention_plane_layout,
                out[index],
                **plan.codec_layer_kwargs(),
            )
            for index, encoded_chunk in enumerate(group_chunks)
        ]

    def _submit_store_baseline(
        self,
        _request_id: str,
        key: Any,
        instance_id: int,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        _event: IPCEvent | None,
        blocks_in_chunk: int,
    ) -> MessagingFuture:
        """Baseline store, byte-for-byte the pre-KVWeave ``submit_store``.

        Used for every group when the KVWeave master switch is off.
        """
        if self._engine_driven_context is None:
            raise RuntimeError(
                "Engine-driven transfer context is not registered. "
                "Call register() before submit_store()."
            )

        transfer_groups = list(
            self.iter_transfer_groups(kv_caches, block_ids, blocks_in_chunk)
        )
        if self._has_maskable_group():
            key = replace(
                key, null_chunk_mask=null_chunk_mask_from_groups(transfer_groups)
            )

        torch_dev.synchronize()
        result = self._engine_driven_context.prepare_store(key, instance_id)
        out_buffers, chunk_indices = result if result is not None else (None, None)
        # All chunks already in cache — nothing to gather or commit.
        if chunk_indices is not None and len(chunk_indices) == 0:
            future: MessagingFuture[bool] = MessagingFuture()
            future.set_result(True)
            return future
        cpu_chunks: list[torch.Tensor] = []
        # ``out_buffers`` / ``chunk_indices`` (when present) are flat,
        # group-major over the whole multi-group chunk sequence; each
        # group's own range is sliced out before gathering it.
        group_offset = 0
        for plan, group_kv_caches, group_block_ids in transfer_groups:
            selection = _select_group_chunks(
                chunk_indices,
                group_offset,
                len(group_block_ids) // plan.blocks_per_chunk,
            )
            group_offset += selection.num_group_chunks
            if selection.is_empty:
                continue
            if chunk_indices is None:
                # No selection: server wants every chunk, already in group order.
                group_out_buffers = out_buffers
            else:
                group_out_buffers = (
                    [out_buffers[out_idx] for out_idx in selection.out_indices]
                    if out_buffers is not None
                    else None
                )
            cpu_chunks.extend(
                gather_paged_kv_to_cpu(
                    group_kv_caches,
                    group_block_ids,
                    plan.blocks_per_chunk,
                    layout_hints=self._layout_hints,
                    # This group's own pre-detected format (see GroupTransferPlan).
                    engine_kv_format=plan.engine_kv_format,
                    out=group_out_buffers,
                    chunk_indices=selection.chunk_indices,
                )
            )
        # Gather issues async device->CPU copies on BOTH transports: into the
        # SHM slots when out_buffers is given, otherwise into fresh buffers that
        # commit_store serializes immediately. Either way the copies must be
        # complete first, so this is unconditional -- guarding it on out_buffers
        # left the pickle path serializing a buffer still being written.
        torch_dev.synchronize()
        ok = self._engine_driven_context.commit_store(key, instance_id, cpu_chunks)

        future = MessagingFuture()
        future.set_result(ok)
        return future

    def _submit_retrieve_baseline(
        self,
        _request_id: str,
        key: Any,
        instance_id: int,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        _event: IPCEvent | None,
        blocks_in_chunk: int,
        skip_first_n_tokens: int = 0,
    ) -> MessagingFuture:
        """Baseline retrieve, byte-for-byte the pre-KVWeave ``submit_retrieve``.

        Used for every group when the KVWeave master switch is off.
        """
        if self._engine_driven_context is None:
            raise RuntimeError(
                "Engine-driven transfer context is not registered. "
                "Call register() before submit_retrieve()."
            )

        transfer_groups = list(
            self.iter_transfer_groups(kv_caches, block_ids, blocks_in_chunk)
        )
        null_chunk_mask = (
            null_chunk_mask_from_groups(transfer_groups)
            if self._has_maskable_group()
            else None
        )
        if null_chunk_mask is not None:
            key = replace(key, null_chunk_mask=null_chunk_mask)

        src_buffers = self._engine_driven_context.prepare_retrieve(key, instance_id)
        ok = src_buffers is not None
        if src_buffers is not None:
            try:
                # ``src_buffers`` is flat, group-major, minus any null
                # chunks the server excluded -- those were never stored, so
                # their positions are dropped rather than filled with data.
                group_offset = 0
                for group_id, (plan, group_kv_caches, group_block_ids) in enumerate(
                    transfer_groups
                ):
                    # Out-of-range or absent mask: treat as "nothing masked".
                    group_mask = (
                        null_chunk_mask[group_id]
                        if null_chunk_mask is not None
                        and group_id < len(null_chunk_mask)
                        else None
                    )
                    scatter_block_ids, num_live_chunks = _select_live_scatter_chunks(
                        group_block_ids, plan.blocks_per_chunk, group_mask
                    )
                    group_chunks = src_buffers[
                        group_offset : group_offset + num_live_chunks
                    ]
                    scatter_cpu_to_paged_kv(
                        group_kv_caches,
                        scatter_block_ids,
                        group_chunks,
                        plan.blocks_per_chunk,
                        skip_first_n_tokens=skip_first_n_tokens,
                        layout_hints=self._layout_hints,
                        # See submit_store(): the group's own format, cached
                        # at register() instead of re-detected per retrieve.
                        engine_kv_format=plan.engine_kv_format,
                    )
                    group_offset += num_live_chunks
            except (RuntimeError, ValueError, TypeError, IndexError):
                logger.exception("Failed to scatter retrieved CPU context chunks")
                ok = False
            # SHM path: ensure all device writes are complete before releasing
            # the SHM slot (server may immediately reuse it after commit_retrieve).
            torch_dev.synchronize()
        self._engine_driven_context.commit_retrieve(key, instance_id)

        future: MessagingFuture[bool] = MessagingFuture()
        future.set_result(ok)
        return future

    def submit_store(
        self,
        _request_id: str,
        key: Any,
        instance_id: int,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        _event: IPCEvent | None,
        blocks_in_chunk: int,
    ) -> MessagingFuture:
        if not self._kvweave_enabled:
            return self._submit_store_baseline(
                _request_id, key, instance_id, kv_caches, block_ids, _event, blocks_in_chunk
            )
        if self._engine_driven_context is None:
            raise RuntimeError(
                "Engine-driven transfer context is not registered. "
                "Call register() before submit_store()."
            )

        transfer_groups = list(
            self.iter_transfer_groups(kv_caches, block_ids, blocks_in_chunk)
        )
        if self._has_maskable_group():
            key = replace(
                key, null_chunk_mask=null_chunk_mask_from_groups(transfer_groups)
            )

        torch_dev.synchronize()
        result = self._engine_driven_context.prepare_store(key, instance_id)
        out_buffers, chunk_indices = result if result is not None else (None, None)
        # All chunks already in cache — nothing to gather or commit.
        if chunk_indices is not None and len(chunk_indices) == 0:
            future: MessagingFuture[bool] = MessagingFuture()
            future.set_result(True)
            return future
        # ``out_buffers`` / ``chunk_indices`` (when present) are flat,
        # group-major over the whole multi-group chunk sequence; each
        # group's own range is sliced out before gathering it. Gather is
        # captured per group here (rather than flattened straight into
        # cpu_chunks) so quantized groups can be encoded in a second pass
        # below, after the single synchronize -- this keeps the "gather,
        # then encode-or-passthrough" split explicit and reuses `selection`
        # for both stages without re-enumerating chunks (MIGRATION_PLAN.md R2).
        # (plan, gathered chunks, quantized SHM slots or None)
        gathered_by_group: list[
            tuple[GroupTransferPlan, list[torch.Tensor], list[torch.Tensor] | None]
        ] = []
        # Quantized-SHM groups' chunks are flattened across ALL such groups
        # (not just within one group) into one ordered list, processed after
        # this loop by a depth-2 gather/encode pipeline -- see
        # _run_bounded_store_pipeline.
        bounded_batches: list[_BoundedStoreBatch] = []
        group_offset = 0
        groups_with_selections = []
        for group_index, (plan, group_kv_caches, group_block_ids) in enumerate(
            transfer_groups
        ):
            selection = _select_group_chunks(
                chunk_indices,
                group_offset,
                len(group_block_ids) // plan.blocks_per_chunk,
            )
            group_offset += selection.num_group_chunks
            groups_with_selections.append(
                (
                    group_index,
                    plan,
                    group_kv_caches,
                    group_block_ids,
                    selection,
                )
            )

        for (
            group_index,
            plan,
            group_kv_caches,
            group_block_ids,
            selection,
        ) in groups_with_selections:
            if selection.is_empty:
                continue
            if chunk_indices is None:
                # No selection: server wants every chunk, already in group order.
                group_slots = out_buffers
            else:
                group_slots = (
                    [out_buffers[out_idx] for out_idx in selection.out_indices]
                    if out_buffers is not None
                    else None
                )
            # Quantized groups need raw scratch before encoding; raw Mamba
            # uses the same single-chunk gather but copies without encoding.
            # Both populate SHM before commit_store releases write locks.
            if (
                group_slots is not None
                and self._store_route(plan, paged_ok=False) is StoreRoute.STAGED
                and isinstance(self._engine_driven_context, EngineDrivenContextShm)
            ):
                group_id = (
                    plan.group_info.engine_group_id
                    if plan.group_info is not None
                    else -1
                )
                bounded_batches.extend(
                    _BoundedStoreBatch(
                        plan=plan,
                        group_kv_caches=group_kv_caches,
                        group_block_ids=group_block_ids,
                        group_slots=group_slots,
                        group_id=group_id,
                        start=start,
                        batch_index=batch_index,
                    )
                    for start, batch_index in enumerate(selection.chunk_indices)
                )
                continue
            # Reaching here means: SHM non-quantized non-Mamba (gather straight into
            # its slots) or pickle mode (no slots; quantized groups gather raw and
            # are encoded below). SHM-quantized and Mamba groups were bounded above.
            gathered = gather_paged_kv_to_cpu(
                group_kv_caches,
                group_block_ids,
                plan.blocks_per_chunk,
                layout_hints=self._layout_hints,
                # This group's own pre-detected format (see GroupTransferPlan).
                engine_kv_format=plan.engine_kv_format,
                out=None if plan.quantized else group_slots,
                chunk_indices=selection.chunk_indices,
            )
            gathered_by_group.append(
                (plan, gathered, group_slots if plan.quantized else None)
            )
        # Process staged SHM groups' chunks, flattened across group
        # boundaries, through the depth-2 gather/encode pipeline. This must
        # complete (every batch's encode landed in its SHM slot) before
        # commit_store below, same as the non-bounded path's synchronize --
        # independent of it otherwise, since the two paths touch disjoint
        # group_slots/cpu_chunks.
        self._run_bounded_store_pipeline(_request_id, bounded_batches)
        # Gather issues async device->CPU copies on BOTH transports: into the
        # SHM slots when out_buffers is given, otherwise into fresh buffers that
        # commit_store serializes immediately. Either way the copies must be
        # complete first, so this is unconditional -- guarding it on out_buffers
        # left the pickle path serializing a buffer still being written. This
        # also gates quantization below: encode_chunk() must not read a
        # gathered tensor whose device->CPU copy has not landed yet.
        torch_dev.synchronize()

        cpu_chunks: list[torch.Tensor] = []
        for plan, gathered, quant_slots in gathered_by_group:
            cpu_chunks.extend(self._encode_group_for_commit(plan, gathered, quant_slots))
        ok = self._engine_driven_context.commit_store(key, instance_id, cpu_chunks)

        future = MessagingFuture()
        future.set_result(ok)
        return future

    def _scatter_raw_mamba_group(
        self,
        plan: GroupTransferPlan,
        group_kv_caches: dict[str, torch.Tensor],
        scatter_block_ids: list[int],
        group_chunks: list[torch.Tensor],
        skip_first_n_tokens: int,
        chunk_positions: list[int],
    ) -> None:
        """Stage raw Mamba SHM chunks one at a time until H2D completes.

        The caller keeps the source SHM read locks until this method returns.
        Scratch is reused only after each chunk's scatter has synchronized.
        """
        if not group_chunks:
            return
        context = self._engine_driven_context
        if not isinstance(context, EngineDrivenContextShm):
            raise RuntimeError("Raw Mamba scratch retrieve requires SHM context")
        if plan.raw_layout_desc is None:
            raise ValueError("Raw Mamba retrieve is missing raw_layout_desc")
        if len(scatter_block_ids) != len(group_chunks) * plan.blocks_per_chunk:
            raise ValueError("Raw Mamba retrieve requires one block list per chunk")
        if len(chunk_positions) != len(group_chunks):
            raise ValueError("Raw Mamba retrieve requires one position per chunk")
        raw_shape = _raw_gather_shape(plan)
        scratch = context.allocate_scratch_tensors(
            raw_shape, plan.raw_layout_desc.dtypes[0], 1, wait=False
        )
        if scratch is None:
            raise RuntimeError("Raw Mamba retrieve scratch is unavailable")
        targets, allocation = scratch
        try:
            for i, chunk in enumerate(group_chunks):
                chunk_skip = max(
                    0, skip_first_n_tokens - chunk_positions[i] * raw_shape[-2]
                )
                if chunk_skip >= raw_shape[-2]:
                    continue
                self._copy_raw_group_chunks_into_slots([chunk], targets)
                start = i * plan.blocks_per_chunk
                block_ids = scatter_block_ids[start : start + plan.blocks_per_chunk]
                scatter_targets = targets
                if chunk_skip:
                    physical_block_size = raw_shape[-2] // plan.blocks_per_chunk
                    skipped_blocks = chunk_skip // physical_block_size
                    aligned_skip = skipped_blocks * physical_block_size
                    if aligned_skip != chunk_skip:
                        logger.error(
                            "skip_first_n_tokens (%d) is not block-aligned "
                            "(block_size=%d); rounding down to %d blocks",
                            chunk_skip,
                            physical_block_size,
                            skipped_blocks,
                        )
                    if aligned_skip:
                        compact_shape = list(raw_shape)
                        compact_shape[-2] -= aligned_skip
                        numel = targets[0].numel() // raw_shape[-2] * compact_shape[-2]
                        compact = targets[0].view(-1)[:numel].view(compact_shape)
                        compact.copy_(chunk.reshape(raw_shape)[..., aligned_skip:, :])
                        scatter_targets = [compact]
                        block_ids = block_ids[skipped_blocks:]
                try:
                    scatter_cpu_to_paged_kv(
                        group_kv_caches,
                        block_ids,
                        scatter_targets,
                        len(block_ids),
                        skip_first_n_tokens=0,
                        layout_hints=self._layout_hints,
                        engine_kv_format=plan.engine_kv_format,
                    )
                finally:
                    # Native H2D consumes scratch through raw pointers, including
                    # any work submitted before a scatter exception.
                    torch_dev.synchronize()
        finally:
            context.free_scratch(allocation)

    def submit_retrieve(
        self,
        _request_id: str,
        key: Any,
        instance_id: int,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        _event: IPCEvent | None,
        blocks_in_chunk: int,
        skip_first_n_tokens: int = 0,
    ) -> MessagingFuture:
        if not self._kvweave_enabled:
            return self._submit_retrieve_baseline(
                _request_id,
                key,
                instance_id,
                kv_caches,
                block_ids,
                _event,
                blocks_in_chunk,
                skip_first_n_tokens,
            )
        if self._engine_driven_context is None:
            raise RuntimeError(
                "Engine-driven transfer context is not registered. "
                "Call register() before submit_retrieve()."
            )

        transfer_groups = list(
            self.iter_transfer_groups(kv_caches, block_ids, blocks_in_chunk)
        )
        null_chunk_mask = (
            null_chunk_mask_from_groups(transfer_groups)
            if self._has_maskable_group()
            else None
        )
        if null_chunk_mask is not None:
            key = replace(key, null_chunk_mask=null_chunk_mask)

        src_buffers = self._engine_driven_context.prepare_retrieve(key, instance_id)
        ok = src_buffers is not None
        retrieve_committed = False
        if src_buffers is not None:
            decode_scratch_allocations: list[ScratchAllocation] = []
            decoded_groups: list[
                tuple[
                    GroupTransferPlan,
                    dict[str, torch.Tensor],
                    list[int],
                    list[torch.Tensor],
                ]
            ] = []
            # Per-group route, and group_id -> paged KV description for the
            # groups that are dequantized in place.
            group_routes: list[RetrieveRoute] = []
            paged_decode_sources: dict[int, PagedFusedSource | PagedMambaSource] = {}
            # group_id -> each live chunk's index among the group's chunks.
            paged_chunk_positions: dict[int, list[int]] = {}
            try:
                # ``src_buffers`` is flat, group-major, minus any null
                # chunks the server excluded -- those were never stored, so
                # their positions are dropped rather than filled with data.
                group_offset = 0
                for group_id, (plan, group_kv_caches, group_block_ids) in enumerate(
                    transfer_groups
                ):
                    # Out-of-range or absent mask: treat as "nothing masked".
                    group_mask = (
                        null_chunk_mask[group_id]
                        if null_chunk_mask is not None
                        and group_id < len(null_chunk_mask)
                        else None
                    )
                    scatter_block_ids, num_live_chunks = _select_live_scatter_chunks(
                        group_block_ids, plan.blocks_per_chunk, group_mask
                    )
                    group_chunks = src_buffers[
                        group_offset : group_offset + num_live_chunks
                    ]
                    paged_source = (
                        self._paged_decode_source(plan, group_kv_caches)
                        if self._paged_retrieve_allowed(plan, group_mask)
                        and isinstance(
                            self._engine_driven_context, EngineDrivenContextShm
                        )
                        else None
                    )
                    route = self._retrieve_route(plan, paged_ok=paged_source is not None)
                    group_routes.append(route)
                    if route is RetrieveRoute.PAGED:
                        # Encoded chunks stay in SHM; they are dequantized
                        # straight into paged KV in the scatter phase below.
                        paged_decode_sources[group_id] = paged_source
                        paged_chunk_positions[group_id] = [
                            i
                            for i in range(
                                len(group_block_ids) // plan.blocks_per_chunk
                            )
                            if not (
                                group_mask and i < len(group_mask) and group_mask[i]
                            )
                        ]
                        decoded_groups.append(
                            (plan, group_kv_caches, scatter_block_ids, group_chunks)
                        )
                        group_offset += num_live_chunks
                        continue
                    decoded_out_buffers: list[torch.Tensor] | None = None
                    if plan.quantized and isinstance(
                        self._engine_driven_context, EngineDrivenContextShm
                    ):
                        if plan.raw_layout_desc is None:
                            raise RuntimeError(
                                "Quantized retrieve group is missing raw_layout_desc"
                            )
                        raw_shape = _raw_gather_shape(plan)
                        raw_dtype = plan.raw_layout_desc.dtypes[0]
                        scratch = self._engine_driven_context.allocate_scratch_tensors(
                            raw_shape,
                            raw_dtype,
                            num_live_chunks,
                            wait=False,
                        )
                        decoded_out_buffers, allocation = scratch
                        decode_scratch_allocations.append(allocation)
                    group_chunks = self._decode_group_chunks(
                        plan, group_chunks, out=decoded_out_buffers
                    )
                    decoded_groups.append(
                        (plan, group_kv_caches, scatter_block_ids, group_chunks)
                    )
                    group_offset += num_live_chunks
            except (RuntimeError, ValueError, TypeError, IndexError):
                logger.exception("Failed to decode retrieved CPU context chunks")
                ok = False

            # Raw groups retain SHM read locks through scatter, including
            # single-chunk scratch staging for Mamba.
            # Groups decoded in place read the encoded SHM chunks during the scatter
            # phase, so their read locks cannot be released before it.
            if (
                ok
                and not paged_decode_sources
                and all(plan.quantized for plan, _, _, _ in decoded_groups)
            ):
                self._engine_driven_context.commit_retrieve(key, instance_id)
                retrieve_committed = True

            try:
                if not ok:
                    raise RuntimeError("Skipping scatter after retrieve decode failure")
                for group_id, (
                    plan,
                    group_kv_caches,
                    scatter_block_ids,
                    group_chunks,
                ) in enumerate(decoded_groups):
                    route = group_routes[group_id]
                    if route is RetrieveRoute.STAGED_RAW and isinstance(
                        self._engine_driven_context, EngineDrivenContextShm
                    ):
                        self._scatter_raw_mamba_group(
                            plan,
                            group_kv_caches,
                            scatter_block_ids,
                            group_chunks,
                            skip_first_n_tokens,
                            [
                                i
                                for i in range(
                                    len(transfer_groups[group_id][2])
                                    // plan.blocks_per_chunk
                                )
                                if null_chunk_mask is None
                                or not null_chunk_mask[group_id][i]
                            ],
                        )
                        continue
                    if route is RetrieveRoute.PAGED:
                        self._decode_group_into_paged_kv(
                            plan,
                            paged_decode_sources[group_id],
                            scatter_block_ids,
                            group_chunks,
                            skip_first_n_tokens,
                            paged_chunk_positions[group_id],
                        )
                        continue
                    scatter_cpu_to_paged_kv(
                        group_kv_caches,
                        scatter_block_ids,
                        group_chunks,
                        plan.blocks_per_chunk,
                        skip_first_n_tokens=skip_first_n_tokens,
                        layout_hints=self._layout_hints,
                        # See submit_store(): the group's own format, cached
                        # at register() instead of re-detected per retrieve.
                        engine_kv_format=plan.engine_kv_format,
                    )
            except (RuntimeError, ValueError, TypeError, IndexError):
                logger.exception("Failed to scatter retrieved CPU context chunks")
                ok = False
            # The raw decode scratch remains live until H2D reads complete.
            torch_dev.synchronize()
            for allocation in decode_scratch_allocations:
                assert isinstance(self._engine_driven_context, EngineDrivenContextShm)
                self._engine_driven_context.free_scratch(allocation)
        if not retrieve_committed:
            self._engine_driven_context.commit_retrieve(key, instance_id)

        future: MessagingFuture[bool] = MessagingFuture()
        future.set_result(ok)
        return future

    def close(self) -> None:
        if self._engine_driven_context is not None:
            self._engine_driven_context.close()
            self._engine_driven_context = None
        self._bounded_gather_executor.shutdown(wait=True)

    def flush_inflight_stores(self) -> None:
        pass


def create_transfer_context(
    kv_caches: dict[str, torch.Tensor],
    mode: "str | MPTransferMode | None" = None,
    **_kwargs: Any,
) -> TransferContext:
    """Create a transfer context from KV cache device type.

    The device check is intentionally centralized here. Routing can be
    overridden via the ``mode`` argument or the ``LMCACHE_MP_TRANSFER_MODE``
    environment variable; see :class:`MPTransferMode` for accepted values.

    Args:
        kv_caches: Worker KV cache tensors keyed by layer name.
        mode: Optional routing override. When ``None`` the value of
            ``LMCACHE_MP_TRANSFER_MODE`` is consulted, defaulting to
            :attr:`MPTransferMode.AUTO`.
        **kwargs: Unused placeholder for forward-compatible factory extension.

    Returns:
        A concrete :class:`TransferContext` implementation.

    Raises:
        ValueError: If ``kv_caches`` is empty, has mixed device types, the
            requested mode string is unknown, or the requested mode is not
            supported for the worker device.
    """
    if not kv_caches:
        raise ValueError("kv_caches is empty")
    device_types = {get_device(v).type for v in kv_caches.values()}
    if len(device_types) != 1:
        raise ValueError(
            f"All KV cache tensors must share one device type, got {device_types}"
        )
    device_type = next(iter(device_types))
    resolved_mode = _resolve_mode(mode)
    logger.info(
        "Creating transfer context (device_type=%s, mode=%s)",
        device_type,
        resolved_mode.value,
    )
    if resolved_mode is MPTransferMode.LMCACHE_DRIVEN:
        return _build_lmcache_driven_context(device_type)
    if resolved_mode is MPTransferMode.ENGINE_DRIVEN:
        return _build_engine_driven_context()
    # AUTO: dispatch by device type (CUDA -> handle path, else -> data path).
    if device_type == "cuda":
        return LMCacheDrivenTransferContext()
    return _build_engine_driven_context()
