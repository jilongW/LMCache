# SPDX-License-Identifier: Apache-2.0
"""Transfer context abstractions for LMCache multiprocess worker adapters."""

# Standard
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import lcm
from typing import Any, Callable, Protocol, cast
import os
import threading
import time

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.client.transfer_context.base import (
    ContextClosedError,
    EngineDrivenContext,
    compute_kv_layout,
    create_engine_driven_context,
    gather_paged_kv_to_cpu,
    scatter_cpu_to_paged_kv,
)
from lmcache.v1.client.transfer_context.inline import EngineDrivenContextInline
from lmcache.v1.client.transfer_context.kvweave_plan import (
    GroupTransferPlan,
    attention_layer_ids,
    build_group_transfer_plan,
    local_kvweave_geometry,
)
from lmcache.v1.client.transfer_context.kvweave_route import (
    GroupKind,
    QuantDevice,
    RetrieveRoute,
    StoreRoute,
    decide_retrieve_route,
    decide_store_route,
    group_kind,
)
from lmcache.v1.client.transfer_context.paged_kv import (
    PagedFusedSource,
    PagedMambaSource,
    paged_block_ids_tensor,
    paged_fused_rejection_reason,
    prepare_paged_fused_source,
    prepare_paged_mamba_source,
)
from lmcache.v1.common.api import MemoryLayoutDesc
from lmcache.v1.common.custom_types import (
    EngineType,
    GroupLayout,
    RegisterEngineDrivenContextPayload,
    RegisterEngineDrivenContextResponse,
    serialize_memory_layout_desc,
)
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.common.kv_layer_groups import KVLayerGroupsManager
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.transfer_context import EngineDrivenContextMetadata
from lmcache.v1.common.utils import (
    LayoutHints,
    get_device,
    normalize_and_discover_per_layer_formats,
)
from lmcache.v1.distributed.serde.kvweave.kvweave_config import (
    KVWeaveRuntimeConfig,
    model_layer_types,
)
from lmcache.v1.distributed.serde.kvweave.kvweave_serde import KVWeaveCodec
from lmcache.v1.platform import (
    get_device_spec,
    resolve_kv_wrapper_factory,
    synchronize_device,
)
from lmcache.v1.platform.base.event_ipc import (
    EventIPCBackend,
    get_event_ipc_backend,
)
from lmcache.v1.platform.kv_wrap import kv_wrapper_fds_delivered, wrap_kv_caches
from lmcache.v1.platform.transfer_mode import MPTransferMode
from lmcache.v1.transport.errors import REQUEST_FAILURES
from lmcache.v1.transport.futures import MessagingFuture
from lmcache.v1.transport.request_client import RequestClient
import lmcache.lmcache_native as lmcache_native

logger = init_logger(__name__)

# Environment variable that lets the user override the default routing
# performed by :func:`create_transfer_context`. Accepted values match the
# string values of :class:`MPTransferMode` (``auto`` / ``engine_driven`` /
# ``lmcache_driven``); ``auto`` defers to the device spec's declared
# default (:meth:`DeviceSpec.default_mp_transfer_mode`).
ENV_MP_TRANSFER_MODE = "LMCACHE_MP_TRANSFER_MODE"
# "0" makes every in-place SHM retrieve decode wait for its own GPU work
# instead of enqueueing all groups and waiting once.
ENV_RETRIEVE_NONBLOCKING_DECODE = "LMCACHE_MP_RETRIEVE_NONBLOCKING_DECODE"


# Helper functions
def _supports_async_primitives() -> bool:
    """Probe whether the worker device supports the async store primitives.

    The async engine-driven store path needs a stream, an event exposing
    ``record``/``synchronize``/``wait``, and pinned (page-locked) host memory.
    When any of these is unavailable (e.g. a CPU-only backend), the factory
    falls back to the synchronous :class:`EngineDrivenTransferContext`. This
    dispatch is internal and capability-based; there is no user-facing
    async/sync flag.

    Returns:
        True if all required async primitives are available, else False.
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
    try:
        probe = torch.empty(1, dtype=torch.uint8, device="cpu", pin_memory=True)
        del probe
    except (RuntimeError, TypeError):
        return False
    return True


def _build_engine_driven_context(
    instance_id: int,
    req_client: RequestClient,
) -> "TransferContext":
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
        from lmcache.v1.client.async_engine_driven import (
            AsyncEngineDrivenTransferContext,
        )

        logger.info("Using AsyncEngineDrivenTransferContext for store path")
        return AsyncEngineDrivenTransferContext(instance_id, req_client)

    logger.info("Using EngineDrivenTransferContext (sync) for store path")
    return EngineDrivenTransferContext(instance_id, req_client)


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


def _build_lmcache_driven_context(
    device_type: str,
    instance_id: int,
    req_client: RequestClient,
    fd_channel_path: str,
) -> "TransferContext":
    """Build a :class:`LMCacheDrivenTransferContext` after capability check."""
    try:
        resolve_kv_wrapper_factory(device_type)
    except ValueError as exc:
        raise ValueError(
            "MP transfer mode 'lmcache_driven' is not supported for device type "
            "%r: no KV-cache wrapper factory is registered. "
            "Use mode 'engine_driven' instead." % device_type
        ) from exc
    device_spec = get_device_spec(device_type)
    if device_spec and not device_spec.is_lmcache_driven_available():
        raise ValueError(
            "MP transfer mode 'lmcache_driven' is not available for device type "
            "%r: required platform capability checks failed. "
            "Use mode 'engine_driven' instead." % device_type
        )
    return LMCacheDrivenTransferContext(instance_id, req_client, fd_channel_path)


class IPCEvent(Protocol):
    """Protocol for device events used by transport operations."""

    def wait(self, stream: object | None = None) -> None:
        """Make ``stream`` wait for this event (async ordering primitive)."""


@dataclass
class _GroupState:
    """Worker-side per-LMCache-group transfer state (multi-group registration).

    Attributes:
        layer_names: KV cache dict keys belonging to this group, in group
            layer order — selects the gather/scatter tensor subset.
        engine_kv_format: Detected KV format for this group's tensors.
        blocks_in_chunk: Paged blocks of THIS group per LMCache chunk
            (``chunk_tokens / tokens_per_block``).
        blocks_per_window: Paged blocks of THIS group actually stored per
            chunk. Equals ``blocks_in_chunk`` for full-attention groups; for a
            sliding-window group it is ``window_tokens / tokens_per_block``, so
            only the trailing ``blocks_per_window`` blocks of each chunk are
            gathered / scattered.
        layout_desc: Chunk layout for this group's objects.
        window_chunks: Trailing chunks this group needs for a cache hit
            (``-1`` = full attention). A retrieve returns only these chunks
            for the group, mirroring the server's prefetch window.
        plan: The group's KVWeave plan (quantized or not), resolved at
            ``register`` time; ``None`` for states built without one.
        paged_source: Paged-KV description for in-place quantization (XPU;
            fused-K/V attention or Mamba), or ``None``.
        store_route: How this group's chunks are quantized on store.
        retrieve_route: How this group's chunks land in paged KV on retrieve.
    """

    layer_names: list[str]
    engine_kv_format: "lmcache_native.EngineKVFormat"
    blocks_in_chunk: int
    blocks_per_window: int
    layout_desc: MemoryLayoutDesc
    window_chunks: int = -1
    plan: "GroupTransferPlan | None" = None
    paged_source: "PagedFusedSource | PagedMambaSource | None" = None
    store_route: StoreRoute = StoreRoute.DIRECT
    retrieve_route: RetrieveRoute = RetrieveRoute.SCATTER

    @property
    def quantized(self) -> bool:
        """Whether this group's chunks travel KVWeave-quantized."""
        return self.plan is not None and self.plan.quantized

    @property
    def transfer_layout_desc(self) -> MemoryLayoutDesc:
        """The layout this group's chunks have on the wire and in L1.

        The quantized byte layout for a quantized group (what the server was
        told through ``GroupLayout.layout_override``), else the raw layout.
        """
        if self.plan is not None and self.plan.quantized:
            assert self.plan.quant_layout_desc is not None
            return self.plan.quant_layout_desc
        return self.layout_desc


# Allocates ``count`` CPU gather targets of one shape and dtype.
_StagingAlloc = Callable[[torch.Size, torch.dtype, int], list[torch.Tensor]]


@dataclass
class _GroupStorePlan:
    """One group's part of a multi-group store.

    Attributes:
        gid: LMCache group index.
        chunk_indices: Chunk positions this group stores (all-null chunks left
            out), in increasing order.
        out: Gather targets parallel to ``chunk_indices`` (SHM slots or pinned
            staging), or ``None`` to let gather allocate fresh CPU tensors.
        raw: For a KVWeave-quantized group, the raw-KV gather targets (its
            ``out`` slots hold encoded bytes instead): SHM scratch or pinned
            staging, or ``None`` to gather into fresh CPU tensors.
        release: Returns ``raw`` to wherever it came from; ``None`` once done.
        encoded: Set once the group's slots already hold the encoded payload
            (quantized straight from paged KV), so nothing is left to gather
            or encode.
    """

    gid: int
    chunk_indices: list[int]
    out: "list[torch.Tensor] | None"
    raw: "list[torch.Tensor] | None" = None
    release: "Callable[[], None] | None" = None
    encoded: bool = False


def _single_group_block_ids(block_ids: list[list[int]]) -> list[int]:
    """Return the flat block-id list for transports without HMA support."""
    if len(block_ids) != 1:
        raise RuntimeError(
            "engine-driven transfer does not support hybrid KV cache groups"
        )
    return block_ids[0]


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
        raise ValueError("Transfer requires at least one KV cache")
    return get_device(next(iter(kv_caches.values())))


class TransferContext(ABC):
    """Abstract transport layer for worker-side KV transfer.

    Concrete implementations encapsulate how worker-side store/retrieve
    operations are transmitted to the multiprocess server. Device-handle paths
    return event-aware futures backed by MQ requests, while CPU paths may perform
    gather/scatter synchronously and return already-resolved futures.
    """

    def __init__(self, instance_id: int, req_client: RequestClient) -> None:
        """Bind this context to a single worker and request client.

        Args:
            instance_id: Worker process instance identifier used by all
                context-owned transport requests.
            req_client: Transport-neutral client used by this context. The
                adapter retains ownership and closes it after the context.
        """
        self._instance_id = instance_id
        self._req_client = req_client
        self._registration_request_sent = False
        self._closed = False
        self._lifecycle_lock = threading.Lock()

    def _submit_registration(
        self, submit: Callable[[], MessagingFuture[Any]]
    ) -> MessagingFuture[Any]:
        """Submit REGISTER before allowing a concurrent UNREGISTER.

        If shutdown won the race before the request was sent, registration is
        rejected. Once submission begins, unregistration remains available even
        if waiting for the registration response times out.
        """
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("Transfer context is closed.")
            self._registration_request_sent = True
            return submit()

    def _submit_unregistration(
        self, submit: Callable[[], MessagingFuture[Any]]
    ) -> MessagingFuture[Any] | None:
        """Submit UNREGISTER only after this context sent REGISTER."""
        with self._lifecycle_lock:
            if not self._registration_request_sent:
                return None
            return submit()

    def _is_closed(self) -> bool:
        """Return whether adapter shutdown closed this context."""
        with self._lifecycle_lock:
            return self._closed

    def _mark_closed(self) -> None:
        """Prevent future registration requests from a racing caller."""
        with self._lifecycle_lock:
            self._closed = True

    @abstractmethod
    def register(
        self,
        _kv_caches: dict[str, torch.Tensor],
        model_name: str,
        world_size: int,
        blocks_in_chunk: int,
        mq_timeout: float,
        layout_hints: LayoutHints | None = None,
        engine_group_infos: Sequence[EngineGroupInfo] = (),
        engine_type: EngineType = EngineType.VLLM,
        lmcache_chunk_tokens: int | None = None,
    ) -> None:
        """Register KV caches with the server and wait for ACK.

        Args:
            kv_caches: Worker KV cache tensors keyed by layer name.
            model_name: Model name used by cache keys.
            world_size: KV world size.
            blocks_in_chunk: Number of engine blocks per LMCache chunk.
            mq_timeout: Timeout in seconds for synchronous request wait.
            layout_hints: Optional inference-engine-provided layout hints.
            engine_group_infos: LMCache-owned engine KV cache group metadata.
            engine_type: Serving engine that produced the caches. Transfer
                contexts use it to normalize engine-specific KV layouts.
                Adapters should pass their own :class:`EngineType`; the
                default is :attr:`EngineType.VLLM` for backwards compatibility.
            lmcache_chunk_tokens: Tokens in one LMCache chunk. Engine-driven
                multi-group registration sizes every group from it; without
                it the chunk is derived from ``blocks_in_chunk`` and this
                worker's own groups, which is wrong when a pipeline stage does
                not hold the group with the largest block. Adapters that know
                the chunk size should pass it.

        Raises:
            TimeoutError: If server registration does not complete before
                ``mq_timeout``.
            RuntimeError: If a concrete context cannot initialize.
        """

    @abstractmethod
    def unregister(self) -> MessagingFuture[Any] | None:
        """Start unregistering this context's server-side KV-cache state.

        Concrete contexts select the unregister RPC that matches the protocol
        used by :meth:`register`. The returned future lets the caller apply
        its own lifecycle timeout policy before :meth:`close` releases local
        state.

        Returns:
            A future that resolves when the server acknowledges unregistration,
            or ``None`` when no registration request was sent.

        """

    def register_q(
        self,
        q_caches: dict[str, torch.Tensor],
        model_name: str,
        world_size: int,
        blocks_in_chunk: int,
        mq_timeout: float,
        layout_hints: LayoutHints | None = None,
        engine_group_infos: Sequence[EngineGroupInfo] = (),
    ) -> None:
        """Register the paged Q ring with the server under the same worker
        instance ID but different model_name (model_name##query).

        Args:
            q_caches: Worker Q cache tensors keyed by layer name.
            model_name: Model name used by cache keys (model_name##query).
            world_size: KV world size.
            blocks_in_chunk: Number of Q ring blocks per LMCache chunk.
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
        q_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent,
        blocks_in_chunk: int,
    ) -> MessagingFuture:
        """Submit a Q ring store request and return a completion future.

        Args:
            request_id: External request identifier.
            key: LMCache key for the Q store range (query-specific model_name).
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

    @abstractmethod
    def submit_store(
        self,
        request_id: str,
        key: Any,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent | None,
        blocks_in_chunk: int,
    ) -> MessagingFuture:
        """Submit a store request and return a completion future.

        Args:
            request_id: External request identifier.
            key: LMCache key object for the store range.
            kv_caches: Worker KV cache tensors keyed by layer name.
            block_ids: Engine block IDs to store, indexed by LMCache KV group id.
            event: Synchronization event object, or ``None`` when the concrete
                context does not require one.
            blocks_in_chunk: Number of engine blocks per LMCache chunk.

        Returns:
            A future compatible with adapter-side ``query()``/``result()`` flow.

        Raises:
            RuntimeError: If register() was not called first.
        """

    def prefetch_store(  # noqa: B027 - optional hook, a no-op by default
        self, request_id: str, key: Any, block_ids: list[list[int]]
    ) -> None:
        """Announce a store this step will submit, before the forward runs.

        A context may use it to start work the store needs that does not
        depend on the forward's output (the async SHM context sends the
        PREPARE_STORE here, so its round trip overlaps the forward). The
        matching :meth:`submit_store` must follow in the same step with the
        same ``request_id``, ``key`` and ``block_ids``. The default does
        nothing.
        """

    @abstractmethod
    def submit_retrieve(
        self,
        request_id: str,
        key: Any,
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
            kv_caches: Worker KV cache tensors keyed by layer name.
            block_ids: Engine block IDs to retrieve into, indexed by LMCache KV
                group id.
            event: Synchronization event object, or ``None`` when the concrete
                context does not require one.
            blocks_in_chunk: Number of engine blocks per LMCache chunk.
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

    def __init__(
        self, instance_id: int, req_client: RequestClient, fd_channel_path: str = ""
    ) -> None:
        """Initialize a handle-path context bound to one worker.

        Args:
            instance_id: Worker process instance identifier.
            req_client: Transport client for this worker.
            fd_channel_path: Socket path of the server's fd channel
                (:func:`~lmcache.v1.platform.fd_channel.fd_channel_path`),
                over which registration delivers the POSIX fds of IPC
                handles; ``""`` when the server has none for this worker.
        """
        super().__init__(instance_id, req_client)
        self._fd_channel_path = fd_channel_path
        self._device: torch.device | None = None
        self._event_backend: EventIPCBackend | None = None
        self._mq_timeout: float = 0.0
        self._chunk_size: int | None = None
        self._inflight_stores: list[MessagingFuture] = []
        self._inflight_lock = threading.Lock()

    @staticmethod
    def _store_settled(future: MessagingFuture) -> bool:
        """Whether the server is done with this store's engine KV blocks.

        ``query()`` raises when the store's RPC failed, so a failed store is
        reported as settled: it is no longer reading the blocks, and its error
        is surfaced by the request path that owns it rather than here.

        Args:
            future: A store future returned by ``submit_store``.

        Returns:
            True if the store completed or failed, False if still in flight.
        """
        try:
            return future.query()
        except Exception:
            logger.debug("Treating a failed store as settled", exc_info=True)
            return True

    def register(
        self,
        kv_caches: dict[str, torch.Tensor],
        model_name: str,
        world_size: int,
        _blocks_in_chunk: int,
        mq_timeout: float,
        layout_hints: LayoutHints | None = None,
        engine_group_infos: Sequence[EngineGroupInfo] = (),
        engine_type: EngineType = EngineType.VLLM,
        lmcache_chunk_tokens: int | None = None,
    ) -> None:
        """Register the worker KV cache with the LMCache server.

        Args:
            kv_caches: Worker KV-cache tensors keyed by layer name.
            model_name: Model identifier used by the server.
            world_size: Tensor-parallel world size.
            _blocks_in_chunk: Engine blocks per LMCache chunk.
            mq_timeout: Timeout for the registration response.
            layout_hints: Optional KV-layout metadata.
            engine_group_infos: Optional engine KV-group metadata.
            engine_type: Serving engine that produced the caches.
            lmcache_chunk_tokens: Effective logical tokens per LMCache chunk,
                or ``None`` to use the server default.

        Raises:
            RuntimeError: If event IPC is unsupported for the KV-cache device,
                or FD-bearing wrappers have no channel path or require fd
                delivery on an unsupported platform.
            ValueError: If ``kv_caches`` is empty.
            ConnectionError: If the wrappers' out-of-band fds cannot be
                delivered to the server.
        """
        device = _get_kv_device(kv_caches)
        event_backend = get_event_ipc_backend(device)
        event_backend.check_event_support(device)

        wrappers = wrap_kv_caches(kv_caches)
        # The server imports the wrappers while handling the request, so
        # their fds must stay claimable until it answers.
        with kv_wrapper_fds_delivered(wrappers, self._fd_channel_path, mq_timeout):
            future = self._submit_registration(
                lambda: self._req_client.register_kv_cache(
                    self._instance_id,
                    wrappers,
                    model_name,
                    world_size,
                    engine_type,
                    layout_hints or {},
                    list(engine_group_infos),
                    None,
                    lmcache_chunk_tokens,
                )
            )
            future.result(timeout=mq_timeout)
        if self._is_closed():
            return
        self._device = device
        self._event_backend = event_backend
        self._mq_timeout = mq_timeout
        self._chunk_size = lmcache_chunk_tokens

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

    def unregister(self) -> MessagingFuture[Any] | None:
        """Start handle-path unregistration for this worker instance.

        Returns:
            A future for the server's unregister acknowledgement.

        """
        return self._submit_unregistration(
            lambda: self._req_client.unregister_kv_cache(self._instance_id)
        )

    def register_q(
        self,
        q_caches: dict[str, torch.Tensor],
        model_name: str,
        world_size: int,
        _blocks_in_chunk: int,
        mq_timeout: float,
        layout_hints: LayoutHints | None = None,
        engine_group_infos: Sequence[EngineGroupInfo] = (),
    ) -> None:
        wrappers = wrap_kv_caches(q_caches)
        with kv_wrapper_fds_delivered(wrappers, self._fd_channel_path, mq_timeout):
            future = self._req_client.register_q_cache(
                self._instance_id,
                wrappers,
                model_name,
                world_size,
                EngineType.VLLM,
                layout_hints or {},
                list(engine_group_infos),
                self._chunk_size,
            )
            future.result(timeout=mq_timeout)

    def submit_store(
        self,
        _request_id: str,
        key: Any,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent | None,
        _blocks_in_chunk: int,
    ) -> MessagingFuture:
        """Submit a handle-based store ordered by ``event``.

        Args:
            _request_id: External request identifier (unused by this transport).
            key: LMCache key for the store range.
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
        if self._device is None or self._event_backend is None:
            raise RuntimeError(
                "LMCache-driven transfer context is not registered. "
                "Call register() before submit_store()."
            )
        if event is None:
            raise RuntimeError("LMCache-driven transfer requires an IPC event.")
        event_ipc_handle = self._event_backend.export_event(event, self._device)
        future = self._req_client.store(
            key, self._instance_id, block_ids, event_ipc_handle
        ).to_device_future(
            device=self._device,
            event_backend=self._event_backend,
        )
        with self._inflight_lock:
            self._inflight_stores = [
                f for f in self._inflight_stores if not self._store_settled(f)
            ]
            self._inflight_stores.append(future)
        return future

    def submit_q_store(
        self,
        _request_id: str,
        key: Any,
        _q_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent,
        _blocks_in_chunk: int,
    ) -> MessagingFuture:
        if self._device is None or self._event_backend is None:
            raise RuntimeError(
                "LMCache-driven transfer context is not registered. "
                "Call register() before submit_q_store()."
            )
        event_ipc_handle = self._event_backend.export_event(event, self._device)
        return self._req_client.store_q(
            key, self._instance_id, block_ids, event_ipc_handle
        ).to_device_future(
            device=self._device,
            event_backend=self._event_backend,
        )

    def submit_retrieve(
        self,
        _request_id: str,
        key: Any,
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
        if self._device is None or self._event_backend is None:
            raise RuntimeError(
                "LMCache-driven transfer context is not registered. "
                "Call register() before submit_retrieve()."
            )
        if event is None:
            raise RuntimeError("LMCache-driven transfer requires an IPC event.")
        event_ipc_handle = self._event_backend.export_event(event, self._device)
        return self._req_client.retrieve(
            key,
            self._instance_id,
            block_ids,
            event_ipc_handle,
            skip_first_n_tokens,
        ).to_device_future(
            device=self._device,
            event_backend=self._event_backend,
        )

    def close(self) -> None:
        """Release the message queue and cached event-backend state."""
        self._mark_closed()
        self._device = None
        self._event_backend = None

    def flush_inflight_stores(self) -> None:
        """Block until the server has finished reading the engine KV blocks.

        In this mode the server copies the blocks on its own stream after the
        forward pass that produced them, and the engine never waits for that
        copy.  When the scheduler preempts a request it frees those blocks
        immediately and may hand them to another request in the same step,
        whose forward pass would overwrite blocks the server is still reading
        and commit the wrong KV under the preempted request's keys.

        A timeout is logged rather than raised, so a slow server degrades to a
        possibly stale store instead of a crashed engine.
        """
        with self._inflight_lock:
            pending = [f for f in self._inflight_stores if not self._store_settled(f)]
            self._inflight_stores = []
        for future in pending:
            try:
                if not future.wait(timeout=self._mq_timeout):
                    logger.warning(
                        "A store did not finish within %.1fs; its KV blocks may "
                        "be overwritten while the server is still reading them",
                        self._mq_timeout,
                    )
            except Exception:
                logger.exception("Failed waiting for an in-flight store")


class EngineDrivenTransferContext(TransferContext):
    """Transfer context for worker-managed KV copies.

    In this mode the engine (worker side) owns the data movement: the
    worker adapter gathers/packs KV into CPU buffers, commits via
    message-queue, and the server side persists/rehydrates from storage.
    """

    def __init__(self, instance_id: int, req_client: RequestClient) -> None:
        """Initialize an engine-driven context bound to one worker.

        Args:
            instance_id: Worker process instance identifier.
            req_client: Transport client for this worker.
        """
        super().__init__(instance_id, req_client)
        self._engine_driven_context: EngineDrivenContext | None = None
        self._layout_hints: LayoutHints | None = None
        self._engine_kv_format: Any = None
        self._engine_type = EngineType.VLLM
        # Multi-group worker state; empty means single-group (stage: filled
        # by register() for hybrid-KV models).
        self._group_states: list = []
        # Engine block ID the server treats as absent KV (from registration).
        self._null_block_id = 0
        # Tokens in one LMCache chunk, set during registration.
        self._chunk_tokens = 0
        # Set by register() when any group is KVWeave-quantized.
        self._kvweave_codec: KVWeaveCodec | None = None

    @property
    def engine_driven_context(self) -> EngineDrivenContext:
        """Return the underlying SHM/inline context created by ``register``.

        Raises:
            RuntimeError: If accessed before ``register`` has run.
        """
        ctx = self._engine_driven_context
        if ctx is None:
            raise RuntimeError(
                "EngineDrivenTransferContext is not registered, call register() first."
            )
        return ctx

    def _context_for_transfer(self, operation: str) -> EngineDrivenContext | None:
        """Read the context once, for one transfer to use throughout.

        ``close`` can clear the attribute at any moment, so a transfer that
        read it twice could find it gone the second time.

        Args:
            operation: Name of the calling method, for the error message.

        Returns:
            The context, or ``None`` if ``close`` already cleared it, in which
            case the transfer resolves ``False``.

        Raises:
            RuntimeError: If :meth:`register` has not completed.
        """
        ctx = self._engine_driven_context
        # close() marks the context closed before clearing the attribute, so
        # a cleared attribute is never mistaken for a missing registration.
        if ctx is None and not self._is_closed():
            raise RuntimeError(
                "Engine-driven transfer context is not registered. "
                f"Call register() before {operation}."
            )
        return ctx

    def register(
        self,
        kv_caches: dict[str, torch.Tensor],
        model_name: str,
        world_size: int,
        blocks_in_chunk: int,
        mq_timeout: float,
        layout_hints: LayoutHints | None = None,
        engine_group_infos: Sequence[EngineGroupInfo] = (),
        engine_type: EngineType = EngineType.VLLM,
        lmcache_chunk_tokens: int | None = None,
    ) -> None:
        """Register KV caches with the engine-driven context server.

        ``engine_type`` selects the KV layout normalization used during
        registration and subsequent gather/scatter operations.

        With multiple ``engine_group_infos`` or a single compressed group, the layers
        are partitioned by :class:`KVLayerGroupsManager` and each group is
        described by its own :class:`GroupLayout` and gathered/scattered with
        that group's block-id list (uniform coverage: every group stores and
        retrieves every chunk; sliding-window groups keep only the trailing
        window of each chunk). Works over both transports: SHM gathers into
        server-reserved slots, inline sends a typed group-major envelope.
        Uncompressed single-group registration keeps the legacy path (see
        ``_single_group_block_ids``). Compressed groups size their buffers in
        physical slots while block counts and windows remain in logical tokens.
        """
        (
            block_size,
            num_layers,
            hidden_dim_size,
            dtype_str,
            engine_kv_format,
            kv_size,
        ) = compute_kv_layout(
            kv_caches,
            layout_hints=layout_hints,
            engine_type=engine_type,
        )
        self._layout_hints = layout_hints
        self._engine_kv_format = engine_kv_format
        self._engine_type = engine_type

        # The wire field is named use_mla but only drives the object plane
        # count: single-plane (kv_size == 1) covers MLA and fused-K/V formats.
        use_mla_flag = kv_size == 1

        group_layouts: list[GroupLayout] = []
        group_states: list[_GroupState] = []
        # KVWeave quantization works per group on the multi-group path, so with
        # KVWeave on even a plain single group takes it. Off, the legacy path
        # is untouched.
        kvweave_enabled = bool(engine_group_infos) and (
            KVWeaveRuntimeConfig.from_env(len(engine_group_infos)).enabled
        )
        if (
            len(engine_group_infos) > 1
            or kvweave_enabled
            or (
                engine_group_infos
                and engine_group_infos[0].tokens_per_block > block_size
            )
        ):
            # One LMCache chunk must cover a whole number of blocks of EVERY
            # group. Prefer the chunk size the adapter knows: blocks_in_chunk
            # is counted in the engine's global block size, and a pipeline
            # stage that does not hold the group with the largest block would
            # otherwise reconstruct a smaller chunk from its own groups' lcm
            # (0 = unreported, treated as the detected engine block size).
            local_lcm = lcm(
                *(group.tokens_per_block or block_size for group in engine_group_infos)
            )
            if lmcache_chunk_tokens is None:
                chunk_tokens = blocks_in_chunk * local_lcm
            else:
                if lmcache_chunk_tokens <= 0 or lmcache_chunk_tokens % local_lcm:
                    raise ValueError(
                        f"LMCache chunk of {lmcache_chunk_tokens} tokens is not "
                        "a positive multiple of this worker's group block "
                        f"sizes (lcm {local_lcm})"
                    )
                chunk_tokens = lmcache_chunk_tokens
            # Route planning below derives each group's tokens per block from
            # the chunk size, so it must be set before the plan, not after.
            self._chunk_tokens = chunk_tokens
            layer_names = list(kv_caches)
            # Per kernel group: (shape, tokens_per_block) behind its layout, kept
            # for the KVWeave plan below.
            group_facts: list[tuple[torch.Size, int]] = []
            normalized_kv, per_layer_formats = normalize_and_discover_per_layer_formats(
                list(kv_caches.values()),
                [group.layer_indices for group in engine_group_infos],
                engine_type,
                layout_hints=layout_hints,
            )
            # The manager rejects a chunk/window that is not a whole multiple
            # of some group's block size, so no divisibility checks here.
            manager = KVLayerGroupsManager(
                normalized_kv,
                per_layer_formats,
                engine_group_infos,
                lmcache_tokens_per_chunk=chunk_tokens,
            )
            for gid in range(manager.num_kernel_groups):
                kernel_group = manager.kernel_groups[gid]
                assert kernel_group.engine_kv_format is not None
                tokens_per_block = (
                    kernel_group.tokens_per_block or kernel_group.slots_per_block
                )
                # Sliding-window groups store only the trailing window of each
                # chunk; for full attention the window is the whole chunk and
                # everything below collapses to full-coverage behaviour.
                window_tokens = manager.get_subchunk_sw_size_tokens(gid)
                window_slots = kernel_group.calculate_slots(window_tokens)
                # Trailing chunks this group needs for a hit; the server sizes
                # lookup/prefetch and the retrieve by it (-1 = full prefix).
                window_chunks = manager.get_kernel_group_window_chunks(gid)
                group_dtype_str = str(kernel_group.dtype).removeprefix("torch.")
                group_shape = (
                    torch.Size(
                        [
                            kernel_group.num_layers,
                            window_slots,
                            kernel_group.hidden_dim_size,
                        ]
                    )
                    if kernel_group.shape_desc.kv_size == 1
                    else torch.Size(
                        [
                            2,
                            kernel_group.num_layers,
                            window_slots,
                            kernel_group.hidden_dim_size,
                        ]
                    )
                )
                group_layouts.append(
                    GroupLayout(
                        num_layers=kernel_group.num_layers,
                        hidden_dim_size=kernel_group.hidden_dim_size,
                        dtype_str=group_dtype_str,
                        tokens_per_block=tokens_per_block,
                        window_tokens=window_tokens,
                        kv_size=kernel_group.shape_desc.kv_size,
                        window_chunks=max(window_chunks, 0),
                        recurrent=kernel_group.recurrent_state,
                        num_physical_slots=window_slots,
                    )
                )
                group_facts.append((group_shape, tokens_per_block))
                group_states.append(
                    _GroupState(
                        layer_names=[
                            layer_names[i] for i in kernel_group.layer_indices
                        ],
                        engine_kv_format=kernel_group.engine_kv_format,
                        blocks_in_chunk=chunk_tokens // tokens_per_block,
                        blocks_per_window=window_tokens // tokens_per_block,
                        layout_desc=MemoryLayoutDesc(
                            shapes=[group_shape], dtypes=[kernel_group.dtype]
                        ),
                        window_chunks=window_chunks,
                    )
                )
            if kvweave_enabled:
                self._plan_kvweave_groups(
                    manager,
                    engine_group_infos,
                    group_states,
                    group_layouts,
                    group_facts,
                    kv_caches,
                )
            # Group 0's layout doubles as the legacy top-level layout so
            # single-group readers of the payload keep working.
            layout_desc = group_states[0].layout_desc
            num_physical_slots = chunk_tokens
        else:
            if lmcache_chunk_tokens is None:
                chunk_tokens = blocks_in_chunk * block_size
            else:
                if lmcache_chunk_tokens <= 0 or lmcache_chunk_tokens % block_size:
                    raise ValueError(
                        f"LMCache chunk of {lmcache_chunk_tokens} tokens is not "
                        f"a positive multiple of block size {block_size}"
                    )
                chunk_tokens = lmcache_chunk_tokens
            shape = (
                torch.Size([num_layers, blocks_in_chunk * block_size, hidden_dim_size])
                if use_mla_flag
                else torch.Size(
                    [2, num_layers, blocks_in_chunk * block_size, hidden_dim_size]
                )
            )
            dtype = getattr(torch, dtype_str)
            layout_desc = MemoryLayoutDesc(shapes=[shape], dtypes=[dtype])
            num_physical_slots = blocks_in_chunk * block_size
        self._chunk_tokens = chunk_tokens
        self._group_states = group_states

        future = self._submit_registration(
            lambda: self._req_client.register_kv_cache_engine_driven_context(
                RegisterEngineDrivenContextPayload(
                    instance_id=self._instance_id,
                    model_name=model_name,
                    world_size=world_size,
                    block_size=block_size,
                    num_layers=num_layers,
                    hidden_dim_size=hidden_dim_size,
                    dtype_str=dtype_str,
                    use_mla=use_mla_flag,
                    chunk_size=chunk_tokens,
                    num_physical_slots=num_physical_slots,
                    group_layouts=group_layouts,
                    enable_l1_kvweave_quant=any(
                        state.quantized for state in group_states
                    ),
                    # Only a quantized group that cannot be quantized in place
                    # gathers raw KV first; a worker without one needs none.
                    needs_scratch=any(
                        state.quantized and state.store_route is not StoreRoute.PAGED
                        for state in group_states
                    ),
                )
            )
        )
        response = future.result(timeout=mq_timeout)
        if self._is_closed():
            return
        shm_name = ""
        pool_size = 0
        null_block_id = 0
        scratch_shm_name = ""
        scratch_size = 0
        if isinstance(response, RegisterEngineDrivenContextResponse):
            if response.error:
                raise RuntimeError(
                    "Server rejected engine-driven context registration: "
                    f"{response.error}"
                )
            shm_name = response.shm_name
            pool_size = response.pool_size
            null_block_id = response.null_block_id
            scratch_shm_name = response.scratch_shm_name
            scratch_size = response.scratch_size
        self._null_block_id = null_block_id

        metadata = EngineDrivenContextMetadata(
            layout_desc=layout_desc,
            block_size=block_size,
            use_mla=use_mla_flag,
            group_layouts=[state.transfer_layout_desc for state in group_states]
            or None,
        )
        self._engine_driven_context = create_engine_driven_context(
            metadata,
            self._req_client,
            mq_timeout,
            shm_name=shm_name,
            pool_size=pool_size,
            scratch_shm_name=scratch_shm_name,
            scratch_size=scratch_size,
        )
        supported_transfer_mode = "SHM" if shm_name and pool_size > 0 else "inline"
        logger.info(
            "Worker engine-driven context registered "
            "(instance_id=%d, mode=%s, groups=%d, kvweave_quantized_groups=%d)",
            self._instance_id,
            supported_transfer_mode,
            max(1, len(self._group_states)),
            sum(state.quantized for state in self._group_states),
        )
        self._warmup_paged_kvweave(kv_caches)

    def _warmup_paged_kvweave(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Run each in-place quantized group's encode and decode once at register.

        The first launch of the XPU quantize/dequantize kernels in a process
        loads and initializes the device code (with a SPIR-V-only build it is
        JIT-compiled: ~90 s on Arc B390; tens of ms per kernel with an AOT
        build), and the first launches also set up per-process state (pinned
        staging, cached tables). Left to the first store and retrieve, that
        lands on the first request -- measured ~0.5 s of engine stall with an
        AOT build. Here it is paid once, on the registering thread, before any
        request runs.

        A chunk made of the engine's null block is quantized into a scratch
        buffer and decoded back into the null block, so no live KV is touched:
        the null block only stands for absent data and nothing has run yet.
        Failures are logged and ignored (the first real transfer then pays the
        cost as before). ``LMCACHE_MP_KVWEAVE_WARMUP=0`` skips it.
        """
        if os.environ.get("LMCACHE_MP_KVWEAVE_WARMUP", "1").strip() == "0":
            return
        groups = [
            gid
            for gid, state in enumerate(self._group_states)
            if state.quantized
            and (
                state.store_route is StoreRoute.PAGED
                or state.retrieve_route is RetrieveRoute.PAGED
            )
        ]
        if not groups or self._kvweave_codec is None:
            return
        # The engine usually still has its own initialization queued on the
        # device (e.g. zero-filling the KV cache). Waiting for it here costs no
        # startup time -- the engine waits for it anyway -- but keep it out of
        # the warmup timing so the log reflects the kernels only.
        device = _get_kv_device(kv_caches)
        queued_start = time.perf_counter()
        synchronize_device(device)
        start = time.perf_counter()
        for gid in groups:
            state = self._group_states[gid]
            try:
                block_ids = [self._null_block_id] * state.blocks_in_chunk
                layout = state.transfer_layout_desc
                slot = torch.zeros(layout.shapes[0], dtype=layout.dtypes[0])
                plan = _GroupStorePlan(gid, [0], [slot])
                if state.store_route is StoreRoute.PAGED:
                    self._encode_paged_group(plan, kv_caches, block_ids)
                if state.retrieve_route is RetrieveRoute.PAGED:
                    if state.store_route is not StoreRoute.PAGED:
                        # No paged encode to produce a payload with: decoding
                        # garbage is not worth it, the encode side is warm.
                        continue
                    self._decode_paged_group(kv_caches, gid, block_ids, [slot], 0, 0)
                synchronize_device(device)
            except Exception:
                logger.warning(
                    "KVWeave warmup of group %d failed; its first transfer will "
                    "pay the kernel initialization instead",
                    gid,
                    exc_info=True,
                )
        logger.info(
            "KVWeave kernels warmed up for %d group(s) in %.2f s "
            "(after %.2f s waiting for work the engine had queued)",
            len(groups),
            time.perf_counter() - start,
            start - queued_start,
        )

    def _plan_paged_routes(
        self,
        state: "_GroupState",
        master_on: bool,
        codec: KVWeaveCodec,
        kv_caches: dict[str, torch.Tensor],
    ) -> None:
        """Decide one group's store/retrieve route, using paged KV when possible.

        A quantized fused-K/V attention or Mamba group on XPU can be quantized
        straight from paged KV and dequantized straight into it, skipping the
        dense gather and scatter. Everything else keeps the staged route.
        Compressed groups stay staged: the in-place kernels address uncompressed
        blocks. A sliding-window attention group quantizes only the trailing
        window blocks of each chunk, like the staged gather does.

        Args:
            state: The group's state; ``plan`` must be set. Its routes and
                ``paged_source`` are filled in.
            master_on: The KVWeave master switch.
            codec: The codec whose geometry checks gate the paged kernels.
            kv_caches: The registered KV tensors.
        """
        plan = state.plan
        assert plan is not None
        device = QuantDevice(codec.device)
        kind = group_kind(plan)
        paged_encode = paged_decode = False
        if (
            master_on
            and device is QuantDevice.XPU
            and plan.quantized
            and kind in (GroupKind.FUSED_ATTENTION, GroupKind.MAMBA)
        ):
            group_kv = {name: kv_caches[name] for name in state.layer_names}
            if (
                state.blocks_per_window != state.blocks_in_chunk
                and kind is not GroupKind.FUSED_ATTENTION
            ):
                logger.info(
                    "Group stays on the staged route: sliding-window blocks "
                    "(window=%d of %d blocks)",
                    state.blocks_per_window,
                    state.blocks_in_chunk,
                )
            elif kind is GroupKind.FUSED_ATTENTION:
                paged_encode, paged_decode = self._describe_fused_group(
                    state, codec, group_kv
                )
            else:
                paged_encode, paged_decode = self._describe_mamba_group(
                    state, plan, codec, group_kv
                )
        state.store_route = decide_store_route(
            master_on=master_on, device=device, plan=plan, paged_ok=paged_encode
        )
        state.retrieve_route = decide_retrieve_route(
            master_on=master_on, device=device, plan=plan, paged_ok=paged_decode
        )

    def _describe_fused_group(
        self,
        state: "_GroupState",
        codec: KVWeaveCodec,
        group_kv: dict[str, torch.Tensor],
    ) -> tuple[bool, bool]:
        """Describe a fused attention group's paged KV and test the codec on it.

        Returns:
            ``(encode_ok, decode_ok)``. ``state.paged_source`` is set when either
            holds.
        """
        tokens_per_block = self._chunk_tokens // state.blocks_in_chunk
        source = prepare_paged_fused_source(group_kv, self._layout_hints)
        if source is None:
            logger.info(
                "Group stays on the staged route: %s",
                paged_fused_rejection_reason(group_kv, self._layout_hints),
            )
            return False, False
        if source.block_size != tokens_per_block:
            logger.info(
                "Group stays on the staged route: compressed blocks "
                "(%d vs %d tokens per block)",
                source.block_size,
                tokens_per_block,
            )
            return False, False
        # A sliding-window group stores only the trailing window of each chunk.
        chunk_tokens = state.blocks_per_window * source.block_size
        encode_ok = codec.supports_paged_fused_encode(source.hidden, chunk_tokens)
        decode_ok = codec.supports_paged_fused_decode(source.hidden, chunk_tokens)
        if encode_ok or decode_ok:
            state.paged_source = source
        return encode_ok, decode_ok

    def _describe_mamba_group(
        self,
        state: "_GroupState",
        plan: GroupTransferPlan,
        codec: KVWeaveCodec,
        group_kv: dict[str, torch.Tensor],
    ) -> tuple[bool, bool]:
        """Describe a Mamba group's paged pages and test the codec on them.

        Returns:
            ``(encode_ok, decode_ok)``. ``state.paged_source`` is set when either
            holds.
        """
        info = plan.group_info
        if info is None or info.mamba_real_layout is None or plan.mamba_options is None:
            return False, False
        source = prepare_paged_mamba_source(group_kv, self._layout_hints)
        if source is None:
            logger.info("Mamba group stays on the staged route: pages not described")
            return False, False
        if any(
            layout.byte_offset + layout.byte_length > source.page_bytes
            for layout in info.mamba_real_layout
        ):
            logger.info(
                "Mamba group stays on the staged route: conv/ssm do not fit the "
                "%d-byte page",
                source.page_bytes,
            )
            return False, False
        args = (info.mamba_real_layout, plan.mamba_options, state.blocks_in_chunk)
        encode_ok = codec.supports_paged_mamba_encode(*args)
        decode_ok = codec.supports_paged_mamba_decode(*args)
        if encode_ok or decode_ok:
            state.paged_source = source
        return encode_ok, decode_ok

    @staticmethod
    def _describe_group_quantization(
        plan: GroupTransferPlan, codec: KVWeaveCodec
    ) -> str:
        """One-line description of the quantization applied to a quantized group."""
        if group_kind(plan) is GroupKind.MAMBA and plan.mamba_options is not None:
            o = plan.mamba_options
            conv = (
                f"q{o.conv_qbit} {o.conv_scaling_method} asym={int(o.asym)}"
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
                ssm = f"q{o.ssm_qbit} {o.ssm_scaling_method} asym={int(o.asym)}"
            return f"conv=[{conv}] ssm=[{ssm}]"
        return (
            f"q{codec.qbit} {codec.scaling_method} rh={int(codec.rh)} "
            f"asym={int(codec.asym)} precond={int(codec.precond)}"
        )

    def _plan_kvweave_groups(
        self,
        manager: KVLayerGroupsManager,
        engine_group_infos: Sequence[EngineGroupInfo],
        group_states: "list[_GroupState]",
        group_layouts: list[GroupLayout],
        group_facts: "list[tuple[torch.Size, int]]",
        kv_caches: dict[str, torch.Tensor],
    ) -> None:
        """Decide each group's KVWeave quantization and record it in place.

        Kernel group ``i`` corresponds to ``engine_group_infos[i]``. A quantized
        group gets its encoded byte layout as ``GroupLayout.layout_override`` so
        the server sizes its SHM slots and L1 objects for the quantized payload;
        every other group keeps the server's own derivation.

        Args:
            manager: The worker's layer-group manager (source of each kernel
                group's dtype, format and layer membership).
            engine_group_infos: The registered groups, one per kernel group.
            group_states: Per-group worker state; each gets its ``plan``.
            group_layouts: Registration layouts; quantized groups get an override.
            group_facts: Per kernel group, its stored raw shape and tokens per
                block.
            kv_caches: The registered KV tensors, to describe for in-place
                quantization.
        """
        infos: Sequence[EngineGroupInfo | None] = engine_group_infos or [None]
        kernel_groups = manager.kernel_groups
        # The head counts in config.json describe the whole model; rescale them
        # to the shard this worker actually holds (tensor parallelism).
        kvweave_config = KVWeaveRuntimeConfig.from_env(
            len(engine_group_infos)
        ).localized_to_shard(
            *local_kvweave_geometry(
                [
                    (infos[i], group_facts[i][0], kernel_groups[i].engine_kv_format)
                    for i in range(len(kernel_groups))
                ]
            )
        )
        codec = KVWeaveCodec(kvweave_config.attention_codec_kwargs)
        for gid, kernel_group in enumerate(kernel_groups):
            shape, tokens_per_block = group_facts[gid]
            plan = build_group_transfer_plan(
                group_info=infos[gid],
                layer_indices=kernel_group.layer_indices,
                blocks_per_chunk=group_states[gid].blocks_in_chunk,
                chunk_shape=shape,
                dtype=kernel_group.dtype,
                engine_kv_format=kernel_group.engine_kv_format,
                block_size=tokens_per_block,
                kvweave_config=kvweave_config,
                codec=codec,
            )
            state = group_states[gid]
            if plan.mamba_options is not None and plan.mamba_options.ssm_codec == "svd":
                # The spectral codec's weight tables are indexed by the layer's
                # rank among the linear-attention layers.
                from kvweave.gdn.layers import linear_layer_ordinals

                plan = replace(
                    plan,
                    mamba_options=replace(
                        plan.mamba_options,
                        ssm_layer_ids=tuple(
                            linear_layer_ordinals(
                                state.layer_names, model_layer_types()
                            )
                        ),
                    ),
                )
            if (
                plan.quantized
                and plan.mamba_options is None
                and kvweave_config.attention_codec_kwargs.get("precond_path")
            ):
                plan = replace(
                    plan, attention_layer_ids=attention_layer_ids(state.layer_names)
                )
                assert plan.attention_layer_ids is not None
                # Fail registration, not the first store, on layer ids the
                # bundle does not cover.
                codec.bundle_tables_for(plan.attention_layer_ids)
                logger.info(
                    "KVWeave: kvbundle %s for %d attention layers (ids %s...)",
                    kvweave_config.attention_codec_kwargs["precond_path"],
                    len(plan.attention_layer_ids),
                    plan.attention_layer_ids[:4],
                )
            state.plan = plan
            if plan.quantized:
                assert plan.quant_layout_desc is not None
                group_layouts[gid].layout_override = serialize_memory_layout_desc(
                    plan.quant_layout_desc
                )
            self._plan_paged_routes(state, kvweave_config.enabled, codec, kv_caches)
            info = infos[gid]
            if plan.quantized:
                logger.info(
                    "KVWeave group %d quantization: %s",
                    gid,
                    self._describe_group_quantization(plan, codec),
                )
            logger.info(
                "KVWeave group %d: engine_group_id=%s category=%s format=%s "
                "attention_layout=%s raw_shape=%s quantized=%s store_route=%s "
                "retrieve_route=%s",
                gid,
                info.engine_group_id if info is not None else None,
                info.cache_category if info is not None else "unknown",
                kernel_group.engine_kv_format,
                plan.attention_plane_layout,
                tuple(shape),
                plan.quantized,
                state.store_route.value,
                state.retrieve_route.value,
            )
        if any(state.quantized for state in group_states):
            self._kvweave_codec = codec

    def unregister(self) -> MessagingFuture[Any] | None:
        """Start engine-driven unregistration for this worker instance.

        Returns:
            A future for the server's unregister acknowledgement.

        """
        return self._submit_unregistration(
            lambda: self._req_client.unregister_kv_cache_engine_driven_context(
                self._instance_id
            )
        )

    def create_recorded_event(self) -> IPCEvent | None:
        """Return no event for the synchronous engine-driven transfer path.

        Returns:
            ``None`` because store and retrieve synchronize the KV tensor device
            before accessing or releasing KV-cache buffers.

        Raises:
            RuntimeError: If :meth:`register` has not completed.
        """
        self._context_for_transfer("creating transfer events")
        return None

    def submit_store(
        self,
        _request_id: str,
        key: Any,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        _event: IPCEvent | None,
        blocks_in_chunk: int,
    ) -> MessagingFuture:
        ctx = self._context_for_transfer("submit_store()")
        future: MessagingFuture[bool] = MessagingFuture()
        if ctx is None:
            # Context was shut down; the store is simply lost.
            future.set_result(False)
            return future
        if self._group_states:
            return self._submit_store_multigroup(ctx, key, kv_caches, block_ids)

        device = _get_kv_device(kv_caches)
        try:
            with ctx.transfer_guard():
                synchronize_device(device)
                result = ctx.prepare_store(key, self._instance_id)
                out_buffers, chunk_indices = (
                    result if result is not None else (None, None)
                )
                # All chunks already in cache — nothing to gather or commit.
                if chunk_indices is not None and len(chunk_indices) == 0:
                    future.set_result(True)
                    return future
                cpu_chunks = gather_paged_kv_to_cpu(
                    kv_caches,
                    _single_group_block_ids(block_ids),
                    blocks_in_chunk,
                    layout_hints=self._layout_hints,
                    engine_kv_format=self._engine_kv_format,
                    out=out_buffers,
                    chunk_indices=chunk_indices,
                    engine_type=self._engine_type,
                )
                # Gather issues async device->CPU copies on BOTH transports:
                # into the SHM slots when out_buffers is given, otherwise into
                # fresh buffers that commit_store serializes immediately. Either
                # way the copies must be complete first, so this is
                # unconditional -- guarding it on out_buffers left the inline
                # path serializing a buffer still being written.
                synchronize_device(device)
                ok = ctx.commit_store(key, self._instance_id, cpu_chunks)
        except ContextClosedError:
            # Context is being swapped/shut down; the store is simply lost
            # (same contract as a store against an unhealthy server).
            future.set_result(False)
            return future
        except REQUEST_FAILURES as exc:
            logger.warning("Transfer failed: %s", exc)
            future.set_result(False)
            return future

        future.set_result(ok)
        return future

    def submit_retrieve(
        self,
        _request_id: str,
        key: Any,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent | None,
        blocks_in_chunk: int,
        skip_first_n_tokens: int = 0,
    ) -> MessagingFuture:
        ctx = self._context_for_transfer("submit_retrieve()")
        future: MessagingFuture[bool] = MessagingFuture()
        if ctx is None:
            # Context was shut down; report a miss so the engine recomputes
            # the blocks.
            future.set_result(False)
            return future
        if self._group_states:
            try:
                # Scatter reads views into context-owned SHM, as below.
                with ctx.transfer_guard():
                    return self._submit_retrieve_multigroup(
                        ctx, key, kv_caches, block_ids, event, skip_first_n_tokens
                    )
            except ContextClosedError:
                # Context is being swapped/shut down; report a miss so the
                # engine recomputes the blocks.
                future.set_result(False)
                return future
            except REQUEST_FAILURES as exc:
                logger.warning("Transfer failed: %s", exc)
                future.set_result(False)
                return future

        device = _get_kv_device(kv_caches)
        full_block_ids = _single_group_block_ids(block_ids)
        if len(full_block_ids) % blocks_in_chunk != 0:
            raise ValueError(
                "Engine block count must be divisible by blocks_in_chunk: "
                f"blocks={len(full_block_ids)}, blocks_in_chunk={blocks_in_chunk}"
            )
        expected_count = len(full_block_ids) // blocks_in_chunk
        try:
            with ctx.transfer_guard():
                src_buffers = ctx.prepare_retrieve(
                    key, self._instance_id, expected_count
                )
                ok = src_buffers is not None
                if src_buffers is not None:
                    try:
                        if event is not None:
                            event.wait()
                        scatter_cpu_to_paged_kv(
                            kv_caches,
                            full_block_ids,
                            src_buffers,
                            blocks_in_chunk,
                            skip_first_n_tokens=skip_first_n_tokens,
                            layout_hints=self._layout_hints,
                            engine_kv_format=self._engine_kv_format,
                            engine_type=self._engine_type,
                        )
                    except (RuntimeError, ValueError, TypeError, IndexError):
                        logger.exception(
                            "Failed to scatter retrieved CPU context chunks"
                        )
                        ok = False
                    # SHM path: ensure all device writes are complete before
                    # releasing the SHM slot (server may immediately reuse it
                    # after commit_retrieve).
                    synchronize_device(device)
                ctx.commit_retrieve(key, self._instance_id, not ok)
        except ContextClosedError:
            # Context is being swapped/shut down; report a miss so the
            # engine recomputes the blocks.
            future.set_result(False)
            return future
        except REQUEST_FAILURES as exc:
            logger.warning("Transfer failed: %s", exc)
            future.set_result(False)
            return future

        future.set_result(ok)
        return future

    def _group_slots(
        self,
        tensors: list[torch.Tensor],
        per_slot_group_ids: list[int],
        gid: int,
        chunk_indices: "list[int] | None" = None,
    ) -> "tuple[list[torch.Tensor], list[int] | None]":
        """Select group ``gid``'s slot tensors (and chunk indices) in order."""
        idxs = [i for i, g in enumerate(per_slot_group_ids) if g == gid]
        picked = [tensors[i] for i in idxs]
        if chunk_indices is None:
            return picked, None
        return picked, [chunk_indices[i] for i in idxs]

    def _null_chunk_indices(self, block_ids: list[list[int]]) -> list[list[int]]:
        """Per group, the chunks whose engine blocks are all the null block.

        Sliding-window groups lose their out-of-window blocks and align-mode
        recurrent (Mamba/linear-attention) groups keep only the block holding
        the last state, so their earlier chunks are entirely the null block.
        Those chunks carry no valid KV and must never be stored: object keys
        are prefix hashes, so a later shorter-prefix hit would restore them.
        Mirrors ``all_null_chunk_masks`` on the lmcache-driven path.
        """
        null_id = self._null_block_id
        skipped: list[list[int]] = []
        for gid, state in enumerate(self._group_states):
            bpc = state.blocks_in_chunk
            ids = block_ids[gid]
            skipped.append(
                [
                    c
                    for c in range(len(ids) // bpc)
                    if all(b == null_id for b in ids[c * bpc : (c + 1) * bpc])
                ]
            )
        return skipped

    def _check_group_block_ids(self, block_ids: list[list[int]]) -> None:
        """Require one block-id list per registered group."""
        if len(block_ids) != len(self._group_states):
            raise RuntimeError(
                f"got {len(block_ids)} block-id lists for "
                f"{len(self._group_states)} registered groups"
            )

    @staticmethod
    def _skipped_arg(skipped: list[list[int]]) -> tuple[tuple[int, ...], ...]:
        """The PREPARE_STORE ``skipped_chunks`` argument; ``()`` for none."""
        return tuple(tuple(g) for g in skipped) if any(skipped) else ()

    def _send_multigroup_prepare(
        self, ctx: "EngineDrivenContext", key: Any, block_ids: list[list[int]]
    ) -> Any:
        """Send an SHM multi-group PREPARE_STORE now; await it later.

        The future goes to :meth:`_prepare_multigroup_store` as ``prepared``
        with the same ``key`` and ``block_ids``.
        """
        return ctx.send_prepare_store_grouped(  # type: ignore[attr-defined]
            key,
            self._instance_id,
            self._skipped_arg(self._null_chunk_indices(block_ids)),
        )

    def _prepare_multigroup_store(
        self,
        ctx: "EngineDrivenContext",
        key: Any,
        block_ids: list[list[int]],
        alloc: "_StagingAlloc | None" = None,
        prepared: Any = None,
    ) -> "list[_GroupStorePlan] | None":
        """Decide what each group stores and where it gathers to.

        All-null chunks are left out on both transports. Over SHM the server
        reserves slots for the rest (and none for skipped chunks) and they are
        the gather targets. Inline has no slots: ``alloc``, when given,
        provides each group's gather targets (the async path's pinned
        staging), otherwise gather allocates fresh CPU tensors.

        Args:
            prepared: SHM only: the future of a PREPARE_STORE already sent for
                this ``key`` and ``block_ids`` (see
                :meth:`_send_multigroup_prepare`); it is awaited instead of
                sending a new one.

        Returns:
            One plan per group with chunks to store (an empty list when
            nothing needs storing), or ``None`` on a malformed SHM response.
        """
        skipped = self._null_chunk_indices(block_ids)
        if not isinstance(ctx, EngineDrivenContextInline):
            if prepared is not None:
                result = ctx.finish_prepare_store_grouped(
                    key, self._instance_id, prepared
                )
            else:
                result = ctx.prepare_store_grouped(
                    key,
                    self._instance_id,
                    self._skipped_arg(skipped),
                )
            if result is None:
                return None
            tensors, chunk_indices, group_ids = result
            plans: list[_GroupStorePlan] = []
            for gid in range(len(self._group_states)):
                out_g, chunks_g = self._group_slots(
                    tensors, group_ids, gid, chunk_indices
                )
                if out_g:
                    assert chunks_g is not None
                    plans.append(_GroupStorePlan(gid, chunks_g, out_g))
            self._stage_quantized_raw(ctx, plans)
            return plans

        plans = []
        for gid, state in enumerate(self._group_states):
            skip = set(skipped[gid])
            num_chunks = len(block_ids[gid]) // state.blocks_in_chunk
            indices = [c for c in range(num_chunks) if c not in skip]
            out: "list[torch.Tensor] | None"
            if state.quantized:
                # The server validates every chunk against the group's registered
                # (quantized) layout, so the encoded payload is sent in a slot of
                # exactly that size. The tail stays zero; the codec ignores it on
                # decode.
                layout = state.transfer_layout_desc
                out = [
                    torch.zeros(layout.shapes[0], dtype=layout.dtypes[0])
                    for _ in indices
                ]
            elif alloc is not None and indices:
                out = alloc(
                    state.layout_desc.shapes[0],
                    state.layout_desc.dtypes[0],
                    len(indices),
                )
            else:
                out = None
            plans.append(_GroupStorePlan(gid, indices, out))
        if not any(plan.chunk_indices for plan in plans):
            return []
        # A quantized group still gathers its raw KV somewhere before encoding.
        self._stage_quantized_raw(ctx, plans)
        # Handshake only: the inline strategy reserves nothing at prepare.
        ctx.prepare_store(key, self._instance_id)
        return plans

    def _gather_multigroup(
        self,
        plans: "list[_GroupStorePlan]",
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
    ) -> list[list[torch.Tensor]]:
        """Enqueue each planned group's device->CPU copies; one list per plan."""
        gathered: list[list[torch.Tensor]] = []
        for plan in plans:
            state = self._group_states[plan.gid]
            if not plan.chunk_indices:
                gathered.append([])
                continue
            if state.store_route is StoreRoute.PAGED:
                # Quantize straight from paged KV into the SHM slots: there is
                # nothing to gather. The native call blocks until the slot is
                # written, so the caller's gather-complete point covers it.
                self._encode_paged_group(plan, kv_caches, block_ids[plan.gid])
                gathered.append([])
                continue
            gathered.append(
                gather_paged_kv_to_cpu(
                    {name: kv_caches[name] for name in state.layer_names},
                    block_ids[plan.gid],
                    state.blocks_in_chunk,
                    layout_hints=self._layout_hints,
                    engine_kv_format=state.engine_kv_format,
                    # A quantized group's slots hold encoded bytes, not raw KV:
                    # gather raw into scratch (or fresh CPU buffers) and encode
                    # into the slots at commit.
                    out=plan.raw if state.quantized else plan.out,
                    chunk_indices=plan.chunk_indices,
                    blocks_per_window=state.blocks_per_window,
                    engine_type=self._engine_type,
                )
            )
        return gathered

    def _codec_group_args(self, gid: int) -> tuple[str, Any, int]:
        """The ``(category, mamba_layout, tokens_per_block)`` the codec takes."""
        state = self._group_states[gid]
        plan = state.plan
        assert plan is not None and plan.group_info is not None
        tokens_per_block = self._chunk_tokens // state.blocks_in_chunk
        return (
            plan.group_info.cache_category,
            plan.group_info.mamba_real_layout,
            tokens_per_block,
        )

    def _check_paged_source(
        self, state: "_GroupState", kv_caches: dict[str, torch.Tensor]
    ) -> "PagedFusedSource | PagedMambaSource":
        """Return the group's paged source after checking the tensors are unchanged.

        Raises:
            RuntimeError: If the group has no paged source, or the engine
                reallocated its KV tensors since registration -- the cached device
                pointers would then read freed memory.
        """
        source = state.paged_source
        if source is None or self._kvweave_codec is None:
            raise RuntimeError("Group has no paged source or KVWeave codec")
        current = tuple(int(kv_caches[name].data_ptr()) for name in state.layer_names)
        if current != source.layer_key:
            raise RuntimeError(
                "KV cache tensors moved since registration; the in-place "
                "quantization pointers are stale"
            )
        return source

    def _chunk_block_ids(
        self,
        source: "PagedFusedSource | PagedMambaSource",
        group_block_ids: list[int],
        chunk: int,
        blocks_per_chunk: int,
        blocks_per_window: int,
    ) -> torch.Tensor:
        """Upload one chunk's trailing window block ids, after checking them.

        Raises:
            ValueError: If the chunk is incomplete or an id is outside the paged
                tensors.
        """
        ids = group_block_ids[chunk * blocks_per_chunk : (chunk + 1) * blocks_per_chunk]
        if len(ids) != blocks_per_chunk or any(
            block_id < 0 or block_id >= source.num_blocks for block_id in ids
        ):
            raise ValueError(
                f"block ids {ids} are incomplete or outside [0, {source.num_blocks})"
            )
        # Sliding-window groups keep only the trailing window blocks of a chunk;
        # for full attention the window is the whole chunk.
        return paged_block_ids_tensor(list(ids[-blocks_per_window:]), source.device)

    def _encode_paged_group(
        self,
        plan: "_GroupStorePlan",
        kv_caches: dict[str, torch.Tensor],
        group_block_ids: list[int],
        nonblocking: bool = False,
    ) -> None:
        """Quantize a group's chunks straight from paged KV into its SHM slots.

        Args:
            plan: The group's store plan; ``plan.out`` are its SHM slots.
            kv_caches: The worker's KV tensors.
            group_block_ids: The group's block ids for the whole request.
            nonblocking: Only enqueue the work on the current stream; the slots
                are complete once that stream reaches this point (see
                ``KVWeaveCodec.supports_nonblocking_paged_encode``).
        """
        state = self._group_states[plan.gid]
        source = self._check_paged_source(state, kv_caches)
        codec = self._kvweave_codec
        assert codec is not None and plan.out is not None
        # Only passed when set, so the blocking call is unchanged for any codec.
        async_kwargs = {"nonblocking": True} if nonblocking else {}
        with torch.inference_mode():
            for chunk, slot in zip(plan.chunk_indices, plan.out, strict=True):
                block_ids = self._chunk_block_ids(
                    source,
                    group_block_ids,
                    chunk,
                    state.blocks_in_chunk,
                    state.blocks_per_window,
                )
                out = slot.view(torch.uint8).view(-1)
                if isinstance(source, PagedMambaSource):
                    group_plan = state.plan
                    assert group_plan is not None and group_plan.group_info is not None
                    assert group_plan.mamba_options is not None
                    layout = group_plan.group_info.mamba_real_layout
                    assert layout is not None
                    codec.serialize_mamba_paged_into(
                        source.layer_ptrs,
                        block_ids,
                        source.num_blocks,
                        source.page_stride_bytes,
                        layout,
                        group_plan.mamba_options,
                        out,
                        **async_kwargs,
                    )
                else:
                    assert state.plan is not None
                    codec.serialize_fused_paged(
                        source.layer_ptrs,
                        block_ids,
                        source.block_size,
                        source.block_stride_elems,
                        source.num_blocks,
                        source.dtype,
                        source.hidden,
                        out,
                        **state.plan.codec_layer_kwargs(),
                        **async_kwargs,
                    )
        plan.encoded = True

    def _decode_paged_group(
        self,
        kv_caches: dict[str, torch.Tensor],
        gid: int,
        group_block_ids: list[int],
        chunks: list[torch.Tensor],
        first_chunk: int,
        skip_first_n_tokens: int,
        nonblocking: bool = False,
    ) -> None:
        """Dequantize a group's chunks straight into its paged KV blocks.

        Args:
            kv_caches: The worker's KV tensors.
            gid: LMCache group index.
            group_block_ids: The group's block ids for the whole request.
            chunks: The retrieved quantized payloads, starting at ``first_chunk``.
            first_chunk: Chunk position of ``chunks[0]``.
            skip_first_n_tokens: Block-aligned prefix of the request that already
                holds valid KV; blocks inside it are left untouched.
            nonblocking: Only enqueue the work on the current stream; the blocks
                are written once that stream gets there and ``chunks`` must stay
                valid until then (see
                ``KVWeaveCodec.supports_nonblocking_paged_decode``).
        """
        state = self._group_states[gid]
        source = self._check_paged_source(state, kv_caches)
        codec = self._kvweave_codec
        assert codec is not None
        # Only passed when set, so the blocking call is unchanged for any codec.
        async_kwargs = {"nonblocking": True} if nonblocking else {}
        tokens_per_block = self._chunk_tokens // state.blocks_in_chunk
        if skip_first_n_tokens % tokens_per_block:
            logger.error(
                "skip_first_n_tokens (%d) is not block-aligned (block_size=%d); "
                "rounding down",
                skip_first_n_tokens,
                tokens_per_block,
            )
        with torch.inference_mode():
            for offset, payload in enumerate(chunks):
                chunk = first_chunk + offset
                skip_blocks = min(
                    max(
                        (skip_first_n_tokens - chunk * self._chunk_tokens)
                        // tokens_per_block,
                        0,
                    ),
                    state.blocks_in_chunk,
                )
                if skip_blocks == state.blocks_in_chunk:
                    continue
                block_ids = self._chunk_block_ids(
                    source,
                    group_block_ids,
                    chunk,
                    state.blocks_in_chunk,
                    state.blocks_per_window,
                )
                if isinstance(source, PagedMambaSource):
                    group_plan = state.plan
                    assert group_plan is not None and group_plan.group_info is not None
                    layout = group_plan.group_info.mamba_real_layout
                    assert layout is not None
                    codec.deserialize_mamba_paged(
                        payload,
                        source.layer_ptrs,
                        block_ids,
                        source.num_blocks,
                        source.page_stride_bytes,
                        layout,
                        skip_blocks,
                        **async_kwargs,
                    )
                else:
                    assert state.plan is not None
                    # The payload holds only the trailing window blocks, so the
                    # blocks to skip are re-expressed inside the window.
                    skip_blocks = max(
                        0,
                        skip_blocks - (state.blocks_in_chunk - state.blocks_per_window),
                    )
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
                        **state.plan.codec_layer_kwargs(),
                        **async_kwargs,
                    )

    def _encode_quantized_groups(
        self,
        plans: "list[_GroupStorePlan]",
        gathered: list[list[torch.Tensor]],
    ) -> None:
        """Encode each quantized group's raw chunks into its SHM slots.

        Groups that are not quantized were gathered straight into their slots and
        are left alone. Must run after the gather copies completed.

        Raises:
            RuntimeError: If a quantized group has no codec or no SHM slots (the
                inline transport cannot carry quantized chunks).
        """
        for store_plan, chunks in zip(plans, gathered, strict=True):
            state = self._group_states[store_plan.gid]
            if not state.quantized or not chunks or store_plan.encoded:
                continue
            group_plan = state.plan
            assert group_plan is not None
            if self._kvweave_codec is None or store_plan.out is None:
                raise RuntimeError(
                    "A KVWeave-quantized group needs the codec and SHM slots "
                    f"(group {store_plan.gid})"
                )
            category, mamba_layout, tokens_per_block = self._codec_group_args(
                store_plan.gid
            )
            for raw_chunk, slot in zip(chunks, store_plan.out, strict=True):
                self._kvweave_codec.encode_chunk_into(
                    category,
                    mamba_layout,
                    tokens_per_block,
                    group_plan.mamba_options,
                    raw_chunk,
                    slot.view(torch.uint8),
                    group_plan.attention_plane_layout,
                    **group_plan.codec_layer_kwargs(),
                )

    def _decode_quantized_chunks(
        self, gid: int, chunks: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        """Decode one group's retrieved chunks back to raw KV, if it is quantized.

        Args:
            gid: LMCache group index.
            chunks: The group's retrieved SHM chunk views.

        Returns:
            ``chunks`` unchanged for a raw group; otherwise one raw CPU tensor
            per chunk, in the group's raw layout.
        """
        state = self._group_states[gid]
        if not state.quantized:
            return chunks
        group_plan = state.plan
        assert group_plan is not None and group_plan.raw_layout_desc is not None
        if self._kvweave_codec is None:
            raise RuntimeError("No KVWeave codec for a quantized group's retrieve")
        category, mamba_layout, tokens_per_block = self._codec_group_args(gid)
        raw_shape = group_plan.raw_layout_desc.shapes[0]
        raw_dtype = group_plan.raw_layout_desc.dtypes[0]
        return [
            self._kvweave_codec.decode_chunk(
                category,
                mamba_layout,
                tokens_per_block,
                raw_shape,
                raw_dtype,
                chunk,
                group_plan.attention_plane_layout,
                **group_plan.codec_layer_kwargs(),
            )
            for chunk in chunks
        ]

    def _raw_staging_alloc(self) -> "_StagingAlloc | None":
        """Fallback allocator for raw gather targets when SHM scratch is absent.

        ``None`` means fresh (unpinned) CPU tensors; the async context returns
        its pinned staging pool.
        """
        return None

    def _release_raw_staging(self, tensors: list[torch.Tensor]) -> None:
        """Return tensors from :meth:`_raw_staging_alloc` (no-op by default)."""

    def _stage_quantized_raw(
        self, ctx: "EngineDrivenContext", plans: "list[_GroupStorePlan]"
    ) -> None:
        """Give each quantized group somewhere to gather its raw KV.

        Order of preference: this worker's SHM scratch partition (its own segment,
        pinned once, bounded), then the
        fallback allocator, then nothing -- gather then allocates fresh CPU
        tensors. A full or absent scratch is never an error.
        """
        for plan in plans:
            state = self._group_states[plan.gid]
            if (
                not state.quantized
                or not plan.chunk_indices
                or state.store_route is StoreRoute.PAGED
            ):
                continue
            shape = state.layout_desc.shapes[0]
            dtype = state.layout_desc.dtypes[0]
            count = len(plan.chunk_indices)
            allocate = getattr(ctx, "allocate_scratch_tensors", None)
            got = allocate(shape, dtype, count) if allocate is not None else None
            if got is not None:
                tensors, allocation = got
                free = ctx.free_scratch  # type: ignore[attr-defined]
                plan.raw = tensors
                plan.release = lambda a=allocation, f=free: f(a)
                continue
            fallback = self._raw_staging_alloc()
            if fallback is not None:
                staged = fallback(shape, dtype, count)
                plan.raw = staged
                plan.release = lambda t=staged: self._release_raw_staging(t)

    def _release_plans(
        self,
        plans: "list[_GroupStorePlan] | None",
        sync_device: "torch.device | None" = None,
    ) -> None:
        """Return every plan's raw staging; safe to call more than once.

        Args:
            plans: The store's plans, or ``None`` when preparation never ran.
            sync_device: Device whose in-flight copies must finish first. Pass it
                on error paths, where gather may still be writing into the
                staging; a normal commit has already synchronized.
        """
        if not plans or not any(plan.release for plan in plans):
            return
        if sync_device is not None:
            synchronize_device(sync_device)
        for plan in plans:
            release, plan.release = plan.release, None
            plan.raw = None
            if release is not None:
                release()

    def _commit_multigroup(
        self,
        ctx: "EngineDrivenContext",
        key: Any,
        plans: "list[_GroupStorePlan]",
        gathered: list[list[torch.Tensor]],
    ) -> bool:
        """Commit a gathered multi-group store; the copies must be complete."""
        try:
            self._encode_quantized_groups(plans, gathered)
        finally:
            self._release_plans(plans)
        if not isinstance(ctx, EngineDrivenContextInline):
            return ctx.commit_store(key, self._instance_id, [])
        return ctx.commit_store(
            key,
            self._instance_id,
            [
                # A quantized group sends its encoded slots, not the raw gather.
                (plan.chunk_indices, plan.out or [])
                if self._group_states[plan.gid].quantized
                else (plan.chunk_indices, chunks)
                for plan, chunks in zip(plans, gathered, strict=True)
            ],
        )

    def _store_multigroup(
        self,
        ctx: "EngineDrivenContext",
        key: Any,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
    ) -> bool:
        """Run a multi-group store to completion on the calling thread."""
        self._check_group_block_ids(block_ids)
        device = _get_kv_device(kv_caches)
        synchronize_device(device)
        plans = self._prepare_multigroup_store(ctx, key, block_ids)
        if plans is None:
            return False
        if not plans:
            return True
        try:
            gathered = self._gather_multigroup(plans, kv_caches, block_ids)
            # Gather issues async device->CPU copies (into SHM slots, or into
            # buffers inline commit serializes at once): complete them first.
            synchronize_device(device)
            return self._commit_multigroup(ctx, key, plans, gathered)
        finally:
            # Normally already released by the commit; on an error the copies
            # may still be in flight, so wait before handing the staging back.
            self._release_plans(plans, sync_device=device)

    def _submit_store_multigroup(
        self,
        ctx: "EngineDrivenContext",
        key: Any,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
    ) -> MessagingFuture:
        """Synchronous multi-group store; resolves before returning."""
        future: MessagingFuture[bool] = MessagingFuture()
        try:
            # The prepared slots are views into context-owned SHM, as on the
            # single-group path.
            with ctx.transfer_guard():
                ok = self._store_multigroup(ctx, key, kv_caches, block_ids)
        except ContextClosedError:
            # Context is being swapped/shut down; the store is simply lost.
            ok = False
        except REQUEST_FAILURES as exc:
            logger.warning("Transfer failed: %s", exc)
            ok = False
        future.set_result(ok)
        return future

    def _group_windows(self, block_ids: list[list[int]]) -> list[tuple[int, int]]:
        """Per group ``(first_chunk, num_chunks)`` a retrieve serves.

        A group with a window of ``w`` chunks gets only its last ``w`` chunks,
        matching the server's prefetch window; full-attention groups get all.
        """
        windows: list[tuple[int, int]] = []
        for gid, state in enumerate(self._group_states):
            if len(block_ids[gid]) % state.blocks_in_chunk != 0:
                raise ValueError(
                    "Engine block count must be divisible by blocks_in_chunk: "
                    f"group={gid}, blocks={len(block_ids[gid])}, "
                    f"blocks_in_chunk={state.blocks_in_chunk}"
                )
            num_chunks = len(block_ids[gid]) // state.blocks_in_chunk
            window = state.window_chunks
            first = 0 if window < 0 else max(0, num_chunks - window)
            windows.append((first, num_chunks))
        return windows

    def _restore_group(
        self,
        kv_caches: dict[str, torch.Tensor],
        gid: int,
        group_block_ids: list[int],
        chunks: list[torch.Tensor],
        first_chunk: int,
        skip_first_n_tokens: int,
        nonblocking: bool = False,
    ) -> None:
        """Put one group's retrieved chunks back into paged KV.

        A quantized group on the in-place route is dequantized straight into its
        blocks; any other group is decoded (when quantized) and scattered. Both
        transports use this, so a payload is handled the same wherever it came
        from.

        Args:
            nonblocking: Only enqueue an in-place decode (see
                :meth:`_decode_paged_group`); the caller synchronizes the device
                before ``chunks`` is released. Ignored on the scatter route.
        """
        if self._group_states[gid].retrieve_route is RetrieveRoute.PAGED:
            self._decode_paged_group(
                kv_caches,
                gid,
                group_block_ids,
                chunks,
                first_chunk,
                skip_first_n_tokens,
                nonblocking=nonblocking,
            )
            return
        self._scatter_group(
            kv_caches,
            gid,
            group_block_ids,
            self._decode_quantized_chunks(gid, chunks),
            first_chunk,
            skip_first_n_tokens,
        )

    def _scatter_group(
        self,
        kv_caches: dict[str, torch.Tensor],
        gid: int,
        group_block_ids: list[int],
        chunks: list[torch.Tensor],
        first_chunk: int,
        skip_first_n_tokens: int,
    ) -> None:
        """Scatter one group's chunks starting at chunk ``first_chunk``.

        The block ids are cut at that chunk boundary, and the already-computed
        token prefix is shifted by the dropped chunks.
        """
        state = self._group_states[gid]
        scatter_cpu_to_paged_kv(
            {name: kv_caches[name] for name in state.layer_names},
            group_block_ids[first_chunk * state.blocks_in_chunk :],
            chunks,
            state.blocks_in_chunk,
            skip_first_n_tokens=max(
                0, skip_first_n_tokens - first_chunk * self._chunk_tokens
            ),
            layout_hints=self._layout_hints,
            engine_kv_format=state.engine_kv_format,
            blocks_per_window=state.blocks_per_window,
            engine_type=self._engine_type,
            tokens_per_block=self._chunk_tokens // state.blocks_in_chunk,
        )

    def _submit_retrieve_multigroup_inline(
        self,
        ctx: "EngineDrivenContextInline",
        key: Any,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent | None,
        skip_first_n_tokens: int,
    ) -> MessagingFuture:
        """Retrieve over inline: scatter each group's in-window chunks.

        Each group's payload is validated against that group's registered
        layout, and its chunk positions must be exactly the group's window.
        """
        future: MessagingFuture[bool] = MessagingFuture()
        device = _get_kv_device(kv_caches)
        windows = self._group_windows(block_ids)
        expected = [
            (
                state.transfer_layout_desc.shapes[0],
                state.transfer_layout_desc.dtypes[0],
                num_chunks,
            )
            for state, (_, num_chunks) in zip(self._group_states, windows, strict=True)
        ]
        groups = ctx.prepare_retrieve_multigroup(
            key, self._instance_id, expected, [first for first, _ in windows]
        )
        if groups is not None and (
            len(groups) != len(self._group_states)
            or any(
                indices != list(range(first, num_chunks))
                for (indices, _), (first, num_chunks) in zip(
                    groups, windows, strict=True
                )
            )
        ):
            logger.error(
                "inline retrieve returned chunks that do not match the "
                "registered group windows (groups=%d)",
                len(groups),
            )
            groups = None
        ok = groups is not None
        if groups is not None:
            try:
                if event is not None:
                    event.wait()
                for gid, ((_, chunks), (first, _)) in enumerate(
                    zip(groups, windows, strict=True)
                ):
                    self._restore_group(
                        kv_caches,
                        gid,
                        block_ids[gid],
                        chunks,
                        first,
                        skip_first_n_tokens,
                    )
            except (RuntimeError, ValueError, TypeError, IndexError):
                logger.exception("Failed to scatter retrieved CPU context chunks")
                ok = False
            synchronize_device(device)
        ctx.commit_retrieve(key, self._instance_id, not ok)
        future.set_result(ok)
        return future

    def _nonblocking_decode(self, gid: int) -> bool:
        """Whether group ``gid``'s SHM retrieve decode may only enqueue its work.

        The SHM slots stay reserved until :meth:`_submit_retrieve_multigroup`
        has synchronized the device, so every in-place decode can be enqueued
        and the device waited for once instead of once per group.
        """
        if os.environ.get(ENV_RETRIEVE_NONBLOCKING_DECODE, "1").strip() == "0":
            return False
        state = self._group_states[gid]
        codec = self._kvweave_codec
        if (
            codec is None
            or not state.quantized
            or state.retrieve_route is not RetrieveRoute.PAGED
        ):
            return False
        supports = getattr(codec, "supports_nonblocking_paged_decode", None)
        if supports is None:
            return False
        mamba_options = state.plan.mamba_options if state.plan is not None else None
        return bool(supports(mamba_options))

    def _submit_retrieve_multigroup(
        self,
        ctx: "EngineDrivenContext",
        key: Any,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent | None,
        skip_first_n_tokens: int,
    ) -> MessagingFuture:
        """Retrieve: scatter each group's in-window chunks from its slots."""
        future: MessagingFuture[bool] = MessagingFuture()
        self._check_group_block_ids(block_ids)
        if isinstance(ctx, EngineDrivenContextInline):
            return self._submit_retrieve_multigroup_inline(
                ctx, key, kv_caches, block_ids, event, skip_first_n_tokens
            )
        device = _get_kv_device(kv_caches)
        windows = self._group_windows(block_ids)
        result = ctx.prepare_retrieve_grouped(key, self._instance_id)
        ok = result is not None
        if result is not None:
            tensors, group_ids, chunk_indices = result
            try:
                per_group = [
                    self._group_slots(tensors, group_ids, gid, chunk_indices)
                    for gid in range(len(self._group_states))
                ]
                for (_, got), (first, num_chunks) in zip(
                    per_group, windows, strict=True
                ):
                    if got != list(range(first, num_chunks)):
                        raise ValueError(
                            "SHM retrieve chunks do not match the registered "
                            f"group window: expected {first}..{num_chunks - 1}, "
                            f"got {got}"
                        )
                if event is not None:
                    event.wait()
                for gid, ((src_g, _), (first, _)) in enumerate(
                    zip(per_group, windows, strict=True)
                ):
                    self._restore_group(
                        kv_caches,
                        gid,
                        block_ids[gid],
                        src_g,
                        first,
                        skip_first_n_tokens,
                        nonblocking=self._nonblocking_decode(gid),
                    )
            except (RuntimeError, ValueError, TypeError, IndexError):
                logger.exception("Failed to scatter retrieved CPU context chunks")
                ok = False
            # Complete device writes before the server may reuse the slots.
            synchronize_device(device)
        ctx.commit_retrieve(key, self._instance_id, not ok)
        future.set_result(ok)
        return future

    def close(self) -> None:
        self._mark_closed()
        ctx = self._engine_driven_context
        if ctx is not None:
            ctx.close()
            self._engine_driven_context = None

    def flush_inflight_stores(self) -> None:
        pass


def create_transfer_context(
    kv_caches: dict[str, torch.Tensor],
    *,
    instance_id: int,
    req_client: RequestClient,
    mode: "str | MPTransferMode | None" = None,
    fd_channel_path: str = "",
    **_kwargs: Any,
) -> TransferContext:
    """Create a transfer context from KV cache device type.

    The device check is intentionally centralized here. Routing can be
    overridden via the ``mode`` argument or the ``LMCACHE_MP_TRANSFER_MODE``
    environment variable; see :class:`MPTransferMode` for accepted values.
    ``auto`` resolves to the device spec's declared default
    (:meth:`DeviceSpec.default_mp_transfer_mode`).

    Args:
        kv_caches: Worker KV cache tensors keyed by layer name.
        instance_id: Worker process instance identifier bound to the context.
        req_client: Transport client bound to the context. The caller retains
            ownership and must close it after the context.
        mode: Optional routing override. When ``None`` the value of
            ``LMCACHE_MP_TRANSFER_MODE`` is consulted, defaulting to
            :attr:`MPTransferMode.AUTO` (the device-declared default).
        fd_channel_path: Socket path of the server's fd channel, to which
            the LMCache-driven context delivers the POSIX fds of IPC handles
            (VMM memory); ``""`` when the server URL defines none.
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
    if resolved_mode is MPTransferMode.AUTO:
        device_spec = get_device_spec(device_type)
        resolved_mode = (
            device_spec.default_mp_transfer_mode()
            if device_spec is not None
            else MPTransferMode.ENGINE_DRIVEN
        )
    logger.info(
        "Creating transfer context (device_type=%s, mode=%s)",
        device_type,
        resolved_mode.value,
    )
    if resolved_mode is MPTransferMode.LMCACHE_DRIVEN:
        return _build_lmcache_driven_context(
            device_type, instance_id, req_client, fd_channel_path
        )
    return _build_engine_driven_context(instance_id, req_client)
