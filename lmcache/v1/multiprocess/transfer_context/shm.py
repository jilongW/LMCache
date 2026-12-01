# SPDX-License-Identifier: Apache-2.0
"""Shared-memory EngineDrivenContext implementation for multiprocess mode."""

# Standard
from dataclasses import dataclass
from multiprocessing import shared_memory
from multiprocessing.resource_tracker import unregister
from typing import Any
import ctypes
import threading

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.logging import init_logger
from lmcache.v1.mp_observability.errors import LMCacheTimeoutError
from lmcache.v1.multiprocess.custom_types import IPCCacheServerKey
from lmcache.v1.multiprocess.scratch_allocator import (
    ScratchAllocation,
    ScratchAllocator,
)
from lmcache.v1.multiprocess.transfer_context.base import (
    EngineDrivenContext,
    EngineDrivenContextMetadata,
)
from lmcache.v1.multiprocess.transport.base import RequestClient
from lmcache.v1.platform import current_device_spec

logger = init_logger(__name__)


# Scratch allocations start and are sized on this boundary.
_SCRATCH_ALIGN = 64


@dataclass(frozen=True)
class ShmSlotDescriptor:
    """Describe one tensor slot in the shared-memory pool.

    Args:
        offset: Byte offset into the shared-memory pool.
        length: Byte length of the slot.
        shape: Logical tensor shape to view at the slot.
        dtype: Torch dtype attribute name, such as ``"bfloat16"``.
    """

    offset: int
    length: int
    shape: list[int]
    dtype: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the slot descriptor into the MQ context schema.

        Returns:
            Dict payload shared between the server and worker for one SHM slot.
        """
        return {
            "offset": self.offset,
            "length": self.length,
            "shape": self.shape,
            "dtype": self.dtype,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ShmSlotDescriptor":
        """Parse a slot descriptor from the MQ context schema.

        Args:
            d: Mapping containing ``offset``, ``length``, ``shape``, and
                ``dtype`` fields.

        Returns:
            Parsed immutable slot descriptor.

        Raises:
            KeyError: If any required field is missing.
            TypeError: If ``shape`` cannot be converted with ``list(...)``.
            ValueError: If numeric fields cannot be coerced to integers.
        """
        return cls(
            offset=int(d["offset"]),
            length=int(d["length"]),
            shape=list(d["shape"]),
            dtype=str(d["dtype"]),
        )


class EngineDrivenContextShm(EngineDrivenContext):
    """Shared-memory implementation of :class:`EngineDrivenContext`."""

    # Upper bound on how long close() waits for in-flight transfers before
    # handing the pool release to a background thread.
    drain_timeout_s = 30.0

    def __init__(
        self,
        metadata: EngineDrivenContextMetadata,
        req_client: RequestClient,
        mq_timeout: float,
        shm_name: str,
        pool_size: int,
        scratch_shm_name: str = "",
        scratch_size: int = 0,
    ) -> None:
        super().__init__(metadata, req_client, mq_timeout)
        if not shm_name or pool_size <= 0:
            raise ValueError("shm_name must be non-empty and pool_size must be > 0")
        if scratch_size < 0:
            raise ValueError("scratch size must be non-negative")
        # This worker's own scratch segment, created by the server only because
        # the worker asked for one; mapped and pinned below.
        self._scratch_shm_name = scratch_shm_name if scratch_size > 0 else ""
        self._scratch_allocator = ScratchAllocator(0, scratch_size)
        self._scratch_size = scratch_size
        self._scratch_shm: shared_memory.SharedMemory | None = None
        self._scratch_buffer: memoryview | None = None
        self._scratch_pinned_ptr = 0

        self._shm_name = shm_name
        self._pool_size = pool_size
        self._shm: shared_memory.SharedMemory | None = None
        self._shm_buffer: memoryview | None = None
        self._pinned = False
        self._pinned_ptr = 0
        self._pinned_size = 0
        self._release_started = False
        try:
            self._shm = shared_memory.SharedMemory(
                name=shm_name.lstrip("/"), create=False
            )
            # The SHM segment is owned by the server process. Unregister it
            # from this worker's resource tracker so that Python does not
            # unlink the segment when this worker exits.
            unregister(f"/{self._shm.name}", "shared_memory")
            self._shm_buffer = self._shm.buf
            # pin memory is per process
            # the shm might be pinned on lmcache server side already
            # pin memory here is for worker side for fast DMA copy
            self._pin_shm_buffer()
            logger.info("SHM pinned=%s for shm_name=%s", self._pinned, self._shm_name)
            if self._scratch_shm_name:
                self._map_scratch_segment()
        except Exception:
            self._shm = None
            self._shm_buffer = None
            raise

    def _make_tensor_view(
        self,
        offset: int,
        length: int,
        shape: list[int],
        dtype_str: str,
        buffer: memoryview | None = None,
    ) -> torch.Tensor:
        """Create a tensor view over a SHM slot via ``torch.frombuffer``.

        ``buffer`` selects another mapped segment (the scratch); by default the
        view is over the L1 pool.
        """
        dtype = getattr(torch, dtype_str, None)
        if dtype is None or not isinstance(dtype, torch.dtype):
            raise ValueError(f"Invalid torch dtype string: {dtype_str}")
        itemsize = torch.empty((), dtype=dtype).element_size()
        if itemsize <= 0:
            raise ValueError(f"Invalid dtype size for {dtype_str}")
        count = length // itemsize
        target = self._shm_buffer if buffer is None else buffer
        if target is None:
            raise RuntimeError(
                f"Shared memory buffer not initialized for shm_name={self._shm_name}"
            )
        tensor_1d = torch.frombuffer(target, dtype=dtype, count=count, offset=offset)
        return tensor_1d.view(torch.Size(shape))

    def _build_slot_tensors(self, slots: list[dict[str, Any]]) -> list[torch.Tensor]:
        descriptors = [ShmSlotDescriptor.from_dict(slot) for slot in slots]
        return [
            self._make_tensor_view(
                offset=descriptor.offset,
                length=descriptor.length,
                shape=descriptor.shape,
                dtype_str=descriptor.dtype,
            )
            for descriptor in descriptors
        ]

    def _map_scratch_segment(self) -> None:
        """Map and pin this worker's scratch segment.

        A failure drops scratch only: the worker then gathers into the fallback
        buffers, which is slower but correct.
        """
        try:
            segment = shared_memory.SharedMemory(
                name=self._scratch_shm_name.lstrip("/"), create=False
            )
            # The server owns the segment; keep this process's resource tracker
            # from unlinking it when the worker exits.
            unregister(f"/{segment.name}", "shared_memory")
        except Exception as exc:  # noqa: BLE001 - scratch is optional
            logger.warning(
                "Could not map scratch segment %s: %r; running without scratch",
                self._scratch_shm_name,
                exc,
            )
            self._scratch_size = 0
            return
        self._scratch_shm = segment
        self._scratch_buffer = segment.buf
        try:
            ptr = ctypes.addressof(ctypes.c_char.from_buffer(segment.buf))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to pin scratch %s: %r", segment.name, exc)
            return
        if torch_dev.is_available() and current_device_spec.pin_memory(
            ptr, self._scratch_size
        ):
            self._scratch_pinned_ptr = ptr
        else:
            logger.warning(
                "pin_memory failed for scratch %s; device copies into it will be "
                "synchronous",
                segment.name,
            )

    @property
    def has_scratch(self) -> bool:
        """Whether this worker was given a scratch partition."""
        return self._scratch_size > 0

    def allocate_scratch_tensors(
        self,
        shape: torch.Size,
        dtype: torch.dtype,
        count: int,
        *,
        wait: bool = True,
        max_retries: int = 3,
        timeout_s: float = 0.5,
    ) -> tuple[list[torch.Tensor], ScratchAllocation] | None:
        """Allocate ``count`` same-shaped tensors from this worker's scratch.

        The views alias this worker's scratch segment, which it pinned once at
        registration, so device copies into them are asynchronous without any
        extra pinned allocation.

        Args:
            shape: Shape of each tensor.
            dtype: Dtype of each tensor.
            count: Number of tensors.
            wait: Whether to wait for other users to free space.
            max_retries: Waits before giving up when ``wait`` is set.
            timeout_s: Total time to wait.

        Returns:
            ``(tensors, allocation)`` -- hand ``allocation`` to :meth:`free_scratch`
            -- or ``None`` when there is no scratch or it is too full.
        """
        if count <= 0:
            raise ValueError("count must be positive")
        itemsize = torch.empty((), dtype=dtype).element_size()
        chunk_bytes = -(-(int(shape.numel()) * itemsize) // _SCRATCH_ALIGN)
        chunk_bytes *= _SCRATCH_ALIGN
        allocation = self._scratch_allocator.allocate(
            chunk_bytes * count,
            wait=wait,
            max_retries=max_retries,
            timeout_s=timeout_s,
        )
        if allocation is None:
            return None
        dtype_name = str(dtype).removeprefix("torch.")
        tensors = [
            self._make_tensor_view(
                offset=allocation.offset + index * chunk_bytes,
                length=int(shape.numel()) * itemsize,
                shape=list(shape),
                dtype_str=dtype_name,
                buffer=self._scratch_buffer,
            )
            for index in range(count)
        ]
        return tensors, allocation

    def free_scratch(self, allocation: ScratchAllocation) -> None:
        """Return a range obtained from :meth:`allocate_scratch_tensors`."""
        self._scratch_allocator.free(allocation)

    def prepare_store(
        self, key: IPCCacheServerKey, instance_id: int
    ) -> tuple[list[torch.Tensor], list[int]] | None:
        future = self.req_client.prepare_store(key, instance_id)
        # wait() first so a timeout raises exactly one LMCacheTimeoutError
        # (one event); result() then returns without its own timeout.
        if not future.wait(timeout=self.mq_timeout):
            raise LMCacheTimeoutError(
                f"PREPARE_STORE timed out for instance_id={instance_id} "
                f"after {self.mq_timeout}s",
                session_id=key.request_id,
            )
        response = future.result()
        context = response.context if isinstance(response.context, dict) else {}
        slots = context.get("slots")
        if not isinstance(slots, list):
            return None
        if not slots:
            # Server explicitly signals all chunks are already cached.
            return [], []
        chunk_indices: list[int] = context["chunk_indices"]
        return self._build_slot_tensors(slots), chunk_indices

    def prepare_store_grouped(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        skipped_chunks: tuple[tuple[int, ...], ...] = (),
    ) -> tuple[list[torch.Tensor], list[int], list[int]] | None:
        """Multi-group prepare: per-slot tensors, chunk indices, group ids.

        Args:
            key: Cache key for the token range to store.
            instance_id: Worker instance identifier.
            skipped_chunks: Per group, chunk positions the worker will not
                store; the server reserves no slot for them.

        Returns:
            ``None`` on a malformed response; ``([], [], [])`` when every
            chunk is already cached in every group; otherwise three parallel
            per-slot lists ``(tensors, chunk_indices, group_ids)``.
        """
        return self.finish_prepare_store_grouped(
            key,
            instance_id,
            self.send_prepare_store_grouped(key, instance_id, skipped_chunks),
        )

    def send_prepare_store_grouped(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        skipped_chunks: tuple[tuple[int, ...], ...] = (),
    ) -> Any:
        """Send the multi-group PREPARE_STORE without waiting for the reply.

        Lets a caller overlap the round trip with other work; pass the
        returned future to :meth:`finish_prepare_store_grouped`. The server
        reserves the slots when it handles the request.
        """
        return self.req_client.prepare_store(key, instance_id, skipped_chunks)

    def finish_prepare_store_grouped(
        self, key: IPCCacheServerKey, instance_id: int, future: Any
    ) -> tuple[list[torch.Tensor], list[int], list[int]] | None:
        """Wait for a :meth:`send_prepare_store_grouped` reply and map its slots.

        Returns:
            Same as :meth:`prepare_store_grouped`.
        """
        if not future.wait(timeout=self.mq_timeout):
            raise LMCacheTimeoutError(
                f"PREPARE_STORE timed out for instance_id={instance_id} "
                f"after {self.mq_timeout}s",
                session_id=key.request_id,
            )
        response = future.result()
        context = response.context if isinstance(response.context, dict) else {}
        slots = context.get("slots")
        group_ids = context.get("group_ids")
        if not isinstance(slots, list) or not isinstance(group_ids, list):
            return None
        if not slots:
            return [], [], []
        chunk_indices: list[int] = context["chunk_indices"]
        return self._build_slot_tensors(slots), chunk_indices, group_ids

    def prepare_retrieve_grouped(
        self, key: IPCCacheServerKey, instance_id: int
    ) -> tuple[list[torch.Tensor], list[int], list[int]] | None:
        """Multi-group retrieve prepare: per-slot tensors, group ids, chunks.

        Returns:
            ``None`` on a miss; otherwise parallel per-slot
            ``(tensors, group_ids, chunk_indices)`` covering each group's
            in-window chunks.
        """
        future = self.req_client.prepare_retrieve(key, instance_id)
        try:
            response = future.result(timeout=self.mq_timeout)
        except TimeoutError:
            return None
        if not response.success:
            return None
        context = response.context if isinstance(response.context, dict) else {}
        slots = context.get("slots", [])
        group_ids = context.get("group_ids")
        chunk_indices = context.get("chunk_indices")
        if (
            not slots
            or not isinstance(group_ids, list)
            or not isinstance(chunk_indices, list)
            or len(group_ids) != len(slots)
            or len(chunk_indices) != len(slots)
        ):
            return None
        return self._build_slot_tensors(slots), group_ids, chunk_indices

    def commit_store(
        self, key: IPCCacheServerKey, instance_id: int, _chunks: list[torch.Tensor]
    ) -> bool:
        future = self.req_client.commit_store(key, instance_id, b"")
        try:
            return bool(future.result(timeout=self.mq_timeout))
        except TimeoutError:
            return False

    def prepare_retrieve(
        self, key: IPCCacheServerKey, instance_id: int, expected_count: int
    ) -> list[torch.Tensor] | None:
        """Prepare and validate SHM views for a retrieve operation.

        Args:
            key: Cache key to retrieve.
            instance_id: Worker instance identifier.
            expected_count: Required number of LMCache chunk views.

        Returns:
            SHM-backed tensors on a hit, or ``None`` on a miss/timeout.

        Raises:
            ValueError: If the server returns a different number of slots.
        """
        future = self.req_client.prepare_retrieve(key, instance_id)
        try:
            response = future.result(timeout=self.mq_timeout)
        except TimeoutError:
            return None
        if not response.success:
            return None
        slots = response.context.get("slots", [])
        if len(slots) != expected_count:
            raise ValueError(
                "SHM retrieve slot count mismatch: "
                f"expected {expected_count}, got {len(slots)}"
            )
        return self._build_slot_tensors(slots) if slots else None

    def commit_retrieve(self, key: IPCCacheServerKey, instance_id: int) -> bool:
        future = self.req_client.commit_retrieve(key, instance_id)
        try:
            return bool(future.result(timeout=self.mq_timeout))
        except TimeoutError:
            return False

    def close(self) -> None:
        with self._guard_cond:
            if self._shm is None or self._release_started:
                return
            self._release_started = True
        # Unpinning and unmapping while a gather/scatter still holds tensor
        # views into the pool is a native crash (use-after-unmap under a
        # copy kernel), so the pool is released only once transfers drain.
        # The wait here is bounded so shutdown cannot hang: past the timeout
        # a background thread waits for the stragglers and releases after
        # them. A transfer that never finishes keeps the pool mapped until
        # the process exits, which beats a crash.
        if self._drain_transfers(timeout=self.drain_timeout_s):
            self._release_shm()
            return
        logger.warning(
            "Deferring release of shm_name=%s until in-flight transfers finish",
            self._shm_name,
        )
        threading.Thread(
            target=self._release_after_transfers,
            name=f"lmcache-shm-release-{self._shm_name}",
            daemon=True,
        ).start()

    def _release_after_transfers(self) -> None:
        self._wait_for_transfers()
        self._release_shm()

    def _release_shm(self) -> None:
        """Unpin and unmap the pool. Call only once no transfer is in flight."""
        self._unpin_shm_buffer()
        if self._scratch_pinned_ptr:
            current_device_spec.unpin_memory(self._scratch_pinned_ptr)
            self._scratch_pinned_ptr = 0
        try:
            if self._scratch_shm is not None:
                self._scratch_buffer = None
                self._scratch_shm.close()
        finally:
            self._scratch_shm = None
            self._scratch_buffer = None
            try:
                if self._shm is not None:
                    self._shm.close()
            finally:
                self._shm = None
                self._shm_buffer = None

    def _pin_shm_buffer(self) -> None:
        """Pin the SHM buffer as page-locked host memory via cudaHostRegister.

        Enables faster async D2H CUDA copies to the SHM region. If pinning is
        not available or fails, logs a warning and continues without pinning.
        """
        if self._shm_buffer is None or not torch_dev.is_available():
            return
        try:
            ptr = ctypes.addressof(ctypes.c_char.from_buffer(self._shm_buffer))
        except Exception as exc:
            logger.warning(
                "Failed to get pointer for shm_name=%s: %r; "
                "D2H copies will be synchronous",
                self._shm_name,
                exc,
            )
            return
        if current_device_spec.pin_memory(ptr, self._pool_size):
            self._pinned = True
            self._pinned_ptr = ptr
            self._pinned_size = self._pool_size
        else:
            logger.warning(
                "pin_memory failed for shm_name=%s ptr=%#x size=%d; "
                "D2H copies will be synchronous",
                self._shm_name,
                ptr,
                self._pool_size,
            )

    def _unpin_shm_buffer(self) -> None:
        """Unpin the SHM buffer if it was previously pinned via cudaHostRegister."""
        if not self._pinned or self._pinned_ptr == 0:
            return
        current_device_spec.unpin_memory(self._pinned_ptr)
        self._pinned = False
        self._pinned_ptr = 0
        self._pinned_size = 0
