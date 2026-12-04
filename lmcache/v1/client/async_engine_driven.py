# SPDX-License-Identifier: Apache-2.0
"""Async engine-driven data transfer context for multiprocess worker adapters."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from typing import Any
import contextlib
import os
import threading

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.client.transfer_context.base import (
    ContextClosedError,
    EngineDrivenContext,
    gather_paged_kv_to_cpu,
)
from lmcache.v1.client.transfer_context.inline import EngineDrivenContextInline
from lmcache.v1.client.transfer_context.kvweave_route import StoreRoute
from lmcache.v1.client.worker_transfer import (
    EngineDrivenTransferContext,
    IPCEvent,
    _single_group_block_ids,
)
from lmcache.v1.common.logging import init_logger
from lmcache.v1.transport.futures import MessagingFuture
from lmcache.v1.transport.request_client import RequestClient

logger = init_logger(__name__)

# Number of background threads used to run commit (CPU->server) work for the
# async engine-driven store path. >1 so that a slow gather for one store does
# not block the commit of another store whose gather already finished.
DEFAULT_ENGINE_DRIVEN_COMMIT_WORKERS = 4

# "0" disables the eager store path (see _store_eager_enqueue_ok).
ENV_EAGER_STORE_ENQUEUE = "LMCACHE_MP_ENGINE_DRIVEN_EAGER_ENCODE"


# TODO: async retrieve path TBD, but benefit might be very limited
class AsyncEngineDrivenTransferContext(EngineDrivenTransferContext):
    """Fully async engine-driven data transfer context (store-only async).

    "Store-only async" means ``submit_store`` returns an *unresolved* future
    that resolves only after the deferred gather (GPU->CPU copy) and commit
    (CPU->server) both complete off the forward thread, while
    ``submit_retrieve`` stays synchronous and returns an already-resolved
    future exactly as on the base context.

    Inherits :class:`EngineDrivenTransferContext` and reuses its
    ``register()`` (layout / SHM registration, no stream dependency) and
    ``submit_retrieve()`` (this path does not change retrieve). Only the store
    is made async.

    Store is three-phase, all executed entirely in a background thread:

    1. prepare: call prepare_store() to negotiate buffers with the server
       (the costliest step in inline mode due to the synchronous RPC round-trip).
    2. gather: wait for the forward event on the copy stream, then enqueue
       GPU->CPU copies. When SHM buffers are available, gather writes directly
       into SHM views (matching the synchronous path). Otherwise, gather
       targets pinned staging buffers.
    3. commit: wait for gather completion (via a recorded CUDA event), then
       perform commit_store() and resolve the returned future.

    ``submit_store`` performs only O(1) work on the forward thread (registration
    check and block-id flattening) before submitting all three phases to the
    background ``commit_executor``, so the forward thread is never blocked by
    the RPC round-trip or gather kernel launch latency.

    This class is only instantiated by the factory when the device is
    async-capable, so the constructor creates async resources unconditionally;
    there is no ``self._async_capable`` flag.
    """

    def __init__(
        self,
        instance_id: int,
        req_client: RequestClient,
        commit_workers: int = DEFAULT_ENGINE_DRIVEN_COMMIT_WORKERS,
    ) -> None:
        """Initialize the async context and create its async resources.

        Args:
            instance_id: Worker process instance identifier.
            req_client: Transport client for this worker.
            commit_workers: Number of background threads used to run commit
                (CPU->server) work. >1 so a slow gather for one store does not
                block the commit of another whose gather is already done.
        """
        super().__init__(instance_id, req_client)
        self._commit_workers = max(1, int(commit_workers))
        self._copy_stream: Any = torch_dev.Stream()
        self._commit_executor: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=self._commit_workers,
            thread_name_prefix="lmcache_engine_driven_commit",
        )
        self._inflight_lock = threading.Lock()
        self._inflight_gather_events: set[Any] = set()
        # Tracks gather tasks that have been submitted to _commit_executor but
        # have not yet recorded their CUDA event. flush_inflight_stores waits
        # on all of these before synchronizing _inflight_gather_events, closing
        # the window where preemption could overwrite paged KV blocks before an
        # in-flight gather has had a chance to record its CUDA event.
        self._pending_stores: set[threading.Event] = set()
        # Serializes commit_store calls across worker threads, since the
        # underlying ZMQ socket is not thread-safe and commit_workers defaults
        # to >1.
        self._commit_lock = threading.Lock()
        self._staging_pool: dict[
            tuple[tuple[int, ...], torch.dtype], list[torch.Tensor]
        ] = {}
        self._is_closing = False
        # request_id -> (context, key, block_ids, PREPARE_STORE future) sent by
        # prefetch_store before the forward; consumed by the step's store.
        # Only the forward thread touches it.
        self._early_prepares: dict[
            str, tuple[Any, Any, tuple[tuple[int, ...], ...], Any]
        ] = {}

    def _alloc_pinned_staging(
        self, shape: torch.Size, dtype: torch.dtype, count: int
    ) -> list[torch.Tensor]:
        """Allocate pinned (page-locked) staging tensors for GPU->CPU copies.

        Tensors are reused from the pool when available to avoid repeated
        allocations on the hot path.

        Args:
            shape: Tensor shape to allocate.
            dtype: Tensor dtype to allocate.
            count: Number of tensors needed.

        Returns:
            List of ``count`` pinned CPU tensors.
        """
        key = (tuple(shape), dtype)
        with self._inflight_lock:
            pooled = self._staging_pool.setdefault(key, [])
            staged = [pooled.pop() for _ in range(min(len(pooled), count))]
        if len(staged) == count:
            return staged

        missing = count - len(staged)
        for _ in range(missing):
            try:
                staged.append(
                    torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
                )
            except RuntimeError:
                # Graceful fallback for CPU-only / pin-memory-disabled setups.
                logger.warning(
                    "Falling back to non-pinned CPU staging buffer "
                    "(shape=%s, dtype=%s)",
                    tuple(shape),
                    dtype,
                )
                staged.append(torch.empty(shape, dtype=dtype, device="cpu"))
        return staged

    def _raw_staging_alloc(self):
        """Raw gather targets fall back to the reusable pinned staging pool."""
        return self._alloc_pinned_staging

    def _release_raw_staging(self, tensors: list[torch.Tensor]) -> None:
        self._release_staging(tensors)

    def _release_staging(self, chunks: list[torch.Tensor]) -> None:
        """Return staging tensors to the pool for reuse.

        Args:
            chunks: Tensors previously obtained from :meth:`_alloc_pinned_staging`.
        """
        if not chunks:
            return
        key = (tuple(chunks[0].shape), chunks[0].dtype)
        with self._inflight_lock:
            self._staging_pool.setdefault(key, []).extend(chunks)

    def create_recorded_event(self) -> IPCEvent:
        """Create a local event that orders compute before the copy stream.

        Returns:
            A local device event recorded on the current stream. The event is
            never exported across processes.

        Raises:
            RuntimeError: If :meth:`register` has not completed.
        """
        self._context_for_transfer("creating transfer events")
        event = torch_dev.Event()
        event.record(torch_dev.current_stream())
        return event

    def submit_store(
        self,
        _request_id: str,
        key: Any,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        _event: IPCEvent | None,
        blocks_in_chunk: int,
    ) -> MessagingFuture:
        """Three-phase async store (prepare, gather and commit all in background).

        Performs only O(1) work on the forward thread (registration check and
        block-id flattening), then submits all three phases — prepare_store,
        gather (GPU->CPU), and commit — to the background ``commit_executor``.
        Returns an unresolved future that resolves only after all three phases
        complete.

        Args:
            _request_id: External request identifier (used for logging).
            key: LMCache key object for the store range.
            kv_caches: Worker KV cache tensors keyed by layer name.
            block_ids: Engine block IDs to store, indexed by LMCache KV group id.
            _event: Synchronization event; ``wait()`` is called in background.
            blocks_in_chunk: Number of engine blocks per LMCache chunk.

        Returns:
            An unresolved :class:`MessagingFuture` that resolves to ``True``
            on success, ``False`` on failure.

        Raises:
            RuntimeError: If register() was not called first.
        """
        engine_driven_context = self._context_for_transfer("submit_store()")
        completion: MessagingFuture[bool] = MessagingFuture()
        if engine_driven_context is None:
            # Context was shut down; the store is simply lost.
            completion.set_result(False)
            return completion
        if _event is None:
            raise RuntimeError(
                "Async engine-driven transfer requires a local ordering event."
            )
        if self._group_states:
            return self._submit_store_multigroup_async(
                engine_driven_context, _request_id, key, kv_caches, block_ids, _event
            )
        commit_executor = self._commit_executor

        # Signals when this task has recorded its CUDA event (or exited early),
        # allowing flush_inflight_stores to safely proceed.
        gather_launched = threading.Event()
        try:
            with self._inflight_lock:
                if self._is_closing:
                    completion.set_result(False)
                    return completion
                self._pending_stores.add(gather_launched)

            full_block_ids = _single_group_block_ids(block_ids)

            def _prepare_gather_and_commit() -> None:
                gather_done: Any | None = None
                ok = False
                # Whether we gathered directly into SHM views (True) or into
                # pinned staging buffers that need to be released later (False).
                used_shm_direct = False
                staged_chunks: list[torch.Tensor] = []
                try:
                    # The whole prepare/gather/commit sequence dereferences
                    # context-owned SHM views; the guard keeps a concurrent
                    # context swap or shutdown from unmapping them mid-copy.
                    with engine_driven_context.transfer_guard():
                        # --- Phase 1: prepare_store ---
                        # In inline mode this is the costliest step (sync RPC
                        # round-trip). Running it here keeps the forward
                        # thread free.
                        result = engine_driven_context.prepare_store(
                            key, self._instance_id
                        )
                        out_buffers, chunk_indices = (
                            result if result is not None else (None, None)
                        )

                        if chunk_indices is not None and len(chunk_indices) == 0:
                            # All chunks are already in cache: no gather, no commit.
                            ok = True
                            return

                        num_chunks = (
                            len(chunk_indices)
                            if chunk_indices is not None
                            else len(full_block_ids) // blocks_in_chunk
                        )

                        # Determine gather target:
                        # - SHM path (out_buffers available): gather into SHM views
                        # - Inline path (no out_buffers): gather into pinned staging
                        if out_buffers is not None:
                            gather_target = out_buffers
                            used_shm_direct = True
                        else:
                            layout_desc = engine_driven_context.layout_desc
                            if not layout_desc.shapes:
                                raise RuntimeError(
                                    "engine-driven layout_desc.shapes is empty"
                                )
                            if not layout_desc.dtypes:
                                raise RuntimeError(
                                    "engine-driven layout_desc.dtypes is empty"
                                )
                            staged_chunks = self._alloc_pinned_staging(
                                layout_desc.shapes[0],
                                layout_desc.dtypes[0],
                                num_chunks,
                            )
                            gather_target = staged_chunks

                        # --- Phase 2: gather (GPU->CPU copy on copy stream) ---
                        with (
                            torch.inference_mode(),
                            torch_dev.stream(self._copy_stream),
                        ):
                            _event.wait(stream=self._copy_stream)

                            gather_paged_kv_to_cpu(
                                kv_caches,
                                full_block_ids,
                                blocks_in_chunk,
                                layout_hints=self._layout_hints,
                                engine_kv_format=self._engine_kv_format,
                                out=gather_target,
                                chunk_indices=chunk_indices,
                                engine_type=self._engine_type,
                            )

                            gather_done = torch_dev.Event()
                            gather_done.record(self._copy_stream)

                        with self._inflight_lock:
                            if gather_done is not None:
                                self._inflight_gather_events.add(gather_done)
                            self._pending_stores.discard(gather_launched)
                        gather_launched.set()

                        if gather_done is not None:
                            gather_done.synchronize()

                        # --- Phase 3: commit ---
                        with self._commit_lock:
                            ok = engine_driven_context.commit_store(
                                key, self._instance_id, gather_target
                            )

                    if not ok:
                        logger.error(
                            "Async engine-driven commit_store failed for request_id=%s",
                            _request_id,
                        )
                except ContextClosedError:
                    # Context is being swapped/shut down; the store is simply
                    # lost (same contract as a store against an unhealthy
                    # server).
                    logger.info(
                        "Store for request_id=%s dropped: transfer context closing",
                        _request_id,
                    )
                    ok = False
                except Exception:
                    logger.exception(
                        "Async engine-driven store failed for request_id=%s",
                        _request_id,
                    )
                    ok = False
                finally:
                    if not used_shm_direct:
                        self._release_staging(staged_chunks)
                    with self._inflight_lock:
                        if gather_done is not None:
                            self._inflight_gather_events.discard(gather_done)
                        self._pending_stores.discard(gather_launched)
                    gather_launched.set()
                    completion.set_result(ok)

            # Submitting the task is the ownership-transfer point: once it
            # succeeds, the closure is solely responsible for releasing staging
            # buffers and resolving the future. The except below therefore only
            # handles failures that occur *before* this submit.
            commit_executor.submit(_prepare_gather_and_commit)
        except Exception:
            logger.exception("Failed to submit async engine-driven store")
            with self._inflight_lock:
                self._pending_stores.discard(gather_launched)
            gather_launched.set()
            completion.set_result(False)
            return completion

        return completion

    def _submit_store_multigroup_async(
        self,
        engine_driven_context: EngineDrivenContext,
        request_id: str,
        key: Any,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
        event: IPCEvent,
    ) -> MessagingFuture:
        """Multi-group store with the single-group path's three async phases.

        Prepare (SHM slots, or pinned staging for inline), gather (every
        group's copies on the copy stream after the forward event, recorded as
        one completion event) and commit (serialized with other commits) all
        run on the background ``commit_executor``. The forward thread only
        validates the block-id lists. In-flight tracking matches the
        single-group path, so preemption and shutdown wait for the gather.

        Args:
            engine_driven_context: The context this store was admitted against.
            request_id: External request identifier (used for logging).
            key: LMCache key object for the store range.
            kv_caches: Worker KV cache tensors keyed by layer name.
            block_ids: Engine block IDs to store, one list per LMCache group.
            event: Local event ordering the forward pass before the copies.

        Returns:
            An unresolved :class:`MessagingFuture` that resolves to ``True``
            on success, ``False`` on failure.
        """
        self._check_group_block_ids(block_ids)
        if self._store_eager_enqueue_ok(engine_driven_context):
            return self._submit_store_multigroup_eager(
                engine_driven_context, request_id, key, kv_caches, block_ids
            )
        completion: MessagingFuture[bool] = MessagingFuture()
        commit_executor = self._commit_executor
        inline = isinstance(engine_driven_context, EngineDrivenContextInline)
        group_block_ids = [list(ids) for ids in block_ids]

        gather_launched = threading.Event()
        try:
            with self._inflight_lock:
                if self._is_closing:
                    completion.set_result(False)
                    return completion
                self._pending_stores.add(gather_launched)

            def _prepare_gather_and_commit() -> None:
                gather_done: Any | None = None
                ok = False
                staged: list[list[torch.Tensor]] = []
                plans: Any = None
                try:
                    # Same guard as the single-group path: the prepared slots are
                    # views into context-owned SHM.
                    with engine_driven_context.transfer_guard():
                        # --- Phase 1: prepare (slots or pinned staging) ---
                        plans = self._prepare_multigroup_store(
                            engine_driven_context,
                            key,
                            group_block_ids,
                            alloc=self._alloc_pinned_staging if inline else None,
                        )
                        if plans is None:
                            return
                        if inline:
                            # A quantized group's slots are its encoded payload,
                            # sent once and dropped; only raw gather targets are
                            # recycled into the staging pool.
                            staged = [
                                plan.out
                                for plan in plans
                                if plan.out
                                and not self._group_states[plan.gid].quantized
                            ]
                        if not plans:
                            # Every chunk already cached or all-null: nothing to do.
                            ok = True
                            return

                        # --- Phase 2: gather every group on the copy stream ---
                        with (
                            torch.inference_mode(),
                            torch_dev.stream(self._copy_stream),
                        ):
                            event.wait(stream=self._copy_stream)
                            gathered = self._gather_multigroup(
                                plans, kv_caches, group_block_ids
                            )
                            gather_done = torch_dev.Event()
                            gather_done.record(self._copy_stream)

                        with self._inflight_lock:
                            self._inflight_gather_events.add(gather_done)
                            self._pending_stores.discard(gather_launched)
                        gather_launched.set()
                        gather_done.synchronize()

                        # --- Phase 3: commit ---
                        with self._commit_lock:
                            ok = self._commit_multigroup(
                                engine_driven_context, key, plans, gathered
                            )
                    if not ok:
                        logger.error(
                            "Async engine-driven multi-group commit_store failed "
                            "for request_id=%s",
                            request_id,
                        )
                except ContextClosedError:
                    logger.info(
                        "Multi-group store for request_id=%s dropped: transfer "
                        "context closing",
                        request_id,
                    )
                    ok = False
                except Exception:
                    logger.exception(
                        "Async engine-driven multi-group store failed for "
                        "request_id=%s",
                        request_id,
                    )
                    ok = False
                finally:
                    for chunks in staged:
                        self._release_staging(chunks)
                    # Raw staging is normally released by the commit. If the store
                    # failed before that, the gather may still be writing into
                    # it, so wait for it before handing the memory back.
                    if gather_done is not None:
                        try:
                            gather_done.synchronize()
                        except Exception:
                            logger.exception("Failed to wait for the gather event")
                    self._release_plans(plans)
                    with self._inflight_lock:
                        if gather_done is not None:
                            self._inflight_gather_events.discard(gather_done)
                        self._pending_stores.discard(gather_launched)
                    gather_launched.set()
                    completion.set_result(ok)

            # Ownership transfers to the closure once submitted (see submit_store).
            commit_executor.submit(_prepare_gather_and_commit)
        except Exception:
            logger.exception("Failed to submit async engine-driven multi-group store")
            with self._inflight_lock:
                self._pending_stores.discard(gather_launched)
            gather_launched.set()
            completion.set_result(False)
            return completion

        return completion

    def prefetch_store(
        self, request_id: str, key: Any, block_ids: list[list[int]]
    ) -> None:
        """Send this step's PREPARE_STORE before the forward (eager path only).

        The eager store needs its SHM slots before it can enqueue the encode,
        so without this the forward thread waits for one PREPARE_STORE round
        trip (~2 ms) after every forward. Sent here, the reply arrives while
        the forward runs. The server reserves the slots a forward earlier;
        nothing else changes (dedup against L1, skipped all-null chunks).

        A reservation is released only by its commit, so a prefetch the step's
        store does not consume stays reserved -- the same as a store that fails
        after its prepare -- and is logged.
        """
        engine_driven_context = self._engine_driven_context
        if (
            engine_driven_context is None
            or self._is_closing
            or not self._group_states
            or not self._store_eager_enqueue_ok(engine_driven_context)
        ):
            return
        try:
            self._check_group_block_ids(block_ids)
            snapshot = tuple(tuple(ids) for ids in block_ids)
            stale = self._early_prepares.pop(request_id, None)
            if stale is not None:
                logger.warning(
                    "Prefetched PREPARE_STORE for request_id=%s was never "
                    "consumed; its reservation stays until the instance "
                    "unregisters",
                    request_id,
                )
            future = self._send_multigroup_prepare(
                engine_driven_context, key, [list(ids) for ids in block_ids]
            )
            self._early_prepares[request_id] = (
                engine_driven_context,
                key,
                snapshot,
                future,
            )
        except Exception:
            # The store then prepares synchronously as before.
            logger.exception(
                "Failed to prefetch PREPARE_STORE for request_id=%s", request_id
            )

    def _take_early_prepare(
        self,
        engine_driven_context: EngineDrivenContext,
        request_id: str,
        key: Any,
        block_ids: list[list[int]],
    ) -> Any:
        """Pop the prefetched PREPARE_STORE future for this exact store, if any.

        It must have been sent on the same transfer context (a re-registration
        swaps it) for the same key and block ids.
        """
        entry = self._early_prepares.pop(request_id, None)
        if entry is None:
            return None
        early_ctx, early_key, early_ids, future = entry
        if (
            early_ctx is engine_driven_context
            and early_key == key
            and early_ids == tuple(tuple(ids) for ids in block_ids)
        ):
            return future
        logger.warning(
            "Prefetched PREPARE_STORE for request_id=%s does not match its "
            "store (context, key or block ids changed); preparing again. The prefetched "
            "reservation stays until the instance unregisters",
            request_id,
        )
        return None

    def _store_eager_enqueue_ok(
        self, engine_driven_context: EngineDrivenContext
    ) -> bool:
        """Whether a multi-group store can take the eager-enqueue path.

        That needs the SHM transport (the encode writes into the reserved slots)
        and every group quantized in place from paged KV by encoders that can
        enqueue without waiting. ``LMCACHE_MP_ENGINE_DRIVEN_EAGER_ENCODE=0``
        turns it off.
        """
        if os.environ.get(ENV_EAGER_STORE_ENQUEUE, "1").strip() == "0":
            return False
        codec = self._kvweave_codec
        if (
            codec is None
            or isinstance(engine_driven_context, EngineDrivenContextInline)
            or not self._group_states
        ):
            return False
        for state in self._group_states:
            if not state.quantized or state.store_route is not StoreRoute.PAGED:
                return False
            mamba_options = state.plan.mamba_options if state.plan is not None else None
            if not codec.supports_nonblocking_paged_encode(mamba_options):
                return False
        return True

    def _submit_store_multigroup_eager(
        self,
        engine_driven_context: EngineDrivenContext,
        request_id: str,
        key: Any,
        kv_caches: dict[str, torch.Tensor],
        block_ids: list[list[int]],
    ) -> MessagingFuture:
        """Multi-group store whose encode is enqueued right behind the forward.

        The async path otherwise launches the encode from a background thread on
        the copy stream, where (on an iGPU that does not overlap the two queues)
        it waits behind whatever forward work the engine has queued meanwhile --
        about one step, ~0.5-1 s per store, during which the request's blocks
        stay pinned. Here the forward thread reserves the SHM slots (one prepare
        RPC) and enqueues every group's quantize kernels and device-to-host
        copies on the current stream, so they run straight after the forward
        that produced the KV and need no wait on its event (the stream is in
        order). Only the event wait and the commit run in the background. The
        GPU work is the same as on the other path; it just is not delayed.

        Args:
            engine_driven_context: The SHM context this store was admitted against.
            request_id: External request identifier (used for logging).
            key: LMCache key object for the store range.
            kv_caches: Worker KV cache tensors keyed by layer name.
            block_ids: Engine block IDs to store, one list per LMCache group.

        Returns:
            A :class:`MessagingFuture` resolving to ``True`` on success.
        """
        completion: MessagingFuture[bool] = MessagingFuture()
        with self._inflight_lock:
            if self._is_closing:
                completion.set_result(False)
                return completion
        # The slots are written by the device after this call returns, so the
        # context must stay open (SHM mapped) until the background commit has
        # waited for them; the guard is released there.
        guard = contextlib.ExitStack()
        plans: Any = None
        encode_done: Any | None = None
        prepared = self._take_early_prepare(
            engine_driven_context, request_id, key, block_ids
        )
        try:
            guard.enter_context(engine_driven_context.transfer_guard())
            plans = self._prepare_multigroup_store(
                engine_driven_context,
                key,
                [list(ids) for ids in block_ids],
                prepared=prepared,
            )
            if not plans:
                # None: malformed SHM response; []: every chunk already cached
                # or all-null.
                guard.close()
                completion.set_result(plans is not None)
                return completion
            stream = torch_dev.current_stream()
            with torch.inference_mode():
                for plan in plans:
                    self._encode_paged_group(
                        plan, kv_caches, block_ids[plan.gid], nonblocking=True
                    )
            encode_done = torch_dev.Event()
            encode_done.record(stream)
            with self._inflight_lock:
                self._inflight_gather_events.add(encode_done)
        except ContextClosedError:
            logger.info(
                "Multi-group store for request_id=%s dropped: transfer context closing",
                request_id,
            )
            guard.close()
            completion.set_result(False)
            return completion
        except Exception:
            logger.exception(
                "Eager engine-driven multi-group store failed for request_id=%s",
                request_id,
            )
            # Part of the encode may be in flight into the reserved slots: let it
            # land before the guard lets the SHM go.
            try:
                torch_dev.current_stream().synchronize()
            finally:
                guard.close()
            completion.set_result(False)
            return completion

        def _wait_and_commit() -> None:
            ok = False
            try:
                encode_done.synchronize()
                with self._commit_lock:
                    ok = self._commit_multigroup(
                        engine_driven_context, key, plans, [[] for _ in plans]
                    )
                if not ok:
                    logger.error(
                        "Eager engine-driven multi-group commit_store failed for "
                        "request_id=%s",
                        request_id,
                    )
            except ContextClosedError:
                ok = False
            except Exception:
                logger.exception(
                    "Eager engine-driven multi-group commit failed for request_id=%s",
                    request_id,
                )
                ok = False
            finally:
                try:
                    encode_done.synchronize()
                except Exception:
                    logger.exception("Failed to wait for the encode event")
                self._release_plans(plans)
                with self._inflight_lock:
                    self._inflight_gather_events.discard(encode_done)
                guard.close()
                completion.set_result(ok)

        try:
            self._commit_executor.submit(_wait_and_commit)
        except Exception:
            # Executor shut down: finish here rather than leak the slots/guard.
            logger.exception("Failed to submit the eager store commit")
            _wait_and_commit()
        return completion

    def flush_inflight_stores(self) -> None:
        """Synchronize all in-flight gather (GPU->CPU) events.

        Called at preemption/eviction time so that vLLM cannot overwrite
        paged KV blocks before a deferred gather has finished reading them.

        Waits for all submitted-but-not-yet-launched stores to record their
        CUDA events before synchronizing those events, preventing a race where
        ``flush_inflight_stores`` returns before a background gather has
        started.
        """
        with self._inflight_lock:
            pending = list(self._pending_stores)
        for ev in pending:
            ev.wait()
        self._sync_gather_events(suppress_errors=False)

    def close(self) -> None:
        """Drain in-flight gather/commit work before closing the base context."""
        with self._inflight_lock:
            self._is_closing = True
            pending = list(self._pending_stores)
        for ev in pending:
            ev.wait()
        self._sync_gather_events(suppress_errors=True)
        self._commit_executor.shutdown(wait=True, cancel_futures=False)
        super().close()

    def _sync_gather_events(self, suppress_errors: bool = False) -> None:
        """Synchronize all in-flight gather (GPU->CPU) events.

        Args:
            suppress_errors: If True, log exceptions instead of propagating.
        """
        with self._inflight_lock:
            gather_events = list(self._inflight_gather_events)
        for event in gather_events:
            try:
                event.synchronize()
            except Exception:
                if not suppress_errors:
                    raise
                logger.exception("Failed while draining gather events")
