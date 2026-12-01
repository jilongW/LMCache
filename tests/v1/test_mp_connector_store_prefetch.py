# SPDX-License-Identifier: Apache-2.0
"""bind_connector_metadata announces the step's stores before the forward."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import pytest

pytest.importorskip("vllm", reason="MP connector imports vLLM at module top")

# Third Party
from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorRole,
)

# First Party
from lmcache.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPConnector,
)
from lmcache.integration.vllm.lmcache_mp_metadata import (  # noqa: E402
    LMCacheMPConnectorMetadata,
    LMCacheMPRequestMetadata,
)


def _connector(role: KVConnectorRole) -> tuple[LMCacheMPConnector, MagicMock]:
    connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    connector._role = role
    connector._connector_metadata = None
    adapter = MagicMock()
    connector.worker_adapter = adapter
    return connector, adapter


def _metadata() -> LMCacheMPConnectorMetadata:
    md = LMCacheMPConnectorMetadata()
    for rid, direction in (("s1", "STORE"), ("r1", "RETRIEVE"), ("s2", "STORE")):
        md.add_request_metadata(
            LMCacheMPRequestMetadata(
                request_id=rid,
                direction=direction,  # type: ignore[arg-type]
                op=SimpleNamespace(name=rid),  # type: ignore[arg-type]
                cache_salt=f"salt-{rid}",
            )
        )
    return md


def test_bind_prefetches_only_the_steps_stores() -> None:
    connector, adapter = _connector(KVConnectorRole.WORKER)
    md = _metadata()
    connector.bind_connector_metadata(md)
    assert connector._connector_metadata is md
    adapter.batched_prefetch_store_requests.assert_called_once()
    call = adapter.batched_prefetch_store_requests.call_args
    assert call.args[0] == ["s1", "s2"]
    assert [op.name for op in call.args[1]] == ["s1", "s2"]
    assert call.kwargs["cache_salts"] == ["salt-s1", "salt-s2"]


def test_bind_on_the_scheduler_or_without_stores_prefetches_nothing() -> None:
    connector, adapter = _connector(KVConnectorRole.SCHEDULER)
    connector.bind_connector_metadata(_metadata())
    adapter.batched_prefetch_store_requests.assert_not_called()

    connector, adapter = _connector(KVConnectorRole.WORKER)
    connector.bind_connector_metadata(LMCacheMPConnectorMetadata())
    adapter.batched_prefetch_store_requests.assert_not_called()


def test_prefetch_failure_does_not_break_bind() -> None:
    connector, adapter = _connector(KVConnectorRole.WORKER)
    adapter.batched_prefetch_store_requests.side_effect = RuntimeError("boom")
    md = _metadata()
    connector.bind_connector_metadata(md)  # must not raise
    assert connector._connector_metadata is md
