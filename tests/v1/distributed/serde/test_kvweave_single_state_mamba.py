# SPDX-License-Identifier: Apache-2.0
"""Single-state Mamba groups (conv_state only), e.g. Qwen4's PLE short conv.

Such a group is carried as ``(conv, empty ssm)``: the ssm sub-state is zero
bytes long. The codec quantizes the conv state alone.
"""

# Standard
from dataclasses import replace

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.group_view import (
    EngineGroupInfo,
    MambaSubStateWireLayout,
    is_single_state_mamba_layout,
)
from lmcache.v1.distributed.serde.kvweave import kvweave_config
from lmcache.v1.distributed.serde.kvweave.kvweave_config import (
    KVWeaveRuntimeConfig,
    MambaCodecOptions,
)
from lmcache.v1.distributed.serde.kvweave.kvweave_serde import (
    KVWeaveCodec,
    MambaChunkSplit,
    kvweave_quant,
    kvweave_quant_xpu,
)

pytestmark = pytest.mark.skipif(
    kvweave_quant is None and kvweave_quant_xpu is None,
    reason="kvweave native extension is not available",
)

# Qwen4 PLE short conv: (state_len, conv_dim) bf16 in a 1088-token block whose
# int8 page view is 144 wide (page padded past the real state bytes).
CONV_SHAPE = (9, 8192)
BLOCK = 1088
PAGE_HIDDEN = 144


def _layout() -> tuple[MambaSubStateWireLayout, MambaSubStateWireLayout]:
    conv_bytes = CONV_SHAPE[0] * CONV_SHAPE[1] * 2
    return (
        MambaSubStateWireLayout(0, conv_bytes, str(torch.bfloat16), CONV_SHAPE),
        MambaSubStateWireLayout(conv_bytes, 0, str(torch.bfloat16), (0,)),
    )


def _options() -> MambaCodecOptions:
    from lmcache.v1.client.transfer_context.kvweave_plan import (
        _single_state_mamba_options,
    )

    info = EngineGroupInfo(
        engine_group_id=3,
        layer_indices=(0,),
        tokens_per_block=BLOCK,
        cache_category="mamba",
        mamba_real_layout=_layout(),
    )
    return _single_state_mamba_options(info, MambaCodecOptions.from_env())


def _raw_page(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    conv = torch.randn(1, 1, *CONV_SHAPE, generator=gen).clamp(-3, 3).to(torch.bfloat16)
    ssm = torch.empty(1, 1, 0, dtype=torch.bfloat16)
    raw = KVWeaveCodec.merge_mamba_chunk(
        MambaChunkSplit(conv, ssm),
        _layout(),
        BLOCK,
        PAGE_HIDDEN,
        raw_shape=torch.Size([1, BLOCK, PAGE_HIDDEN]),
        raw_dtype=torch.int8,
    )
    return raw, conv


def test_single_state_layout_helper():
    assert is_single_state_mamba_layout(_layout())
    conv, ssm = _layout()
    two_state = MambaSubStateWireLayout(ssm.byte_offset, 8, ssm.dtype_str, (2,))
    assert not is_single_state_mamba_layout((conv, two_state))


def test_single_state_options_fit_conv_width():
    options = _options()
    split = options.conv_qkv_split
    assert split.key_dim * 2 + split.value_dim == CONV_SHAPE[1]
    assert options.ssm_quant_enabled is False
    assert options.conv_quant_enabled is True


@pytest.mark.parametrize("method", ["per_channel", "per_token"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "xpu",
            marks=pytest.mark.skipif(
                kvweave_quant_xpu is None
                or not (hasattr(torch, "xpu") and torch.xpu.is_available()),
                reason="XPU not available",
            ),
        ),
    ],
)
def test_single_state_round_trip(device, method):
    options = replace(_options(), conv_scaling_method=method)
    raw, conv = _raw_page()
    codec = KVWeaveCodec({"device": device, "num_threads": 2})
    layout = _layout()

    payload = codec.encode_chunk("mamba", layout, BLOCK, options, raw)
    estimate = KVWeaveCodec.estimate_mamba_serialized_size(
        _layout_desc(raw),
        layout,
        BLOCK,
        options.conv_qkv_split,
        scaling_methods=(options.conv_scaling_method, options.ssm_scaling_method),
        qbits=(options.conv_qbit, options.ssm_qbit),
        quant_enabled=(True, False),
    )
    # The quantized payload fits its reserved slot and beats the raw state.
    assert len(payload) <= estimate
    assert len(payload) < conv.numel() * conv.element_size()

    restored = codec.decode_chunk(
        "mamba", layout, BLOCK, raw.shape, raw.dtype, _as_tensor(payload)
    )
    split = KVWeaveCodec.split_mamba_chunk(restored, layout, BLOCK)
    assert split.ssm.numel() == 0
    got = split.conv.float()
    want = conv.float()
    rel = (got - want).norm() / want.norm()
    assert rel < 0.15, f"relative error too large: {float(rel):.4f}"


def _layout_desc(raw: torch.Tensor):
    from lmcache.v1.distributed.api import MemoryLayoutDesc

    return MemoryLayoutDesc(shapes=[raw.shape], dtypes=[raw.dtype])


def _as_tensor(payload: bytes) -> torch.Tensor:
    return torch.frombuffer(bytearray(payload), dtype=torch.uint8)


def test_plan_quantizes_single_state_group():
    from lmcache.v1.client.transfer_context.kvweave_plan import (
        _decide_group_quantization,
    )

    info = EngineGroupInfo(
        engine_group_id=3,
        layer_indices=(0,),
        tokens_per_block=BLOCK,
        cache_category="mamba",
        mamba_real_layout=_layout(),
    )
    config = replace(KVWeaveRuntimeConfig.from_env(1), enabled=True)
    quantized, desc, options = _decide_group_quantization(
        info,
        torch.Size([1, BLOCK, PAGE_HIDDEN]),
        torch.int8,
        BLOCK,
        None,
        config,
        KVWeaveCodec({"device": "cpu"}),
    )
    assert quantized and desc is not None and options is not None
    assert options.ssm_quant_enabled is False
    assert desc.shapes[0].numel() < BLOCK * PAGE_HIDDEN
    _ = kvweave_config  # keep the import used for patching in future tests
