# SPDX-License-Identifier: Apache-2.0

"""kvbundle (calibrated D&P tables, ``LMCACHE_MP_KVWEAVE_PRECOND_PATH``) in the KVWeave attention codec."""

import json
import struct

import numpy as np
import pytest
import torch

from lmcache.v1.client.transfer_context.kvweave_plan import (
    GroupTransferPlan,
    attention_layer_ids,
)
from lmcache.v1.distributed.serde.kvweave.kvweave_config import (
    AttentionPlaneLayout,
    KVWeaveRuntimeConfig,
)
from lmcache.v1.distributed.serde.kvweave.kvweave_serde import _KVWeaveCodec

try:
    from kvweave.kvbundle import BundleError
except ImportError:  # pragma: no cover
    BundleError = None

pytestmark = pytest.mark.skipif(
    BundleError is None, reason="kvweave.kvbundle is not installed"
)

LAYERS, HEADS, HEAD_DIM = 4, 2, 32
HIDDEN = HEADS * 2 * HEAD_DIM
TOKENS = 16
LAYER_IDS = (1, 3)  # a hybrid model hands the codec only its attention layers


def _write_bundle(
    path, layout, block=None, model="Qwen/Qwen3-4B", revision=None, seed=0
):
    """A synthetic kvbundle v1 file (BUNDLE_FORMAT.md) with random signs/perm for sites k_post_rope and v."""
    rng = np.random.default_rng(seed)
    width = HEAD_DIM if layout == "per_head" else HEADS * HEAD_DIM
    block = block or (HEAD_DIM if layout == "per_head" else HEADS * HEAD_DIM)
    shape = (LAYERS, HEADS, width) if layout == "per_head" else (LAYERS, width)
    tensors = {}
    for site in ("k_post_rope", "v"):
        signs = rng.choice([-1, 1], size=shape).astype("<i1")
        perm = (
            np.stack([rng.permutation(width) for _ in range(int(np.prod(shape[:-1])))])
            .reshape(shape)
            .astype("<i2")
        )
        tensors[f"{site}.signs"] = signs
        tensors[f"{site}.perm"] = perm
    meta = {
        "head_dim": HEAD_DIM,
        "num_layers": LAYERS,
        "num_kv_heads": HEADS,
        "full_dim": HEADS * HEAD_DIM,
        "model": model,
        "model_revision": revision,
        "kind": "random",
        "sites": {
            s: {"layout": layout, "hadamard_block": block} for s in ("k_post_rope", "v")
        },
    }
    header, blob, offset = {}, b"", 0
    for name, arr in tensors.items():
        raw = arr.tobytes()
        header[name] = {
            "dtype": "I8" if arr.dtype == np.int8 else "I16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blob += raw
        offset += len(raw)
    header["__metadata__"] = {
        "format": "kvbundle",
        "format_version": "1",
        "kvbundle_meta": json.dumps(meta),
    }
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + blob)
    return str(path)


def _codec(bundle=None, **kwargs):
    settings = {
        "quantize": True,
        "qbit": 4,
        "scaling_method": "per_token",
        "rh": True,
        "asym": True,
        "precond": True,
        "block_size": TOKENS,
        "num_kv_heads": HEADS,
        "head_dim": HEAD_DIM,
        "model_name": "/models/Qwen3-4B",
        "precond_path": bundle,
    }
    settings.update(kwargs)
    return _KVWeaveCodec(settings)


def _payload(codec, source, ids=LAYER_IDS):
    out = codec.encode_chunk(
        "attention",
        None,
        TOKENS,
        None,
        source,
        AttentionPlaneLayout.FUSED_KV,
        None,
        ids,
    )
    return torch.frombuffer(bytearray(out), dtype=torch.uint8)


def _decode(codec, payload, shape, ids=LAYER_IDS):
    return codec.decode_chunk(
        "attention",
        None,
        TOKENS,
        shape,
        torch.float16,
        payload,
        AttentionPlaneLayout.FUSED_KV,
        None,
        ids,
    )


def _source(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(len(LAYER_IDS), TOKENS, HIDDEN, generator=g) * 0.5).to(
        torch.float16
    )


@pytest.mark.parametrize("layout", ["per_head", "per_layer"])
@pytest.mark.parametrize("scaling", ["per_token", "per_channel"])
def test_bundle_round_trip(tmp_path, layout, scaling):
    path = _write_bundle(
        tmp_path / "b.safetensors",
        layout,
        block=HEAD_DIM if layout == "per_layer" else None,
    )
    codec = _codec(path, scaling_method=scaling)
    source = _source()
    payload = _payload(codec, source)
    parsed = codec._read_fused_header(payload)
    assert parsed["bundle"] and parsed["precond"] and parsed["rh"]
    restored = _decode(codec, payload, source.shape)
    assert torch.isfinite(restored).all()
    err = (restored.float() - source.float()).pow(2).sum() / source.float().pow(2).sum()
    assert err < 0.05  # 4-bit


def test_bundle_matches_unrotated_reference(tmp_path):
    """The bundle codec's rotation is the bundle's: rotating with torch and quantizing plainly gives the same result."""
    path = _write_bundle(tmp_path / "b.safetensors", "per_head")
    codec = _codec(path)
    plain = _codec(None, rh=False, precond=False)
    source = _source(1)
    got = _decode(codec, _payload(codec, source), source.shape)
    tables = codec.bundle_tables_for(LAYER_IDS)
    signs = tables.signs.reshape(len(LAYER_IDS), HEADS, 2, HEAD_DIM)
    perm = tables.perm.reshape(len(LAYER_IDS), HEADS, 2, HEAD_DIM).long()
    x = source.float().reshape(len(LAYER_IDS), TOKENS, HEADS, 2, HEAD_DIM)
    z = torch.gather(x, -1, perm[:, None].expand_as(x)) * signs[:, None]
    n = HEAD_DIM
    had = torch.ones(1, 1)
    while had.shape[0] < n:
        had = torch.cat([torch.cat([had, had], 1), torch.cat([had, -had], 1)], 0)
    y = (z @ (had / n**0.5)).to(torch.float16)
    yq = (
        _decode(plain, _payload(plain, y.reshape(source.shape)), source.shape)
        .float()
        .reshape(x.shape)
    )
    back = (yq @ (had / n**0.5)) * signs[:, None]
    ref = torch.zeros_like(back).scatter_(-1, perm[:, None].expand_as(back), back)
    assert (got.float().reshape(x.shape) - ref).abs().max() < 0.05


def test_bundle_payload_needs_a_bundle_and_layer_ids(tmp_path):
    path = _write_bundle(tmp_path / "b.safetensors", "per_head")
    codec = _codec(path)
    source = _source()
    payload = _payload(codec, source)
    with pytest.raises(ValueError, match="layer ids"):
        _decode(codec, payload, source.shape, ids=None)
    with pytest.raises(ValueError, match="layer ids"):
        _decode(codec, payload, source.shape, ids=(1,))
    with pytest.raises(ValueError, match="PRECOND_PATH"):
        _decode(_codec(None), payload, source.shape)


def test_without_a_bundle_nothing_changes(tmp_path):
    path = _write_bundle(tmp_path / "b.safetensors", "per_head")
    plain = _codec(None)
    source = _source()
    payload = _payload(plain, source, ids=None)
    assert not plain._read_fused_header(payload)["bundle"]
    # A payload written without the bundle still decodes with the seeded table on a bundle-enabled codec.
    restored = _decode(_codec(path), payload, source.shape)
    assert torch.equal(restored, _decode(plain, payload, source.shape, ids=None))


def test_bundle_rejects_other_models_and_bad_setups(tmp_path):
    good = _write_bundle(tmp_path / "good.safetensors", "per_head")
    _codec(good, model_name="Qwen3-4B")
    with pytest.raises(BundleError):
        _codec(good, model_name="Qwen3.5-9B")
    with pytest.raises(BundleError):
        _codec(good, num_kv_heads=4)
    with pytest.raises(BundleError):
        _codec(good, head_dim=64)
    revised = _write_bundle(tmp_path / "rev.safetensors", "per_head", revision="a" * 40)
    _codec(revised, model_revision="a" * 40)
    with pytest.raises(BundleError):
        _codec(revised, model_revision="b" * 40)
    with pytest.raises(ValueError, match="rh and precond"):
        _codec(good, rh=False)
    with pytest.raises(ValueError, match="scaling"):
        _codec(good, scaling_method="per_tensor")
    codec = _codec(good)
    with pytest.raises(ValueError):
        codec.bundle_tables_for((1, LAYERS))  # outside the bundle's layers


def test_per_layer_bundle_needs_all_kv_heads(tmp_path):
    path = _write_bundle(tmp_path / "pl.safetensors", "per_layer")
    with pytest.raises(BundleError):
        _codec(path, num_kv_heads=1)


def test_attention_layer_ids_from_names():
    assert attention_layer_ids(
        {
            "model.layers.3.self_attn.attn": None,
            "model.language_model.layers.11.self_attn.attn": None,
        }
    ) == (3, 11)
    with pytest.raises(ValueError, match="decoder layer index"):
        attention_layer_ids({"attn_0": None})


def test_plan_passes_layer_ids_only_with_a_bundle():
    plan = GroupTransferPlan(
        group_info=None,
        layer_indices=frozenset(),
        blocks_per_chunk=1,
        chunk_shape=torch.Size([1]),
        engine_kv_format=None,
    )
    assert plan.codec_layer_kwargs() == {}
    plan = GroupTransferPlan(
        group_info=None,
        layer_indices=frozenset(),
        blocks_per_chunk=1,
        chunk_shape=torch.Size([1]),
        engine_kv_format=None,
        attention_layer_ids=(3, 7),
    )
    assert plan.codec_layer_kwargs() == {"attention_layer_ids": (3, 7)}


def test_env_selects_the_bundle(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "LMCACHE_MP_L1_KVWEAVE_QUANT", "false"
    )  # a bundle with quantization on also needs the model config
    monkeypatch.delenv("LMCACHE_MP_KVWEAVE_PRECOND_PATH", raising=False)
    assert (
        KVWeaveRuntimeConfig.from_env(1).attention_codec_kwargs["precond_path"] is None
    )
    monkeypatch.setenv(
        "LMCACHE_MP_KVWEAVE_PRECOND_PATH", str(tmp_path / "x.safetensors")
    )
    assert KVWeaveRuntimeConfig.from_env(1).attention_codec_kwargs[
        "precond_path"
    ] == str(tmp_path / "x.safetensors")


def test_model_revision_from_snapshot_path(monkeypatch, tmp_path):
    snap = tmp_path / "models--org--m" / "snapshots" / ("c" * 40)
    snap.mkdir(parents=True)
    monkeypatch.setenv("MODEL_PATH", str(snap.parent))
    monkeypatch.setenv("MODEL", "c" * 40)
    assert (
        KVWeaveRuntimeConfig.from_env(1).attention_codec_kwargs["model_revision"]
        == "c" * 40
    )
    monkeypatch.setenv("MODEL", "other")
    assert (
        KVWeaveRuntimeConfig.from_env(1).attention_codec_kwargs["model_revision"]
        is None
    )


@pytest.mark.parametrize("layout", ["per_head", "per_layer"])
@pytest.mark.parametrize("scaling", ["per_token", "per_channel"])
def test_split_kv_planes_use_the_bundle_too(tmp_path, layout, scaling):
    """Split K/V attention ([2, L, T, H]) is re-laid out as fused K|V heads, encoded with the bundle, and restored."""
    path = _write_bundle(tmp_path / "b.safetensors", layout)
    codec = _codec(path, scaling_method=scaling)
    g = torch.Generator().manual_seed(5)
    source = (
        torch.randn(2, len(LAYER_IDS), TOKENS, HEADS * HEAD_DIM, generator=g) * 0.5
    ).to(torch.float16)
    payload = _payload_split(codec, source)
    assert codec._read_fused_header(payload)["bundle"]
    restored = torch.empty_like(source)
    codec.decode_chunk(
        "attention",
        None,
        TOKENS,
        source.shape,
        source.dtype,
        payload,
        None,
        restored,
        LAYER_IDS,
    )
    assert (restored.float() - source.float()).pow(2).sum() / source.float().pow(
        2
    ).sum() < 0.05
    # the same K/V data as a fused chunk lands on the same payload
    fused = codec._split_to_fused(source)
    assert torch.equal(codec._fused_to_split(fused), source)
    assert bytes(payload.numpy()) == bytes(
        codec.serialize_fused_tensor(fused, attention_layer_ids=LAYER_IDS)
    )
    # a 3-D [T, 2, H] chunk of one layer
    one = source[:, :1]
    restored3 = torch.empty(TOKENS, 2, HEADS * HEAD_DIM, dtype=torch.float16)
    payload3 = torch.frombuffer(
        bytearray(
            codec.encode_chunk(
                "attention",
                None,
                TOKENS,
                None,
                one.permute(2, 0, 1, 3).squeeze(2),
                None,
                None,
                LAYER_IDS[:1],
            )
        ),
        dtype=torch.uint8,
    )
    codec.decode_chunk(
        "attention",
        None,
        TOKENS,
        restored3.shape,
        restored3.dtype,
        payload3,
        None,
        restored3,
        LAYER_IDS[:1],
    )
    assert (restored3.float() - one.permute(2, 0, 1, 3).squeeze(2).float()).pow(
        2
    ).sum() / one.float().pow(2).sum() < 0.05
    # without ids the bundle path says so
    with pytest.raises(ValueError, match="layer ids"):
        codec.encode_chunk("attention", None, TOKENS, None, source, None)
    # the estimate covers the payload
    from lmcache.v1.distributed.api import MemoryLayoutDesc

    assert (
        codec.estimate_serialized_size(
            MemoryLayoutDesc(shapes=[source.shape], dtypes=[source.dtype])
        )
        >= payload.numel()
    )


def _payload_split(codec, source):
    return torch.frombuffer(
        bytearray(
            codec.encode_chunk(
                "attention", None, TOKENS, None, source, None, None, LAYER_IDS
            )
        ),
        dtype=torch.uint8,
    )


def test_bundle_needs_the_model_geometry(monkeypatch, tmp_path):
    """Without MODEL_PATH/MODEL the Qwen3.5 defaults would be taken for the model; a bundle refuses that."""
    monkeypatch.setenv("LMCACHE_MP_L1_KVWEAVE_QUANT", "true")
    monkeypatch.setenv(
        "LMCACHE_MP_KVWEAVE_PRECOND_PATH", str(tmp_path / "x.safetensors")
    )
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.delenv("MODEL", raising=False)
    with pytest.raises(ValueError, match="MODEL_PATH"):
        KVWeaveRuntimeConfig.from_env(1)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path))
    monkeypatch.setenv("MODEL", "missing")
    with pytest.raises(ValueError, match="config.json|model config"):
        KVWeaveRuntimeConfig.from_env(1)
    model = tmp_path / "Qwen3-4B"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"head_dim": 128, "num_key_value_heads": 8})
    )
    monkeypatch.setenv("MODEL", "Qwen3-4B")
    kwargs = KVWeaveRuntimeConfig.from_env(1).attention_codec_kwargs
    assert (kwargs["head_dim"], kwargs["num_kv_heads"]) == (128, 8)
    # quantization off: nothing to check, the old defaults rule
    monkeypatch.setenv("LMCACHE_MP_L1_KVWEAVE_QUANT", "false")
    monkeypatch.delenv("MODEL_PATH")
    assert (
        KVWeaveRuntimeConfig.from_env(1).attention_codec_kwargs["precond_path"]
        is not None
    )
