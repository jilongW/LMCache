"""KVWeave attention and Mamba codec for LMCache L1 quantization."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Sequence
import struct
import threading

import numpy as np
import torch

from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.distributed.serde.kvweave.kvweave_config import (
    AttentionPlaneLayout,
    ConvQKVSplit,
    KVWeaveCodecConfig,
    MambaCodecOptions,
    SvdOptions,
)
from lmcache.v1.multiprocess.group_view import MambaSubStateWireLayout

try:
    from kvweave import kvweave_quant
except ImportError:  # pragma: no cover
    kvweave_quant = None

try:
    from kvweave import kvweave_quant_xpu
except ImportError:  # pragma: no cover
    kvweave_quant_xpu = None

try:
    from kvweave.kvbundle import Bundle, FusedTables
except ImportError:  # pragma: no cover
    Bundle = None

logger = init_logger(__name__)


def _cpu_thread_kwargs(device: str, num_threads: int) -> dict:
    """``num_threads`` kwarg for the CPU (OpenMP) native module only.

    Without it the CPU kernels use ``omp_get_max_threads()`` (torch's thread
    count), which oversubscribes against torch's own pool; the SYCL module
    has no such argument.
    """
    return {"num_threads": num_threads} if device == "cpu" and num_threads > 0 else {}


def _resolve_native(device: str):
    """Return the native quantization module for ``device`` ('cpu' or 'xpu').

    Single canonical native-module resolver used everywhere in this file --
    both modules expose identical kvweave_serialize_chunk*/
    kvweave_dequantize_chunk* signatures (the XPU ones added a native
    ``num_layers`` axis and fused K/V entry points in the SYCL kernels,
    mirroring the CPU wrapper's fused chunk entry points -- see
    quant_sycl.cpp / kvweave_quant_xpu_wrapper.cpp), so every call site here
    just picks a module and calls the same function name/arguments
    regardless of device.
    """
    if device == "xpu":
        if kvweave_quant_xpu is None:
            raise RuntimeError(
                "KVWeave native XPU quantization extension is unavailable"
            )
        return kvweave_quant_xpu
    if kvweave_quant is None:
        raise RuntimeError("KVWeave native quantization extension is unavailable")
    return kvweave_quant


@dataclass
class _KVShape:
    tensor4d: torch.Tensor
    header_shape: tuple[int, ...]
    num_layers: int
    chunk_tokens: int
    hidden_dim: int
    original_ndim: int


@dataclass(frozen=True)
class MambaChunkSplit:
    conv: torch.Tensor
    ssm: torch.Tensor


_SVD_CODECS: dict = {}
_SVD_CODECS_LOCK = threading.Lock()
_SVD_LAST_OPTIONS: list = []  # options of the last codec built: decode (a static path without options) reuses their weights


def _svd_codec(options):
    """The ``kvweave.gdn`` spectral ssm codec for ``options`` (SvdOptions); built once per option set (the weight tables
    stay resident on the device).  Needs the kvweave spectral XPU kernels."""
    with _SVD_CODECS_LOCK:
        codec = _SVD_CODECS.get(options)
        if codec is None:
            from kvweave.gdn import xpu

            if not xpu.available():
                raise RuntimeError(
                    "LMCACHE_MP_KVWEAVE_SSM_CODEC=svd needs the kvweave spectral XPU kernels "
                    "(kvweave_quant_xpu.spectral_encode_chunk) and an XPU device"
                )
            _SVD_LAST_OPTIONS[:] = [options]
            codec = _SVD_CODECS[options] = xpu.XpuSpectralCodec.from_options(
                options.weights,
                options.weights_path or None,
                options.budget_bits,
                options.r_max,
                options.eps_abs,
                options.max_sweeps,
            )
        return codec


class _KVWeaveCodec:
    """Self-describing attention and Mamba KVWeave codec."""

    def __init__(self, kwargs: dict[str, object] | None = None):
        kwargs = kwargs or {}
        config = KVWeaveCodecConfig(
            quantize=bool(kwargs.get("quantize", True)),
            qbit=int(kwargs.get("qbit", 4)),
            scaling_method=str(kwargs.get("scaling_method", "per_channel")),
            rh=bool(kwargs.get("rh", True)),
            asym=bool(kwargs.get("asym", True)),
            log=bool(kwargs.get("log", False)),
            precond=bool(kwargs.get("precond", False)),
            num_threads=int(kwargs.get("num_threads", 8)),
            precond_seed=int(kwargs.get("precond_seed", 42)),
            precond_path=kwargs.get("precond_path") or None,
        )
        self._config = config
        self.quantize = config.quantize
        self.qbit = config.qbit
        self.scaling_method = config.scaling_method
        self.rh = config.rh
        self.asym = config.asym
        self.precond = config.precond
        self.num_threads = config.num_threads
        self.block_size = int(kwargs.get("block_size", config.DEFAULT_BLOCK_SIZE))
        self.num_kv_heads = int(kwargs.get("num_kv_heads", kwargs.get("head_num", 1)))
        self.head_dim = int(kwargs.get("head_dim", 0))
        self.device = str(kwargs.get("device", "cpu")).strip().lower()
        if self.device not in {"cpu", "xpu"}:
            raise ValueError(f"device={self.device!r} is not one of ['cpu', 'xpu']")
        if self.device == "xpu" and not torch.xpu.is_available():
            raise RuntimeError("device='xpu' but torch.xpu.is_available() is False")
        self.native = _resolve_native(self.device)
        # fp8 KV cache: the engine hands over uint8 tensors, this says which fp8 format they hold.
        self.kv_fp8_dtype: torch.dtype | None = kwargs.get("kv_fp8_dtype")  # type: ignore[assignment]
        self.fused_direct_quant = bool(kwargs.get("fused_direct_quant", True))
        self.fused_direct_dequant = bool(kwargs.get("fused_direct_dequant", True))
        self.paged_direct_encode = bool(kwargs.get("paged_direct_encode", True))
        self.paged_direct_decode = bool(kwargs.get("paged_direct_decode", True))
        # Calibrated D&P tables (kvbundle) for full attention; None keeps the seeded random table.
        self._bundle: Bundle | None = None
        self._bundle_tables: dict[tuple[int, ...], FusedTables] = {}
        self._bundle_lock = threading.Lock()
        if config.precond_path:
            self._load_bundle(kwargs)

    def _load_bundle(self, kwargs: dict[str, object]) -> None:
        """Load ``precond_path`` (LMCACHE_MP_KVWEAVE_PRECOND_PATH) and check it against the served model."""
        if Bundle is None:
            raise RuntimeError("kvweave.kvbundle is unavailable")
        if not (self.rh and self.precond):
            raise ValueError(
                "a kvbundle (precond_path) needs rh and precond to be enabled"
            )
        if self.scaling_method not in ("per_token", "per_channel"):
            raise ValueError(
                f"a kvbundle needs per_token or per_channel scaling, got {self.scaling_method!r}"
            )
        if self.head_dim <= 0 or self.num_kv_heads <= 0:
            raise ValueError("a kvbundle needs the model's head_dim and num_kv_heads")
        bundle = Bundle.load(self._config.precond_path)
        bundle.check_model(
            head_dim=self.head_dim,
            num_kv_heads=self.num_kv_heads,
            model_name=kwargs.get("model_name"),  # type: ignore[arg-type]
            model_revision=kwargs.get("model_revision"),  # type: ignore[arg-type]
        )
        self._bundle = bundle

    def bundle_tables_for(self, layer_ids: Sequence[int]) -> "FusedTables":
        """The kvbundle tables of fused chunks over the attention layers ``layer_ids`` (built once, then cached).

        Raises:
            ValueError: Without a bundle, or if a layer id is outside the bundle.
        """
        if self._bundle is None:
            raise ValueError(
                "no kvbundle is configured (LMCACHE_MP_KVWEAVE_PRECOND_PATH)"
            )
        ids = tuple(int(i) for i in layer_ids)
        tables = self._bundle_tables.get(ids)
        if tables is None:
            with self._bundle_lock:
                tables = self._bundle_tables.get(ids)
                if tables is None:
                    tables = self._bundle.fused_tables(ids, self.num_kv_heads)
                    if self.device == "xpu":
                        tables = replace(
                            tables,
                            signs=tables.signs.to("xpu"),
                            perm=tables.perm.to("xpu"),
                        )
                    self._bundle_tables[ids] = tables
        return tables

    def _bundle_kwargs(
        self, layer_ids: Sequence[int] | None, layers: int, hidden: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        """``(signs, perm, native kwargs)`` of the bundle tables of a fused chunk of the attention layers ``layer_ids``.

        The tables are built once per layer-id tuple (on the XPU for the XPU codec) and the same tensors are reused by
        every call.
        """
        if self._bundle is None:
            raise ValueError(
                "the payload was encoded with a kvbundle; set LMCACHE_MP_KVWEAVE_PRECOND_PATH"
            )
        if layer_ids is None:
            raise ValueError(
                "a kvbundle needs the decoder layer ids of the chunk's attention layers"
            )
        ids = tuple(int(i) for i in layer_ids)
        if len(ids) != layers:
            raise ValueError(
                f"{layers} layers in the chunk but {len(ids)} attention layer ids"
            )
        if (
            self._fused_head_num(hidden) != 2 * self.num_kv_heads
            or self._fused_head_dim(hidden) != self.head_dim
        ):
            raise ValueError(
                f"fused width {hidden} does not match the bundle's {self.num_kv_heads}x{self.head_dim} heads"
            )
        tables = self.bundle_tables_for(ids)
        return (
            tables.signs,
            tables.perm,
            {"bundle_mode": tables.mode, "bundle_block": tables.block},
        )

    def supports_fp8_attention(self) -> bool:
        """Whether this codec can quantize an fp8 KV cache (fused-K/V attention).

        Both the XPU and the CPU kernels read and write fp8 natively.
        """
        return self.kv_fp8_dtype is not None and self.scaling_method in {
            "per_channel",
            "per_token",
        }

    def _kv_dtype(self, dtype: torch.dtype) -> torch.dtype:
        """Map the engine's uint8 fp8-KV storage dtype to the configured fp8 format."""
        if dtype == torch.uint8 and self.kv_fp8_dtype is not None:
            return self.kv_fp8_dtype
        return dtype

    def _kv_view(self, tensor: torch.Tensor) -> torch.Tensor:
        """Reinterpret a uint8 fp8-KV tensor as the configured fp8 dtype (same memory)."""
        if tensor.dtype == torch.uint8 and self.kv_fp8_dtype is not None:
            return tensor.view(self.kv_fp8_dtype)
        return tensor

    def supports_fused_direct_quant(self) -> bool:
        """Whether fused-K/V attention quantizes without a separate head split."""
        return (
            self.fused_direct_quant
            and self.quantize
            and self.scaling_method in {"per_channel", "per_token"}
            and hasattr(self.native, "kvweave_serialize_fused_chunk_direct")
        )

    def fused_quant_uses_direct(
        self, hidden: int, scaling_method: str | None = None
    ) -> bool:
        """Whether ``serialize_fused_tensor`` takes the direct kernel for this
        hidden size, in which case the heads are never split on the host."""
        method = scaling_method or self.scaling_method
        per_head_scales = method != "per_tensor" and self._fused_head_num(hidden) > 1
        return per_head_scales and self.supports_fused_direct_quant()

    def _paged_fused_geometry_ok(self, hidden: int, tokens: int | None = None) -> bool:
        """Whether paged in-place quant/dequant handles this fused width.

        XPU, per_token or per_channel scaling, per-K/V-plane heads, an
        RH-compatible transform length, and a native kernel whose SLM path fits one
        quantization chunk. A chunk is one head row (per_token, or per_channel with
        RH, which rotates along the channel axis) or one channel column over the
        chunk's ``tokens`` (per_channel without RH), so the latter also needs the
        chunk's token count.
        """
        if self.device != "xpu" or self.scaling_method not in {
            "per_token",
            "per_channel",
        }:
            return False
        head_num = self._fused_head_num(hidden)
        head_dim = self._fused_head_dim(hidden)
        if head_num <= 1:
            return False
        if self.scaling_method == "per_channel" and not self.rh:
            if tokens is None or tokens <= 0:
                return False
            transform_len = tokens
        else:
            transform_len = head_dim
        if self.rh and transform_len & (transform_len - 1):
            return False
        return bool(self.native.kvweave_fused_paged_supported(transform_len))

    def supports_paged_fused_encode(
        self, hidden: int, tokens: int | None = None
    ) -> bool:
        """Whether a fused-K/V chunk can be quantized straight from paged KV.

        The caller can then skip the gather: only the quantized payload is copied
        to host. Output bytes match :meth:`serialize_fused_tensor` on the gathered
        chunk.
        """
        return (
            self.paged_direct_encode
            and self.quantize
            and hasattr(self.native, "kvweave_serialize_fused_paged_direct")
            and self._paged_fused_geometry_ok(hidden, tokens)
        )

    def supports_nonblocking_paged_encode(
        self, mamba_options: MambaCodecOptions | None = None
    ) -> bool:
        """Whether the paged encoders can enqueue their work without waiting for it.

        With ``nonblocking=True`` :meth:`serialize_fused_paged` and
        :meth:`serialize_mamba_paged_into` return once the quantize kernels and the
        device-to-host copies into ``out`` are enqueued on the current stream;
        ``out`` is complete only after that stream's work so far has finished.
        Needs a native module that has the ``nonblocking`` option (older builds
        lack it), and is not available for the spectral (svd) ssm codec.

        Args:
            mamba_options: The Mamba group's options, or ``None`` for attention.
        """
        if mamba_options is not None and mamba_options.ssm_codec == "svd":
            return False
        names = (
            "kvweave_serialize_fused_paged_direct",
            "kvweave_serialize_mamba_state_paged",
        )
        return all(
            "nonblocking"
            in (getattr(getattr(self.native, n, None), "__doc__", None) or "")
            for n in names
        )

    def supports_nonblocking_paged_decode(
        self, mamba_options: MambaCodecOptions | None = None
    ) -> bool:
        """Whether the paged decoders can enqueue their work without waiting for it.

        With ``nonblocking=True`` :meth:`deserialize_fused_paged` and
        :meth:`deserialize_mamba_paged` return once the q upload, the scale
        upload and the dequantize kernel are enqueued on the current stream;
        the paged KV is written once that stream gets there, and ``src`` must
        stay valid (and unmodified) until then. Needs a native module with the
        ``nonblocking`` option; not available for the spectral (svd) ssm codec.

        Args:
            mamba_options: The Mamba group's options, or ``None`` for attention.
        """
        if mamba_options is not None and mamba_options.ssm_codec == "svd":
            return False
        names = (
            "kvweave_dequantize_fused_paged_direct",
            "kvweave_dequantize_mamba_state_paged",
        )
        return all(
            "nonblocking"
            in (getattr(getattr(self.native, n, None), "__doc__", None) or "")
            for n in names
        )

    @staticmethod
    def _decode_async_kwargs(src: torch.Tensor, nonblocking: bool) -> dict[str, bool]:
        """``{"nonblocking": True}`` when asked for and ``src`` can back an async upload.

        The native side DMAs q straight from ``src``'s memory, so ``src`` has to be
        a contiguous CPU tensor (e.g. an SHM slot); anything else would be parsed
        from a temporary copy that is gone before the upload runs.
        """
        if nonblocking and src.device.type == "cpu" and src.is_contiguous():
            return {"nonblocking": True}
        return {}

    def supports_paged_fused_decode(
        self, hidden: int, tokens: int | None = None
    ) -> bool:
        """Whether a fused-K/V payload can be dequantized straight into paged KV.

        The caller can then skip the dense raw decode and the scatter.
        """
        return (
            self.paged_direct_decode
            and hasattr(self.native, "kvweave_dequantize_fused_paged_direct")
            and self._paged_fused_geometry_ok(hidden, tokens)
        )

    def serialize_fused_paged(
        self,
        layer_ptrs: torch.Tensor,
        block_ids: torch.Tensor,
        block_size: int,
        block_stride_elems: int,
        num_blocks: int,
        dtype: torch.dtype,
        hidden: int,
        out: torch.Tensor,
        attention_layer_ids: Sequence[int] | None = None,
        nonblocking: bool = False,
    ) -> int:
        """Quantize one fused-K/V chunk straight from paged KV into ``out``.

        Args:
            layer_ptrs: int64 XPU vector, one paged-KV base pointer per layer.
            block_ids: int64 XPU vector of this chunk's block ids.
            block_size: Tokens per paged block.
            block_stride_elems: Elements between consecutive blocks.
            num_blocks: Number of blocks in each paged tensor (id bound).
            dtype: Paged KV dtype.
            hidden: Fused content width (``num_heads * 2 * head_size``).
            out: Contiguous uint8 CPU tensor receiving the payload.
            attention_layer_ids: Decoder layer index of each layer of the chunk; needed (and only used) with a kvbundle.
            nonblocking: Return once the work is enqueued on the current stream; see
                :meth:`supports_nonblocking_paged_encode`.

        Returns:
            Number of payload bytes written to ``out``.

        Raises:
            ValueError: If the codec cannot encode paged KV for this ``hidden``.
        """
        tokens = int(block_ids.numel()) * block_size
        if not self.supports_paged_fused_encode(hidden, tokens):
            raise ValueError("paged fused encode is not supported for this codec/shape")
        dtype = self._kv_dtype(dtype)
        shape = (int(layer_ptrs.numel()), tokens, hidden)
        header, rh, asym, signs, perm, extra = self._fused_quant_params(
            dtype,
            shape,
            self.scaling_method,
            per_head_scales=True,
            attention_layer_ids=attention_layer_ids,
        )
        head_num = self._fused_head_num(hidden)
        head_dim = self._fused_head_dim(hidden)
        if nonblocking:
            extra = {**extra, "nonblocking": True}
        return int(
            self.native.kvweave_serialize_fused_paged_direct(
                layer_ptrs,
                block_ids,
                block_size,
                block_stride_elems,
                num_blocks,
                dtype,
                header,
                self.qbit,
                head_num,
                head_dim,
                rh=rh,
                asym=asym,
                signs=signs,
                perm=perm,
                out=out,
                **self._paged_scaling_kwargs(),
                **extra,
            )
        )

    def deserialize_fused_paged(
        self,
        src: torch.Tensor,
        layer_ptrs: torch.Tensor,
        block_ids: torch.Tensor,
        block_size: int,
        block_stride_elems: int,
        num_blocks: int,
        skip_blocks: int,
        dtype: torch.dtype,
        hidden: int,
        attention_layer_ids: Sequence[int] | None = None,
        nonblocking: bool = False,
    ) -> None:
        """Decode a fused-K/V payload straight into paged KV.

        Args:
            src: Encoded payload (trailing padding is ignored).
            layer_ptrs: int64 XPU vector, one paged-KV base pointer per layer.
            block_ids: int64 XPU vector of this chunk's destination block ids.
            block_size: Tokens per paged block.
            block_stride_elems: Elements between consecutive blocks.
            num_blocks: Number of blocks in each paged tensor (id bound).
            skip_blocks: Leading blocks of the chunk to leave untouched.
            dtype: Paged KV dtype.
            hidden: Fused content width (``num_heads * 2 * head_size``).
            attention_layer_ids: Decoder layer index of each layer of the chunk; needed (and only used) for payloads
                encoded with a kvbundle.
            nonblocking: Only enqueue the work on the current stream; see
                :meth:`supports_nonblocking_paged_decode`. Ignored unless ``src``
                is a contiguous CPU tensor.

        Raises:
            ValueError: If the payload is not decodable in place for this
                destination (unsupported codec/shape, or a header that does not
                match the paged geometry).
        """
        if not self.supports_paged_fused_decode(
            hidden, int(block_ids.numel()) * block_size
        ):
            raise ValueError("paged fused decode is not supported for this codec/shape")
        dtype = self._kv_dtype(dtype)
        payload = self._payload_u8(src)
        parsed = self._read_fused_header(payload)
        layers, tokens, parsed_hidden = parsed["shape"]
        if (
            not parsed["per_head_scales"]
            or parsed["scaling"] != self.scaling_method
            or parsed["qbit"] > 8
            or parsed_hidden != hidden
            or layers != int(layer_ptrs.numel())
            or tokens != int(block_ids.numel()) * block_size
            or parsed["head_dim"] != self._fused_head_dim(hidden)
            or parsed["head_num"] != self._fused_head_num(hidden)
        ):
            raise ValueError(
                f"fused payload (shape={parsed['shape']}, scaling={parsed['scaling']}) "
                "does not match the paged destination"
            )
        q = self._payload_tail(payload, parsed["q_offset"], torch.int8)
        signs = perm = None
        extra: dict[str, int] = {}
        if parsed["bundle"]:
            signs, perm, extra = self._bundle_kwargs(
                attention_layer_ids, layers, hidden
            )
        elif parsed["precond"]:
            transform_size = self._fused_rh_transform_size(
                tokens, hidden, parsed["head_dim"], parsed["scaling"], True
            )
            signs, perm = self._config.precond_tensors(transform_size)
        self.native.kvweave_dequantize_fused_paged_direct(
            q,
            parsed["scales"],
            layer_ptrs,
            block_ids,
            block_size,
            block_stride_elems,
            num_blocks,
            skip_blocks,
            dtype,
            parsed["qbit"],
            parsed["head_num"],
            parsed["head_dim"],
            rh=parsed["rh"],
            asym=parsed["asym"],
            signs=signs,
            perm=perm,
            **self._paged_scaling_kwargs(),
            **extra,
            **self._decode_async_kwargs(src, nonblocking),
        )

    def _paged_scaling_kwargs(self) -> dict[str, str]:
        """Scaling-method kwarg for the paged native calls (omitted for per_token, the
        native default, so an older extension without the argument keeps working)."""
        if self.scaling_method == "per_token":
            return {}
        return {"scaling_method": self.scaling_method}

    def _paged_mamba_geometry_ok(
        self,
        mamba_layout: tuple[MambaSubStateWireLayout, MambaSubStateWireLayout],
        mamba_options: MambaCodecOptions,
        blocks_per_chunk: int,
        for_decode: bool = False,
    ) -> bool:
        """Whether Mamba quant / dequant can read or write paged pages in place.

        Needs XPU, both sub-states quantized (and ssm not in the raw-fp16
        fallback), per_token or per_channel scaling, element-aligned sub-state
        offsets, and every sub-state's quantization chunk to fit the kernel's SLM
        path (or the tiny-chunk kernels).  The spectral (svd) ssm codec is encoded
        and decoded in place too (``spectral_encode_chunk_paged`` /
        ``spectral_decode_chunk_paged``: 128 x 128 heads, element-aligned offset).
        """
        svd = mamba_options.ssm_codec == "svd"
        if (
            self.device != "xpu"
            or not hasattr(self.native, "kvweave_paged_state_supported")
            or not (
                mamba_options.conv_quant_enabled and mamba_options.ssm_quant_enabled
            )
            or (mamba_options.ssm_qbit == 16 and not svd)
        ):
            return False
        conv_layout, ssm_layout = mamba_layout
        if svd and (
            not hasattr(
                self.native,
                "spectral_decode_chunk_paged"
                if for_decode
                else "spectral_encode_chunk_paged",
            )
            or tuple(ssm_layout.shape[1:]) != (128, 128)
            or ssm_layout.byte_offset
            % KVWeaveCodecConfig.mamba_dtype(ssm_layout.dtype_str).itemsize
        ):
            return False
        split = mamba_options.conv_qkv_split
        # (layout, scaling method, row widths): conv is quantized as three Q/K/V
        # segments, each its own row width; ssm is a single state.
        states = (
            (
                conv_layout,
                mamba_options.conv_scaling_method,
                (split.key_dim, split.key_dim, split.value_dim),
            ),
            (
                ssm_layout,
                mamba_options.ssm_scaling_method,
                (int(ssm_layout.shape[-1]),),
            ),
        )
        for layout, method, widths in states:
            if svd and layout is ssm_layout:
                continue  # the spectral kernel gathers the ssm itself; no quantization-chunk geometry applies
            if method not in {"per_token", "per_channel"}:
                return False
            itemsize = KVWeaveCodecConfig.mamba_dtype(layout.dtype_str).itemsize
            if layout.byte_offset % itemsize or min(widths) <= 0:
                return False
            rows_per_page = int(np.prod(layout.shape[:-1]))
            for width in widths:
                chunk_size = (
                    width if method == "per_token" else blocks_per_chunk * rows_per_page
                )
                if not self.native.kvweave_paged_state_supported(chunk_size):
                    return False
        return True

    def supports_paged_mamba_encode(
        self,
        mamba_layout: tuple[MambaSubStateWireLayout, MambaSubStateWireLayout],
        mamba_options: MambaCodecOptions,
        blocks_per_chunk: int,
    ) -> bool:
        """Whether a Mamba chunk can be quantized straight from paged KV pages.

        The kernel reads conv's Q/K/V segments and ssm in place (no gather, no
        split, no raw upload) and only the payloads are copied to host.
        """
        return (
            self.paged_direct_encode
            and hasattr(self.native, "kvweave_serialize_mamba_state_paged")
            and self._paged_mamba_geometry_ok(
                mamba_layout, mamba_options, blocks_per_chunk
            )
        )

    def supports_paged_mamba_decode(
        self,
        mamba_layout: tuple[MambaSubStateWireLayout, MambaSubStateWireLayout],
        mamba_options: MambaCodecOptions,
        blocks_per_chunk: int,
    ) -> bool:
        """Whether a Mamba payload can be dequantized straight into paged KV pages.

        Judged from the group's options, which also produced the stored payloads;
        :meth:`deserialize_mamba_paged` re-checks the payload itself.
        """
        return (
            self.paged_direct_decode
            and hasattr(self.native, "kvweave_dequantize_mamba_state_paged")
            and self._paged_mamba_geometry_ok(
                mamba_layout, mamba_options, blocks_per_chunk, for_decode=True
            )
        )

    def serialize_mamba_paged_into(
        self,
        layer_ptrs: torch.Tensor,
        block_ids: torch.Tensor,
        num_blocks: int,
        page_stride_bytes: int,
        mamba_layout: tuple[MambaSubStateWireLayout, MambaSubStateWireLayout],
        mamba_options: MambaCodecOptions,
        out: torch.Tensor,
        nonblocking: bool = False,
    ) -> int:
        """Quantize one Mamba chunk straight from paged KV pages into ``out``.

        Produces the same bytes as :meth:`encode_chunk` on the gathered chunk
        (conv's Q/K/V segments and ssm, each framed exactly as there).

        Args:
            layer_ptrs: int64 XPU vector, one paged-KV base pointer per layer.
            block_ids: int64 XPU vector of this chunk's block ids.
            num_blocks: Number of pages in each paged tensor (id bound).
            page_stride_bytes: Bytes between consecutive pages.
            mamba_layout: ``(conv, ssm)`` byte layout inside one page.
            mamba_options: Resolved Mamba codec options for this group.
            out: Contiguous uint8 CPU tensor receiving the payload.
            nonblocking: Return once the work is enqueued on the current stream; see
                :meth:`supports_nonblocking_paged_encode`. Only the zero-copy
                assembly into a contiguous uint8 CPU ``out`` honours it; the svd
                ssm codec and the other paths still wait.

        Returns:
            Number of payload bytes written to ``out``.

        Raises:
            ValueError: If the codec cannot encode this chunk from paged KV.
        """
        blocks = int(block_ids.numel())
        if not self.supports_paged_mamba_encode(mamba_layout, mamba_options, blocks):
            raise ValueError(
                "paged Mamba encode is not supported for this codec/layout"
            )
        layers = int(layer_ptrs.numel())
        conv_layout, ssm_layout = mamba_layout
        conv_dtype = KVWeaveCodecConfig.mamba_dtype(conv_layout.dtype_str)
        conv_dim = int(conv_layout.shape[-1])
        split = mamba_options.conv_qkv_split
        if conv_dim != split.key_dim * 2 + split.value_dim:
            raise ValueError(
                f"conv_state last dim ({conv_dim}) does not match "
                f"key_dim*2 + value_dim ({split.key_dim * 2 + split.value_dim})"
            )

        def state_payload(
            substate: str,
            dtype: torch.dtype,
            tail: tuple[int, ...],
            base_off: int,
            row_stride_bytes: int,
            scaling_method: str,
            qbit: int,
            dest: torch.Tensor | None = None,
        ) -> bytes | int:
            """Quantize one sub-state; returns bytes, or the byte count when ``dest`` is given."""
            shape = (layers, blocks, *tail)
            header, blocks_num, heads, head_dim = self._mamba_state_params(
                shape, dtype, substate, scaling_method, mamba_options.asym, qbit
            )
            # Without ``dest`` the native call returns bytes, so it must wait.
            async_kwargs = (
                {"nonblocking": True} if nonblocking and dest is not None else {}
            )
            result = self.native.kvweave_serialize_mamba_state_paged(
                layer_ptrs,
                block_ids,
                num_blocks,
                page_stride_bytes,
                base_off,
                head_dim,
                row_stride_bytes,
                int(np.prod(tail[:-1])),
                dtype,
                header,
                qbit,
                blocks_num,
                heads,
                head_dim,
                asym=mamba_options.asym,
                scaling_method=scaling_method,
                out=dest,
                **async_kwargs,
            )
            return int(result) if dest is not None else bytes(result)

        ssm_dtype = KVWeaveCodecConfig.mamba_dtype(ssm_layout.dtype_str)
        conv_segments = (split.key_dim, split.key_dim, split.value_dim)

        def svd_ssm_payload(target: torch.Tensor) -> int:
            """Spectral ssm: gathered from the pages and encoded on the device, framed GSP1 copied into ``target``."""
            if mamba_options.ssm_layer_ids is None:
                raise RuntimeError(
                    "ssm_codec='svd' needs MambaCodecOptions.ssm_layer_ids (set at register())"
                )
            return _svd_codec(mamba_options.ssm_svd).encode_framed_paged(
                layer_ptrs,
                block_ids,
                num_blocks,
                page_stride_bytes,
                ssm_layout.byte_offset,
                ssm_dtype,
                int(ssm_layout.shape[0]),
                mamba_options.ssm_layer_ids,
                target,
            )

        dest = out.view(-1)
        if (
            dest.dtype == torch.uint8
            and dest.device.type == "cpu"
            and dest.is_contiguous()
        ):
            # Zero-copy assembly: every sub-state is written by the native call straight
            # into its final position in ``out`` (the framing below is exactly what
            # pack_mamba_payloads / pack_conv_qkv_payloads produce), and the 4-byte length
            # prefixes are back-patched once each sub-payload's size is known. This avoids
            # a bytes object per sub-state, the concatenations, and the final copy.
            capacity = int(dest.numel())
            frame = memoryview(dest.numpy())  # shares memory with ``out``

            def reserve(position: int, count: int) -> None:
                if position + count > capacity:
                    raise ValueError(
                        f"encoded payload exceeds destination capacity ({capacity} bytes)"
                    )

            conv_len_pos = 0
            reserve(0, 5)
            frame[4] = 1  # conv payload flag: quantized
            position = 5
            segment_start = 0
            for width in conv_segments:
                length_pos = position
                reserve(position, 4)
                position += 4
                written = state_payload(
                    "conv",
                    conv_dtype,
                    (*conv_layout.shape[:-1], width),
                    conv_layout.byte_offset + segment_start * conv_dtype.itemsize,
                    conv_dim * conv_dtype.itemsize,
                    mamba_options.conv_scaling_method,
                    mamba_options.conv_qbit,
                    dest[position:],
                )
                struct.pack_into(">I", frame, length_pos, written)
                position += written
                segment_start += width
            struct.pack_into(">I", frame, conv_len_pos, position - conv_len_pos - 4)
            length_pos = position
            reserve(position, 5)
            position += 4
            if mamba_options.ssm_codec == "svd":
                frame[position] = 3  # ssm payload flag: spectral (svd), framed GSP1
                position += 1
                written = svd_ssm_payload(dest[position:])
            else:
                frame[position] = 1  # ssm payload flag: quantized
                position += 1
                written = state_payload(
                    "ssm",
                    ssm_dtype,
                    tuple(ssm_layout.shape),
                    ssm_layout.byte_offset,
                    int(ssm_layout.shape[-1]) * ssm_dtype.itemsize,
                    mamba_options.ssm_scaling_method,
                    mamba_options.ssm_qbit,
                    dest[position:],
                )
            struct.pack_into(">I", frame, length_pos, written + 1)
            return position + written

        conv_parts = []
        segment_start = 0
        for width in conv_segments:
            conv_parts.append(
                state_payload(
                    "conv",
                    conv_dtype,
                    (*conv_layout.shape[:-1], width),
                    conv_layout.byte_offset + segment_start * conv_dtype.itemsize,
                    conv_dim * conv_dtype.itemsize,
                    mamba_options.conv_scaling_method,
                    mamba_options.conv_qbit,
                )
            )
            segment_start += width
        if mamba_options.ssm_codec == "svd":
            from kvweave.gdn.format import framed_upper_bound

            heads = int(ssm_layout.shape[0])
            scratch = torch.empty(
                framed_upper_bound(
                    layers, blocks, heads, 128, 128, mamba_options.ssm_svd.budget_bits
                ),
                dtype=torch.uint8,
            )
            ssm_flag, ssm_payload = (
                b"\x03",
                bytes(memoryview(scratch.numpy())[: svd_ssm_payload(scratch)]),
            )
        else:
            ssm_flag, ssm_payload = (
                b"\x01",
                state_payload(
                    "ssm",
                    ssm_dtype,
                    tuple(ssm_layout.shape),
                    ssm_layout.byte_offset,
                    int(ssm_layout.shape[-1]) * ssm_dtype.itemsize,
                    mamba_options.ssm_scaling_method,
                    mamba_options.ssm_qbit,
                ),
            )
        payload = self.pack_mamba_payloads(
            b"\x01" + self.pack_conv_qkv_payloads(*conv_parts), ssm_flag + ssm_payload
        )
        return self._copy_payload_into(payload, out)

    def deserialize_mamba_paged(
        self,
        src: torch.Tensor,
        layer_ptrs: torch.Tensor,
        block_ids: torch.Tensor,
        num_blocks: int,
        page_stride_bytes: int,
        mamba_layout: tuple[MambaSubStateWireLayout, MambaSubStateWireLayout],
        skip_blocks: int,
        nonblocking: bool = False,
    ) -> None:
        """Decode a Mamba payload straight into paged KV pages.

        Only conv's and ssm's own bytes inside each page are written, so page
        padding keeps its value. The first ``skip_blocks`` blocks of the chunk are
        left untouched.

        Args:
            src: Encoded Mamba payload (trailing padding is ignored).
            layer_ptrs: int64 XPU vector, one paged-KV base pointer per layer.
            block_ids: int64 XPU vector of this chunk's destination block ids.
            num_blocks: Number of pages in each paged tensor (id bound).
            page_stride_bytes: Bytes between consecutive pages.
            mamba_layout: ``(conv, ssm)`` byte layout inside one page.
            skip_blocks: Leading blocks of the chunk to leave untouched.
            nonblocking: Only enqueue the work on the current stream; see
                :meth:`supports_nonblocking_paged_decode`. Ignored unless ``src``
                is a contiguous CPU tensor; the svd ssm sub-state still waits.

        Raises:
            ValueError: If the payload cannot be decoded in place (a sub-state is
                not quantized, or its header does not match the destination).
        """
        async_kwargs = self._decode_async_kwargs(src, nonblocking)
        if src.device.type == "cpu":
            # Parse in place: slicing a memoryview of the (SHM) tensor copies nothing, whereas
            # _tensor_bytes() would first copy the whole payload.
            blob = memoryview(src.detach().contiguous().view(torch.uint8).numpy())
        else:
            blob = self._tensor_bytes(src)
        conv_payload, ssm_payload = self.unpack_mamba_payloads(blob)
        svd_ssm = (
            ssm_payload[0] == 3
        )  # spectral ssm: framed GSP1, decoded by the spectral kernel
        if conv_payload[0] != 1 or ssm_payload[0] not in (1, 3):
            raise ValueError("paged Mamba decode needs both sub-states quantized")
        conv_layout, ssm_layout = mamba_layout
        layers = int(layer_ptrs.numel())
        blocks = int(block_ids.numel())
        conv_itemsize = KVWeaveCodecConfig.mamba_dtype(conv_layout.dtype_str).itemsize
        conv_dim = int(conv_layout.shape[-1])

        def decode(
            payload: bytes, base_off: int, row_stride_bytes: int, tail: tuple[int, ...]
        ) -> None:
            p = self._read_mamba_substate_payload(payload)
            shape = tuple(p["shape"])
            if (
                shape[0] != layers
                or shape[1] != blocks
                or tuple(shape[2:-1]) != tuple(tail[:-1])
                or p["head_dim"] != shape[-1]
                or p["qbit"] > 8
            ):
                raise ValueError(
                    f"Mamba payload shape {shape} does not match the paged destination"
                )
            self.native.kvweave_dequantize_mamba_state_paged(
                p["q_data"],
                p["scales"],
                layer_ptrs,
                block_ids,
                num_blocks,
                page_stride_bytes,
                base_off,
                int(shape[-1]),
                row_stride_bytes,
                int(np.prod(tail[:-1])),
                skip_blocks,
                p["output_dtype"],
                p["qbit"],
                p["blocks_num"],
                p["head_num"],
                p["head_dim"],
                asym=p["asym"],
                scaling_method=p["scaling_method"],
                **async_kwargs,
            )

        segment_start = 0
        for part in self.unpack_conv_qkv_payloads(conv_payload[1:]):
            width = int(self._read_mamba_substate_payload(part)["shape"][-1])
            decode(
                part,
                conv_layout.byte_offset + segment_start * conv_itemsize,
                conv_dim * conv_itemsize,
                (*conv_layout.shape[:-1], width),
            )
            segment_start += width
        if segment_start != conv_dim:
            raise ValueError(
                f"conv segments cover {segment_start} of {conv_dim} columns"
            )
        ssm_itemsize = KVWeaveCodecConfig.mamba_dtype(ssm_layout.dtype_str).itemsize
        if svd_ssm:
            if not hasattr(self.native, "spectral_decode_chunk_paged") or tuple(
                ssm_layout.shape[1:]
            ) != (128, 128):
                raise ValueError(
                    "paged svd ssm decode needs the spectral paged kernel and 128 x 128 heads"
                )
            _svd_codec(
                _SVD_LAST_OPTIONS[0] if _SVD_LAST_OPTIONS else SvdOptions.from_env()
            ).decode_framed_paged(
                ssm_payload[1:],
                layer_ptrs,
                block_ids,
                num_blocks,
                page_stride_bytes,
                ssm_layout.byte_offset,
                KVWeaveCodecConfig.mamba_dtype(ssm_layout.dtype_str),
                int(ssm_layout.shape[0]),
                skip_blocks,
            )
            return
        decode(
            ssm_payload[1:],
            ssm_layout.byte_offset,
            int(ssm_layout.shape[-1]) * ssm_itemsize,
            tuple(ssm_layout.shape),
        )

    def supports_fused_direct_dequant(self) -> bool:
        """Whether fused-K/V attention decodes straight into the fused layout."""
        # CPU only: on XPU the wide-stride fused writes are slower than dequant + device permute.
        # Re-measured 2026-10-13 (tests/benchmarks/bench_kvweave_fused_direct_quant.py and an
        # ad hoc dequant-only microbench): kvweave_dequantize_fused_chunk_direct on XPU is
        # ~15-20% slower than the existing kvweave_dequantize_chunk_state_into path for
        # per_channel, roughly a wash (+/-7%) for per_token. Keep this CPU-only until that
        # changes; see docs/env_vars.md LMCACHE_MP_KVWEAVE_FUSED_DIRECT_DEQUANT.
        return (
            self.fused_direct_dequant
            and self.device == "cpu"
            and hasattr(self.native, "kvweave_dequantize_fused_chunk_direct")
        )

    def supports_mamba_ssm_direct(
        self, mamba_options: MambaCodecOptions, raw_chunk: torch.Tensor
    ) -> bool:
        """Whether the Mamba ssm sub-state can quantize/dequantize directly
        against the opaque page, skipping ``split_mamba_chunk``'s/
        ``merge_mamba_chunk``'s gather/scatter.

        Requires CPU (no XPU native entry point exists yet). Compatible
        native builds fuse per-token rows and per-channel tiles. Older
        builds retain their original eligibility.
        Two-plane chunks require element-aligned offsets and boundaries;
        per_tensor still uses the split path.
        """
        is_two_plane = raw_chunk.dim() == 4 and int(raw_chunk.shape[0]) == 2
        if (
            is_two_plane
            and mamba_options.ssm_scaling_method != "per_channel"
            and not (
                mamba_options.ssm_scaling_method == "per_token"
                and getattr(self.native, "MAMBA_FUSED_SCALING", False)
            )
        ):
            return False
        return (
            mamba_options.ssm_direct_quant_enabled
            and self.device == "cpu"
            and hasattr(self.native, "kvweave_serialize_mamba_page_substate_direct")
            and hasattr(self.native, "kvweave_dequantize_mamba_page_substate_direct")
        )

    def supports_mamba_conv_direct(
        self, mamba_options: MambaCodecOptions, raw_chunk: torch.Tensor
    ) -> bool:
        """Whether Mamba conv's query/key/value segments can quantize/
        dequantize directly against the opaque page, skipping
        ``split_mamba_chunk``'s/``merge_mamba_chunk``'s gather/scatter.

        Requires CPU. Compatible native builds fuse per-token Q/K/V rows
        and per-channel tiles. Older native builds require per_channel.

        Two-plane chunks are supported too: conv's byte range always fits
        entirely within plane 0 for every known Mamba layout (conv is a
        narrow convolution history, structurally far smaller than half a
        page -- see the Phase 3 design doc), so the direct path treats
        plane 0 as an ordinary single-plane page and needs no native
        two-plane addressing for conv at all. ``_quantize_mamba_conv_qkv_
        direct``/``_dequantize_mamba_conv_qkv_direct_into`` defensively
        re-check this fits-in-plane-0 assumption. Encode/decode dispatch
        validates the layout too and falls back if it crosses planes.
        """
        return (
            mamba_options.conv_direct_quant_enabled
            and (
                mamba_options.conv_scaling_method == "per_channel"
                or (
                    mamba_options.conv_scaling_method == "per_token"
                    and getattr(self.native, "MAMBA_FUSED_SCALING", False)
                )
            )
            and self.device == "cpu"
            and hasattr(self.native, "kvweave_serialize_mamba_page_substate_direct")
            and hasattr(self.native, "kvweave_dequantize_mamba_page_substate_direct")
        )

    def mamba_encode_direct_paths(
        self,
        mamba_layout: tuple[MambaSubStateWireLayout, MambaSubStateWireLayout],
        tokens_per_block: int,
        mamba_options: MambaCodecOptions,
        raw_chunk: torch.Tensor,
    ) -> tuple[bool, bool]:
        """Return conv/SSM direct eligibility before any split is prepared."""
        conv_layout, ssm_layout = mamba_layout
        is_two_plane = raw_chunk.dim() == 4 and int(raw_chunk.shape[0]) == 2
        plane_bytes = tokens_per_block * raw_chunk.shape[-1] * raw_chunk.element_size()
        ssm_element_size = KVWeaveCodecConfig.mamba_dtype(ssm_layout.dtype_str).itemsize
        conv_direct = (
            mamba_options.conv_quant_enabled
            and self.supports_mamba_conv_direct(mamba_options, raw_chunk)
            and conv_layout.byte_offset + conv_layout.byte_length <= plane_bytes
        )
        ssm_direct = (
            mamba_options.ssm_quant_enabled
            and mamba_options.ssm_qbit != 16
            and self.supports_mamba_ssm_direct(mamba_options, raw_chunk)
            and (
                not is_two_plane
                or (
                    plane_bytes % ssm_element_size == 0
                    and ssm_layout.byte_offset % ssm_element_size == 0
                )
            )
        )
        return conv_direct, ssm_direct

    @staticmethod
    def _tensor_bytes(tensor: torch.Tensor) -> bytes:
        return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()

    @staticmethod
    def _payload_u8(tensor: torch.Tensor) -> torch.Tensor:
        payload = tensor.detach()
        if payload.dtype != torch.uint8:
            raise ValueError("KVWeave payload tensor must have dtype torch.uint8")
        if payload.device.type != "cpu":
            payload = payload.cpu()
        if not payload.is_contiguous():
            payload = payload.contiguous()
        return payload.view(torch.uint8)

    @staticmethod
    def _payload_buffer(payload: torch.Tensor) -> memoryview:
        return memoryview(payload.numpy())

    @staticmethod
    def _payload_tail(
        payload: torch.Tensor, offset: int, dtype: torch.dtype
    ) -> torch.Tensor:
        if dtype == torch.int8:
            return payload[offset:].view(torch.int8)
        if dtype == torch.uint8:
            return payload[offset:]
        if dtype == torch.int16:
            if offset % 2:
                raise ValueError("KVWeave int16 q_data is not 2-byte aligned")
            return payload[offset:].view(torch.int16)
        if dtype in {
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        }:
            itemsize = dtype.itemsize
            tail = payload[offset:]
            if offset % itemsize:
                return torch.frombuffer(
                    bytearray(tail.contiguous().numpy().tobytes()), dtype=dtype
                )
            return tail.view(dtype)
        raise ValueError(f"unsupported KVWeave payload view dtype: {dtype}")

    def estimate_serialized_size(
        self, layout_desc: MemoryLayoutDesc, scaling_method: Optional[str] = None
    ) -> int:
        """Estimate the upper bound needed for one serialized KV buffer."""
        return sum(
            self._estimate_shape(
                tuple(int(dim) for dim in shape), dtype, scaling_method
            )
            for shape, dtype in zip(layout_desc.shapes, layout_desc.dtypes, strict=True)
        )

    def estimate_fused_serialized_size(
        self, layout_desc: MemoryLayoutDesc, scaling_method: Optional[str] = None
    ) -> int:
        """Estimate the upper bound for one serialized fused-K/V KV buffer."""
        return sum(
            self._estimate_fused_shape(
                tuple(int(dim) for dim in shape), dtype, scaling_method
            )
            for shape, dtype in zip(layout_desc.shapes, layout_desc.dtypes, strict=True)
        )

    def _estimate_fused_shape(
        self, shape: tuple[int, ...], dtype: torch.dtype, method: str | None
    ) -> int:
        if len(shape) != 3:
            raise ValueError(
                f"KVWeave fused-K/V estimate expects [L, T, H], got {shape}"
            )
        layers, tokens, hidden = shape
        method = method or self.scaling_method
        elements = int(layers) * int(tokens) * int(hidden)
        if not self.quantize:
            return 32 + elements * dtype.itemsize
        scales = self._fused_scale_count(tokens, hidden, layers, method)
        header = 32 + 4 * len(shape)
        return (
            int(
                (
                    header
                    + 4
                    + scales * 12
                    + KVWeaveCodecConfig.quantized_bytes(elements, self.qbit)
                )
                * 1.02
            )
            + 4096
        )

    def _estimate_shape(
        self, shape: tuple[int, ...], dtype: torch.dtype, method: str | None
    ) -> int:
        if len(shape) == 3:
            tokens, kv_size, hidden = shape
            layers = 1
        elif len(shape) == 4:
            kv_size, layers, tokens, hidden = shape
        else:
            return 64 + dtype.itemsize * int(torch.tensor(shape).prod().item())
        if kv_size != 2:
            raise ValueError(f"KVWeave expects K/V dimension 2, got {shape}")
        method = method or self.scaling_method
        elements = int(layers) * int(tokens) * int(hidden)
        if not self.quantize:
            return 32 + 2 * elements * dtype.itemsize
        if self._bundle is not None:
            return self._estimate_fused_shape(
                (int(layers), int(tokens), 2 * int(hidden)), dtype, method
            )
        scales = self._scale_count(tokens, hidden, layers, method)
        header = 32 + 4 * len(shape)
        return (
            int(
                (
                    header
                    + 8
                    + 2 * (4 + scales * 12)
                    + 2 * KVWeaveCodecConfig.quantized_bytes(elements, self.qbit)
                )
                * 1.02
            )
            + 4096
        )

    def serialize_tensor(
        self,
        tensor: torch.Tensor,
        scaling_method: str | None = None,
        attention_layer_ids: Sequence[int] | None = None,
    ) -> bytes:
        """Normalize a KV tensor and serialize it as raw or 4-bit data.

        With a kvbundle the split K/V planes are re-laid out as fused K|V heads and encoded by
        :meth:`serialize_fused_tensor` (the bundle tables, and the per-head scales the paper's grouping needs, only
        exist there); ``attention_layer_ids`` is then required.
        """
        work = self._kv_view(tensor.detach().to("cpu").contiguous())
        shape = self._normalize(work)
        method = scaling_method or self.scaling_method
        if not self.quantize:
            return self._raw_payload(work, shape)
        if not self._is_attention_shape(shape.hidden_dim):
            raise ValueError(
                f"KVWeave attention quantization expects hidden size "
                f"{self.num_kv_heads * self.head_dim}, got {shape.hidden_dim}"
            )
        if self._bundle is not None:
            return bytes(
                self.serialize_fused_tensor(
                    self._split_to_fused(shape.tensor4d),
                    method,
                    attention_layer_ids=attention_layer_ids,
                )
            )
        rh, asym, precond = (
            (False, False, False)
            if method == "per_tensor"
            else (self.rh, self.asym, self.precond)
        )
        header = self._quant_header(shape, work.dtype, method, rh, asym, precond)
        ids = KVWeaveCodecConfig.next_scale_ids(2)
        signs, perm = self._attention_precond(
            method, rh, precond, shape.chunk_tokens, shape.hidden_dim
        )
        payload = bytes(
            self.native.kvweave_serialize_chunk(
                shape.tensor4d,
                header,
                ids[0],
                ids[1],
                qbit=self.qbit,
                blocks_num=max(1, shape.chunk_tokens // self.block_size),
                block_size=self.block_size,
                head_num=self._head_num(shape.hidden_dim),
                head_dim=self._head_dim(shape.hidden_dim),
                num_layers=shape.num_layers,
                rh=rh,
                asym=asym,
                scaling_method=method,
                signs=signs,
                perm=perm,
                num_threads=self.num_threads,
            )
        )
        raw_bytes = work.numel() * work.element_size()
        logger.debug(
            "KVWeave quantize store shape=%s dtype=%s qbit=%d scaling=%s "
            "raw_bytes=%d payload_bytes=%d ratio=%.4f",
            tuple(work.shape),
            work.dtype,
            self.qbit,
            method,
            raw_bytes,
            len(payload),
            len(payload) / raw_bytes if raw_bytes else 0.0,
        )
        return payload

    def deserialize_tensor(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        attention_layer_ids: Sequence[int] | None = None,
    ) -> None:
        """Decode a payload and restore it into the destination KV tensor.

        A payload written with a kvbundle is a fused-K/V payload (see :meth:`serialize_tensor`); it is decoded
        through :meth:`deserialize_fused_tensor` and laid back out as split K/V planes.
        """
        dst = self._kv_view(dst)
        payload = self._payload_u8(src)
        if bytes(self._payload_buffer(payload)[:4]) == self._config.MAGIC_QUANT_FUSED:
            layers, tokens, hidden = self._read_fused_header(payload)["shape"]
            fused = torch.empty((layers, tokens, hidden), dtype=dst.dtype)
            self.deserialize_fused_tensor(src, fused, attention_layer_ids)
            restored = self._fused_to_split(fused)
            if dst.dim() == 3:
                restored = restored.squeeze(1).permute(1, 0, 2)
            dst.copy_(restored.to(dtype=dst.dtype, device=dst.device))
            return
        parsed = self._read_header(payload)
        if parsed["raw"]:
            data = self._payload_tail(payload, parsed["data_offset"], parsed["dtype"])
            dst.copy_(data.reshape(dst.shape).to(dtype=dst.dtype, device=dst.device))
            return
        shape = parsed["shape4d"]
        q_dtype = torch.int8 if parsed["qbit"] <= 8 else torch.int16
        q = self._payload_tail(payload, parsed["q_offset"], q_dtype)
        signs, perm = self._attention_precond(
            parsed["scaling"], parsed["rh"], parsed["precond"], shape[2], shape[3]
        )
        kwargs = dict(
            qbit=parsed["qbit"],
            blocks_num=parsed["blocks_num"],
            block_size=self.block_size,
            head_num=parsed["head_num"],
            head_dim=parsed["head_dim"],
            rh=parsed["rh"],
            asym=parsed["asym"],
            scaling_method=parsed["scaling"],
            output_dtype=dst.dtype,
            signs=signs,
            perm=perm,
            num_threads=self.num_threads,
        )
        if (
            hasattr(self.native, "kvweave_dequantize_chunk_into_4d")
            and dst.dim() == 4
            and dst.device.type == "cpu"
        ):
            self.native.kvweave_dequantize_chunk_into_4d(
                q,
                parsed["k_scales"],
                parsed["v_scales"],
                dst,
                shape[1],
                shape[2],
                shape[3],
                **kwargs,
            )
            return
        restored = self.native.kvweave_dequantize_chunk(
            q,
            parsed["k_scales"],
            parsed["v_scales"],
            shape[1],
            shape[2],
            shape[3],
            **kwargs,
        )
        if dst.dim() == 3:
            restored = restored.squeeze(1).permute(1, 0, 2)
        dst.copy_(restored.to(dtype=dst.dtype, device=dst.device))

    def _split_to_fused(self, tensor4d: torch.Tensor) -> torch.Tensor:
        """``[2, L, T, NH*D]`` split K/V planes -> fused ``[L, T, NH*2*D]`` (``[NH, K|V, D]`` per token)."""
        _, layers, tokens, _ = tensor4d.shape
        heads, dim = self.num_kv_heads, self.head_dim
        return (
            tensor4d.reshape(2, layers, tokens, heads, dim)
            .permute(1, 2, 3, 0, 4)
            .reshape(layers, tokens, heads * 2 * dim)
            .contiguous()
        )

    def _fused_to_split(self, fused: torch.Tensor) -> torch.Tensor:
        """Inverse of :meth:`_split_to_fused`."""
        layers, tokens, _ = fused.shape
        heads, dim = self.num_kv_heads, self.head_dim
        return (
            fused.reshape(layers, tokens, heads, 2, dim)
            .permute(3, 0, 1, 2, 4)
            .reshape(2, layers, tokens, heads * dim)
            .contiguous()
        )

    def _fused_quant_params(
        self,
        dtype: torch.dtype,
        shape: tuple[int, int, int],
        method: str,
        per_head_scales: bool,
        attention_layer_ids: Sequence[int] | None = None,
    ) -> tuple[
        bytes, bool, bool, torch.Tensor | None, torch.Tensor | None, dict[str, int]
    ]:
        """Header and RH/asym/precond parameters for quantizing a fused chunk.

        Returns:
            ``(header, rh, asym, signs, perm, extra)``; ``signs``/``perm`` are ``None``
            unless preconditioning is on, ``extra`` holds the native kwargs of a kvbundle (empty otherwise; flag
            bit 16 of the header marks bundle payloads). Shared by every fused encode entry so their payloads
            cannot drift apart.
        """
        layers, tokens, hidden = shape
        rh, asym = (False, False) if method == "per_tensor" else (self.rh, self.asym)
        precond = rh and self.precond
        bundle = precond and self._bundle is not None
        if bundle and not per_head_scales:
            raise ValueError(
                "kvbundle tables need the per-head fused K|V attention layout"
            )
        flags = (
            (1 if rh else 0)
            | (2 if asym else 0)
            | (4 if precond else 0)
            | (8 if per_head_scales else 0)
            | (16 if bundle else 0)
        )
        header = self._config.MAGIC_QUANT_FUSED + struct.pack(
            ">BBBBB" + "i" * len(shape),
            self.qbit,
            self._config.DTYPE_TO_CODE.get(dtype, 0),
            flags,
            self._config.SCALING_TO_CODE.get(method, 1),
            len(shape),
            *shape,
        )
        signs = perm = None
        extra: dict[str, int] = {}
        if bundle:
            signs, perm, extra = self._bundle_kwargs(
                attention_layer_ids, layers, hidden
            )
        elif precond:
            transform_size = self._fused_rh_transform_size(
                tokens, hidden, self._fused_head_dim(hidden), method, per_head_scales
            )
            signs, perm = self._config.precond_tensors(transform_size)
        return header, rh, asym, signs, perm, extra

    def serialize_fused_tensor(
        self,
        tensor: torch.Tensor,
        scaling_method: str | None = None,
        out: torch.Tensor | None = None,
        attention_layer_ids: Sequence[int] | None = None,
    ) -> bytes | int:
        """Serialize a fused-K/V attention chunk (no leading K/V axis).

        Returns the payload as ``bytes``. If ``out`` (a contiguous ``uint8``
        CPU tensor) is given and the native module can write in place (the
        direct CPU kernel, or ``kvweave_serialize_chunk_state_into`` on XPU),
        the payload is written straight into ``out`` and its length returned.
        """
        if tensor.dim() != 3:
            raise ValueError(
                f"KVWeave fused-K/V tensor expects [L, T, H], got {tuple(tensor.shape)}"
            )
        work = self._kv_view(tensor.detach().to("cpu").contiguous())
        shape = tuple(int(dim) for dim in work.shape)
        layers, tokens, hidden = shape
        method = scaling_method or self.scaling_method
        head_num = self._fused_head_num(hidden)
        head_dim = self._fused_head_dim(hidden)
        per_head_scales = method != "per_tensor" and head_num > 1
        header, rh, asym, signs, perm, extra = self._fused_quant_params(
            work.dtype,
            shape,
            method,
            per_head_scales,
            attention_layer_ids=attention_layer_ids,
        )
        blocks_num = max(1, tokens // self.block_size)
        if self.fused_quant_uses_direct(hidden, method):
            result = self.native.kvweave_serialize_fused_chunk_direct(
                work,
                header,
                self.qbit,
                head_num,
                head_dim,
                rh=rh,
                asym=asym,
                scaling_method=method,
                signs=signs,
                perm=perm,
                num_threads=self.num_threads,
                out=out,
                **extra,
            )
            return result if out is not None else bytes(result)
        if extra:
            raise ValueError(
                "kvbundle tables need the direct fused quantization kernels"
            )
        native_src = work
        native_layers = layers
        if per_head_scales:
            native_src = self.split_fused_attention_heads(work, head_num, head_dim)
            native_layers *= head_num
        native_kwargs = dict(
            qbit=self.qbit,
            blocks_num=blocks_num,
            block_size=self.block_size,
            head_num=head_num,
            head_dim=head_dim,
            num_layers=native_layers,
            rh=rh,
            asym=asym,
            scaling_method=method,
            signs=signs,
            perm=perm,
            num_threads=self.num_threads,
        )
        if out is not None and hasattr(
            self.native, "kvweave_serialize_chunk_state_into"
        ):
            return int(
                self.native.kvweave_serialize_chunk_state_into(
                    native_src.view(-1),
                    out.view(-1),
                    header,
                    KVWeaveCodecConfig.next_scale_id(),
                    **native_kwargs,
                )
            )
        return bytes(
            self.native.kvweave_serialize_chunk_state(
                native_src.view(-1),
                header,
                KVWeaveCodecConfig.next_scale_id(),
                **native_kwargs,
            )
        )

    @staticmethod
    def split_fused_attention_heads(
        source: torch.Tensor,
        head_num: int,
        head_dim: int,
        num_threads: int = 0,
    ) -> torch.Tensor:
        """Reorder fused ``[L,T,H*D]`` attention into contiguous head rows."""
        layers, tokens, hidden = map(int, source.shape)
        if hidden != head_num * head_dim:
            raise ValueError("fused hidden size does not match head layout")
        if kvweave_quant is not None and hasattr(
            kvweave_quant, "kvweave_split_fused_heads"
        ):
            return kvweave_quant.kvweave_split_fused_heads(
                source.contiguous(), head_num, head_dim, num_threads, None
            )
        return (
            source.reshape(layers, tokens, head_num, head_dim)
            .permute(0, 2, 1, 3)
            .reshape(layers * head_num, tokens, head_dim)
            .contiguous()
        )

    def deserialize_fused_tensor(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        attention_layer_ids: Sequence[int] | None = None,
    ) -> None:
        """Decode a fused-K/V payload and restore it into the destination tensor.

        ``attention_layer_ids`` (decoder layer index of each layer of the chunk) is needed, and only used, for payloads
        encoded with a kvbundle.
        """
        dst = self._kv_view(dst)
        payload = self._payload_u8(src)
        parsed = self._read_fused_header(payload)
        layers, tokens, hidden = parsed["shape"]
        blocks_num = max(1, tokens // self.block_size)
        q_dtype = torch.int8 if parsed["qbit"] <= 8 else torch.int16
        q = self._payload_tail(payload, parsed["q_offset"], q_dtype)
        signs = perm = None
        extra: dict[str, int] = {}
        if parsed["bundle"]:
            signs, perm, extra = self._bundle_kwargs(
                attention_layer_ids, layers, hidden
            )
        elif parsed["precond"]:
            transform_size = self._fused_rh_transform_size(
                tokens,
                hidden,
                parsed["head_dim"],
                parsed["scaling"],
                parsed["per_head_scales"],
            )
            signs, perm = self._config.precond_tensors(transform_size)
        native_layers = (
            layers * parsed["head_num"] if parsed["per_head_scales"] else layers
        )
        native_hidden = parsed["head_dim"] if parsed["per_head_scales"] else hidden
        if (
            parsed["per_head_scales"]
            and parsed["scaling"] in {"per_channel", "per_token"}
            and parsed["qbit"] <= 8
            and dst.device.type == "cpu"
            and dst.is_contiguous()
            # kvbundle tables only exist in the direct kernels (on XPU too, where it is otherwise the slower path)
            and (
                self.supports_fused_direct_dequant()
                or (
                    parsed["bundle"]
                    and hasattr(self.native, "kvweave_dequantize_fused_chunk_direct")
                )
            )
        ):
            self.native.kvweave_dequantize_fused_chunk_direct(
                q,
                parsed["scales"],
                dst,
                layers,
                tokens,
                parsed["head_num"],
                parsed["head_dim"],
                parsed["qbit"],
                rh=parsed["rh"],
                asym=parsed["asym"],
                scaling_method=parsed["scaling"],
                signs=signs,
                perm=perm,
                num_threads=self.num_threads,
                **extra,
            )
            return
        if extra:
            raise ValueError(
                "kvbundle tables need the direct fused dequantization kernels"
            )
        native_kwargs = dict(
            qbit=parsed["qbit"],
            blocks_num=blocks_num,
            block_size=self.block_size,
            head_num=parsed["head_num"],
            head_dim=parsed["head_dim"],
            rh=parsed["rh"],
            asym=parsed["asym"],
            scaling_method=parsed["scaling"],
            output_dtype=dst.dtype,
            signs=signs,
            perm=perm,
            num_threads=self.num_threads,
        )
        if (
            hasattr(self.native, "kvweave_dequantize_chunk_state_into")
            and dst.device.type == "cpu"
            and dst.is_contiguous()
        ):
            # XPU module: DMA straight into dst, head merge done on the device.
            self.native.kvweave_dequantize_chunk_state_into(
                q,
                parsed["scales"],
                dst.view(-1),
                native_layers,
                tokens,
                native_hidden,
                merge_head_num=parsed["head_num"] if parsed["per_head_scales"] else 0,
                **native_kwargs,
            )
            return
        restored = self.native.kvweave_dequantize_chunk_state(
            q,
            parsed["scales"],
            native_layers,
            tokens,
            native_hidden,
            **native_kwargs,
        )
        if parsed["per_head_scales"]:
            if kvweave_quant is not None and hasattr(
                kvweave_quant, "kvweave_merge_fused_heads"
            ):
                kvweave_quant.kvweave_merge_fused_heads(
                    restored,
                    layers,
                    parsed["head_num"],
                    native_hidden,
                    self.num_threads,
                    dst.reshape(layers, tokens, hidden),
                )
                return
            else:
                restored = (
                    restored.reshape(layers, parsed["head_num"], tokens, native_hidden)
                    .permute(0, 2, 1, 3)
                    .reshape(layers, tokens, hidden)
                    .contiguous()
                )
        dst.copy_(restored.reshape(dst.shape).to(dtype=dst.dtype, device=dst.device))

    def _read_fused_header(self, payload: torch.Tensor) -> dict[str, object]:
        """Read a fused-K/V header without copying the quantized payload."""
        raw = self._payload_buffer(payload)
        magic = bytes(raw[:4])
        if magic != self._config.MAGIC_QUANT_FUSED:
            raise ValueError(f"invalid KVWeave fused payload magic: {magic!r}")
        offset = 4
        qbit, dtype_code, flags, scaling_code, ndim = struct.unpack_from(
            ">BBBBB", raw, offset
        )
        offset += 5
        shape = tuple(struct.unpack_from(">" + "i" * ndim, raw, offset))
        offset += 4 * ndim
        if len(shape) != 3:
            raise ValueError(f"KVWeave fused payload expects 3-D shape, got {shape}")
        (scale_len,) = struct.unpack_from(">I", raw, offset)
        offset += 4
        scales = bytes(raw[offset : offset + scale_len])
        offset += scale_len
        method = {
            value: key for key, value in self._config.SCALING_TO_CODE.items()
        }.get(scaling_code, self.scaling_method)
        hidden = shape[2]
        return {
            "shape": shape,
            "qbit": qbit,
            "rh": bool(flags & 1),
            "asym": bool(flags & 2),
            "precond": bool(flags & 4),
            "per_head_scales": bool(flags & 8),
            "bundle": bool(flags & 16),
            "scaling": method,
            "dtype": self._config.CODE_TO_DTYPE.get(dtype_code, torch.float16),
            "scales": scales,
            "q_offset": offset,
            "head_num": self._fused_head_num(hidden),
            "head_dim": self._fused_head_dim(hidden),
        }

    @staticmethod
    def _fused_rh_transform_size(
        tokens: int,
        hidden: int,
        head_dim: int,
        method: str,
        per_head_scales: bool = False,
    ) -> int:
        # The Hadamard runs along the channel axis: one head_dim row for per_channel (its scales then run over the
        # rotated rows) and for per-head per_token, one full row for per_token without per-head scales.
        if method == "per_channel" or (per_head_scales and method == "per_token"):
            return head_dim
        if method == "per_token":
            return hidden
        return tokens * hidden

    def _normalize(self, tensor: torch.Tensor) -> _KVShape:
        """Convert supported 3D/4D KV layouts to canonical 4D metadata."""
        if tensor.dim() == 3:
            tokens, kv_size, hidden = map(int, tensor.shape)
            if kv_size != 2:
                raise ValueError("KVWeave expects [T, 2, H]")
            return _KVShape(
                tensor.permute(1, 0, 2).unsqueeze(1).contiguous(),
                tuple(tensor.shape),
                1,
                tokens,
                hidden,
                3,
            )
        if tensor.dim() == 4:
            kv_size, layers, tokens, hidden = map(int, tensor.shape)
            if kv_size != 2:
                raise ValueError("KVWeave expects [2, L, T, H]")
            return _KVShape(tensor, tuple(tensor.shape), layers, tokens, hidden, 4)
        raise ValueError(f"unsupported KVWeave tensor shape: {tuple(tensor.shape)}")

    def _raw_payload(self, tensor: torch.Tensor, shape: _KVShape) -> bytes:
        header = struct.pack(
            ">4sBBB",
            self._config.MAGIC_RAW,
            shape.original_ndim,
            1,
            self._config.DTYPE_TO_CODE.get(tensor.dtype, 0),
        )
        return (
            header
            + struct.pack(">" + "i" * shape.original_ndim, *shape.header_shape)
            + self._tensor_bytes(tensor)
        )

    def _quant_header(
        self,
        shape: _KVShape,
        dtype: torch.dtype,
        method: str,
        rh: bool,
        asym: bool,
        precond: bool,
    ) -> bytes:
        return struct.pack(
            ">4sBBBBBBBB" + "i" * shape.original_ndim,
            self._config.MAGIC_QUANT,
            self.qbit,
            int(rh),
            int(asym),
            int(precond),
            shape.original_ndim,
            1,
            self._config.SCALING_TO_CODE.get(method, 1),
            self._config.DTYPE_TO_CODE.get(dtype, 0),
            *shape.header_shape,
        )

    def _read_header(self, payload: torch.Tensor) -> dict[str, object]:
        """Read the attention payload header without copying q_data."""
        raw = self._payload_buffer(payload)
        magic = bytes(raw[:4])
        offset = 4
        if magic == self._config.MAGIC_RAW:
            ndim, _, dtype_code = struct.unpack_from(">BBB", raw, offset)
            offset += 3
            shape = tuple(struct.unpack_from(">" + "i" * ndim, raw, offset))
            offset += 4 * ndim
            return {
                "raw": True,
                "shape": shape,
                "dtype": self._config.CODE_TO_DTYPE.get(dtype_code, torch.float16),
                "data_offset": offset,
            }
        if magic != self._config.MAGIC_QUANT:
            raise ValueError(f"invalid KVWeave payload magic: {magic!r}")
        qbit, rh, asym, precond, ndim, _, scaling_code, dtype_code = struct.unpack_from(
            ">BBBBBBBB", raw, offset
        )
        offset += 8
        shape = tuple(struct.unpack_from(">" + "i" * ndim, raw, offset))
        offset += 4 * ndim
        shape4d = (shape[1], 1, shape[0], shape[2]) if ndim == 3 else shape
        scales = []
        for _ in range(2):
            size = struct.unpack_from(">I", raw, offset)[0]
            offset += 4
            scales.append(bytes(raw[offset : offset + size]))
            offset += size
        method = {
            value: key for key, value in self._config.SCALING_TO_CODE.items()
        }.get(scaling_code, self.scaling_method)
        return {
            "raw": False,
            "shape4d": shape4d,
            "qbit": qbit,
            "rh": bool(rh),
            "asym": bool(asym),
            "precond": bool(precond),
            "scaling": method,
            "dtype": self._config.CODE_TO_DTYPE.get(dtype_code, torch.float16),
            "k_scales": scales[0],
            "v_scales": scales[1],
            "q_offset": offset,
            "blocks_num": max(1, shape4d[2] // self.block_size),
            "head_num": self._head_num(shape4d[3]),
            "head_dim": self._head_dim(shape4d[3]),
        }

    def _attention_precond(
        self, method: str, rh: bool, precond: bool, tokens: int, hidden: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return the (signs, perm) P/D pair for the attention path, if any.

        The transform length is the quantization chunk size of one layer plane
        (same rule as the fused-K/V path). Serialize and deserialize must derive
        it identically; the header's precond flag is only set when this applies.
        """
        if not (rh and precond):
            return None, None
        size = self._fused_rh_transform_size(
            tokens, hidden, self._head_dim(hidden), method
        )
        return self._config.precond_tensors(size)

    def _head_num(self, hidden: int) -> int:
        return (
            self.num_kv_heads
            if self.num_kv_heads > 1 and hidden % self.num_kv_heads == 0
            else 1
        )

    def _head_dim(self, hidden: int) -> int:
        return self.head_dim or hidden // self._head_num(hidden)

    def _is_attention_shape(self, h_merged: int) -> bool:
        expected_hidden = (
            self.num_kv_heads * self.head_dim if self.head_dim > 0 else h_merged
        )
        return h_merged > 0 and h_merged == expected_hidden

    def _fused_head_dim(self, hidden: int) -> int:
        """Width of one K or V plane in a fused ``[K|V]`` content axis."""
        return hidden // self._fused_head_num(hidden)

    def _fused_head_num(self, hidden: int) -> int:
        """Treat each packed K/V half as its own native quantization head.

        vLLM stores fused attention as ``[NH, K|V, HS]`` flattened to a
        trailing ``CS = 2 * HS`` axis. Passing ``NH`` and ``2*HS`` to the
        native codec incorrectly groups each K/V pair under one scale/RH
        transform. ``2*NH`` heads of width ``HS`` preserves the byte order
        while keeping K and V as independent quantization planes.
        """
        heads = self._head_num(hidden)
        if hidden % (2 * heads) == 0:
            return 2 * heads
        return 1

    def _fused_scale_count(
        self, tokens: int, hidden: int, layers: int, method: str
    ) -> int:
        base = (
            tokens
            if method == "per_token"
            else self._fused_head_dim(hidden)
            if method == "per_channel"
            else 1
        )
        if method != "per_tensor":
            layers *= self._fused_head_num(hidden)
        return max(1, base * layers if layers > 1 else base)

    def _scale_count(self, tokens: int, hidden: int, layers: int, method: str) -> int:
        base = (
            tokens
            if method == "per_token"
            else self._head_dim(hidden)
            if method == "per_channel"
            else 1
        )
        return max(1, base * layers if layers > 1 else base)

    @staticmethod
    def _mamba_layout(
        substate: str, shape: tuple[int, ...], method: str
    ) -> tuple[int, int, int, int]:
        return KVWeaveCodecConfig.mamba_layout(substate, shape, method)

    @staticmethod
    def split_mamba_chunk(
        raw: torch.Tensor,
        layout: tuple[MambaSubStateWireLayout, MambaSubStateWireLayout],
        block_size: int,
        out: MambaChunkSplit | None = None,
    ) -> MambaChunkSplit:
        """Recover real conv/ssm bytes from the opaque synthetic page view.

        When ``out`` is provided its contiguous sub-state tensors receive the
        recovered bytes. This lets engine-driven store use pool scratch rather
        than allocate ordinary CPU tensors for Stage 2.
        """
        conv_layout, ssm_layout = layout
        if block_size <= 0 or raw.shape[-2] % block_size:
            raise ValueError(
                f"chunk_tokens ({raw.shape[-2]}) is not a multiple of block_size ({block_size})"
            )
        is_two_plane = raw.dim() == 4 and int(raw.shape[0]) == 2
        if is_two_plane:
            _, layers, tokens, hidden = map(int, raw.shape)
            page_bytes = 2 * block_size * hidden * raw.element_size()
        elif raw.dim() == 3:
            layers, tokens, hidden = map(int, raw.shape)
            page_bytes = block_size * hidden * raw.element_size()
        else:
            raise ValueError(
                f"expected Mamba chunk shape [2,L,T,H] or [L,T,H], got {tuple(raw.shape)}"
            )
        blocks = tokens // block_size
        blocks = tokens // block_size

        def validate_and_target(
            desc: MambaSubStateWireLayout,
            dtype: torch.dtype,
            target: torch.Tensor | None,
        ) -> torch.Tensor:
            end = desc.byte_offset + desc.byte_length
            if desc.byte_offset < 0 or end > page_bytes:
                raise ValueError("Mamba sub-state byte layout exceeds page size")
            expected_shape = (layers, blocks, *desc.shape)
            if target is None:
                return torch.empty(expected_shape, dtype=dtype)
            if (
                target.shape != expected_shape
                or target.dtype != dtype
                or not target.is_contiguous()
            ):
                raise ValueError("Mamba split out tensor does not match real layout")
            return target

        def read(
            desc: MambaSubStateWireLayout,
            dtype: torch.dtype,
            target: torch.Tensor | None,
        ) -> torch.Tensor:
            destination = validate_and_target(desc, dtype, target)
            destination_bytes = destination.view(torch.uint8).reshape(
                layers, blocks, -1
            )
            end = desc.byte_offset + desc.byte_length
            if not is_two_plane:
                pages = raw.view(torch.uint8).reshape(layers, blocks, page_bytes)
                destination_bytes.copy_(pages[:, :, desc.byte_offset : end])
                return destination

            plane_bytes = block_size * hidden * raw.element_size()
            source_offset = 0
            page_offset = desc.byte_offset
            while source_offset < desc.byte_length:
                plane_index = page_offset // plane_bytes
                plane_offset = page_offset % plane_bytes
                copy_bytes = min(
                    desc.byte_length - source_offset, plane_bytes - plane_offset
                )
                # Vectorized over all (layer, block) pairs at once instead of a
                # per-(layer, block) Python loop -- raw[plane_index] is already
                # contiguous (slicing a contiguous tensor's outermost dim).
                plane_view = (
                    raw[plane_index]
                    .view(torch.uint8)
                    .reshape(layers, blocks, plane_bytes)
                )
                destination_bytes[:, :, source_offset : source_offset + copy_bytes] = (
                    plane_view[:, :, plane_offset : plane_offset + copy_bytes]
                )
                source_offset += copy_bytes
                page_offset += copy_bytes
            return destination

        conv = read(
            conv_layout,
            KVWeaveCodecConfig.mamba_dtype(conv_layout.dtype_str),
            out.conv if out is not None else None,
        )
        ssm = read(
            ssm_layout,
            KVWeaveCodecConfig.mamba_dtype(ssm_layout.dtype_str),
            out.ssm if out is not None else None,
        )
        return MambaChunkSplit(conv, ssm)

    @staticmethod
    def write_mamba_substate_into(
        tensor: torch.Tensor,
        desc: MambaSubStateWireLayout,
        out: torch.Tensor,
        layers: int,
        blocks: int,
        block_size: int,
        hidden_dim: int,
        planes: int,
        output_dtype: torch.dtype,
    ) -> None:
        """Write one real Mamba sub-state's bytes into its region of a
        caller-owned opaque page buffer.

        This is :meth:`merge_mamba_chunk`'s per-substate write step, exposed
        standalone so callers that already have one sub-state's bytes ready
        (e.g. a direct dequantize scatter) can write just that one substate
        without needing the other substate's tensor in hand -- unlike
        :meth:`merge_mamba_chunk`, which always requires both.

        Args:
            tensor: The real sub-state tensor, shape
                ``(layers, blocks, *desc.shape)``.
            desc: The sub-state's byte layout within one page.
            out: Contiguous opaque page buffer to write into, in place.
            layers, blocks: The chunk's layer/block counts.
            block_size: Tokens per block.
            hidden_dim: The opaque page's last-dimension width.
            planes: ``1`` for a single-plane page, ``2`` for a two-plane page.
            output_dtype: The opaque page's element dtype.

        Raises:
            ValueError: If ``tensor``'s byte size does not match
                ``desc.byte_length``, or exceeds the page's byte size.
        """
        page_bytes = planes * block_size * hidden_dim * output_dtype.itemsize
        raw = tensor.contiguous().view(torch.uint8).reshape(layers, blocks, -1)
        end = desc.byte_offset + desc.byte_length
        if raw.shape[-1] != desc.byte_length or end > page_bytes:
            raise ValueError("Mamba sub-state tensor does not match byte layout")
        if planes == 1:
            out.view(torch.uint8).reshape(layers, blocks, page_bytes)[
                :, :, desc.byte_offset : end
            ] = raw
            return
        plane_bytes = block_size * hidden_dim * output_dtype.itemsize
        source_offset = 0
        page_offset = desc.byte_offset
        while source_offset < desc.byte_length:
            plane_index = page_offset // plane_bytes
            plane_offset = page_offset % plane_bytes
            copy_bytes = min(
                desc.byte_length - source_offset,
                plane_bytes - plane_offset,
            )
            # Vectorized over all (layer, block) pairs at once instead
            # of a per-block Python loop -- out[plane_index] is
            # already contiguous (slicing a contiguous tensor's
            # outermost dim).
            dest_view = (
                out[plane_index].view(torch.uint8).reshape(layers, blocks, plane_bytes)
            )
            dest_view[:, :, plane_offset : plane_offset + copy_bytes] = raw[
                :, :, source_offset : source_offset + copy_bytes
            ]
            source_offset += copy_bytes
            page_offset += copy_bytes

    @staticmethod
    def merge_mamba_chunk(
        split: MambaChunkSplit,
        layout: tuple[MambaSubStateWireLayout, MambaSubStateWireLayout],
        block_size: int,
        hidden_dim: int,
        raw_shape: torch.Size | None = None,
        raw_dtype: torch.dtype | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Rebuild the opaque page view, optionally in a caller-owned buffer."""
        conv_layout, ssm_layout = layout
        layers, blocks = map(int, split.conv.shape[:2])
        if split.ssm.shape[:2] != (layers, blocks):
            raise ValueError(
                "conv and ssm chunks have different layer/block dimensions"
            )
        output_dtype = raw_dtype or split.conv.dtype
        planes = 1 if raw_shape is not None and len(raw_shape) == 3 else 2
        page_bytes = planes * block_size * hidden_dim * output_dtype.itemsize
        if out is not None:
            if raw_shape is None or raw_dtype is None:
                raise ValueError("raw_shape and raw_dtype are required with out")
            if (
                out.shape != raw_shape
                or out.dtype != raw_dtype
                or not out.is_contiguous()
            ):
                raise ValueError(
                    "out must be a contiguous tensor matching raw_shape/raw_dtype"
                )
            _KVWeaveCodec.write_mamba_substate_into(
                split.conv,
                conv_layout,
                out,
                layers,
                blocks,
                block_size,
                hidden_dim,
                planes,
                output_dtype,
            )
            _KVWeaveCodec.write_mamba_substate_into(
                split.ssm,
                ssm_layout,
                out,
                layers,
                blocks,
                block_size,
                hidden_dim,
                planes,
                output_dtype,
            )
            return out
        pages = torch.zeros(layers, blocks, page_bytes, dtype=torch.uint8)
        for tensor, desc in ((split.conv, conv_layout), (split.ssm, ssm_layout)):
            raw = tensor.contiguous().view(torch.uint8).reshape(layers, blocks, -1)
            end = desc.byte_offset + desc.byte_length
            if raw.shape[-1] != desc.byte_length or end > page_bytes:
                raise ValueError("Mamba sub-state tensor does not match byte layout")
            pages[:, :, desc.byte_offset : end] = raw
        if raw_shape is not None and len(raw_shape) == 3:
            return pages.view(output_dtype).reshape(raw_shape).contiguous()
        return (
            pages.view(split.conv.dtype)
            .reshape(layers, blocks, 2, block_size, hidden_dim)
            .permute(2, 0, 1, 3, 4)
            .reshape(2, layers, blocks * block_size, hidden_dim)
            .contiguous()
        )

    @staticmethod
    def _mamba_state_geometry(
        shape: tuple[int, ...], substate: str, scaling_method: str
    ) -> tuple[int, int, int]:
        """Native geometry ``(blocks_num, heads, head_dim)`` of a dense Mamba sub-state."""
        blocks_num, heads, head_dim, _ = _KVWeaveCodec._mamba_layout(
            substate, shape, scaling_method
        )
        return blocks_num, heads, head_dim

    @staticmethod
    def _mamba_state_params(
        shape: tuple[int, ...],
        dtype: torch.dtype,
        substate: str,
        scaling_method: str,
        asym: bool,
        qbit: int,
    ) -> tuple[bytes, int, int, int]:
        """Header and native geometry for quantizing one Mamba sub-state.

        Args:
            shape: Dense sub-state shape ``(layers, blocks, *tail)``.
            dtype: Sub-state dtype.
            substate: ``"conv"`` or ``"ssm"``.
            scaling_method: ``per_tensor`` / ``per_channel`` / ``per_token``.
            asym: Whether asymmetric quantization is on.
            qbit: Quantization bit width.

        Returns:
            ``(header, blocks_num, heads, head_dim)``. Shared by every Mamba
            encode entry so their payloads cannot drift apart.
        """
        blocks_num, heads, head_dim = _KVWeaveCodec._mamba_state_geometry(
            shape, substate, scaling_method
        )
        flags = KVWeaveCodecConfig.MAMBA_FLAG_ASYM if asym else 0
        header = KVWeaveCodecConfig.MAMBA_MAGIC + struct.pack(
            ">BBBBBB" + "i" * len(shape),
            qbit,
            KVWeaveCodecConfig.DTYPE_TO_CODE[dtype],
            flags,
            KVWeaveCodecConfig.SCALING_TO_CODE[scaling_method],
            KVWeaveCodecConfig.SUBSTATE_TO_CODE[substate],
            len(shape),
            *shape,
        )
        return header, blocks_num, heads, head_dim

    @staticmethod
    def _quantize_mamba_substate_payload(
        tensor: torch.Tensor,
        *,
        substate: str,
        scaling_method: str,
        asym: bool,
        qbit: int = KVWeaveCodecConfig.MAMBA_QBIT,
        device: str = "cpu",
        num_threads: int = 0,
    ) -> bytes:
        """Quantize one real Mamba sub-state with native state kernels."""
        if tensor.dtype not in KVWeaveCodecConfig.DTYPE_TO_CODE:
            raise ValueError(
                f"unsupported dtype for 4-bit quantization: {tensor.dtype}"
            )
        if substate not in KVWeaveCodecConfig.SUBSTATE_TO_CODE:
            raise ValueError(f"unsupported substate: {substate!r}")
        if scaling_method not in KVWeaveCodecConfig.SCALING_TO_CODE:
            raise ValueError(f"unsupported scaling_method: {scaling_method!r}")
        if tensor.dim() < 2:
            raise ValueError("invalid Mamba tensor")
        work = tensor.detach().to("cpu").contiguous()
        shape = tuple(int(dim) for dim in work.shape)
        header, blocks, heads, head_dim = _KVWeaveCodec._mamba_state_params(
            shape, work.dtype, substate, scaling_method, asym, qbit
        )
        native = _resolve_native(device)
        payload = bytes(
            native.kvweave_serialize_chunk_state(
                work.view(-1),
                header,
                KVWeaveCodecConfig.next_scale_id(),
                qbit=qbit,
                blocks_num=blocks,
                block_size=1,
                head_num=heads,
                head_dim=head_dim,
                num_layers=shape[0],
                asym=asym,
                scaling_method=scaling_method,
                **_cpu_thread_kwargs(device, num_threads),
            )
        )
        raw_bytes = work.numel() * work.element_size()
        logger.debug(
            "Mamba quantize %s shape=%s dtype=%s qbit=%d raw_bytes=%d "
            "payload_bytes=%d ratio=%.4f",
            substate,
            shape,
            work.dtype,
            qbit,
            raw_bytes,
            len(payload),
            len(payload) / raw_bytes if raw_bytes else 0.0,
        )
        return payload

    @staticmethod
    def _quantize_mamba_ssm_direct(
        raw_chunk: torch.Tensor,
        ssm_layout: MambaSubStateWireLayout,
        block_size: int,
        layers: int,
        blocks: int,
        *,
        scaling_method: str,
        asym: bool,
        qbit: int,
        num_threads: int = 0,
    ) -> bytes:
        """Quantize the ssm sub-state straight out of the opaque page tensor.

        Zero-copy counterpart of :meth:`_quantize_mamba_substate_payload`:
        reads directly from ``raw_chunk``'s ssm byte range instead of first
        gathering a real ssm tensor via :meth:`split_mamba_chunk`. Supports
        both single-plane and two-plane chunks. Callers must check
        :meth:`supports_mamba_ssm_direct` first.
        """
        ssm_dtype = KVWeaveCodecConfig.mamba_dtype(ssm_layout.dtype_str)
        shape = (layers, blocks, *ssm_layout.shape)
        header, blocks_num, heads, head_dim = _KVWeaveCodec._mamba_state_params(
            shape, ssm_dtype, "ssm", scaling_method, asym, qbit
        )
        is_two_plane = raw_chunk.dim() == 4 and int(raw_chunk.shape[0]) == 2
        page_bytes = block_size * raw_chunk.shape[-1] * raw_chunk.element_size()
        if is_two_plane:
            page_bytes *= 2
        elem_size = ssm_dtype.itemsize
        rows_per_page = ssm_layout.byte_length // elem_size // head_dim
        native = _resolve_native("cpu")
        payload = bytes(
            native.kvweave_serialize_mamba_page_substate_direct(
                raw_chunk,
                page_bytes,
                ssm_layout.byte_offset,
                head_dim,
                rows_per_page,
                layers,
                blocks,
                is_two_plane,
                header,
                KVWeaveCodecConfig.next_scale_id(),
                qbit=qbit,
                blocks_num=blocks_num,
                block_size=1,
                head_num=heads,
                head_dim=head_dim,
                asym=asym,
                scaling_method=scaling_method,
                substate_dtype=ssm_dtype,
                col_offset=0,
                **_cpu_thread_kwargs("cpu", num_threads),
            )
        )
        logger.debug(
            "Mamba quantize ssm (direct) shape=%s dtype=%s qbit=%d payload_bytes=%d",
            shape,
            ssm_dtype,
            qbit,
            len(payload),
        )
        return payload

    @staticmethod
    def _dequantize_mamba_ssm_direct_into(
        ssm_payload: bytes,
        ssm_layout: MambaSubStateWireLayout,
        block_size: int,
        target: torch.Tensor,
        num_threads: int = 0,
    ) -> None:
        """Dequantize an ssm payload straight into the opaque page tensor.

        Zero-copy counterpart of :meth:`dequantize_mamba_substate_4bit`
        followed by :meth:`merge_mamba_chunk`'s ssm write: scatters directly
        into ``target``'s ssm byte range instead of materializing an
        independent ssm tensor first. Eligible token rows and channel tiles
        use per-thread scratch.
        ``target`` must be a contiguous opaque
        page tensor (the same shape/dtype :meth:`merge_mamba_chunk` would
        produce). Two-plane scaling support depends on the native capability.
        """
        p = _KVWeaveCodec._read_mamba_substate_payload(ssm_payload)
        _KVWeaveCodec._dequantize_mamba_ssm_direct_into_parsed(
            p, ssm_layout, block_size, target, num_threads=num_threads
        )

    @staticmethod
    def _dequantize_mamba_ssm_direct_into_parsed(
        parsed_ssm_payload: dict[str, object],
        ssm_layout: MambaSubStateWireLayout,
        block_size: int,
        target: torch.Tensor,
        num_threads: int = 0,
    ) -> None:
        """Same as :meth:`_dequantize_mamba_ssm_direct_into`, but takes an
        already-:meth:`_read_mamba_substate_payload`-parsed payload to avoid
        parsing the payload header twice when the caller needed to inspect
        it first to decide whether the direct path applies.

        ``target`` may be a contiguous single-plane or two-plane opaque page
        tensor. The caller must verify scaling support from the payload and
        native capabilities before selecting the direct decode path.
        """
        p = parsed_ssm_payload
        is_two_plane = target.dim() == 4 and int(target.shape[0]) == 2
        page_bytes = block_size * target.shape[-1] * target.element_size()
        if is_two_plane:
            page_bytes *= 2
        head_dim = p["head_dim"]
        elem_size = p["output_dtype"].itemsize
        rows_per_page = ssm_layout.byte_length // elem_size // head_dim
        native = _resolve_native("cpu")
        native.kvweave_dequantize_mamba_page_substate_direct(
            p["q_data"],
            p["scales"],
            target,
            page_bytes,
            ssm_layout.byte_offset,
            head_dim,
            rows_per_page,
            p["num_layers"],
            p["num_blocks"],
            is_two_plane,
            qbit=p["qbit"],
            blocks_num=p["blocks_num"],
            block_size=1,
            head_num=p["head_num"],
            head_dim=head_dim,
            asym=p["asym"],
            scaling_method=p["scaling_method"],
            substate_dtype=p["output_dtype"],
            col_offset=0,
            **_cpu_thread_kwargs("cpu", num_threads),
        )

    @staticmethod
    def _quantize_mamba_conv_qkv_direct(
        raw_chunk: torch.Tensor,
        conv_layout: MambaSubStateWireLayout,
        conv_qkv_split: ConvQKVSplit,
        block_size: int,
        layers: int,
        blocks: int,
        *,
        scaling_method: str,
        asym: bool,
        qbit: int,
        num_threads: int = 0,
    ) -> bytes:
        """Quantize conv's query/key/value segments straight out of the
        opaque page tensor, as a 3-way bundle (see :meth:`pack_conv_qkv_payloads`).

        Zero-copy counterpart of :meth:`_split_conv_qkv` followed by
        :meth:`_quantize_mamba_substate_payload` for each segment: each
        segment is quantized by reading its column sub-range directly out of
        ``raw_chunk``'s conv byte region instead of first gathering a real
        conv tensor via :meth:`split_mamba_chunk` and slicing it. Supports
        both single-plane and two-plane chunks (conv's byte range always
        fits entirely within plane 0 for every known Mamba layout -- see the
        Phase 3 design doc -- so the two-plane case is handled by treating
        ``raw_chunk[0]`` as an ordinary single-plane 3-D tensor with
        ``page_bytes`` halved to one plane's size, reusing the single-plane
        native kernel unchanged). Compatible native builds fuse Q/K/V
        per_token rows and per_channel tiles. Callers must check
        :meth:`supports_mamba_conv_direct` first.
        """
        conv_dtype = KVWeaveCodecConfig.mamba_dtype(conv_layout.dtype_str)
        conv_dim = conv_layout.shape[-1]
        key_dim, value_dim = conv_qkv_split.key_dim, conv_qkv_split.value_dim
        if conv_dim != key_dim * 2 + value_dim:
            raise ValueError(
                f"conv_state last dim ({conv_dim}) does not match "
                f"key_dim*2 + value_dim ({key_dim * 2 + value_dim})"
            )
        kernel_hist = conv_layout.shape[-2]
        elem_size = conv_dtype.itemsize
        rows_per_page = conv_layout.byte_length // elem_size // conv_dim
        is_two_plane = raw_chunk.dim() == 4 and int(raw_chunk.shape[0]) == 2
        hidden = raw_chunk.shape[-1]
        page_bytes = block_size * hidden * raw_chunk.element_size()
        if is_two_plane:
            # This expression already measures one plane, not the full page.
            native_raw = raw_chunk[0]
        else:
            native_raw = raw_chunk
        if conv_layout.byte_offset + conv_layout.byte_length > page_bytes:
            raise ValueError(
                "conv's byte range does not fit within plane 0 -- the "
                "direct conv path assumes conv always fits in a single "
                "plane; caller must have validated this via "
                "supports_mamba_conv_direct before calling this method."
            )
        native = _resolve_native("cpu")

        segments = (
            ("query", 0, key_dim),
            ("key", key_dim, key_dim),
            ("value", 2 * key_dim, value_dim),
        )
        payloads: list[bytes] = []
        for _name, col_offset, seg_dim in segments:
            header, blocks_num, heads, head_dim = _KVWeaveCodec._mamba_state_params(
                (layers, blocks, kernel_hist, seg_dim),
                conv_dtype,
                "conv",
                scaling_method,
                asym,
                qbit,
            )
            payload = bytes(
                native.kvweave_serialize_mamba_page_substate_direct(
                    native_raw,
                    page_bytes,
                    conv_layout.byte_offset,
                    conv_dim,
                    rows_per_page,
                    layers,
                    blocks,
                    False,
                    header,
                    KVWeaveCodecConfig.next_scale_id(),
                    qbit=qbit,
                    blocks_num=blocks_num,
                    block_size=1,
                    head_num=heads,
                    head_dim=head_dim,
                    asym=asym,
                    scaling_method=scaling_method,
                    substate_dtype=conv_dtype,
                    col_offset=col_offset,
                    **_cpu_thread_kwargs("cpu", num_threads),
                )
            )
            payloads.append(payload)
        return _KVWeaveCodec.pack_conv_qkv_payloads(*payloads)

    @staticmethod
    def _dequantize_mamba_conv_qkv_direct_into(
        conv_qkv_payload: bytes,
        conv_layout: MambaSubStateWireLayout,
        block_size: int,
        target: torch.Tensor,
        num_threads: int = 0,
    ) -> None:
        """Dequantize conv's 3-way query/key/value bundle straight into the
        opaque page tensor.

        Zero-copy counterpart of three :meth:`dequantize_mamba_substate_4bit`
        calls followed by ``torch.cat`` and :meth:`merge_mamba_chunk`'s conv
        write: scatters each segment directly into ``target``'s conv byte
        region instead of materializing independent q/k/v tensors and
        concatenating them first. ``target`` may be a contiguous
        single-plane or two-plane opaque page tensor -- conv's byte range
        always fits entirely within plane 0 (see the Phase 3 design doc),
        so the two-plane case is handled by scattering into ``target[0]``
        as an ordinary single-plane 3-D tensor with ``page_bytes`` halved,
        reusing the single-plane native kernel unchanged. Callers must
        check :meth:`supports_mamba_conv_direct` first. Each segment's own
        self-describing header gives its width, so query/key/value column
        offsets are derived in order (query=0, key=query's width, etc.)
        without needing the caller to pass ``ConvQKVSplit`` separately.

        """
        conv_dim = conv_layout.shape[-1]
        is_two_plane = target.dim() == 4 and int(target.shape[0]) == 2
        page_bytes = block_size * target.shape[-1] * target.element_size()
        if is_two_plane:
            native_target = target[0]
        else:
            native_target = target
        if conv_layout.byte_offset + conv_layout.byte_length > page_bytes:
            raise ValueError(
                "conv's byte range does not fit within plane 0 -- the "
                "direct conv path assumes conv always fits in a single "
                "plane; caller must have validated this via "
                "supports_mamba_conv_direct before calling this method."
            )
        native = _resolve_native("cpu")
        col_offset = 0
        for payload in _KVWeaveCodec.unpack_conv_qkv_payloads(conv_qkv_payload):
            p = _KVWeaveCodec._read_mamba_substate_payload(payload)
            head_dim = p["head_dim"]
            elem_size = p["output_dtype"].itemsize
            rows_per_page = conv_layout.byte_length // elem_size // conv_dim
            native.kvweave_dequantize_mamba_page_substate_direct(
                p["q_data"],
                p["scales"],
                native_target,
                page_bytes,
                conv_layout.byte_offset,
                conv_dim,
                rows_per_page,
                p["num_layers"],
                p["num_blocks"],
                False,
                qbit=p["qbit"],
                blocks_num=p["blocks_num"],
                block_size=1,
                head_num=p["head_num"],
                head_dim=head_dim,
                asym=p["asym"],
                scaling_method=p["scaling_method"],
                substate_dtype=p["output_dtype"],
                col_offset=col_offset,
                **_cpu_thread_kwargs("cpu", num_threads),
            )
            col_offset += head_dim

    @staticmethod
    def _quantize_mamba_substates_batch_xpu(jobs: list[dict]) -> list[bytes]:
        """Batch >=2 independent Mamba substate quantize jobs into one XPU
        round trip via ``kvweave_quant_xpu.kvweave_serialize_chunk_state_multi``.

        Each ``job`` dict carries the same per-item inputs
        :meth:`_quantize_mamba_substate_payload` takes (``tensor``,
        ``substate``, ``scaling_method``, ``asym``, ``qbit``).
        Produces byte-identical payloads to calling
        ``quantize_mamba_substate_4bit(..., device="xpu")`` once per job --
        this only collapses the redundant per-job H2D upload/D2H download
        into one combined transfer, never changes the wire format. All jobs
        must share one tensor dtype (enforced by the native entry point);
        callers group jobs by dtype first (see :meth:`_quantize_mamba_jobs`).
        """
        native = _resolve_native("xpu")
        works, headers = [], []
        blocks_list, block_sizes, head_nums, head_dims = [], [], [], []
        num_layers_list, asym_list, scaling_list = [], [], []
        for job in jobs:
            tensor = job["tensor"]
            work = tensor.detach().to("cpu").contiguous()
            shape = tuple(int(dim) for dim in work.shape)
            header, blocks, heads, head_dim = _KVWeaveCodec._mamba_state_params(
                shape,
                work.dtype,
                job["substate"],
                job["scaling_method"],
                job["asym"],
                job["qbit"],
            )
            works.append(work.view(-1))
            headers.append(header)
            blocks_list.append(blocks)
            block_sizes.append(1)
            head_nums.append(heads)
            head_dims.append(head_dim)
            num_layers_list.append(shape[0])
            asym_list.append(job["asym"])
            scaling_list.append(job["scaling_method"])
        return list(
            native.kvweave_serialize_chunk_state_multi(
                works,
                headers,
                [0] * len(jobs),
                [job["qbit"] for job in jobs],
                blocks_list,
                block_sizes,
                head_nums,
                head_dims,
                num_layers_list,
                [False] * len(jobs),
                asym_list,
                scaling_list,
                [None] * len(jobs),
                [None] * len(jobs),
            )
        )

    @staticmethod
    def _quantize_mamba_jobs(
        jobs: list[dict], device: str, num_threads: int = 0
    ) -> list[bytes]:
        """Quantize N independent Mamba substate jobs (e.g. conv-query/
        conv-key/conv-value/ssm), batching same-dtype groups into a single
        XPU round trip when ``device == "xpu"``. CPU device, a single job,
        or a dtype-singleton group all fall back to one native call per job
        -- unchanged from the pre-batching behavior, since there is no
        transfer to save in those cases.
        """
        if device != "xpu" or len(jobs) <= 1:
            return [
                _KVWeaveCodec.quantize_mamba_substate_4bit(
                    job["tensor"],
                    substate=job["substate"],
                    scaling_method=job["scaling_method"],
                    asym=job["asym"],
                    qbit=job["qbit"],
                    device=device,
                    num_threads=num_threads,
                )
                for job in jobs
            ]
        results: list[bytes] = [b""] * len(jobs)
        groups: dict[torch.dtype, list[int]] = {}
        for idx, job in enumerate(jobs):
            groups.setdefault(job["tensor"].dtype, []).append(idx)
        for indices in groups.values():
            if len(indices) == 1:
                idx = indices[0]
                job = jobs[idx]
                results[idx] = _KVWeaveCodec.quantize_mamba_substate_4bit(
                    job["tensor"],
                    substate=job["substate"],
                    scaling_method=job["scaling_method"],
                    asym=job["asym"],
                    qbit=job["qbit"],
                    device=device,
                    num_threads=num_threads,
                )
                continue
            batch_payloads = _KVWeaveCodec._quantize_mamba_substates_batch_xpu(
                [jobs[i] for i in indices]
            )
            for idx, payload in zip(indices, batch_payloads):
                results[idx] = payload
        return results

    @staticmethod
    def _decode_mamba_substate(
        flagged_payload: bytes,
        layout: MambaSubStateWireLayout,
        layers: int,
        blocks: int,
        device: str = "cpu",
        num_threads: int = 0,
    ) -> torch.Tensor:
        """Decode one sub-state payload, honoring its leading quant-enabled flag.

        DEBUG ONLY dispatch (see ``LMCACHE_MP_KVWEAVE_CONV_QUANT_ENABLED``/
        ``SSM_QUANT_ENABLED``): a leading ``\\x00`` byte means ``encode_chunk``
        skipped 4-bit quantization for this sub-state and wrote its real
        bytes verbatim; ``\\x01`` means the rest is a normal MQ01 payload.
        """
        view = memoryview(flagged_payload)
        flag, payload = view[0], view[1:]
        if flag == 0:
            dtype = KVWeaveCodecConfig.mamba_dtype(layout.dtype_str)
            if len(payload) == 0:
                # A single-state group's empty ssm side (zero bytes long);
                # torch.frombuffer rejects an empty buffer.
                return torch.empty((layers, blocks, *layout.shape), dtype=dtype)
            return torch.frombuffer(payload, dtype=dtype).reshape(
                layers, blocks, *layout.shape
            )
        if flag == 2:
            return (
                torch.frombuffer(payload, dtype=torch.float16)
                .reshape(layers, blocks, *layout.shape)
                .to(dtype=KVWeaveCodecConfig.mamba_dtype(layout.dtype_str))
            )
        if flag == 3:  # spectral (svd) ssm: framed GSP1, self-describing
            # decode needs only the weight tables: those of the codec encoding here, else from the environment
            ssm = _svd_codec(
                _SVD_LAST_OPTIONS[0] if _SVD_LAST_OPTIONS else SvdOptions.from_env()
            ).decode_framed(payload)
            if tuple(ssm.shape) != (layers, blocks, *layout.shape):
                raise RuntimeError(
                    f"svd ssm payload decoded to {tuple(ssm.shape)}, expected {(layers, blocks, *layout.shape)}"
                )
            return ssm.to(
                device=device, dtype=KVWeaveCodecConfig.mamba_dtype(layout.dtype_str)
            )
        return _KVWeaveCodec.dequantize_mamba_substate_4bit(
            payload, device=device, num_threads=num_threads
        )

    @staticmethod
    def _decode_conv_substate(
        flagged_payload: bytes,
        layout: MambaSubStateWireLayout,
        layers: int,
        blocks: int,
        device: str = "cpu",
        num_threads: int = 0,
    ) -> torch.Tensor:
        """Decode conv_state's payload, honoring its leading quant-enabled flag.

        Mirrors :meth:`_decode_mamba_substate`, except the ``\\x01``
        (quantized) branch's payload is a 3-way query/key/value bundle (see
        :meth:`_split_conv_qkv`/:meth:`pack_conv_qkv_payloads`) rather than a
        single MQ01 payload: each sub-tensor is self-describing and decoded
        independently, then concatenated back along the last (``conv_dim``)
        dimension. conv never produces flag ``2`` (that fp16 fallback is
        ssm-only, see ``encode_chunk``), but it's handled the same way as
        ``_decode_mamba_substate`` for symmetry.
        """
        view = memoryview(flagged_payload)
        flag, payload = view[0], view[1:]
        if flag == 0:
            dtype = KVWeaveCodecConfig.mamba_dtype(layout.dtype_str)
            if len(payload) == 0:
                # A single-state group's empty ssm side (zero bytes long);
                # torch.frombuffer rejects an empty buffer.
                return torch.empty((layers, blocks, *layout.shape), dtype=dtype)
            return torch.frombuffer(payload, dtype=dtype).reshape(
                layers, blocks, *layout.shape
            )
        if flag == 2:
            return (
                torch.frombuffer(payload, dtype=torch.float16)
                .reshape(layers, blocks, *layout.shape)
                .to(dtype=KVWeaveCodecConfig.mamba_dtype(layout.dtype_str))
            )
        query, key, value = _KVWeaveCodec.unpack_conv_qkv_payloads(payload)
        return torch.cat(
            [
                _KVWeaveCodec.dequantize_mamba_substate_4bit(
                    sub, device=device, num_threads=num_threads
                )
                for sub in (query, key, value)
            ],
            dim=-1,
        )

    @staticmethod
    def _read_mamba_substate_payload(payload) -> dict[str, object]:
        """Read a native Mamba sub-state payload header without copying q_data.

        Split out of :meth:`dequantize_mamba_substate_4bit` so several
        payloads' native calls can be batched into one XPU round trip while
        the metadata decode stays single-sourced between the batched and
        single-item paths.
        """
        view = memoryview(payload)
        magic = bytes(view[:4])
        if magic != KVWeaveCodecConfig.MAMBA_MAGIC:
            raise ValueError(f"unrecognized payload magic: {magic!r}")
        qbit, dtype_code, flags, scaling_code, substate_code, ndim = struct.unpack_from(
            ">BBBBBB", view, 4
        )
        scaling_map = {v: k for k, v in KVWeaveCodecConfig.SCALING_TO_CODE.items()}
        substate_map = {v: k for k, v in KVWeaveCodecConfig.SUBSTATE_TO_CODE.items()}
        if qbit not in {4, 8} or dtype_code not in KVWeaveCodecConfig.CODE_TO_DTYPE:
            raise ValueError("unsupported qbit or dtype in Mamba payload")
        if scaling_code not in scaling_map or substate_code not in substate_map:
            raise ValueError("unsupported scaling method or substate in Mamba payload")
        offset = 10
        shape = tuple(struct.unpack_from(">" + "i" * ndim, view, offset))
        offset += 4 * ndim
        scaling = scaling_map[scaling_code]
        substate = substate_map[substate_code]
        numel = 1
        for dim in shape:
            numel *= dim
        num_layers = shape[0]
        num_blocks = shape[1]
        if flags & KVWeaveCodecConfig.MAMBA_FLAG_RH:
            raise ValueError(
                "Mamba payload was written with the retired RH rotation; "
                "clear the LMCache cache written by the older version"
            )
        blocks, heads, head_dim = _KVWeaveCodec._mamba_state_geometry(
            shape, substate, scaling
        )
        (scale_size,) = struct.unpack_from(">I", view, offset)
        offset += 4
        scales = bytes(view[offset : offset + scale_size])
        offset += scale_size
        output_dtype = KVWeaveCodecConfig.CODE_TO_DTYPE[dtype_code]
        q_data = torch.frombuffer(view[offset:], dtype=torch.int8)
        return {
            "qbit": qbit,
            "blocks_num": blocks,
            "head_num": heads,
            "head_dim": head_dim,
            "num_layers": num_layers,
            "num_blocks": num_blocks,
            "h_merged": numel // (num_layers * num_blocks),
            "asym": bool(flags & KVWeaveCodecConfig.MAMBA_FLAG_ASYM),
            "scaling_method": scaling,
            "output_dtype": output_dtype,
            "q_data": q_data,
            "scales": scales,
            "shape": shape,
        }

    @staticmethod
    def dequantize_mamba_substate_4bit(
        payload: bytes, device: str = "cpu", num_threads: int = 0
    ) -> torch.Tensor:
        """Decode a self-describing native Mamba sub-state payload."""
        p = _KVWeaveCodec._read_mamba_substate_payload(payload)
        native = _resolve_native(device)
        restored = native.kvweave_dequantize_chunk_state(
            p["q_data"],
            p["scales"],
            p["num_layers"],
            p["num_blocks"],
            p["h_merged"],
            qbit=p["qbit"],
            blocks_num=p["blocks_num"],
            block_size=1,
            head_num=p["head_num"],
            head_dim=p["head_dim"],
            asym=p["asym"],
            scaling_method=p["scaling_method"],
            output_dtype=p["output_dtype"],
            **_cpu_thread_kwargs(device, num_threads),
        )
        return restored.reshape(p["shape"])

    @staticmethod
    def _dequantize_mamba_substates_batch_xpu(
        parsed_list: list[dict],
    ) -> list[torch.Tensor]:
        """Batch >=2 already-parsed Mamba substate specs into one XPU
        dequantize round trip via
        ``kvweave_quant_xpu.kvweave_dequantize_chunk_state_multi``. Requires
        all items share one output dtype (enforced by the native entry
        point); callers group parsed specs by output dtype first (see
        :meth:`_dequantize_mamba_payloads`).
        """
        native = _resolve_native("xpu")
        results = native.kvweave_dequantize_chunk_state_multi(
            [p["q_data"] for p in parsed_list],
            [p["scales"] for p in parsed_list],
            [p["num_layers"] for p in parsed_list],
            [p["num_blocks"] for p in parsed_list],
            [p["h_merged"] for p in parsed_list],
            [p["qbit"] for p in parsed_list],
            [p["blocks_num"] for p in parsed_list],
            [1] * len(parsed_list),
            [p["head_num"] for p in parsed_list],
            [p["head_dim"] for p in parsed_list],
            [False] * len(parsed_list),
            [p["asym"] for p in parsed_list],
            [p["scaling_method"] for p in parsed_list],
            [p["output_dtype"] for p in parsed_list],
            [None] * len(parsed_list),
            [None] * len(parsed_list),
        )
        return [r.reshape(p["shape"]) for r, p in zip(results, parsed_list)]

    @staticmethod
    def _dequantize_mamba_payloads(
        payloads: list[bytes], device: str, num_threads: int = 0
    ) -> list[torch.Tensor]:
        """Dequantize N independent Mamba substate payloads, batching
        same-output-dtype groups into a single XPU round trip when
        ``device == "xpu"`` (mirrors :meth:`_quantize_mamba_jobs`). CPU
        device, a single payload, or a dtype-singleton group all fall back
        to one native call per payload -- unchanged behavior, since there
        is no transfer to save in those cases.
        """
        if device != "xpu" or len(payloads) <= 1:
            return [
                _KVWeaveCodec.dequantize_mamba_substate_4bit(
                    p, device=device, num_threads=num_threads
                )
                for p in payloads
            ]
        parsed_list = [_KVWeaveCodec._read_mamba_substate_payload(p) for p in payloads]
        results: list[torch.Tensor] = [None] * len(payloads)  # type: ignore[list-item]
        groups: dict[torch.dtype, list[int]] = {}
        for idx, parsed in enumerate(parsed_list):
            groups.setdefault(parsed["output_dtype"], []).append(idx)
        native = _resolve_native("xpu")
        for indices in groups.values():
            if len(indices) == 1:
                idx = indices[0]
                p = parsed_list[idx]
                restored = native.kvweave_dequantize_chunk_state(
                    p["q_data"],
                    p["scales"],
                    p["num_layers"],
                    p["num_blocks"],
                    p["h_merged"],
                    qbit=p["qbit"],
                    blocks_num=p["blocks_num"],
                    block_size=1,
                    head_num=p["head_num"],
                    head_dim=p["head_dim"],
                    asym=p["asym"],
                    scaling_method=p["scaling_method"],
                    output_dtype=p["output_dtype"],
                )
                results[idx] = restored.reshape(p["shape"])
                continue
            batch_results = _KVWeaveCodec._dequantize_mamba_substates_batch_xpu(
                [parsed_list[i] for i in indices]
            )
            for idx, r in zip(indices, batch_results):
                results[idx] = r
        return results

    @staticmethod
    def _decode_mamba_substates_xpu_batched(
        conv_payload: bytes,
        ssm_payload: bytes,
        conv_layout: MambaSubStateWireLayout,
        ssm_layout: MambaSubStateWireLayout,
        layers: int,
        blocks: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """XPU fast path for :meth:`decode_chunk`'s Mamba branch: collects
        every substate payload that needs a native dequantize call (conv's
        query/key/value when quantized, ssm when quantized) and dequantizes
        them together via :meth:`_dequantize_mamba_payloads`'s batching,
        instead of each substate independently round-tripping to the
        device. Falls back to :meth:`_decode_conv_substate`/
        :meth:`_decode_mamba_substate` for a substate whose flag byte says
        it was never natively quantized (flag 0/2) -- those never touch the
        device either way, so there is nothing to batch there.
        """
        conv_flag = conv_payload[0]
        ssm_flag = ssm_payload[0]

        native_payloads: list[bytes] = []
        conv_indices: tuple[int, int, int] | None = None
        ssm_index: int | None = None
        if conv_flag == 1:
            qkv = _KVWeaveCodec.unpack_conv_qkv_payloads(conv_payload[1:])
            conv_indices = (0, 1, 2)
            native_payloads.extend(qkv)
        if ssm_flag == 1:
            ssm_index = len(native_payloads)
            native_payloads.append(ssm_payload[1:])

        dequantized = (
            _KVWeaveCodec._dequantize_mamba_payloads(native_payloads, device="xpu")
            if native_payloads
            else []
        )

        if conv_indices is not None:
            conv = torch.cat([dequantized[i] for i in conv_indices], dim=-1)
        else:
            conv = _KVWeaveCodec._decode_conv_substate(
                conv_payload, conv_layout, layers, blocks, device="xpu"
            )

        if ssm_index is not None:
            ssm = dequantized[ssm_index]
        else:
            ssm = _KVWeaveCodec._decode_mamba_substate(
                ssm_payload, ssm_layout, layers, blocks, device="xpu"
            )

        return conv, ssm

    @staticmethod
    def quantize_mamba_substate_4bit(
        tensor: torch.Tensor,
        *,
        substate: str,
        scaling_method: str = "per_tensor",
        asym: bool = False,
        qbit: int = KVWeaveCodecConfig.MAMBA_QBIT,
        device: str = "cpu",
        num_threads: int = 0,
    ) -> bytes:
        """Quantize a Mamba sub-state using the verified state layout contract."""
        return _KVWeaveCodec._quantize_mamba_substate_payload(
            tensor,
            substate=substate,
            scaling_method=scaling_method,
            asym=asym,
            qbit=qbit,
            device=device,
            num_threads=num_threads,
        )

    @staticmethod
    def _estimate_substate_quantized_size(
        substate_name: str,
        shape: tuple[int, ...],
        dtype_str: str,
        scaling_method: str,
        qbit: int,
        quant_enabled: bool = True,
    ) -> int:
        """Estimate one sub-state tensor's upper-bound serialized byte size.

        Shared by :meth:`estimate_mamba_serialized_size`'s ssm branch and its
        per-sub-tensor conv q/k/v branch (see :meth:`_split_conv_qkv`) --
        both need the same native-payload-size formula, just applied to a
        differently-shaped tensor.

        Args:
            substate_name: ``"conv"`` or ``"ssm"`` (selects the native
                ``mamba_layout`` grouping rule).
            shape: The full ``(layers, blocks, *tail)`` shape being sized.
            dtype_str: The tensor's real wire dtype, as ``str(torch.dtype)``.
            scaling_method: This sub-state's configured scaling method.
            qbit: This sub-state's configured quantization bit width.
            quant_enabled: This sub-state's resolved
                ``LMCACHE_MP_KVWEAVE_CONV_QUANT_ENABLED``/``SSM_QUANT_ENABLED``
                value (read once via ``MambaCodecOptions.from_env()`` at
                registration and fixed for the group's lifetime -- it is not
                re-read per store call, so ``encode_chunk`` can never switch
                branches after registration). When ``True`` (the default),
                only the quantized-payload upper bound is sized, since
                ``encode_chunk`` will never fall back to raw bytes for this
                sub-state. When ``False``, only the raw byte size is sized.

        Returns:
            The quantized-payload upper bound, or the raw (unquantized)
            byte size when ``quant_enabled`` is ``False`` -- whichever
            branch ``encode_chunk`` will actually take for this sub-state.
        """
        layers, blocks = shape[0], shape[1]
        elements = (
            layers * blocks * max(int(np.prod(shape[2:])) if len(shape) > 2 else 1, 1)
        )
        raw_size = elements * KVWeaveCodecConfig.mamba_dtype(dtype_str).itemsize
        if not quant_enabled:
            return raw_size
        native_blocks, _, native_head_dim, _ = _KVWeaveCodec._mamba_layout(
            substate_name, shape, scaling_method
        )
        if scaling_method == "per_tensor":
            native_chunks = 1
        elif scaling_method == "per_channel":
            native_chunks = native_head_dim
        else:
            native_chunks = native_blocks
        scale_blob = 4 + layers * (4 + native_chunks * 12)
        quantized_size = (
            elements * 2
            if qbit == 16
            else 10
            + 4 * len(shape)
            + scale_blob
            + KVWeaveCodecConfig.quantized_bytes(elements, qbit)
        )
        return quantized_size

    @staticmethod
    def estimate_mamba_serialized_size(
        raw_layout: MemoryLayoutDesc,
        mamba_layout: tuple[MambaSubStateWireLayout, MambaSubStateWireLayout],
        block_size: int,
        conv_qkv_split: ConvQKVSplit,
        scaling_methods: tuple[str, str] = ("per_channel", "per_channel"),
        qbits: tuple[int, int] = (4, 8),
        quant_enabled: tuple[bool, bool] = (True, True),
        ssm_svd: SvdOptions | None = None,
    ) -> int:
        """Estimate the upper bound needed for one packed conv+ssm Mamba chunk.

        Unlike :meth:`estimate_serialized_size` (attention K/V pairs),
        this does not assume a per-token-per-head element layout: it derives
        the element count for each sub-state directly from its own
        ``MambaSubStateWireLayout.shape`` and the group's ``layers``/``tokens``
        (recovered from ``raw_layout``), scaled by the native 4-bit packing
        rate. The result sizes whichever branch (quantized or raw)
        ``encode_chunk`` will actually take per ``quant_enabled`` -- these
        flags are resolved once at registration and fixed for the group's
        lifetime, so there is no need to reserve for both branches at once.

        Args:
            conv_qkv_split: This model's ``key_dim``/``value_dim`` boundary.
                conv_state's last dimension is sized as three
                independently-quantized query/key/value payloads (see
                :meth:`_split_conv_qkv`/:meth:`pack_conv_qkv_payloads`) plus
                their 3-way length-prefix framing, matching
                ``encode_chunk``'s actual conv encoding -- ``encode_chunk``
                always splits conv when quantizing, so this must always
                match the split it will actually use.
            quant_enabled: ``(conv_quant_enabled, ssm_quant_enabled)`` --
                see :meth:`_estimate_substate_quantized_size`.
        """
        shape = tuple(int(dim) for dim in raw_layout.shapes[0])
        if len(shape) == 4:
            _, layers, tokens, _ = shape
        elif len(shape) == 3:
            layers, tokens, _ = shape
        else:
            raise ValueError(
                f"expected Mamba chunk shape [2,L,T,H] or [L,T,H], got {shape}"
            )
        if block_size <= 0 or tokens % block_size:
            raise ValueError(
                f"chunk_tokens ({tokens}) is not a multiple of block_size ({block_size})"
            )
        blocks = tokens // block_size
        total = 8  # pack_mamba_payloads() conv + ssm length-prefix framing
        conv_layout, ssm_layout = mamba_layout
        conv_scaling, ssm_scaling = scaling_methods
        conv_qbit, ssm_qbit = qbits
        conv_quant_enabled, ssm_quant_enabled = quant_enabled

        conv_dim = conv_layout.shape[-1]
        expected_conv_dim = conv_qkv_split.key_dim * 2 + conv_qkv_split.value_dim
        if conv_dim != expected_conv_dim:
            raise ValueError(
                f"conv_state last dim ({conv_dim}) does not match "
                f"key_dim*2 + value_dim ({expected_conv_dim})"
            )
        total += 12  # pack_conv_qkv_payloads() 3-way length-prefix framing
        for sub_dim in (
            conv_qkv_split.key_dim,
            conv_qkv_split.key_dim,
            conv_qkv_split.value_dim,
        ):
            sub_shape = (layers, blocks, *conv_layout.shape[:-1], sub_dim)
            total += 1 + _KVWeaveCodec._estimate_substate_quantized_size(
                "conv",
                sub_shape,
                conv_layout.dtype_str,
                conv_scaling,
                conv_qbit,
                quant_enabled=conv_quant_enabled,
            )

        ssm_shape = (layers, blocks, *ssm_layout.shape)
        if ssm_svd is not None and ssm_quant_enabled:
            # spectral ssm: flag byte + framed GSP1 (kvweave.gdn.format.framed_upper_bound)
            from kvweave.gdn.format import framed_upper_bound

            heads, v_dim, k_dim = ssm_layout.shape
            return (
                total
                + 1
                + framed_upper_bound(
                    layers, blocks, heads, k_dim, v_dim, ssm_svd.budget_bits
                )
            )
        total += 1 + _KVWeaveCodec._estimate_substate_quantized_size(
            "ssm",
            ssm_shape,
            ssm_layout.dtype_str,
            ssm_scaling,
            ssm_qbit,
            quant_enabled=ssm_quant_enabled,
        )
        return total

    @staticmethod
    def pack_mamba_payloads(conv: bytes, ssm: bytes) -> bytes:
        """Frame conv and ssm payloads into one stored blob.

        Both sub-payloads get an explicit length prefix -- relying on ssm
        being "whatever bytes remain" breaks once the blob is zero-padded to
        a fixed slot size by the transport layer (the storage layout reserves
        ``estimate_mamba_serialized_size()``'s conservative upper bound, not
        the exact encoded length): the padding zeros would then be read back
        as trailing ssm quantized data, corrupting the recurrent state.
        """
        return struct.pack(">I", len(conv)) + conv + struct.pack(">I", len(ssm)) + ssm

    @staticmethod
    def unpack_mamba_payloads(blob: bytes) -> tuple[bytes, bytes]:
        """Split a framed Mamba blob back into conv and ssm payloads."""
        if len(blob) < 4:
            raise ValueError("Mamba payload bundle is truncated")
        conv_size = struct.unpack(">I", blob[:4])[0]
        if conv_size > len(blob) - 4:
            raise ValueError("Mamba payload bundle is truncated")
        offset = 4 + conv_size
        conv = blob[4:offset]
        if len(blob) - offset < 4:
            raise ValueError("Mamba payload bundle is truncated")
        ssm_size = struct.unpack(">I", blob[offset : offset + 4])[0]
        offset += 4
        if ssm_size > len(blob) - offset:
            raise ValueError("Mamba payload bundle is truncated")
        return conv, blob[offset : offset + ssm_size]

    @staticmethod
    def _split_conv_qkv(
        conv: torch.Tensor, split: ConvQKVSplit
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Slice a fused conv_state tensor into its query/key/value sub-tensors.

        ``conv``'s last dimension is ``conv_dim = key_dim*2 + value_dim``
        (query and key share ``key_dim``, see ``mamba_conv_ssm_layout_params.md``
        §1's ``torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)``).
        Slicing (not splitting into new storage) keeps this a view until
        ``quantize_mamba_substate_4bit`` makes each sub-tensor contiguous.

        Args:
            conv: Fused conv_state, shape ``(layers, blocks, kernel_hist, conv_dim)``.
            split: This model's ``key_dim``/``value_dim`` boundary.

        Returns:
            ``(query, key, value)`` views, each ``key_dim`` (query/key) or
            ``value_dim`` (value) wide on the last dimension.

        Raises:
            ValueError: If ``conv``'s last dimension does not match
                ``key_dim*2 + value_dim``.
        """
        key_dim, value_dim = split.key_dim, split.value_dim
        conv_dim = conv.shape[-1]
        if conv_dim != key_dim * 2 + value_dim:
            raise ValueError(
                f"conv_state last dim ({conv_dim}) does not match "
                f"key_dim*2 + value_dim ({key_dim * 2 + value_dim})"
            )
        return (
            conv[..., :key_dim],
            conv[..., key_dim : 2 * key_dim],
            conv[..., 2 * key_dim :],
        )

    @staticmethod
    def pack_conv_qkv_payloads(query: bytes, key: bytes, value: bytes) -> bytes:
        """Frame conv query/key/value payloads into one stored blob."""
        return (
            struct.pack(">I", len(query))
            + query
            + struct.pack(">I", len(key))
            + key
            + struct.pack(">I", len(value))
            + value
        )

    @staticmethod
    def unpack_conv_qkv_payloads(blob: bytes) -> tuple[bytes, bytes, bytes]:
        """Split a framed conv Q/K/V blob back into query, key, and value payloads."""
        if len(blob) < 4:
            raise ValueError("Conv QKV payload bundle is truncated")

        query_size = struct.unpack(">I", blob[:4])[0]
        if query_size > len(blob) - 4:
            raise ValueError("Conv QKV payload bundle is truncated")
        offset = 4 + query_size
        query = blob[4:offset]

        if len(blob) - offset < 4:
            raise ValueError("Conv QKV payload bundle is truncated")
        key_size = struct.unpack(">I", blob[offset : offset + 4])[0]
        offset += 4
        if key_size > len(blob) - offset:
            raise ValueError("Conv QKV payload bundle is truncated")
        key = blob[offset : offset + key_size]
        offset += key_size

        if len(blob) - offset < 4:
            raise ValueError("Conv QKV payload bundle is truncated")
        value_size = struct.unpack(">I", blob[offset : offset + 4])[0]
        offset += 4
        if value_size > len(blob) - offset:
            raise ValueError("Conv QKV payload bundle is truncated")
        value = blob[offset : offset + value_size]
        return query, key, value

    _VALID_CACHE_CATEGORIES = frozenset({"attention", "mamba", "unknown"})

    @staticmethod
    def _validate_cache_category_dispatch(
        cache_category: str,
        mamba_layout: tuple[MambaSubStateWireLayout, MambaSubStateWireLayout] | None,
        attention_plane_layout: AttentionPlaneLayout | None = None,
    ) -> None:
        """Reject any category/layout combination that would mis-dispatch.

        ``cache_category`` must be exactly one of ``"attention"``,
        ``"mamba"``, or ``"unknown"`` (see ``EngineGroupInfo.cache_category``).
        Only ``"mamba"`` may carry a non-``None`` ``mamba_layout``. Only
        ``"attention"`` may carry a non-``None`` ``attention_plane_layout``.
        ``"unknown"`` is rejected unconditionally: it exists so that a
        caller who failed to resolve a group's real category fails loudly
        here instead of silently falling into the attention path (the
        historical incident this guards against: a Mamba group's opaque
        page-view chunk shape happens to be compatible with the attention
        codec's fused K/V shape, so a shape-based dispatch would silently
        corrupt the recurrent state instead of raising -- see
        MIGRATION_PLAN.md R1/R6).

        Args:
            cache_category: The group's declared category.
            mamba_layout: The group's real conv/ssm sub-state layout, or
                ``None`` for a non-Mamba group.
            attention_plane_layout: The group's classified attention K/V
                plane layout, or ``None`` for a non-attention group.

        Raises:
            ValueError: If ``cache_category`` is not one of the three
                valid values, if ``cache_category != "mamba"`` but
                ``mamba_layout`` is provided, if ``cache_category ==
                "mamba"`` but ``mamba_layout`` is missing, if
                ``cache_category == "unknown"``, or if
                ``attention_plane_layout`` is provided but
                ``cache_category != "attention"``.
        """
        if cache_category not in _KVWeaveCodec._VALID_CACHE_CATEGORIES:
            raise ValueError(
                f"Unknown cache_category {cache_category!r}; expected one "
                f"of {sorted(_KVWeaveCodec._VALID_CACHE_CATEGORIES)}"
            )
        if cache_category == "unknown":
            raise ValueError(
                "cache_category='unknown' must never be passed to "
                "encode_chunk/decode_chunk -- quantization dispatch "
                "requires an explicitly classified group (see "
                "EngineGroupInfo.cache_category); resolve the category "
                "before calling"
            )
        if cache_category == "mamba" and mamba_layout is None:
            raise ValueError(
                "cache_category='mamba' requires a non-None mamba_layout "
                "(conv, ssm); the caller must resolve "
                "EngineGroupInfo.mamba_real_layout before calling "
                "encode_chunk/decode_chunk"
            )
        if cache_category != "mamba" and mamba_layout is not None:
            raise ValueError(
                f"mamba_layout was provided but cache_category="
                f"{cache_category!r} is not 'mamba'; this would misroute "
                "a non-Mamba chunk into the Mamba split/merge codec"
            )
        if cache_category != "attention" and attention_plane_layout is not None:
            raise ValueError(
                f"attention_plane_layout was provided but cache_category="
                f"{cache_category!r} is not 'attention'; this would "
                "misroute a non-attention chunk into the fused-K/V codec"
            )

    def encode_chunk(
        self,
        cache_category: str,
        mamba_layout: tuple[MambaSubStateWireLayout, MambaSubStateWireLayout] | None,
        tokens_per_block: int,
        mamba_options: MambaCodecOptions | None,
        raw_chunk: torch.Tensor,
        attention_plane_layout: AttentionPlaneLayout | None = None,
        mamba_split: MambaChunkSplit | None = None,
        attention_layer_ids: Sequence[int] | None = None,
    ) -> bytes:
        """Encode one gathered raw chunk into its wire-quantized byte payload.

        Dispatches on ``cache_category``: Mamba groups are split into their
        real ``conv``/``ssm`` sub-states and quantized independently (Phase
        4's dedicated Mamba codec); attention groups are quantized via
        ``self.serialize_fused_tensor`` when ``attention_plane_layout`` is
        ``AttentionPlaneLayout.FUSED_KV`` (K/V packed into one tensor, no
        leading K/V axis), or ``self.serialize_tensor`` (Phase 3's codec)
        otherwise. Applying the attention codec to a Mamba group's opaque
        page-view chunk would silently corrupt its recurrent state -- see
        Phase 6 in MIGRATION_PLAN.md.

        Raises:
            ValueError: If ``cache_category``/``mamba_layout``/
                ``attention_plane_layout`` do not form a valid, unambiguous
                dispatch -- see :meth:`_validate_cache_category_dispatch`.
        """
        self._validate_cache_category_dispatch(
            cache_category, mamba_layout, attention_plane_layout
        )
        if mamba_layout is not None:
            if mamba_options is None:
                raise RuntimeError("Mamba codec options are not initialized")
            conv_layout, ssm_layout = mamba_layout
            is_two_plane = raw_chunk.dim() == 4 and int(raw_chunk.shape[0]) == 2
            conv_enabled = getattr(mamba_options, "conv_quant_enabled", True)
            ssm_enabled = getattr(mamba_options, "ssm_quant_enabled", True)
            ssm_svd = ssm_enabled and mamba_options.ssm_codec == "svd"
            ssm_raw_fallback = (
                ssm_enabled and not ssm_svd and mamba_options.ssm_qbit == 16
            )
            eligible_direct = self.mamba_encode_direct_paths(
                mamba_layout, tokens_per_block, mamba_options, raw_chunk
            )
            conv_direct, ssm_direct = (
                eligible_direct if mamba_split is None else (False, False)
            )
            ssm_direct = (
                ssm_direct and not ssm_svd
            )  # the spectral codec always works on the split ssm tensor
            layers = int(raw_chunk.shape[1] if is_two_plane else raw_chunk.shape[0])
            blocks = int(raw_chunk.shape[-2]) // tokens_per_block

            # split_mamba_chunk's gather is needed only for whichever
            # sub-state(s) aren't covered by a direct path: conv's
            # query/key/value quantization (conv_direct) or conv_payload's
            # disabled branch (needs real split.conv bytes either way) for
            # conv; similarly for ssm. When both substates are handled
            # without split (direct, or simply disabled upstream of needing
            # real bytes), skip the gather entirely.
            need_split_conv = not conv_direct
            need_split_ssm = not (ssm_direct and ssm_enabled)
            split = mamba_split
            if split is None and (need_split_conv or need_split_ssm):
                split = self.split_mamba_chunk(
                    raw_chunk, mamba_layout, tokens_per_block
                )

            # Collect every substate that needs a native quantize call
            # (conv's query/key/value when enabled and not conv_direct, ssm
            # when enabled, not the raw-fp16 fallback, and not ssm_direct)
            # and quantize them together: on device="xpu" this collapses what
            # would otherwise be up to 4 independent host<->XPU round trips
            # (one per substate) into as few as 1, since they usually share
            # the KV cache's tensor dtype. See _quantize_mamba_jobs.
            jobs = []
            if conv_enabled and not conv_direct:
                query, key, value = self._split_conv_qkv(
                    split.conv, mamba_options.conv_qkv_split
                )
                for sub in (query, key, value):
                    jobs.append(
                        dict(
                            tensor=sub,
                            substate="conv",
                            scaling_method=mamba_options.conv_scaling_method,
                            asym=mamba_options.asym,
                            qbit=mamba_options.conv_qbit,
                        )
                    )
            if ssm_enabled and not ssm_raw_fallback and not ssm_direct and not ssm_svd:
                jobs.append(
                    dict(
                        tensor=split.ssm,
                        substate="ssm",
                        scaling_method=mamba_options.ssm_scaling_method,
                        asym=mamba_options.asym,
                        qbit=mamba_options.ssm_qbit,
                    )
                )

            payloads = iter(
                self._quantize_mamba_jobs(jobs, self.device, self.num_threads)
            )

            if conv_enabled:
                if conv_direct:
                    conv_payload = b"\x01" + self._quantize_mamba_conv_qkv_direct(
                        raw_chunk,
                        conv_layout,
                        mamba_options.conv_qkv_split,
                        tokens_per_block,
                        layers,
                        blocks,
                        scaling_method=mamba_options.conv_scaling_method,
                        asym=mamba_options.asym,
                        qbit=mamba_options.conv_qbit,
                        num_threads=self.num_threads,
                    )
                else:
                    conv_payload = b"\x01" + self.pack_conv_qkv_payloads(
                        *(next(payloads) for _ in range(3))
                    )
            else:
                conv_payload = b"\x00" + self._tensor_bytes(split.conv)

            if ssm_enabled:
                if ssm_svd:
                    if mamba_options.ssm_layer_ids is None:
                        raise RuntimeError(
                            "ssm_codec='svd' needs MambaCodecOptions.ssm_layer_ids (set at register())"
                        )
                    ssm_payload = b"\x03" + _svd_codec(
                        mamba_options.ssm_svd
                    ).encode_framed(
                        split.ssm.to(torch.float32), mamba_options.ssm_layer_ids
                    )
                elif ssm_raw_fallback:
                    ssm_payload = b"\x02" + self._tensor_bytes(
                        split.ssm.to(dtype=torch.float16)
                    )
                elif ssm_direct:
                    ssm_payload = b"\x01" + self._quantize_mamba_ssm_direct(
                        raw_chunk,
                        ssm_layout,
                        tokens_per_block,
                        layers,
                        blocks,
                        scaling_method=mamba_options.ssm_scaling_method,
                        asym=mamba_options.asym,
                        qbit=mamba_options.ssm_qbit,
                        num_threads=self.num_threads,
                    )
                else:
                    ssm_payload = b"\x01" + next(payloads)
            else:
                ssm_payload = b"\x00" + self._tensor_bytes(split.ssm)
            return self.pack_mamba_payloads(conv_payload, ssm_payload)
        if attention_plane_layout == AttentionPlaneLayout.FUSED_KV:
            return self.serialize_fused_tensor(
                raw_chunk, attention_layer_ids=attention_layer_ids
            )
        if attention_layer_ids is not None:
            return self.serialize_tensor(
                raw_chunk, attention_layer_ids=attention_layer_ids
            )
        return self.serialize_tensor(raw_chunk)

    def encode_chunk_into(
        self,
        cache_category: str,
        mamba_layout: tuple[MambaSubStateWireLayout, MambaSubStateWireLayout] | None,
        tokens_per_block: int,
        mamba_options: MambaCodecOptions | None,
        raw_chunk: torch.Tensor,
        destination: torch.Tensor,
        attention_plane_layout: AttentionPlaneLayout | None = None,
        mamba_split: MambaChunkSplit | None = None,
        attention_layer_ids: Sequence[int] | None = None,
    ) -> int:
        """Encode a chunk and copy its payload directly into ``destination``.

        ``destination`` is normally the durable quantized SHM slot. For fused-K/V
        attention chunks on a native path that supports it (direct CPU kernel or
        XPU), the payload is written straight into ``destination`` with no
        intermediate ``bytes`` object; every other path builds the payload as
        ``bytes`` and copies it in. Returns the number of payload bytes written.
        """
        if destination.dtype != torch.uint8 or not destination.is_contiguous():
            raise ValueError("destination must be a contiguous torch.uint8 tensor")
        if (
            mamba_layout is None
            and attention_plane_layout == AttentionPlaneLayout.FUSED_KV
        ):
            self._validate_cache_category_dispatch(
                cache_category, mamba_layout, attention_plane_layout
            )
            written = self.serialize_fused_tensor(
                raw_chunk,
                out=destination.view(-1),
                attention_layer_ids=attention_layer_ids,
            )
            if isinstance(written, int):
                return written
            return self._copy_payload_into(written, destination)
        payload = self.encode_chunk(
            cache_category,
            mamba_layout,
            tokens_per_block,
            mamba_options,
            raw_chunk,
            attention_plane_layout,
            mamba_split,
            attention_layer_ids,
        )
        return self._copy_payload_into(payload, destination)

    @staticmethod
    def _copy_payload_into(payload: bytes, destination: torch.Tensor) -> int:
        if len(payload) > destination.numel():
            raise ValueError(
                f"encoded payload ({len(payload)} bytes) exceeds destination "
                f"capacity ({destination.numel()} bytes)"
            )
        destination.view(-1)[: len(payload)].copy_(
            torch.frombuffer(memoryview(payload), dtype=torch.uint8)
        )
        return len(payload)

    def decode_chunk(
        self,
        cache_category: str,
        mamba_layout: tuple[MambaSubStateWireLayout, MambaSubStateWireLayout] | None,
        tokens_per_block: int,
        raw_shape: torch.Size,
        raw_dtype: torch.dtype,
        chunk: torch.Tensor,
        attention_plane_layout: AttentionPlaneLayout | None = None,
        out: torch.Tensor | None = None,
        attention_layer_ids: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Decode one retrieved wire-quantized byte chunk back to its raw shape.

        Mirrors :meth:`encode_chunk`'s dispatch. When ``out`` is supplied,
        the decoded raw chunk is written there; otherwise a fresh tensor is
        allocated.

        Raises:
            ValueError: If ``cache_category``/``mamba_layout``/
                ``attention_plane_layout`` do not form a valid, unambiguous
                dispatch -- see :meth:`_validate_cache_category_dispatch`.
        """
        self._validate_cache_category_dispatch(
            cache_category, mamba_layout, attention_plane_layout
        )
        if mamba_layout is not None:
            conv_layout, ssm_layout = mamba_layout
            conv_payload, ssm_payload = self.unpack_mamba_payloads(
                self._tensor_bytes(chunk)
            )
            layers = raw_shape[1] if len(raw_shape) == 4 else raw_shape[0]
            tokens = raw_shape[-2]
            blocks = max(tokens // tokens_per_block, 1)
            is_two_plane = len(raw_shape) == 4
            plane_bytes = tokens_per_block * raw_shape[-1] * raw_dtype.itemsize
            has_direct_native = hasattr(
                self.native, "kvweave_dequantize_mamba_page_substate_direct"
            )

            ssm_quantized = ssm_payload[0] == 1
            ssm_parsed = (
                _KVWeaveCodec._read_mamba_substate_payload(ssm_payload[1:])
                if ssm_quantized
                else None
            )
            # Older native builds lack two-plane per-token support.
            ssm_direct = (
                self.device == "cpu"
                and ssm_quantized
                and (
                    not is_two_plane
                    or ssm_parsed["scaling_method"] == "per_channel"
                    or (
                        ssm_parsed["scaling_method"] == "per_token"
                        and getattr(self.native, "MAMBA_FUSED_SCALING", False)
                    )
                )
                and (
                    not is_two_plane
                    or (
                        plane_bytes % ssm_parsed["output_dtype"].itemsize == 0
                        and ssm_layout.byte_offset % ssm_parsed["output_dtype"].itemsize
                        == 0
                    )
                )
                and has_direct_native
            )

            conv_quantized = conv_payload[0] == 1
            conv_query_parsed = None
            if conv_quantized:
                query_payload, _key_payload, _value_payload = (
                    self.unpack_conv_qkv_payloads(conv_payload[1:])
                )
                conv_query_parsed = _KVWeaveCodec._read_mamba_substate_payload(
                    query_payload
                )
            conv_direct = (
                self.device == "cpu"
                and conv_quantized
                and (
                    conv_query_parsed["scaling_method"] == "per_channel"
                    or (
                        conv_query_parsed["scaling_method"] == "per_token"
                        and getattr(self.native, "MAMBA_FUSED_SCALING", False)
                    )
                )
                and has_direct_native
                and conv_layout.byte_offset + conv_layout.byte_length <= plane_bytes
            )

            hidden_dim = raw_shape[-1]

            if not conv_direct and not ssm_direct:
                # Neither substate has a direct scatter path available
                # (XPU device, unsupported scaling/layout, etc.) -- fall
                # back to the original gather-both-then-merge-both path.
                if self.device == "xpu":
                    conv, ssm = self._decode_mamba_substates_xpu_batched(
                        conv_payload,
                        ssm_payload,
                        conv_layout,
                        ssm_layout,
                        layers,
                        blocks,
                    )
                else:
                    conv = self._decode_conv_substate(
                        conv_payload,
                        conv_layout,
                        layers,
                        blocks,
                        device=self.device,
                        num_threads=self.num_threads,
                    )
                    ssm = self._decode_mamba_substate(
                        ssm_payload,
                        ssm_layout,
                        layers,
                        blocks,
                        device=self.device,
                        num_threads=self.num_threads,
                    )
                return self.merge_mamba_chunk(
                    MambaChunkSplit(conv, ssm),
                    mamba_layout,
                    tokens_per_block,
                    hidden_dim,
                    raw_shape=raw_shape,
                    raw_dtype=raw_dtype,
                    out=out,
                )

            # At least one substate scatters directly into the opaque page;
            # the other (if any) is decoded into a real tensor and written
            # into the same buffer via write_mamba_substate_into, instead of
            # routing through merge_mamba_chunk (which would need both
            # substates as real tensors) or reading the just-scattered bytes
            # back out via split_mamba_chunk (which would turn the scatter's
            # saved copy into a gather, erasing the benefit of going direct).
            target = out if out is not None else torch.empty(raw_shape, dtype=raw_dtype)
            planes = 1 if len(raw_shape) == 3 else 2

            if conv_direct:
                self._dequantize_mamba_conv_qkv_direct_into(
                    conv_payload[1:],
                    conv_layout,
                    tokens_per_block,
                    target,
                    num_threads=self.num_threads,
                )
            else:
                conv = self._decode_conv_substate(
                    conv_payload,
                    conv_layout,
                    layers,
                    blocks,
                    device=self.device,
                    num_threads=self.num_threads,
                )
                self.write_mamba_substate_into(
                    conv,
                    conv_layout,
                    target,
                    layers,
                    blocks,
                    tokens_per_block,
                    hidden_dim,
                    planes,
                    raw_dtype,
                )

            if ssm_direct:
                self._dequantize_mamba_ssm_direct_into_parsed(
                    ssm_parsed,
                    ssm_layout,
                    tokens_per_block,
                    target,
                    num_threads=self.num_threads,
                )
            else:
                ssm = self._decode_mamba_substate(
                    ssm_payload,
                    ssm_layout,
                    layers,
                    blocks,
                    device=self.device,
                    num_threads=self.num_threads,
                )
                self.write_mamba_substate_into(
                    ssm,
                    ssm_layout,
                    target,
                    layers,
                    blocks,
                    tokens_per_block,
                    hidden_dim,
                    planes,
                    raw_dtype,
                )

            # ``target`` is an opaque page view. Its bytes already contain
            # each sub-state in its own wire dtype; converting the page tensor
            # numerically would corrupt fp32 SSM bytes when the page dtype is
            # fp16 (the normal Qwen3.5 layout).
            return target
        destination = (
            out if out is not None else torch.empty(raw_shape, dtype=raw_dtype)
        )
        if destination.shape != raw_shape or destination.dtype != raw_dtype:
            raise ValueError("out must match raw_shape and raw_dtype")
        if attention_plane_layout == AttentionPlaneLayout.FUSED_KV:
            self.deserialize_fused_tensor(chunk, destination, attention_layer_ids)
        elif attention_layer_ids is not None:
            self.deserialize_tensor(chunk, destination, attention_layer_ids)
        else:
            self.deserialize_tensor(chunk, destination)
        return destination


KVWeaveCodec = _KVWeaveCodec
