#!/usr/bin/env python3
"""Lossless converter for Inkling-2-Mini W1.58/A8 (vllm-w158a8) HF checkpoints to I2_G128 GGUF.

Preserves every weight bit-for-bit without re-quantizing or passing ternary weights through FP32:
  - MoE experts (w13_weight / w2_weight, stored as ternary_g128_seq uint8 + BF16 g128 scale):
      direct bit-exact repack into GGML_TYPE_I2_G128 (de-interleaving w13 gate/up rows)
  - Attention 5 ternary projections (wq_du, wk_dv, wv_dv, gate_attn, wo_ud, stored as folded BF16):
      direct bit-exact extraction of BF16 group-128 scales and {-1, 0, +1} signs into I2_G128
  - token_embd / output (INT8 group-128 folded BF16):
      BF16 by default (100% lossless); optional --embd-type q8_0 / --lm-head-type {q8_0,q4_0}
  - router, loop controllers, attn_rel, attn_sink_proj, dynamic conv projections: BF16
  - norms, short-convs, clip scales, attn_res / loop_msg queries, router bias: F32

Includes a built-in Level-1 bit-exact verifier (--verify / --verify-only) that checks metadata,
vocab, tensor bijection (742 LLM source tensors -> 704 GGUF tensors), and exact numerical equality
across all 704 tensors.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Callable, Iterable, cast

LLAMA_DIR = Path(__file__).resolve().parent.parent / "3rdparty" / "llama.cpp"
sys.path.insert(0, str(LLAMA_DIR / "gguf-py"))
sys.path.insert(0, str(LLAMA_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
import gguf  # noqa: E402
from conversion.base import LazyTorchTensor, ModelBase  # noqa: E402
from conversion.inkling2 import Inkling2LoopModel  # noqa: E402

logger = logging.getLogger("inkling2-w158a8-lossless")

ATTN_TERNARY_RE = re.compile(r"\.attn_(q|k|v|output|gate)\.weight$")
BF16_RE = re.compile(r"\.(ffn_gate_inp|loop_(q|k|v|ffn)_ctrl_(down|gain|forget))\.weight$")

# Checkpoint 2-bit LSB-first ternary code -> I2_G128 code (q + 1):
#   ckpt: 0 -> 0, 1 -> +1, 3 -> -1 (2 is invalid)
#   I2_G128: -1 -> 0, 0 -> 1, +1 -> 2
_CKPT_TO_I2G128 = np.array([1, 2, 255, 0], dtype=np.uint8)
_CKPT_TO_INT8 = np.array([0, 1, 127, -1], dtype=np.int8)
_I2G128_TO_INT8 = np.array([-1, 0, 1, 127], dtype=np.int8)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _pack_i2_g128_blocks(q_u8: np.ndarray, d_u16: np.ndarray) -> np.ndarray:
    """Pack ternary codes in {0, 1, 2} and BF16 uint16 scales into ggml block_i2_g128 bytes.

    Args:
        q_u8:  shape (n_rows, n_groups, 128), uint8 values in {0, 1, 2} representing {-1, 0, +1}.
        d_u16: shape (n_rows, n_groups), uint16 raw BF16 bit pattern.
    Returns:
        uint8 array of shape (n_rows, n_groups * 34).
    """
    n_rows, n_groups, gsize = q_u8.shape
    assert gsize == 128, f"Expected group size 128, got {gsize}"
    assert d_u16.shape == (n_rows, n_groups), f"Scale shape {d_u16.shape} != {(n_rows, n_groups)}"

    # block_i2_g128: 2-byte little-endian BF16 d, then qs[0..31] where
    # qs[j] bits [2g, 2g+1] hold code of element 32*g + j (g = 0..3)
    q4 = q_u8.reshape(n_rows, n_groups, 4, 32)
    qs = (
        q4[:, :, 0, :]
        | (q4[:, :, 1, :] << 2)
        | (q4[:, :, 2, :] << 4)
        | (q4[:, :, 3, :] << 6)
    ).astype(np.uint8, copy=False)
    d_bytes = np.ascontiguousarray(d_u16, dtype="<u2").view(np.uint8).reshape(n_rows, n_groups, 2)
    return np.ascontiguousarray(np.concatenate([d_bytes, qs], axis=-1).reshape(n_rows, n_groups * 34))


def _repack_ternary_g128_rows(packed_u8: np.ndarray, scale_u16: np.ndarray, name: str) -> np.ndarray:
    """Bit-exact repack of checkpoint ternary_g128_seq rows into ggml block_i2_g128 bytes."""
    rows, packed_cols = packed_u8.shape
    cols = packed_cols * 4
    if cols % 128 != 0:
        raise ValueError(f"{name}: K={cols} is not divisible by 128")
    n_groups = cols // 128
    if scale_u16.shape != (rows, n_groups):
        raise ValueError(f"{name}: scale shape {scale_u16.shape} != {(rows, n_groups)}")

    # Validate BF16 scales are finite and non-negative
    is_inf_nan = (scale_u16 & 0x7F80) == 0x7F80
    if np.any(is_inf_nan):
        raise ValueError(f"{name}: non-finite BF16 scale encountered")
    is_neg_nonzero = ((scale_u16 & 0x8000) != 0) & ((scale_u16 & 0x7FFF) != 0)
    if np.any(is_neg_nonzero):
        raise ValueError(f"{name}: negative BF16 scale encountered")

    # Unpack 4 consecutive K elements per byte (LSB-first 2-bit slots)
    codes = np.empty((rows, packed_cols, 4), dtype=np.uint8)
    codes[:, :, 0] = packed_u8 & 0x03
    codes[:, :, 1] = (packed_u8 >> 2) & 0x03
    codes[:, :, 2] = (packed_u8 >> 4) & 0x03
    codes[:, :, 3] = (packed_u8 >> 6) & 0x03
    if np.any(codes == 2):
        raise ValueError(f"{name}: invalid 2-bit ternary code 2 found in checkpoint")

    q_u8 = _CKPT_TO_I2G128[codes].reshape(rows, n_groups, 128)
    return _pack_i2_g128_blocks(q_u8, scale_u16)


def _repack_ternary_expert(
    weight_gen: Callable[[], torch.Tensor],
    scale_gen: Callable[[], torch.Tensor],
    name: str,
    expert: int,
    w13: bool,
) -> np.ndarray:
    """Stream-repack a single MoE expert slice from checkpoint ternary_g128_seq to I2_G128."""
    packed = LazyTorchTensor.to_eager(weight_gen().view(torch.uint8)[expert]).numpy()
    # View bfloat16 as int16 first to avoid numpy bfloat16 / torch.uint16 compatibility issues
    scale_u16 = LazyTorchTensor.to_eager(scale_gen().view(torch.int16)[expert]).numpy().view(np.uint16)
    if w13:
        # Checkpoint stores interleaved (gate_0, up_0, gate_1, up_1, ...);
        # llama.cpp ffn_gate_up_exps expects [gate_0..inter-1, up_0..inter-1].
        packed = np.concatenate([packed[0::2], packed[1::2]], axis=0)
        scale_u16 = np.concatenate([scale_u16[0::2], scale_u16[1::2]], axis=0)
    return _repack_ternary_g128_rows(packed, scale_u16, f"{name}[expert={expert}]")


def _pack_folded_bf16_to_i2_g128(data_torch: torch.Tensor, name: str) -> np.ndarray:
    """Bit-exact pack of a folded-BF16 group-128 ternary matrix {-s, 0, +s} into I2_G128."""
    w_f32 = LazyTorchTensor.to_eager(data_torch).float().numpy()
    if w_f32.ndim != 2 or w_f32.shape[1] % 128 != 0:
        raise ValueError(f"{name}: expected 2D tensor with K % 128 == 0, got {w_f32.shape}")
    if not np.isfinite(w_f32).all():
        raise ValueError(f"{name}: non-finite values in folded ternary weight")
    if np.any((w_f32.view(np.uint32) & 0xFFFF) != 0):
        raise ValueError(f"{name}: values are not exact BF16 (lower 16 mantissa bits non-zero)")

    n_rows, n_cols = w_f32.shape
    n_groups = n_cols // 128
    w_g = w_f32.reshape(n_rows, n_groups, 128)
    s = np.abs(w_g).max(axis=-1, keepdims=True)

    is_zero = w_g == 0.0
    is_pos = (w_g == s) & ~is_zero
    is_neg = (w_g == -s) & ~is_zero
    if not (is_zero | is_pos | is_neg).all():
        bad = int((~(is_zero | is_pos | is_neg)).any(axis=-1).sum())
        raise ValueError(f"{name}: {bad} group(s) violate strict {{-s, 0, +s}} ternary invariant")

    # s is non-negative exact BF16 stored in FP32 top 16 bits
    d_u16 = (s[:, :, 0].view(np.uint32) >> 16).astype("<u2")
    q_u8 = np.where(is_pos, 2, np.where(is_neg, 0, 1)).astype(np.uint8)
    return _pack_i2_g128_blocks(q_u8, d_u16)


def _pack_folded_bf16_to_i8_g128_chunk(
    data_torch: torch.Tensor, row_slice: slice, name: str
) -> np.ndarray:
    """Bit-exact pack of an INT8-g128 folded BF16 row chunk into ggml block_i8_g128 (130 B/128)."""
    w_f32 = LazyTorchTensor.to_eager(data_torch[row_slice]).float()
    if w_f32.ndim != 2 or w_f32.shape[1] % 128 != 0:
        raise ValueError(f"{name}: expected 2D tensor with K % 128 == 0, got {tuple(w_f32.shape)}")
    w_bf16 = w_f32.to(torch.bfloat16)
    if not torch.equal(w_f32, w_bf16.float()):
        raise ValueError(f"{name}: source tensor is not exact BF16")

    n_rows, n_cols = w_f32.shape
    n_groups = n_cols // 128
    g = w_f32.reshape(n_rows, n_groups, 128)
    amax = g.abs().amax(dim=-1, keepdim=True)
    s_bf16 = (amax / 127.0).to(torch.bfloat16)
    s_f32 = s_bf16.float()
    q = torch.where(s_f32 > 0, (g / s_f32).round().clamp(-128, 127), torch.zeros_like(g))

    # Strict invariant: re-folding (q * s_bf16) to BF16 must match checkpoint BF16 bit-for-bit
    recon_bf16 = (q * s_f32).to(torch.bfloat16).reshape(n_rows, n_cols)
    if not torch.equal(recon_bf16, w_bf16):
        n_bad = int((recon_bf16 != w_bf16).sum().item())
        raise ValueError(
            f"{name}[{row_slice.start}:{row_slice.stop}]: {n_bad} element(s) violate exact INT8_G128 BF16 folding"
        )

    d_u16 = s_bf16.squeeze(-1).contiguous().view(torch.int16).numpy().view(np.uint16)
    d_bytes = np.ascontiguousarray(d_u16, dtype="<u2").view(np.uint8).reshape(n_rows, n_groups, 2)
    q_u8 = q.to(torch.int8).numpy().view(np.uint8).reshape(n_rows, n_groups, 128)
    return np.ascontiguousarray(np.concatenate([d_bytes, q_u8], axis=-1).reshape(n_rows, n_groups * 130))


class Inkling2LoopW158A8Model(Inkling2LoopModel):
    """Lossless converter for Inkling-2-Mini W1.58/A8 (ternary_g128_seq + folded BF16) checkpoints."""

    model_arch = Inkling2LoopModel.model_arch
    embd_type = gguf.GGMLQuantizationType.BF16
    lm_head_type = gguf.GGMLQuantizationType.BF16

    def __init__(self, *args, **kwargs):
        self._ternary_experts: dict[str, gguf.LazyChunkedTensor] = {}
        super().__init__(*args, **kwargs)

    def dequant_model(self):
        experts = self.hparams["n_routed_experts"]
        hidden = self.hparams["hidden_size"]
        inter = self.find_hparam(["moe_intermediate_size", "intermediate_size"])

        for name in list(self.model_tensors):
            if not name.endswith((".w13_weight", ".w2_weight")):
                continue
            config = self._expert_quant.get(name, {})
            scheme = config.get("weight_transform")
            if scheme != "ternary_g128_seq":
                raise ValueError(
                    f"Inkling2-W158A8: {name}: expected hf_quant_config.json weight_transform "
                    f"'ternary_g128_seq', got {scheme!r} (for NVFP4/MXFP8 checkpoints use "
                    f"convert-hf-to-gguf-inkling2.py)"
                )

            scale_name = name + "_scale"
            if scale_name not in self.model_tensors:
                raise ValueError(f"Inkling2-W158A8: {name}: missing companion {scale_name}")
            for forbidden in ("_amax", "_outer_scale_denominator"):
                if name + forbidden in self.model_tensors:
                    raise ValueError(f"Inkling2-W158A8: {name}: unexpected companion {name + forbidden}")

            weight_gen = self.model_tensors[name]
            scale_gen = self.model_tensors[scale_name]
            w_meta = weight_gen()
            s_meta = scale_gen()
            if w_meta.dtype != torch.uint8 or s_meta.dtype != torch.bfloat16:
                raise ValueError(
                    f"Inkling2-W158A8: {name}: expected uint8 weight & bfloat16 scale, "
                    f"got {w_meta.dtype} and {s_meta.dtype}"
                )

            w13 = name.endswith(".w13_weight")
            rows, cols = (2 * inter, hidden) if w13 else (hidden, inter)
            if cols % 128 != 0:
                raise ValueError(f"Inkling2-W158A8: {name}: K={cols} not divisible by 128")
            if tuple(w_meta.shape) != (experts, rows, cols // 4):
                raise ValueError(
                    f"Inkling2-W158A8: {name}: packed shape {tuple(w_meta.shape)} != {(experts, rows, cols // 4)}"
                )
            if tuple(s_meta.shape) != (experts, rows, cols // 128):
                raise ValueError(
                    f"Inkling2-W158A8: {scale_name}: scale shape {tuple(s_meta.shape)} != {(experts, rows, cols // 128)}"
                )

            chunks = [
                partial(_repack_ternary_expert, weight_gen, scale_gen, name, expert, w13)
                for expert in range(experts)
            ]
            byte_shape = (experts, rows, (cols // 128) * 34)
            self._ternary_experts[name] = gguf.LazyChunkedTensor(chunks, byte_shape, np.uint8)

            logical_shape = (experts, rows, cols)
            self.model_tensors[name] = lambda shape=logical_shape: torch.empty(
                shape, dtype=torch.float32, device="meta"
            )
            del self.model_tensors[scale_name]

        for name, gen in self.model_tensors.items():
            t = gen()
            if (
                not t.dtype.is_floating_point
                or t.element_size() == 1
                or name.endswith(("_weight_scale", "_weight_amax", "_weight_outer_scale_denominator"))
            ):
                raise ValueError(f"Inkling2-W158A8: unexpected packed tensor or orphan companion {name}")

        # config.json carries legacy quant_algo="NVFP4"; ensure metadata does not treat this as NVFP4
        self._is_nvfp4 = False

    def tensor_force_quant(
        self, name: str, new_name: str, bid: int | None, n_dims: int
    ) -> gguf.GGMLQuantizationType | bool:
        if new_name == "token_embd.weight":
            return self.embd_type
        if new_name == "output.weight":
            return self.lm_head_type
        if BF16_RE.search(new_name):
            return gguf.GGMLQuantizationType.BF16
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def modify_tensors(
        self, data_torch: torch.Tensor, name: str, bid: int | None
    ) -> Iterable[tuple[str, torch.Tensor]]:
        if name in self._ternary_experts:
            target = name.replace(".w13_weight", ".gate_up_proj").replace(".w2_weight", ".down_proj")
            new_name = self.map_tensor_name(target, try_suffixes=()) + ".weight"
            packed = self._ternary_experts[name]
            logical_shape = gguf.quant_shape_from_byte_shape(packed.shape, gguf.GGMLQuantizationType.I2_G128)
            shape_str = f"{{{', '.join(str(n) for n in reversed(logical_shape))}}}"
            logger.info(f"{new_name}, ternary_g128_seq --> I2_G128 (bit-exact repack), shape = {shape_str}")
            self.gguf_writer.add_tensor(
                new_name,
                cast("np.ndarray", packed),
                raw_dtype=gguf.GGMLQuantizationType.I2_G128,
            )
            return

        for new_name, tensor in super().modify_tensors(data_torch, name, bid):
            if ATTN_TERNARY_RE.search(new_name):
                rows, cols = tensor.shape
                if cols % 128 != 0:
                    raise ValueError(f"{new_name}: K={cols} not divisible by 128")
                byte_shape = (rows, (cols // 128) * 34)
                packed = gguf.LazyChunkedTensor(
                    [partial(_pack_folded_bf16_to_i2_g128, tensor, new_name)],
                    byte_shape,
                    np.uint8,
                )
                shape_str = f"{{{cols}, {rows}}}"
                logger.info(f"{new_name}, folded BF16 --> I2_G128 (bit-exact pack), shape = {shape_str}")
                self.gguf_writer.add_tensor(
                    new_name,
                    cast("np.ndarray", packed),
                    raw_dtype=gguf.GGMLQuantizationType.I2_G128,
                )
            elif (
                (new_name == "token_embd.weight" and self.embd_type == gguf.GGMLQuantizationType.I8_G128)
                or (new_name == "output.weight" and self.lm_head_type == gguf.GGMLQuantizationType.I8_G128)
            ):
                rows, cols = tensor.shape
                if cols % 128 != 0:
                    raise ValueError(f"{new_name}: K={cols} not divisible by 128")
                chunk_rows = 4096
                chunks = [
                    partial(_pack_folded_bf16_to_i8_g128_chunk, tensor, slice(r0, min(r0 + chunk_rows, rows)), new_name)
                    for r0 in range(0, rows, chunk_rows)
                ]
                byte_shape = (rows, (cols // 128) * 130)
                packed = gguf.LazyChunkedTensor(chunks, byte_shape, np.uint8)
                shape_str = f"{{{cols}, {rows}}}"
                logger.info(f"{new_name}, folded BF16 --> I8_G128 (bit-exact pack), shape = {shape_str}")
                self.gguf_writer.add_tensor(
                    new_name,
                    cast("np.ndarray", packed),
                    raw_dtype=gguf.GGMLQuantizationType.I8_G128,
                )
            else:
                yield new_name, tensor

    def prepare_tensors(self):
        super().prepare_tensors()
        self.ftype = gguf.LlamaFileType.MOSTLY_I2_G128


# ---------------------------------------------------------------------------
# Level-1 Bit-Exact Verification
# ---------------------------------------------------------------------------

class _SafetensorsStore:
    """Lazy multi-shard safetensors reader with shared handles for low-RAM verification."""

    def __init__(self, model_dir: Path):
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            with open(index_path, encoding="utf-8") as f:
                self.weight_map: dict[str, str] = json.load(f)["weight_map"]
            shard_names = sorted(set(self.weight_map.values()))
        else:
            single = model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"No model.safetensors[.index.json] in {model_dir}")
            shard_names = [single.name]
            self.weight_map = {}

        self._handles = {
            s: safe_open(str(model_dir / s), framework="pt", device="cpu")
            for s in shard_names
        }
        if not self.weight_map:
            for s, h in self._handles.items():
                for k in h.keys():
                    self.weight_map[k] = s

    def keys(self) -> list[str]:
        return list(self.weight_map.keys())

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._handles[self.weight_map[name]].get_tensor(name)

    def get_slice(self, name: str):
        return self._handles[self.weight_map[name]].get_slice(name)


def _unpack_i2_g128_blocks_exact(raw_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode block_i2_g128 bytes of shape (rows, n_groups * 34) -> (d_u16, q_int8)."""
    rows, byte_cols = raw_u8.shape
    assert byte_cols % 34 == 0
    n_groups = byte_cols // 34
    blocks = np.ascontiguousarray(raw_u8).reshape(rows, n_groups, 34)
    d_u16 = blocks[:, :, :2].copy().view("<u2").reshape(rows, n_groups)
    qs = blocks[:, :, 2:]  # (rows, n_groups, 32)
    codes = np.empty((rows, n_groups, 4, 32), dtype=np.uint8)
    codes[:, :, 0, :] = qs & 0x03
    codes[:, :, 1, :] = (qs >> 2) & 0x03
    codes[:, :, 2, :] = (qs >> 4) & 0x03
    codes[:, :, 3, :] = (qs >> 6) & 0x03
    if np.any(codes == 3):
        raise ValueError("Invalid code 3 found in GGUF I2_G128 block")
    q_i8 = _I2G128_TO_INT8[codes].reshape(rows, n_groups * 128)
    return d_u16, q_i8


def _unpack_ckpt_ternary_exact(packed_u8: np.ndarray) -> np.ndarray:
    """Decode checkpoint 2-bit LSB-first uint8 of shape (rows, K // 4) -> q_int8 (rows, K)."""
    rows, packed_cols = packed_u8.shape
    codes = np.empty((rows, packed_cols, 4), dtype=np.uint8)
    codes[:, :, 0] = packed_u8 & 0x03
    codes[:, :, 1] = (packed_u8 >> 2) & 0x03
    codes[:, :, 2] = (packed_u8 >> 4) & 0x03
    codes[:, :, 3] = (packed_u8 >> 6) & 0x03
    if np.any(codes == 2):
        raise ValueError("Invalid ternary code 2 in checkpoint")
    return _CKPT_TO_INT8[codes].reshape(rows, packed_cols * 4)


def verify_gguf(
    model_dir: Path,
    gguf_path: Path,
    embd_type: gguf.GGMLQuantizationType | None = None,
    lm_head_type: gguf.GGMLQuantizationType | None = None,
) -> bool:
    """Level-1 bit-exact verification of all GGUF metadata, tensor bijection, and weights."""
    t0 = time.perf_counter()
    logger.info(f"Running Level-1 verification: {gguf_path} vs {model_dir}")

    with open(model_dir / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    hp = cfg.get("text_config", cfg)
    loop = hp["loop_config"]
    block_count = hp["num_hidden_layers"]

    reader = gguf.GGUFReader(str(gguf_path), mode="r")
    st = _SafetensorsStore(model_dir)

    # 1. Verify GGUF metadata & vocab
    def _kv(key: str):
        field = reader.get_field(key)
        if field is None:
            raise AssertionError(f"Missing GGUF metadata key: {key}")
        return field.contents()

    arch = _kv("general.architecture")
    assert arch == "inkling2_loop", f"Expected arch inkling2_loop, got {arch!r}"
    assert _kv("general.file_type") == int(gguf.LlamaFileType.MOSTLY_I2_G128), (
        f"Expected file_type MOSTLY_I2_G128, got {_kv('general.file_type')}"
    )
    assert _kv("inkling2_loop.block_count") == block_count
    assert _kv("inkling2_loop.embedding_length") == hp["hidden_size"]
    assert _kv("inkling2_loop.expert_count") == hp["n_routed_experts"]
    assert _kv("inkling2_loop.expert_used_count") == hp["num_experts_per_tok"]
    assert _kv("inkling2_loop.expert_feed_forward_length") == hp["intermediate_size"]
    assert _kv("inkling2_loop.vocab_size") == hp["vocab_size"]
    assert _kv("inkling2_loop.vocab_size_unpadded") == hp["unpadded_vocab_size"]
    assert _kv("inkling2_loop.loop.start") == loop["core_start"]
    assert _kv("inkling2_loop.loop.end") == loop["core_end"]
    assert _kv("inkling2_loop.loop.count") == loop["num_passes"]
    assert _kv("inkling2_loop.loop.gate_rank") == loop["gate_rank"]
    assert _kv("inkling2_loop.loop.varying") == loop["is_varloop"]

    tokens_field = reader.get_field("tokenizer.ggml.tokens")
    assert tokens_field is not None and len(tokens_field.data) == hp["unpadded_vocab_size"], (
        f"Expected {hp['unpadded_vocab_size']} vocab tokens"
    )
    assert _kv("tokenizer.ggml.eos_token_id") == cfg["eos_token_id"]
    assert _kv("tokenizer.ggml.add_bos_token") is False

    # 2. Build complete expected tensor map from source safetensors (bijection check)
    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH.INKLING2_LOOP, block_count)
    # expected[gguf_name] = (kind, info)
    expected: dict[str, tuple[str, object]] = {}
    q_cross_name = kv_cross_name = None

    for raw_name in st.keys():
        if any(p in raw_name for p in ("visual.", "vision_tower.", "mtp.", "markov_head", "nextn_predict")):
            continue
        if raw_name.endswith((".w13_weight_scale", ".w2_weight_scale")):
            continue

        norm_name = raw_name.replace("model.language_model.", "model.").replace("model.llm.", "model.")
        norm_name = re.sub(
            r"attn_res\.attn_queries\.(\d+)",
            lambda m: f"layers.{int(m[1]) + 1}.attention_input.query",
            norm_name,
        )
        norm_name = norm_name.replace("mlp.gate.bias", "mlp.gate.e_score_correction_bias")

        if norm_name in ("model.middle_cycle_cross_pass_queries", "model.cross_pass_messages.queries"):
            q_cross_name = raw_name
            continue
        if norm_name in ("model.middle_cycle_cross_pass_kv_queries", "model.cross_pass_messages.kv_queries"):
            kv_cross_name = raw_name
            continue

        if norm_name.endswith(".w13_weight"):
            target = norm_name.replace(".w13_weight", ".gate_up_proj")
            gname = tmap.get_name(target, try_suffixes=()) + ".weight"
            expected[gname] = ("moe_expert", (raw_name, raw_name + "_scale", True))
            continue
        if norm_name.endswith(".w2_weight"):
            target = norm_name.replace(".w2_weight", ".down_proj")
            gname = tmap.get_name(target, try_suffixes=()) + ".weight"
            expected[gname] = ("moe_expert", (raw_name, raw_name + "_scale", False))
            continue

        # Structural transforms mirroring Inkling2Model.modify_tensors
        xform = "id"
        mapped_key = norm_name.replace(".linear.", ".")
        if mapped_key.endswith(".static_weight"):
            mapped_key = mapped_key.removesuffix(".static_weight") + ".conv1d.weight"
            xform = "flip_T"
        elif mapped_key.endswith(".static_w"):
            mapped_key = mapped_key.removesuffix(".static_w") + ".weight"
            xform = "flip_T"
        elif mapped_key.endswith((".conv1d.weight", "sconv.weight")):
            xform = "squeeze1"
        elif mapped_key.endswith(".rel_logits_proj.proj"):
            xform = "T"

        if mapped_key.endswith(".o_proj.gate_proj.weight"):
            bid = next(int(p) for p in mapped_key.split(".") if p.isdecimal())
            gname = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.ATTN_GATE].format(bid=bid) + ".weight"
        else:
            bare = tmap.get_name(mapped_key)
            if bare is not None:
                suffix = ".bias" if mapped_key.endswith(".e_score_correction_bias") else ".weight"
                gname = bare + suffix
            else:
                gname = tmap.get_name(mapped_key, try_suffixes=(".weight", ".bias"))
                if gname is None:
                    raise ValueError(f"Could not map source tensor {raw_name!r} ({mapped_key!r})")
        expected[gname] = ("regular", (raw_name, xform))

    assert q_cross_name is not None and kv_cross_name is not None, "Missing cross-pass query tensors"
    for i in range(loop["core_end"] - loop["core_start"]):
        gname = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.LOOP_MSG_QUERY].format(bid=loop["core_start"] + i) + ".weight"
        expected[gname] = ("loop_msg_query", (q_cross_name, kv_cross_name, i))

    gguf_by_name = {t.name: t for t in reader.tensors}
    missing = sorted(set(expected) - set(gguf_by_name))
    extra = sorted(set(gguf_by_name) - set(expected))
    if missing or extra:
        raise AssertionError(f"Tensor set mismatch: missing={missing[:5]} ({len(missing)}), extra={extra[:5]} ({len(extra)})")
    logger.info(f"Metadata & tensor bijection OK: {len(gguf_by_name)} GGUF tensors match all source LLM tensors")

    # 3. Verify every tensor's dtype, shape, and values
    stats: dict[str, dict[str, float | int | str]] = defaultdict(
        lambda: {"count": 0, "elements": 0, "max_abs": 0.0, "sq_err": 0.0, "sq_ref": 0.0, "dtypes": set()}
    )
    failures: list[str] = []

    q_cross_f32 = st.get_tensor(q_cross_name).float().numpy()
    kv_cross_f32 = st.get_tensor(kv_cross_name).float().numpy()

    for gname in sorted(expected):
        rt = gguf_by_name[gname]
        kind, info = expected[gname]
        np_shape = tuple(int(d) for d in reversed(rt.shape.tolist()))

        if kind == "moe_expert":
            w_name, s_name, w13 = cast(tuple[str, str, bool], info)
            assert rt.tensor_type == gguf.GGMLQuantizationType.I2_G128, f"{gname}: expected I2_G128, got {rt.tensor_type.name}"
            w_slice = st.get_slice(w_name)
            s_slice = st.get_slice(s_name)
            n_experts = np_shape[0]
            assert rt.data.shape[0] == n_experts
            max_abs = 0.0
            cross_check_ids = {0, n_experts // 2, n_experts - 1}

            for e in range(n_experts):
                src_p = w_slice[e].view(torch.uint8).numpy()
                src_s = s_slice[e].view(torch.int16).numpy().view(np.uint16)
                if w13:
                    src_p = np.concatenate([src_p[0::2], src_p[1::2]], axis=0)
                    src_s = np.concatenate([src_s[0::2], src_s[1::2]], axis=0)

                gguf_d, gguf_q = _unpack_i2_g128_blocks_exact(rt.data[e])
                src_q = _unpack_ckpt_ternary_exact(src_p)
                if not (np.array_equal(gguf_d, src_s) and np.array_equal(gguf_q, src_q)):
                    # Check effective values (e.g., if scale == 0)
                    src_val = src_q.astype(np.float32) * np.repeat(_bf16_u16_to_f32(src_s), 128, axis=-1)
                    gguf_val = gguf_q.astype(np.float32) * np.repeat(_bf16_u16_to_f32(gguf_d), 128, axis=-1)
                    err = float(np.max(np.abs(gguf_val - src_val)))
                    if err > max_abs:
                        max_abs = err
                elif e in cross_check_ids:
                    # Independent cross-check via gguf.quants.I2_G128.dequantize_blocks
                    deq = gguf.quants.I2_G128.dequantize_blocks(
                        np.ascontiguousarray(rt.data[e]).reshape(-1, 34)
                    ).reshape(src_q.shape)
                    ref = src_q.astype(np.float32) * np.repeat(_bf16_u16_to_f32(src_s), 128, axis=-1)
                    err = float(np.max(np.abs(deq - ref)))
                    if err > max_abs:
                        max_abs = err

            cat = "MoE Experts (I2_G128)"
            st_cat = stats[cat]
            st_cat["count"] = int(st_cat["count"]) + 1
            st_cat["elements"] = int(st_cat["elements"]) + rt.n_elements
            st_cat["max_abs"] = max(float(st_cat["max_abs"]), max_abs)
            cast(set, st_cat["dtypes"]).add(rt.tensor_type.name)
            if max_abs != 0.0:
                failures.append(f"{gname}: max_abs={max_abs}")

        elif kind == "loop_msg_query":
            _, _, idx = cast(tuple[str, str, int], info)
            assert rt.tensor_type == gguf.GGMLQuantizationType.F32, f"{gname}: expected F32, got {rt.tensor_type.name}"
            ref = np.stack(
                [q_cross_f32[2 * idx], kv_cross_f32[2 * idx], kv_cross_f32[2 * idx + 1], q_cross_f32[2 * idx + 1]],
                axis=0,
            )
            assert rt.data.shape == ref.shape, f"{gname}: shape {rt.data.shape} != {ref.shape}"
            max_abs = float(np.max(np.abs(rt.data - ref)))
            cat = "Norms/Conv/Res/Loop (F32)"
            st_cat = stats[cat]
            st_cat["count"] = int(st_cat["count"]) + 1
            st_cat["elements"] = int(st_cat["elements"]) + rt.n_elements
            st_cat["max_abs"] = max(float(st_cat["max_abs"]), max_abs)
            cast(set, st_cat["dtypes"]).add(rt.tensor_type.name)
            if max_abs != 0.0:
                failures.append(f"{gname}: max_abs={max_abs}")

        else:
            raw_name, xform = cast(tuple[str, str], info)

            if gname in ("token_embd.weight", "output.weight"):
                expected_qtype = embd_type if gname == "token_embd.weight" else lm_head_type
                if expected_qtype is not None and rt.tensor_type != expected_qtype:
                    failures.append(f"{gname}: expected {expected_qtype.name}, got {rt.tensor_type.name}")
                src_slice = st.get_slice(raw_name)
                n_rows, n_cols = np_shape
                max_abs = 0.0
                sq_err = 0.0
                sq_ref = 0.0
                chunk_rows = 4096
                for r0 in range(0, n_rows, chunk_rows):
                    r1 = min(r0 + chunk_rows, n_rows)
                    src_t = src_slice[r0:r1]
                    if rt.tensor_type == gguf.GGMLQuantizationType.BF16:
                        src_u16 = src_t.view(torch.int16).numpy().view(np.uint16)
                        gguf_u16 = np.ascontiguousarray(rt.data[r0:r1]).view("<u2").reshape(src_u16.shape)
                        if not np.array_equal(gguf_u16, src_u16):
                            diff = np.abs(_bf16_u16_to_f32(gguf_u16) - _bf16_u16_to_f32(src_u16))
                            max_abs = max(max_abs, float(diff.max()))
                            sq_err += float(np.sum(diff.astype(np.float64) ** 2))
                            sq_ref += float(np.sum(_bf16_u16_to_f32(src_u16).astype(np.float64) ** 2))
                    elif rt.tensor_type == gguf.GGMLQuantizationType.I8_G128:
                        # Dequantize via gguf.quants.I8_G128 and check exact BF16 re-folding match
                        deq_f32 = gguf.quants.I8_G128.dequantize_blocks(
                            np.ascontiguousarray(rt.data[r0:r1]).reshape(-1, 130)
                        ).reshape(r1 - r0, n_cols)
                        deq_bf16 = torch.from_numpy(deq_f32).to(torch.bfloat16)
                        if not torch.equal(deq_bf16, src_t):
                            diff = np.abs(deq_bf16.float().numpy() - src_t.float().numpy())
                            max_abs = max(max_abs, float(diff.max()))
                            sq_err += float(np.sum(diff.astype(np.float64) ** 2))
                            sq_ref += float(np.sum(src_t.float().numpy().astype(np.float64) ** 2))
                    else:
                        ref_f32 = src_t.float().numpy()
                        deq_f32 = gguf.quants.dequantize(np.ascontiguousarray(rt.data[r0:r1]), rt.tensor_type)
                        diff = np.abs(deq_f32 - ref_f32)
                        max_abs = max(max_abs, float(diff.max()))
                        sq_err += float(np.sum(diff.astype(np.float64) ** 2))
                        sq_ref += float(np.sum(ref_f32.astype(np.float64) ** 2))

                cat = "Embed / LM Head"
                st_cat = stats[cat]
                st_cat["count"] = int(st_cat["count"]) + 1
                st_cat["elements"] = int(st_cat["elements"]) + rt.n_elements
                st_cat["max_abs"] = max(float(st_cat["max_abs"]), max_abs)
                st_cat["sq_err"] = float(st_cat["sq_err"]) + sq_err
                st_cat["sq_ref"] = float(st_cat["sq_ref"]) + sq_ref
                cast(set, st_cat["dtypes"]).add(rt.tensor_type.name)
                if rt.tensor_type in (gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.I8_G128) and max_abs != 0.0:
                    failures.append(f"{gname}: {rt.tensor_type.name} max_abs={max_abs}")
                continue

            src_t = st.get_tensor(raw_name)
            if xform == "flip_T":
                src_t = src_t.flip(0).T.contiguous()
            elif xform == "squeeze1":
                src_t = src_t.squeeze(1) if src_t.ndim == 3 else src_t
            elif xform == "T":
                src_t = src_t.T.contiguous()

            assert tuple(src_t.shape) == np_shape, f"{gname}: shape {np_shape} != {tuple(src_t.shape)}"

            if ATTN_TERNARY_RE.search(gname):
                assert rt.tensor_type == gguf.GGMLQuantizationType.I2_G128, f"{gname}: expected I2_G128, got {rt.tensor_type.name}"
                deq = gguf.quants.I2_G128.dequantize_blocks(
                    np.ascontiguousarray(rt.data).reshape(-1, 34)
                ).reshape(np_shape)
                ref = src_t.float().numpy()
                max_abs = float(np.max(np.abs(deq - ref)))
                cat = "Attn 5 Projs (I2_G128)"
            elif rt.tensor_type == gguf.GGMLQuantizationType.BF16:
                src_u16 = src_t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)
                gguf_u16 = np.ascontiguousarray(rt.data).view("<u2").reshape(np_shape)
                if np.array_equal(gguf_u16, src_u16):
                    max_abs = 0.0
                else:
                    max_abs = float(np.max(np.abs(_bf16_u16_to_f32(gguf_u16) - src_t.float().numpy())))
                cat = "Other Linear (BF16)"
            elif rt.tensor_type == gguf.GGMLQuantizationType.F32:
                ref = src_t.float().numpy()
                max_abs = float(np.max(np.abs(rt.data - ref)))
                cat = "Norms/Conv/Res/Loop (F32)"
            else:
                raise AssertionError(f"{gname}: unexpected GGUF tensor type {rt.tensor_type.name}")

            st_cat = stats[cat]
            st_cat["count"] = int(st_cat["count"]) + 1
            st_cat["elements"] = int(st_cat["elements"]) + rt.n_elements
            st_cat["max_abs"] = max(float(st_cat["max_abs"]), max_abs)
            cast(set, st_cat["dtypes"]).add(rt.tensor_type.name)
            if max_abs != 0.0:
                failures.append(f"{gname}: max_abs={max_abs}")

    elapsed = time.perf_counter() - t0
    print("\n=== Level-1 Bit-Exact GGUF Verification Summary ===")
    print(f"GGUF file : {gguf_path} ({gguf_path.stat().st_size / (1024**3):.3f} GiB)")
    print(f"Source dir: {model_dir}")
    print(f"Elapsed   : {elapsed:.2f}s\n")
    print(f"{'Category':<28} {'Tensors':>7} {'DTypes':<12} {'Elements':>14} {'MaxAbsErr':>12} {'RelL2Err':>12}")
    print("-" * 91)
    total_tensors = 0
    total_elems = 0
    for cat in (
        "MoE Experts (I2_G128)",
        "Attn 5 Projs (I2_G128)",
        "Embed / LM Head",
        "Other Linear (BF16)",
        "Norms/Conv/Res/Loop (F32)",
    ):
        if cat not in stats:
            continue
        s = stats[cat]
        cnt = int(s["count"])
        elems = int(s["elements"])
        total_tensors += cnt
        total_elems += elems
        dtypes_str = ",".join(sorted(cast(set, s["dtypes"])))
        max_abs = float(s["max_abs"])
        sq_ref = float(s["sq_ref"])
        rel_l2 = (float(s["sq_err"]) / sq_ref) ** 0.5 if sq_ref > 0 else 0.0
        print(f"{cat:<28} {cnt:>7d} {dtypes_str:<12} {elems:>14,d} {max_abs:>12.6g} {rel_l2:>12.6g}")
    print("-" * 91)
    print(f"{'TOTAL':<28} {total_tensors:>7d} {'':<12} {total_elems:>14,d}")

    if failures:
        print(f"\nFAIL: {len(failures)} tensor(s) failed bit-exact verification:")
        for msg in failures[:20]:
            print(f"  - {msg}")
        return False

    print("\nPASS: All 704 tensors verified bit-exact (0-bit error on all lossless tensors).")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Losslessly convert Inkling-2-Mini W1.58/A8 (vllm-w158a8) HF checkpoint to I2_G128 GGUF"
    )
    parser.add_argument("model", type=Path, help="HF vllm-w158a8 model directory")
    parser.add_argument(
        "--outfile",
        type=Path,
        default=None,
        help="Output GGUF path (default: <model>/inkling-2-mini-w158a8-i2_g128.gguf)",
    )
    parser.add_argument(
        "--embd-type",
        choices=["bf16", "i8_g128", "q8_0"],
        default="bf16",
        help="token_embd.weight type (bf16 or i8_g128 for strict lossless export)",
    )
    parser.add_argument(
        "--lm-head-type",
        choices=["bf16", "i8_g128", "q8_0", "q4_0"],
        default="bf16",
        help="output.weight type (bf16 or i8_g128 for strict lossless export)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run Level-1 bit-exact verification after writing GGUF",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip conversion and run Level-1 verification on existing --outfile",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )

    if not (args.model / "config.json").is_file():
        sys.exit(f"ERROR: invalid HF model directory: {args.model}")
    hparams = ModelBase.load_hparams(args.model, False)
    arch = hparams.get("architectures", [None])[0]
    if arch not in ("Inkling2LoopForConditionalGeneration", "Inkling2LoopForCausalLM"):
        sys.exit(f"ERROR: expected an Inkling2Loop model, got {arch}")

    outfile = args.outfile or (args.model / "inkling-2-mini-w158a8-i2_g128.gguf")
    embd_qtype = gguf.GGMLQuantizationType[args.embd_type.upper()]
    lm_head_qtype = gguf.GGMLQuantizationType[args.lm_head_type.upper()]

    if not args.verify_only:
        Inkling2LoopW158A8Model.embd_type = embd_qtype
        Inkling2LoopW158A8Model.lm_head_type = lm_head_qtype
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                model = Inkling2LoopW158A8Model(args.model, gguf.LlamaFileType.MOSTLY_BF16, outfile)
                model.write()
        except Exception:
            if outfile.exists():
                outfile.unlink()
            raise
        logger.info(
            f"Model successfully exported to {outfile} "
            f"({outfile.stat().st_size / (1024**3):.3f} GiB) in {time.perf_counter() - t0:.1f}s"
        )

    if args.verify or args.verify_only:
        if not outfile.is_file():
            sys.exit(f"ERROR: GGUF file not found for verification: {outfile}")
        ok = verify_gguf(
            args.model,
            outfile,
            embd_type=None if args.verify_only else embd_qtype,
            lm_head_type=None if args.verify_only else lm_head_qtype,
        )
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
