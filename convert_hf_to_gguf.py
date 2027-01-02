#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import logging
import argparse
import contextlib
import json
import os
import re
import sys
from enum import IntEnum
from pathlib import Path
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Callable, ContextManager, Iterable, Iterator, Literal, Sequence, TypeVar, cast
from functools import cached_property, partial
from itertools import chain

import math
import tempfile
import numpy as np
import torch

if TYPE_CHECKING:
    from torch import Tensor

if 'NO_LOCAL_GGUF' not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent / 'gguf-py'))
import gguf

logger = logging.getLogger("hf-to-gguf")


###### MODEL DEFINITIONS ######

class SentencePieceTokenTypes(IntEnum):
    NORMAL = 1
    UNKNOWN = 2
    CONTROL = 3
    USER_DEFINED = 4
    UNUSED = 5
    BYTE = 6


AnyModel = TypeVar("AnyModel", bound="type[Model]")


class FP8Tensor:
    def __init__(self, data: Tensor, qtype: gguf.GGMLQuantizationType):
        self.data = data
        self.qtype = qtype

    @property
    def shape(self):
        return gguf.quant_shape_from_byte_shape(self.data.shape, self.qtype)

    @property
    def dtype(self):
        return torch.float8_e4m3fn

    def reshape(self, *shape):
        if len(shape) == 1:
            shape = tuple(shape[0])
        return FP8Tensor(self.data.reshape(*shape[:-1], self.data.shape[-1]), self.qtype)

    def swapaxes(self, axis0, axis1):
        return FP8Tensor(self.data.swapaxes(axis0, axis1), self.qtype)

    def numpy(self, big_endian=False):
        data = self.data.numpy()
        if big_endian:
            def swap_scales(data, qtype=self.qtype):
                data = data.copy()
                blocks = data.reshape(-1, 132) if qtype == gguf.GGMLQuantizationType.F8_E4M3_B128 else data
                blocks[..., :4] = blocks[..., :4][..., ::-1]
                return data
            if isinstance(data, gguf.LazyNumpyTensor):
                data = gguf.LazyNumpyTensor._wrap_fn(swap_scales, meta_noop=True)(data)
            else:
                data = swap_scales(data)
        return data

    @classmethod
    def stack(cls, tensors):
        if not isinstance(tensors[0], cls):
            return torch.stack(tensors, dim=0)
        return cls(torch.stack([t.data for t in tensors], dim=0), tensors[0].qtype)


def repack_mxfp4_blocks(packed, scale):
    """Repack MXFP4 nibble pairs into ggml block_mxfp4 layout."""
    packed = packed.contiguous().view(torch.uint8)
    scale = scale.contiguous().view(torch.uint8)
    rows, packed_cols = packed.shape
    cols = packed_cols * 2
    if cols % 32:
        raise ValueError(f"MXFP4 source row has {cols} values, expected a multiple of 32")
    n_blocks = cols // 32
    if tuple(scale.shape) != (rows, n_blocks):
        raise ValueError(f"MXFP4 scale shape {tuple(scale.shape)} does not match {(rows, n_blocks)}")
    src = packed.reshape(rows, n_blocks, 16)
    lo, hi = src & 0x0F, (src >> 4) & 0x0F
    vals = torch.stack((lo, hi), dim=-1).reshape(rows, n_blocks, 32)
    qs = vals[:, :, :16] | (vals[:, :, 16:] << 4)
    return torch.cat((scale.unsqueeze(-1), qs.to(torch.uint8)), dim=-1).reshape(rows, n_blocks * 17)


class Model:
    _model_classes: dict[str, type[Model]] = {}
    mtp_only = False
    keep_source_dtypes = False

    dir_model: Path
    ftype: gguf.LlamaFileType
    fname_out: Path
    is_big_endian: bool
    endianess: gguf.GGUFEndian
    use_temp_file: bool
    lazy: bool
    part_names: list[str]
    is_safetensors: bool
    hparams: dict[str, Any]
    block_count: int
    tensor_map: gguf.TensorNameMap
    tensor_names: set[str] | None
    gguf_writer: gguf.GGUFWriter
    model_name: str | None
    metadata_override: Path | None
    dir_model_card: Path
    target_model_dir: Path | None

    # subclasses should define this!
    model_arch: gguf.MODEL_ARCH

    def __init__(self, dir_model: Path, ftype: gguf.LlamaFileType, fname_out: Path, is_big_endian: bool = False,
                 use_temp_file: bool = False, eager: bool = False,
                 metadata_override: Path | None = None, model_name: str | None = None,
                 split_max_tensors: int = 0, split_max_size: int = 0, dry_run: bool = False, small_first_shard: bool = False,
                 target_model_dir: Path | None = None, fp8_dequant: bool = False,
                 dflash_target_tap: str | None = None):
        if type(self) is Model:
            raise TypeError(f"{type(self).__name__!r} should not be directly instantiated")

        self.dir_model = dir_model
        self.ftype = ftype
        self.fname_out = fname_out
        self.is_big_endian = is_big_endian
        self.endianess = gguf.GGUFEndian.BIG if is_big_endian else gguf.GGUFEndian.LITTLE
        self.use_temp_file = use_temp_file
        self.lazy = not eager
        self.part_names = Model.get_model_part_names(self.dir_model, "model", ".safetensors")
        if len(self.part_names) == 0:
            self.part_names = Model.get_model_part_names_from_weight_map(self.dir_model, "model.safetensors.index.json")
        self.is_safetensors = len(self.part_names) > 0
        if not self.is_safetensors:
            self.part_names = Model.get_model_part_names(self.dir_model, "pytorch_model", ".bin")
            if len(self.part_names) == 0:
                self.part_names = Model.get_model_part_names_from_weight_map(self.dir_model, "pytorch_model.bin.index.json")
        self.hparams = type(self).load_hparams(self.dir_model)
        self.block_count = self.find_hparam(["n_layers", "num_hidden_layers", "n_layer", "num_layers"])
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)
        self.tensor_names = None
        self.metadata_override = metadata_override
        self.model_name = model_name
        self.dir_model_card = dir_model  # overridden in convert_lora_to_gguf.py
        self.target_model_dir = target_model_dir
        self.dflash_target_tap = dflash_target_tap
        self.fp8_dequant = fp8_dequant
        self._fp8_types: set[gguf.GGMLQuantizationType] = set()
        self._fp8_input_scales: dict[str, Tensor] = {}
        self._fp8_ue8m0 = False
        self._fp8_block_size: Sequence[int] | None = None

        # Apply heuristics to figure out typical tensor encoding based on first layer tensor encoding type
        if self.ftype == gguf.LlamaFileType.GUESSED:
            # NOTE: can't use field "torch_dtype" in config.json, because some finetunes lie.
            _, first_tensor = next(self.get_tensors())
            if first_tensor.dtype == torch.float16:
                logger.info(f"choosing --outtype f16 from first tensor type ({first_tensor.dtype})")
                self.ftype = gguf.LlamaFileType.MOSTLY_F16
            else:
                logger.info(f"choosing --outtype bf16 from first tensor type ({first_tensor.dtype})")
                self.ftype = gguf.LlamaFileType.MOSTLY_BF16

        # Configure GGUF Writer
        self.gguf_writer = gguf.GGUFWriter(path=None, arch=gguf.MODEL_ARCH_NAMES[self.model_arch], endianess=self.endianess, use_temp_file=self.use_temp_file,
                                           split_max_tensors=split_max_tensors, split_max_size=split_max_size, dry_run=dry_run, small_first_shard=small_first_shard)

    @classmethod
    def __init_subclass__(cls):
        # can't use an abstract property, because overriding it without type errors
        # would require using decorated functions instead of simply defining the property
        if "model_arch" not in cls.__dict__:
            raise TypeError(f"Missing property 'model_arch' for {cls.__name__!r}")

    def find_hparam(self, keys: Iterable[str], optional: bool = False) -> Any:
        key = next((k for k in keys if k in self.hparams), None)
        if key is not None:
            return self.hparams[key]
        if optional:
            return None
        raise KeyError(f"could not find any of: {keys}")

    def set_vocab(self):
        self._set_vocab_gpt2()

    def get_tensors(self) -> Iterator[tuple[str, Tensor]]:
        tensor_names_from_parts: set[str] = set()

        if len(self.part_names) > 1:
            self.tensor_names = set()
            index_name = "model.safetensors" if self.is_safetensors else "pytorch_model.bin"
            index_name += ".index.json"
            logger.info(f"gguf: loading model weight map from '{index_name}'")
            with open(self.dir_model / index_name, "r", encoding="utf-8") as f:
                index: dict[str, Any] = json.load(f)
                weight_map = index.get("weight_map")
                if weight_map is None or not isinstance(weight_map, dict):
                    raise ValueError(f"Can't load 'weight_map' from {index_name!r}")
                self.tensor_names.update(weight_map.keys())
        else:
            self.tensor_names = tensor_names_from_parts

        for part_name in self.part_names:
            logger.info(f"gguf: loading model part '{part_name}'")
            ctx: ContextManager[Any]
            if self.is_safetensors:
                from safetensors import safe_open
                ctx = cast(ContextManager[Any], safe_open(self.dir_model / part_name, framework="pt", device="cpu"))
            else:
                ctx = contextlib.nullcontext(torch.load(str(self.dir_model / part_name), map_location="cpu", mmap=True, weights_only=True))

            with ctx as model_part:
                tensor_names_from_parts.update(model_part.keys())

                for name in model_part.keys():
                    if self.is_safetensors:
                        if self.lazy:
                            data = model_part.get_slice(name)
                            data = LazyTorchTensor.from_safetensors_slice(data)
                        else:
                            data = model_part.get_tensor(name)
                    else:
                        data = model_part[name]
                        if self.lazy:
                            data = LazyTorchTensor.from_eager(data)
                    yield name, data

        # only verify tensor name presence; it doesn't matter if they are not in the right files
        if len(sym_diff := tensor_names_from_parts.symmetric_difference(self.tensor_names)) > 0:
            raise ValueError(f"Mismatch between weight map and model parts for tensor names: {sym_diff}")

    @staticmethod
    def _fp8_scale_rows(weight: Tensor, scale: Tensor, block_size: Sequence[int] | None) -> tuple[Tensor, int | None]:
        rows, cols = weight.shape[-2:]
        scale = scale.float()
        if block_size is not None:
            if len(block_size) != 2 or min(block_size) <= 0:
                raise ValueError(f"Invalid FP8 weight_block_size: {block_size}")
            block_rows, block_cols = block_size
            expected = (*weight.shape[:-2], (rows + block_rows - 1) // block_rows, (cols + block_cols - 1) // block_cols)
            if tuple(scale.shape) == expected:
                return scale.repeat_interleave(block_rows, dim=-2)[..., :rows, :], block_cols
        if scale.numel() == 1:
            return scale.reshape(1, 1).expand(*weight.shape[:-1], 1), None
        if tuple(scale.shape) in (tuple(weight.shape[:-1]), (*weight.shape[:-1], 1)):
            return scale.reshape(*weight.shape[:-1], 1), None
        if block_size is None:
            raise ValueError(f"FP8 scale shape {tuple(scale.shape)} needs a weight_block_size")
        raise ValueError(f"FP8 scale shape {tuple(scale.shape)} does not match {expected}")

    @staticmethod
    def _dequantize_fp8(weight: Tensor, scales: Tensor, block_cols: int | None) -> Tensor:
        if block_cols is not None:
            scales = scales.repeat_interleave(block_cols, dim=-1)[..., :weight.shape[-1]]
        return weight.float() * scales

    @staticmethod
    def _ue8m0_to_float(scale: Tensor) -> Tensor:
        return torch.pow(2.0, scale.to(torch.float32) - 127.0)

    def _convert_fp8(self, name: str, weight: Tensor, scale: Tensor, block_size: Sequence[int] | None,
                     transforms_done: bool = False):
        if len(weight.shape) < 2:
            return weight.float() * scale.float()
        if self._fp8_ue8m0 and scale.dtype == torch.uint8:
            if block_size is None or tuple(block_size) != (1, 32):
                raise ValueError(f"MXFP8 requires weight_block_size (1, 32), got {block_size}")
            rows, cols = weight.shape[-2:]
            if cols % 32:
                raise ValueError(f"MXFP8 row length {cols} is not a multiple of 32")
            scale_u8 = scale.contiguous().view(torch.uint8)
            expected = (*weight.shape[:-2], rows, cols // 32)
            if tuple(scale_u8.shape) != expected:
                raise ValueError(f"MXFP8 scale shape {tuple(scale_u8.shape)} does not match {expected}")
            reason = None
            if not transforms_done and type(self).modify_tensors not in (Model.modify_tensors, LlamaModel.modify_tensors,
                                               Qwen2MoeModel.modify_tensors, DeepseekV2Model.modify_tensors,
                                               LFM2MoeModel.modify_tensors, GlmLoopModel.modify_tensors):
                reason = f"{type(self).__name__} tensor transforms require dequantization"
            if name.endswith("kv_b_proj.weight"):
                reason = "kv_b_proj column transpose requires dequantization"
            if self.fp8_dequant or reason is not None:
                logger.info("%s: dequantizing MXFP8 (%s)", name, "--fp8-dequant" if self.fp8_dequant else reason)
                scale_f = self._ue8m0_to_float(scale_u8).repeat_interleave(32, dim=-1)[..., :cols]
                return weight.float() * scale_f
            codes = weight.view(torch.uint8).reshape(*weight.shape[:-1], -1, 32)
            packed = torch.cat((scale_u8.unsqueeze(-1), codes), dim=-1)
            packed = packed.reshape(*weight.shape[:-1], -1)
            return FP8Tensor(packed, gguf.GGMLQuantizationType.F8_E4M3_B32)
        scales, block_cols = self._fp8_scale_rows(weight, scale, block_size)
        qtype = gguf.GGMLQuantizationType.F8_E4M3_KS
        reason = None
        if block_cols is not None:
            qtype = gguf.GGMLQuantizationType.F8_E4M3_B128
            if block_cols != 128 or weight.shape[-1] % 128:
                reason = "block layout is not representable as F8_E4M3_B128"
        if not transforms_done and type(self).modify_tensors not in (Model.modify_tensors, LlamaModel.modify_tensors,
                                           Qwen2MoeModel.modify_tensors, DeepseekV2Model.modify_tensors,
                                           LFM2MoeModel.modify_tensors):
            reason = f"{type(self).__name__} tensor transforms require dequantization"
        if type(self).modify_tensors is DeepseekV2Model.modify_tensors and name.endswith("kv_b_proj.weight"):
            reason = "kv_b_proj column transpose requires dequantization"
        if self.fp8_dequant or reason is not None:
            logger.info("%s: dequantizing FP8 (%s)", name, "--fp8-dequant" if self.fp8_dequant else reason)
            return self._dequantize_fp8(weight, scales, block_cols)
        codes = weight.view(torch.uint8)
        if qtype == gguf.GGMLQuantizationType.F8_E4M3_B128:
            codes = codes.reshape(*weight.shape[:-1], -1, 128)
            scales = scales.unsqueeze(-1)
        header = scales.contiguous().view(torch.uint8)
        if qtype == gguf.GGMLQuantizationType.F8_E4M3_KS:
            header = torch.nn.functional.pad(header, (0, gguf.GGML_ROW_META_SIZES[qtype] - header.shape[-1]))
        packed = torch.cat((header, codes), dim=-1)
        packed = packed.reshape(*weight.shape[:-1], -1)
        return FP8Tensor(packed, qtype)

    def get_fp8_tensors(self):
        quant = self.hparams.get("quantization_config") or {}
        compressed_fp8 = quant.get("quant_method") == "compressed-tensors" and any(
            (group.get("weights") or {}).get("type") == "float" and (group.get("weights") or {}).get("num_bits") == 8
            for group in (quant.get("config_groups") or {}).values()
        )
        enabled = quant.get("quant_method") in ("fp8", "mxfp8") or quant.get("quant_algo") == "FP8" or compressed_fp8
        if not enabled or self.keep_source_dtypes or self.mtp_only:
            yield from self.get_tensors()
            return
        self._fp8_ue8m0 = quant.get("scale_fmt") == "ue8m0"
        self._fp8_block_size = quant.get("weight_block_size")
        weights: dict[str, Tensor] = {}
        scales: dict[str, Tensor] = {}
        for name, data in self.get_tensors():
            if isinstance(data, FP8Tensor):
                yield name, data
                continue
            if name.endswith(".input_scale"):
                weight_name = name.removesuffix("input_scale") + "weight"
                self._fp8_input_scales[weight_name] = data
            elif name.endswith((".input_scale_inv", ".activation_scale", ".activation_scale_inv",
                                ".output_scale", ".input_zero_point")):
                continue
            elif name.endswith((".weight_scale", ".weight_scale_inv")):
                weight_name = name.rsplit(".", 1)[0] + ".weight"
                scales[weight_name] = data
            elif data.dtype == torch.float8_e4m3fn:
                weight_name = name
                weights[name] = data
            else:
                yield name, data
                continue
            if weight_name in weights and weight_name in scales and (
                    weight_name in self._fp8_input_scales
                    or weight_name.removesuffix("weight") + "input_scale" not in (self.tensor_names or ())):
                yield weight_name, self._convert_fp8(weight_name, weights.pop(weight_name), scales.pop(weight_name),
                                                     quant.get("weight_block_size"))
        if weights or scales:
            raise ValueError(f"Unpaired FP8 weights: {sorted(weights)}; scales: {sorted(scales)}")

    def format_tensor_name(self, key: gguf.MODEL_TENSOR, bid: int | None = None, suffix: str = ".weight") -> str:
        if key not in gguf.MODEL_TENSORS[self.model_arch]:
            raise ValueError(f"Missing {key!r} for MODEL_TENSORS of {self.model_arch!r}")
        name: str = gguf.TENSOR_NAMES[key]
        if "{bid}" in name:
            assert bid is not None
            name = name.format(bid=bid)
        return name + suffix

    def match_model_tensor_name(self, name: str, key: gguf.MODEL_TENSOR, bid: int | None, suffix: str = ".weight") -> bool:
        if key not in gguf.MODEL_TENSORS[self.model_arch]:
            return False
        key_name: str = gguf.TENSOR_NAMES[key]
        if "{bid}" in key_name:
            if bid is None:
                return False
            key_name = key_name.format(bid=bid)
        else:
            if bid is not None:
                return False
        return name == (key_name + suffix)

    def map_tensor_name(self, name: str, try_suffixes: Sequence[str] = (".weight", ".bias")) -> str:
        new_name = self.tensor_map.get_name(key=name, try_suffixes=try_suffixes)
        if new_name is None:
            raise ValueError(f"Can not map tensor {name!r}")
        return new_name

    def set_gguf_parameters(self):
        self.gguf_writer.add_block_count(self.block_count)

        if (n_ctx := self.find_hparam(["max_position_embeddings", "n_ctx"], optional=True)) is not None:
            self.gguf_writer.add_context_length(n_ctx)
            logger.info(f"gguf: context length = {n_ctx}")

        n_embd = self.find_hparam(["hidden_size", "n_embd"])
        self.gguf_writer.add_embedding_length(n_embd)
        logger.info(f"gguf: embedding length = {n_embd}")

        if (n_ff := self.find_hparam(["intermediate_size", "n_inner"], optional=True)) is not None:
            self.gguf_writer.add_feed_forward_length(n_ff)
            logger.info(f"gguf: feed forward length = {n_ff}")

        n_head = self.find_hparam(["num_attention_heads", "n_head"])
        self.gguf_writer.add_head_count(n_head)
        logger.info(f"gguf: head count = {n_head}")

        if (n_head_kv := self.hparams.get("num_key_value_heads")) is not None:
            self.gguf_writer.add_head_count_kv(n_head_kv)
            logger.info(f"gguf: key-value head count = {n_head_kv}")

        if (rope_theta := self.hparams.get("rope_theta")) is not None:
            self.gguf_writer.add_rope_freq_base(rope_theta)
            logger.info(f"gguf: rope theta = {rope_theta}")
        if (f_rms_eps := self.hparams.get("rms_norm_eps")) is not None:
            self.gguf_writer.add_layer_norm_rms_eps(f_rms_eps)
            logger.info(f"gguf: rms norm epsilon = {f_rms_eps}")
        if (f_norm_eps := self.find_hparam(["layer_norm_eps", "layer_norm_epsilon", "norm_epsilon"], optional=True)) is not None:
            self.gguf_writer.add_layer_norm_eps(f_norm_eps)
            logger.info(f"gguf: layer norm epsilon = {f_norm_eps}")
        if (n_experts := self.hparams.get("num_local_experts")) is not None:
            self.gguf_writer.add_expert_count(n_experts)
            logger.info(f"gguf: expert count = {n_experts}")
        if (n_experts_used := self.hparams.get("num_experts_per_tok")) is not None:
            self.gguf_writer.add_expert_used_count(n_experts_used)
            logger.info(f"gguf: experts used count = {n_experts_used}")

        if (head_dim := self.hparams.get("head_dim")) is not None:
            self.gguf_writer.add_key_length(head_dim)
            self.gguf_writer.add_value_length(head_dim)

        self.gguf_writer.add_file_type(self.ftype)
        logger.info(f"gguf: file type = {self.ftype}")

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        return [(self.map_tensor_name(name), data_torch)]

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        del name, new_name, bid, n_dims  # unused

        return False

    # some models need extra generated tensors (like rope_freqs)
    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        return ()

    def prepare_tensors(self):
        max_name_len = max(len(s) for _, s in self.tensor_map.mapping.values()) + len(".weight,")

        for name, data_torch in chain(self.generate_extra_tensors(), self.get_fp8_tensors()):
            # we don't need these
            if name.endswith((".attention.masked_bias", ".attention.bias", ".rotary_emb.inv_freq")):
                continue
            if name.endswith((".k_scale", ".v_scale")):
                if (new_name := self.tensor_map.get_name(name, (".k_scale", ".v_scale"))) is not None:
                    self.gguf_writer.add_tensor(new_name, LazyTorchTensor.to_eager(data_torch).float().reshape(1).numpy())
                continue

            old_dtype = data_torch.dtype

            # convert any unsupported data types to float32
            if not isinstance(data_torch, FP8Tensor) and data_torch.dtype not in (torch.float16, torch.float32) and not (self.mtp_only and self.model_arch in (gguf.MODEL_ARCH.DEEPSEEK4, gguf.MODEL_ARCH.DEEPSEEK41)) and not self.keep_source_dtypes:
                data_torch = data_torch.to(torch.float32)

            # use the first number-like part of the tensor name as the block id
            bid = None
            for part in name.split("."):
                if part.isdecimal():
                    bid = int(part)
                    break

            for new_name, d in self.modify_tensors(data_torch, name, bid):
                if isinstance(d, FP8Tensor):
                    data = d.numpy(self.is_big_endian)
                    self.gguf_writer.add_tensor(new_name, data, raw_dtype=d.qtype)
                    self._fp8_types.add(d.qtype)
                    input_scale = self._fp8_input_scales.get(name)
                    if input_scale is not None and len(d.shape) == 2 and math.prod(input_scale.shape) == 1:
                        self.gguf_writer.add_tensor(new_name.removesuffix(".weight") + ".input_scale", input_scale.float().reshape(1).numpy())
                    logger.info("%s, %s --> %s, shape = %s", new_name, old_dtype, d.qtype.name, d.shape[::-1])
                    continue
                data = (d if self.mtp_only and self.model_arch in (gguf.MODEL_ARCH.DEEPSEEK4, gguf.MODEL_ARCH.DEEPSEEK41) and new_name == "output_hc_scale.weight" else (d.squeeze() if d.ndim > 1 else d)).numpy()
                data: np.ndarray  # type hint
                n_dims = len(data.shape)
                data_qtype: gguf.GGMLQuantizationType | bool = self.tensor_force_quant(name, new_name, bid, n_dims)

                # Most of the codebase that takes in 1D tensors or norms only handles F32 tensors
                if n_dims <= 1 or new_name.endswith("_norm.weight"):
                    data_qtype = gguf.GGMLQuantizationType.F32

                # Conditions should closely match those in llama_model_quantize_internal in llama.cpp
                # Some tensor types are always in float32
                if data_qtype is False and (
                    any(
                        self.match_model_tensor_name(new_name, key, bid)
                        for key in (
                            gguf.MODEL_TENSOR.FFN_GATE_INP,
                            gguf.MODEL_TENSOR.POS_EMBD,
                            gguf.MODEL_TENSOR.TOKEN_TYPES,
                            gguf.MODEL_TENSOR.SHORTCONV_CONV,
                        )
                    )
                    or (not name.endswith(".weight") and not (
                        self.model_arch == gguf.MODEL_ARCH.DFLASH2 and new_name.endswith(".weight")
                    ))
                ):
                    data_qtype = gguf.GGMLQuantizationType.F32

                if data_qtype is False and any(
                    self.match_model_tensor_name(new_name, key, bid)
                    for key in (
                        gguf.MODEL_TENSOR.TOKEN_EMBD,
                        gguf.MODEL_TENSOR.OUTPUT,
                        gguf.MODEL_TENSOR.ATTN_V,
                        gguf.MODEL_TENSOR.ATTN_K,
                        gguf.MODEL_TENSOR.ATTN_QKV,
                    )
                ):
                    if self.ftype in (
                        gguf.LlamaFileType.MOSTLY_Q4_0,
                        gguf.LlamaFileType.MOSTLY_Q4_1,
                    ):
                        data_qtype = gguf.GGMLQuantizationType.Q5_0
                    elif self.ftype in (
                        gguf.LlamaFileType.MOSTLY_Q5_0,
                        gguf.LlamaFileType.MOSTLY_Q5_1,
                    ):
                        data_qtype = gguf.GGMLQuantizationType.Q6_0

                # No override (data_qtype is False), or wants to be quantized (data_qtype is True)
                if isinstance(data_qtype, bool):
                    if self.ftype == gguf.LlamaFileType.ALL_F32:
                        data_qtype = gguf.GGMLQuantizationType.F32
                    elif self.ftype == gguf.LlamaFileType.MOSTLY_F16:
                        data_qtype = gguf.GGMLQuantizationType.F16
                    elif self.ftype == gguf.LlamaFileType.MOSTLY_BF16:
                        data_qtype = gguf.GGMLQuantizationType.BF16
                    elif self.ftype == gguf.LlamaFileType.MOSTLY_Q4_0:
                        data_qtype = gguf.GGMLQuantizationType.Q4_0
                    elif self.ftype == gguf.LlamaFileType.MOSTLY_Q4_1:
                        data_qtype = gguf.GGMLQuantizationType.Q4_1
                    elif self.ftype == gguf.LlamaFileType.MOSTLY_Q5_0:
                        data_qtype = gguf.GGMLQuantizationType.Q5_0
                    elif self.ftype == gguf.LlamaFileType.MOSTLY_Q5_1:
                        data_qtype = gguf.GGMLQuantizationType.Q5_1
                    elif self.ftype == gguf.LlamaFileType.MOSTLY_Q6_0:
                        data_qtype = gguf.GGMLQuantizationType.Q6_0
                    elif self.ftype == gguf.LlamaFileType.MOSTLY_Q8_0:
                        data_qtype = gguf.GGMLQuantizationType.Q8_0
                    else:
                        raise ValueError(f"Unknown file type: {self.ftype.name}")

                try:
                    data = gguf.quants.quantize(data, data_qtype)
                except gguf.QuantError as e:
                    logger.warning("%s, %s", e, "falling back to F16")
                    data_qtype = gguf.GGMLQuantizationType.F16
                    data = gguf.quants.quantize(data, data_qtype)

                shape = gguf.quant_shape_from_byte_shape(data.shape, data_qtype) if data.dtype == np.uint8 else data.shape

                # reverse shape to make it similar to the internal ggml dimension order
                shape_str = f"{{{', '.join(str(n) for n in reversed(shape))}}}"

                # n_dims is implicit in the shape
                logger.info(f"{f'%-{max_name_len}s' % f'{new_name},'} {old_dtype} --> {data_qtype.name}, shape = {shape_str}")

                self.gguf_writer.add_tensor(new_name, data, raw_dtype=data_qtype)

    def set_type(self):
        self.gguf_writer.add_type(gguf.GGUFType.MODEL)

    def _add_fp8_activations(self):
        quant = self.hparams.get("quantization_config") or {}
        acts = [group.get("input_activations") or {} for group in [quant, *(quant.get("config_groups") or {}).values()]]
        acts = [act for act in acts if act.get("type") == "float" and act.get("num_bits") == 8]
        scheme = quant.get("activation_scheme") if quant.get("quant_method") == "fp8" else None
        if acts:
            scheme = "static" if all(act.get("dynamic") is False for act in acts) else "dynamic"
        if scheme in ("dynamic", "static"):
            self.gguf_writer.add_string(gguf.Keys.General.FP8_ACTIVATIONS, scheme)

    def prepare_metadata(self, vocab_only: bool):
        if self._fp8_types:
            self.ftype = (gguf.LlamaFileType.MOSTLY_F8_E4M3_B32 if gguf.GGMLQuantizationType.F8_E4M3_B32 in self._fp8_types
                          else gguf.LlamaFileType.MOSTLY_F8_E4M3_B128 if gguf.GGMLQuantizationType.F8_E4M3_B128 in self._fp8_types
                          else gguf.LlamaFileType.MOSTLY_F8_E4M3_KS)
            self._add_fp8_activations()

        total_params, shared_params, expert_params, expert_count = self.gguf_writer.get_total_parameter_count()

        if self.model_arch == gguf.MODEL_ARCH.INKLING2_LOOP:
            self.metadata = gguf.Metadata.load(self.metadata_override, model_name=self.model_name)
            self.metadata.name = self.metadata.name or "Inkling 2 Mini"
            self.metadata.basename = self.metadata.basename or "Inkling-2-Mini"
        else:
            self.metadata = gguf.Metadata.load(self.metadata_override, self.dir_model_card, self.model_name, total_params)

        # Fallback to model directory name if metadata name is still missing
        if self.metadata.name is None:
            self.metadata.name = self.dir_model.name

        # Generate parameter weight class (useful for leader boards) if not yet determined
        if self.metadata.size_label is None and total_params > 0:
            self.metadata.size_label = gguf.size_label(total_params, shared_params, expert_params, expert_count)

        # Extract the encoding scheme from the file type name. e.g. 'gguf.LlamaFileType.MOSTLY_Q8_0' --> 'Q8_0'
        output_type: str = self.ftype.name.partition("_")[2]

        # Filename Output
        if self.fname_out.is_dir():
            # Generate default filename based on model specification and available metadata
            if not vocab_only:
                fname_default: str = gguf.naming_convention(self.metadata.name, self.metadata.basename, self.metadata.finetune, self.metadata.version, self.metadata.size_label, output_type, model_type="LoRA" if total_params < 0 else None)
            else:
                fname_default: str = gguf.naming_convention(self.metadata.name, self.metadata.basename, self.metadata.finetune, self.metadata.version, size_label=None, output_type=None, model_type="vocab")

            # Use the default filename
            self.fname_out = self.fname_out / f"{fname_default}.gguf"
        else:
            # Output path is a custom defined templated filename
            # Note: `not is_dir()` is used because `.is_file()` will not detect
            #       file template strings as it doesn't actually exist as a file

            # Process templated file name with the output ftype, useful with the "auto" ftype
            self.fname_out = self.fname_out.parent / gguf.fill_templated_filename(self.fname_out.name, output_type)

        self.set_type()

        logger.info("Set meta model")
        self.metadata.set_gguf_meta_model(self.gguf_writer)

        logger.info("Set model parameters")
        self.set_gguf_parameters()

        logger.info("Set model tokenizer")
        self.set_vocab()

        logger.info("Set model quantization version")
        self.gguf_writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

        logger.info("***********************************************************************************************")
        logger.info("** Converting to `q4_0`,`q4_1`,`q5_0`, `q5_1` or `q6_0` is not equiv to using `llama-quantize`!")
        logger.info("** Ftype `q4_0`,`q4_1` are here converting embeddings, output, attn_k and attn_v/qkv in q5_0.")
        logger.info("** Ftype `q5_0`,`q5_1` are here converting embeddings, output, attn_k and attn_v/qkv in q6_0.")
        logger.info("** This, in order to create a small but viable conv. to then for example make an iMatrix file.")
        logger.info("***********************************************************************************************")

    def write(self):
        self.prepare_tensors()
        self.prepare_metadata(vocab_only=False)
        self.gguf_writer.write_header_to_file(path=self.fname_out)
        self.gguf_writer.write_kv_data_to_file()
        self.gguf_writer.write_tensors_to_file(progress=True)
        self.gguf_writer.close()

    def write_vocab(self):
        if len(self.gguf_writer.tensors) != 1:
            raise ValueError('Splitting the vocabulary is not supported')

        self.prepare_metadata(vocab_only=True)
        self.gguf_writer.write_header_to_file(path=self.fname_out)
        self.gguf_writer.write_kv_data_to_file()
        self.gguf_writer.close()

    @staticmethod
    def get_model_part_names(dir_model: Path, prefix: str, suffix: str) -> list[str]:
        part_names: list[str] = []
        for filename in os.listdir(dir_model):
            if filename.startswith(prefix) and filename.endswith(suffix):
                part_names.append(filename)

        part_names.sort()

        return part_names

    @staticmethod
    def get_model_part_names_from_weight_map(dir_model: Path, index_name: str) -> list[str]:
        index_path = dir_model / index_name
        if not index_path.exists():
            return []

        with open(index_path, "r", encoding="utf-8") as f:
            index: dict[str, Any] = json.load(f)
            weight_map = index.get("weight_map")
            if weight_map is None or not isinstance(weight_map, dict):
                raise ValueError(f"Can't load 'weight_map' from {index_name!r}")

        part_names = sorted({str(part_name) for part_name in weight_map.values()})
        # Only surface shards that exist on disk; a stale index.json would otherwise set
        # is_safetensors=True and suppress the pytorch_model*.bin fallback.
        part_names = [name for name in part_names if (dir_model / name).is_file()]
        return part_names

    @staticmethod
    def load_hparams(dir_model: Path):
        with open(dir_model / "config.json", "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def load_text_hparams(dir_model: Path) -> dict[str, Any]:
        hparams = Model.load_hparams(dir_model)
        text_config = hparams.get("text_config")
        if isinstance(text_config, dict):
            return {**hparams, **text_config}
        return hparams

    @classmethod
    def register(cls, *names: str) -> Callable[[AnyModel], AnyModel]:
        assert names

        def func(modelcls: AnyModel) -> AnyModel:
            for name in names:
                cls._model_classes[name] = modelcls
            return modelcls
        return func

    @classmethod
    def from_model_architecture(cls, arch: str) -> type[Model]:
        try:
            return cls._model_classes[arch]
        except KeyError:
            raise NotImplementedError(f'Architecture {arch!r} not supported!') from None

    def does_token_look_special(self, token: str | bytes) -> bool:
        if isinstance(token, (bytes, bytearray)):
            token_text = token.decode(encoding="utf-8")
        elif isinstance(token, memoryview):
            token_text = token.tobytes().decode(encoding="utf-8")
        else:
            token_text = token

        # Some models mark some added tokens which ought to be control tokens as not special.
        # (e.g. command-r, command-r-plus, deepseek-coder, gemma{,-2})
        seems_special = token_text in (
            "<pad>",  # deepseek-coder
            "<mask>", "<2mass>", "[@BOS@]",  # gemma{,-2}
        )

        seems_special = seems_special or (token_text.startswith("<|") and token_text.endswith("|>"))
        seems_special = seems_special or (token_text.startswith("<｜") and token_text.endswith("｜>"))  # deepseek-coder

        # TODO: should these be marked as UNUSED instead? (maybe not)
        seems_special = seems_special or (token_text.startswith("<unused") and token_text.endswith(">"))  # gemma{,-2}

        return seems_special

    def _set_vocab_inkling(self, dir_model, hparams):
        tokens, types, pre = self.get_vocab_base(dir_model, vocab_size=hparams["unpadded_vocab_size"])
        w = self.gguf_writer
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre(pre)
        w.add_token_list(tokens)
        w.add_token_types(types)
        special = gguf.SpecialVocab(dir_model, load_merges=True, special_token_types=("eos", "pad"))
        special.special_token_ids["eot"] = hparams["eos_token_id"]
        special.add_special_token.update(bos=False, eos=False)
        special.add_to_gguf(w)
        w.add_bool("tokenizer.ggml.clean_spaces", False)

    # used for GPT-2 BPE and WordPiece vocabs
    def get_vocab_base(self, dir_model: Path | None = None, vocab_size: int | None = None) -> tuple[list[str], list[int], str]:
        tokens: list[str] = []
        toktypes: list[int] = []

        from transformers import AutoTokenizer
        dir_model = dir_model or self.dir_model
        tokenizer = AutoTokenizer.from_pretrained(dir_model, trust_remote_code=True)
        vocab_size = vocab_size or self.hparams.get("vocab_size", len(tokenizer.vocab))
        assert max(tokenizer.vocab.values()) < vocab_size

        tokpre = self.get_vocab_base_pre(tokenizer)

        reverse_vocab = {id_: encoded_tok for encoded_tok, id_ in tokenizer.vocab.items()}
        added_vocab = tokenizer.get_added_vocab()

        for i in range(vocab_size):
            if i not in reverse_vocab:
                tokens.append(f"[PAD{i}]")
                toktypes.append(gguf.TokenType.UNUSED)
            else:
                token: str = reverse_vocab[i]
                if token in added_vocab:
                    if tokenizer.added_tokens_decoder[i].special or self.does_token_look_special(token):
                        toktypes.append(gguf.TokenType.CONTROL)
                    else:
                        token = token.replace(b"\xe2\x96\x81".decode("utf-8"), " ")  # pre-normalize user-defined spaces
                        toktypes.append(gguf.TokenType.USER_DEFINED)
                else:
                    toktypes.append(gguf.TokenType.NORMAL)
                tokens.append(token)

        return tokens, toktypes, tokpre

    # NOTE: this function is generated by convert_hf_to_gguf_update.py
    #       do not modify it manually!
    # ref:  https://github.com/ggerganov/llama.cpp/pull/6920
    # Marker: Start get_vocab_base_pre
    def get_vocab_base_pre(self, tokenizer) -> str:
        # encoding this string and hashing the resulting tokens would (hopefully) give us a unique identifier that
        # is specific for the BPE pre-tokenizer used by the model
        # we will use this unique identifier to write a "tokenizer.ggml.pre" entry in the GGUF file which we can
        # use in llama.cpp to implement the same pre-tokenizer

        chktxt = '\n \n\n \n\n\n \t \t\t \t\n  \n   \n    \n     \n🚀 (normal) 😶\u200d🌫️ (multiple emojis concatenated) ✅ 🦙🦙 3 33 333 3333 33333 333333 3333333 33333333 3.3 3..3 3...3 កាន់តែពិសេសអាច😁 ?我想在apple工作1314151天～ ------======= нещо на Български \'\'\'\'\'\'```````""""......!!!!!!?????? I\'ve been \'told he\'s there, \'RE you sure? \'M not sure I\'ll make it, \'D you like some tea? We\'Ve a\'lL'

        chktok = tokenizer.encode(chktxt)
        chkhsh = sha256(str(chktok).encode()).hexdigest()

        logger.debug(f"chktok: {chktok}")
        logger.debug(f"chkhsh: {chkhsh}")

        res = None

        # NOTE: if you get an error here, you need to update the convert_hf_to_gguf_update.py script
        #       or pull the latest version of the model from Huggingface
        #       don't edit the hashes manually!
        if chkhsh == "66b8d4e19ab16c3bfd89bce5d785fb7e0155e8648708a1f42077cb9fe002c273":
            # ref: https://huggingface.co/alvarobartt/grok-2-tokenizer
            res = "grok-2"
        if chkhsh == "65df2fe396b537a53433301848c0a739f56d56f67ad3d35eba27961ac33c12bb":
            # ref: https://huggingface.co/openpangu/openPangu-2.0-Flash
            res = "openpangu"
        if chkhsh == "972da7b59cec44d1f0a490a86c96df53859e486e481563e5dddac155013d87ac":
            # ref: https://huggingface.co/poolside/Laguna-XS.2
            res = "laguna"
        if chkhsh == "169bf0296a13c4d9b7672313f749eb36501d931022de052aad6e36f2bf34dd51":
            # ref: https://huggingface.co/LiquidAI/LFM2-Tokenizer
            res = "lfm2"
        if chkhsh == "9e454714343b69b99b71795c1d27a68c2a1d15dab111f4d353109f966af29da7":
            # ref: https://huggingface.co/LiquidAI/LFM2.5-8B-A1B
            res = "lfm2"
        if chkhsh == "ffdae2f611dc6903980be2fbb108467cb97376d7d03cd332bb7e2602f87fa1f1":
            # ref: https://huggingface.co/KRAFTON/Raon-1-mini-preview
            res = "raon"
        if chkhsh == "0ef9807a4087ebef797fc749390439009c3b9eda9ad1a097abbe738f486c01e5":
            # ref: https://huggingface.co/meta-llama/Meta-Llama-3-8B
            res = "llama-bpe"
        if chkhsh == "049ecf7629871e3041641907f3de7c733e4dbfdc736f57d882ba0b0845599754":
            # ref: https://huggingface.co/deepseek-ai/deepseek-llm-7b-base
            res = "deepseek-llm"
        if chkhsh == "347715f544604f9118bb75ed199f68779f423cabb20db6de6f31b908d04d7821":
            # ref: https://huggingface.co/deepseek-ai/deepseek-coder-6.7b-base
            res = "deepseek-coder"
        if chkhsh == "8aeee3860c56296a157a1fe2fad249ec40aa59b1bb5709f4ade11c4e6fe652ed":
            # ref: https://huggingface.co/tiiuae/falcon-7b
            res = "falcon"
        if chkhsh == "0876d13b50744004aa9aeae05e7b0647eac9d801b5ba4668afc01e709c15e19f":
            # ref: https://huggingface.co/BAAI/bge-small-en-v1.5
            res = "bert-bge"
        if chkhsh == "b6dc8df998e1cfbdc4eac8243701a65afe638679230920b50d6f17d81c098166":
            # ref: https://huggingface.co/mosaicml/mpt-7b
            res = "mpt"
        if chkhsh == "35d91631860c815f952d711435f48d356ebac988362536bed955d43bfa436e34":
            # ref: https://huggingface.co/bigcode/starcoder2-3b
            res = "starcoder"
        if chkhsh == "3ce83efda5659b07b1ad37ca97ca5797ea4285d9b9ab0dc679e4a720c9da7454":
            # ref: https://huggingface.co/openai-community/gpt2
            res = "gpt-2"
        if chkhsh == "32d85c31273f8019248f2559fed492d929ea28b17e51d81d3bb36fff23ca72b3":
            # ref: https://huggingface.co/stabilityai/stablelm-2-zephyr-1_6b
            res = "stablelm2"
        if chkhsh == "6221ad2852e85ce96f791f476e0b390cf9b474c9e3d1362f53a24a06dc8220ff":
            # ref: https://huggingface.co/smallcloudai/Refact-1_6-base
            res = "refact"
        if chkhsh == "9c2227e4dd922002fb81bde4fc02b0483ca4f12911410dee2255e4987644e3f8":
            # ref: https://huggingface.co/CohereForAI/c4ai-command-r-v01
            res = "command-r"
        if chkhsh == "52df12b4c8d4176e7481aab4b6e8454d1fd0a210a04a574f6d4e067d10e23c3e":
            # ref: https://huggingface.co/CohereLabs/North-Mini-Code-1.0
            res = "cohere2_moe"
        if chkhsh == "e636dc30a262dcc0d8c323492e32ae2b70728f4df7dfe9737d9f920a282b8aea":
            # ref: https://huggingface.co/Qwen/Qwen1.5-7B
            res = "qwen2"
        if chkhsh == "d30d75d9059f1aa2c19359de71047b3ae408c70875e8a3ccf8c5fba56c9d8af4":
            # ref: https://huggingface.co/Qwen/Qwen3.5-9B-Instruct
            res = "qwen35"
        if chkhsh == "d353350c764d8c3b39c763113960e4fb4919bea5fbf208a0e3b22e8469dc7406":
            # ref: https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct
            res = "llama4"
        if chkhsh == "99cc61242f7106804ce24fdf3a6451e4a55251078dffd5453c806e11b2310db3":
            # ref: https://huggingface.co/Qwen/Qwen3.5-27B
            res = "qwen35"
        if chkhsh == "1444df51289cfa8063b96f0e62b1125440111bc79a52003ea14b6eac7016fd5f":
            # ref: https://huggingface.co/z-lab/Qwen3.5-27B-DFlash (uses Qwen3.5 tokenizer)
            res = "qwen35"
        if chkhsh == "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945":
            # ref: https://huggingface.co/Qwen/Qwen3.6-35B-A3B (identical pre-tokenizer regex to qwen35)
            res = "qwen35"
        if chkhsh == "b6dc8df998e1cfbdc4eac8243701a65afe638679230920b50d6f17d81c098166":
            # ref: https://huggingface.co/allenai/OLMo-1.7-7B-hf
            res = "olmo"
        if chkhsh == "a8594e3edff7c29c003940395316294b2c623e09894deebbc65f33f1515df79e":
            # ref: https://huggingface.co/databricks/dbrx-base
            res = "dbrx"
        if chkhsh == "0876d13b50744004aa9aeae05e7b0647eac9d801b5ba4668afc01e709c15e19f":
            # ref: https://huggingface.co/jinaai/jina-embeddings-v2-base-en
            res = "jina-v2-en"
        if chkhsh == "171aeeedd6fb548d418a7461d053f11b6f1f1fc9b387bd66640d28a4b9f5c643":
            # ref: https://huggingface.co/jinaai/jina-embeddings-v2-base-es
            res = "jina-v2-es"
        if chkhsh == "27949a2493fc4a9f53f5b9b029c82689cfbe5d3a1929bb25e043089e28466de6":
            # ref: https://huggingface.co/jinaai/jina-embeddings-v2-base-de
            res = "jina-v2-de"
        if chkhsh == "c136ed14d01c2745d4f60a9596ae66800e2b61fa45643e72436041855ad4089d":
            # ref: https://huggingface.co/abacusai/Smaug-Llama-3-70B-Instruct
            res = "smaug-bpe"
        if chkhsh == "c7ea5862a53e4272c035c8238367063e2b270d51faa48c0f09e9d5b54746c360":
            # ref: https://huggingface.co/LumiOpen/Poro-34B-chat
            res = "poro-chat"
        if chkhsh == "7967bfa498ade6b757b064f31e964dddbb80f8f9a4d68d4ba7998fcf281c531a":
            # ref: https://huggingface.co/jinaai/jina-embeddings-v2-base-code
            res = "jina-v2-code"
        if chkhsh == "b6e8e1518dc4305be2fe39c313ed643381c4da5db34a98f6a04c093f8afbe99b":
            # ref: https://huggingface.co/THUDM/glm-4-9b-chat
            res = "chatglm-bpe"
        if chkhsh == "81d72c7348a9f0ebe86f23298d37debe0a5e71149e29bd283904c02262b27516":
            # ref: https://huggingface.co/THUDM/glm-4-9b-chat
            res = "chatglm-bpe"
        if chkhsh == "a1336059768a55c99a734006ffb02203cd450fed003e9a71886c88acf24fdbc2":
            # ref: https://huggingface.co/THUDM/glm-4-9b-hf
            res = "glm4"
        if chkhsh == "9ca2dd618e8afaf09731a7cf6e2105b373ba6a1821559f258b272fe83e6eb902":
            # ref: https://huggingface.co/zai-org/GLM-4.5-Air, https://huggingface.co/zai-org/GLM-4.5
            res = "glm4"
        if chkhsh == "7fc505bd3104ca1083b150b17d088b59534ede9bde81f0dd2090967d7fe52cee":
            # ref: https://huggingface.co/LumiOpen/Viking-7B
            res = "viking"
        if chkhsh == "b53802fb28e26d645c3a310b34bfe07da813026ec7c7716883404d5e0f8b1901":
            # ref: https://huggingface.co/core42/jais-13b
            res = "jais"
        if chkhsh == "7b3e7548e4308f52a76e8229e4e6cc831195d0d1df43aed21ac6c93da05fec5f":
            # ref: https://huggingface.co/WisdomShell/CodeShell-7B
            res = "codeshell"
        if chkhsh == "63b97e4253352e6f357cc59ea5b583e3a680eaeaf2632188c2b952de2588485e":
            # ref: https://huggingface.co/mistralai/Mistral-Nemo-Base-2407
            res = "tekken"
        if chkhsh == "855059429035d75a914d1eda9f10a876752e281a054a7a3d421ef0533e5b6249":
            # ref: https://huggingface.co/HuggingFaceTB/SmolLM-135M
            res = "smollm"
        if chkhsh == "877081d19cf6996e2c4ff0e1236341e9b7bde288f5311a56a937f0afbbb3aeb5":
            # ref: https://huggingface.co/deepseek-ai/DeepSeek-V3
            res = "deepseek-v3"
        if chkhsh == "b4b8ca1f9769494fbd956ebc4c249de6131fb277a4a3345a7a92c7dd7a55808d":
            # ref: https://huggingface.co/ddh0/DeepSeek-V4-Flash-GGUF
            res = "joyai-llm"
        if chkhsh == "d5f1dd6f980fec569fb218a81a7658ac45fc56b38c5a0adeb1c232fbe04ef5ec":
            # ref: https://huggingface.co/ByteDance-Seed/Seed-Coder-8B-Base
            res = "seed-coder"
        if chkhsh == "81212dc7cdb7e0c1074ca62c5aeab0d43c9f52b8a737be7b12a777c953027890":
            # ref: https://huggingface.co/moonshotai/Kimi-K2-Base
            res = "kimi-k2"
        if chkhsh == "9b1be57e70d20d9501b2b3186e792d81181ae36ada3903c26f9fea418cf87206":
            # ref: https://huggingface.co/inclusionAI/Ling-mini-base-2.0
            res = "bailingmoe2"
        if chkhsh == "f4f37b6c8eb9ea29b3eac6bb8c8487c5ab7885f8d8022e67edc1c68ce8403e95":
            # ref: https://huggingface.co/MiniMaxAI/MiniMax-M2
            res = "minimax-m2"
        if chkhsh == "5635e1c8d621dff7b4825f41f2f97b6ceb39bcf2d5c541db28577080d6efd5e5":
            res = "inkling2"
        if chkhsh == "9dcf830ee9990cdbf78cc523a5f7bd9ad8f3f9890c2d3581d2785ad10f07049d":
            # ref: https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Base
            res = "mellum2"
        if chkhsh == "ccc2ef013c104be7bae2965776d611e1d7a8a2a9c547dd93a682c9a9fc80352e":
            # ref: https://huggingface.co/openai/gpt-oss-20b
            res = "gpt-4o"
        if chkhsh == "0a766d034107bc736a3f2dc4968fd62e54a3570f1454443e0c5a4cc6bd7941ed":
            # ref: https://huggingface.co/XHToken/Spark-X2.5-1.7B
            res = "spark2_5"
        if chkhsh == "d5420e601e979078c670bc503d9ac411c311fa76b76a76267c31e0d6ba816637":
            # ref: https://huggingface.co/RecursiveSI/flint-preview
            res = "flint"
        if chkhsh == "0e9433cbbb161f89e264eb32e8e64bfe69e834973ffca5d41d3948a604a3e2a3":
            # ref: https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16
            res = "pixtral"
        if chkhsh == "cdf5f35325780597efd76153d4d1c16778f766173908894c04afc20108536267":
            res = "glm4"
        if res is None:
            logger.warning("\n")
            logger.warning("**************************************************************************************")
            logger.warning("** WARNING: The BPE pre-tokenizer was not recognized!")
            logger.warning("**          There are 2 possible reasons for this:")
            logger.warning("**          - the model has not been added to convert_hf_to_gguf_update.py yet")
            logger.warning("**          - the pre-tokenization config has changed upstream")
            logger.warning("**          Check your model files and convert_hf_to_gguf_update.py and update them accordingly.")
            logger.warning("** ref:     https://github.com/ggerganov/llama.cpp/pull/6920")
            logger.warning("**")
            logger.warning(f"** chkhsh:  {chkhsh}")
            logger.warning("**************************************************************************************")
            logger.warning("\n")
            raise NotImplementedError("BPE pre-tokenizer was not recognized - update get_vocab_base_pre()")

        logger.debug(f"tokenizer.ggml.pre: {repr(res)}")
        logger.debug(f"chkhsh: {chkhsh}")

        return res
        # Marker: End get_vocab_base_pre

    def _set_vocab_gpt2(self, dir_model: Path | None = None, vocab_size: int | None = None) -> None:
        dir_model = dir_model or self.dir_model
        tokens, toktypes, tokpre = self.get_vocab_base(dir_model=dir_model, vocab_size=vocab_size)
        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre(tokpre)
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(dir_model, load_merges=True)
        special_vocab.add_to_gguf(self.gguf_writer)

    def _set_vocab_qwen(self, dir_model: Path | None = None, hparams: dict[str, Any] | None = None):
        dir_model = dir_model or self.dir_model
        hparams = hparams or self.hparams
        tokens: list[str] = []
        toktypes: list[int] = []

        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(dir_model, trust_remote_code=True)
        vocab_size = hparams["vocab_size"]
        assert max(tokenizer.get_vocab().values()) < vocab_size

        tokpre = self.get_vocab_base_pre(tokenizer)

        merges = []
        vocab = {}
        mergeable_ranks = tokenizer.mergeable_ranks
        for token, rank in mergeable_ranks.items():
            vocab[QwenModel.token_bytes_to_string(token)] = rank
            if len(token) == 1:
                continue
            merged = QwenModel.bpe(mergeable_ranks, token, max_rank=rank)
            assert len(merged) == 2
            merges.append(' '.join(map(QwenModel.token_bytes_to_string, merged)))

        # for this kind of tokenizer, added_vocab is not a subset of vocab, so they need to be combined
        added_vocab = tokenizer.special_tokens
        reverse_vocab = {id_ : encoded_tok for encoded_tok, id_ in {**vocab, **added_vocab}.items()}

        for i in range(vocab_size):
            if i not in reverse_vocab:
                tokens.append(f"[PAD{i}]")
                toktypes.append(gguf.TokenType.UNUSED)
            elif reverse_vocab[i] in added_vocab:
                tokens.append(reverse_vocab[i])
                toktypes.append(gguf.TokenType.CONTROL)
            else:
                tokens.append(reverse_vocab[i])
                toktypes.append(gguf.TokenType.NORMAL)

        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre(tokpre)
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(dir_model, load_merges=False)
        special_vocab.merges = merges
        # only add special tokens when they were not already loaded from config.json
        if len(special_vocab.special_token_ids) == 0:
            special_vocab._set_special_token("bos", tokenizer.special_tokens["<|endoftext|>"])
            special_vocab._set_special_token("eos", tokenizer.special_tokens["<|endoftext|>"])
        # this one is usually not in config.json anyway
        special_vocab._set_special_token("unk", tokenizer.special_tokens["<|endoftext|>"])
        special_vocab.add_to_gguf(self.gguf_writer)

    def _set_vocab_sentencepiece(self, add_to_gguf=True):
        tokens, scores, toktypes = self._create_vocab_sentencepiece()

        self.gguf_writer.add_tokenizer_model("llama")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)

    def _create_vocab_sentencepiece(self):
        from sentencepiece import SentencePieceProcessor

        tokenizer_path = self.dir_model / 'tokenizer.model'

        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"File not found: {tokenizer_path}")

        tokenizer = SentencePieceProcessor()
        tokenizer.LoadFromFile(str(tokenizer_path))

        vocab_size = self.hparams.get('vocab_size', tokenizer.vocab_size())

        tokens: list[bytes] = [f"[PAD{i}]".encode("utf-8") for i in range(vocab_size)]
        scores: list[float] = [-10000.0] * vocab_size
        toktypes: list[int] = [SentencePieceTokenTypes.UNUSED] * vocab_size

        for token_id in range(tokenizer.vocab_size()):
            piece = tokenizer.IdToPiece(token_id)
            text = piece.encode("utf-8")
            score = tokenizer.GetScore(token_id)

            toktype = SentencePieceTokenTypes.NORMAL
            if tokenizer.IsUnknown(token_id):
                toktype = SentencePieceTokenTypes.UNKNOWN
            elif tokenizer.IsControl(token_id):
                toktype = SentencePieceTokenTypes.CONTROL
            elif tokenizer.IsUnused(token_id):
                toktype = SentencePieceTokenTypes.UNUSED
            elif tokenizer.IsByte(token_id):
                toktype = SentencePieceTokenTypes.BYTE

            tokens[token_id] = text
            scores[token_id] = score
            toktypes[token_id] = toktype

        added_tokens_file = self.dir_model / 'added_tokens.json'
        if added_tokens_file.is_file():
            with open(added_tokens_file, "r", encoding="utf-8") as f:
                added_tokens_json = json.load(f)
                for key in added_tokens_json:
                    token_id = added_tokens_json[key]
                    if token_id >= vocab_size:
                        logger.warning(f'ignore token {token_id}: id is out of range, max={vocab_size - 1}')
                        continue

                    tokens[token_id] = key.encode("utf-8")
                    scores[token_id] = -1000.0
                    toktypes[token_id] = SentencePieceTokenTypes.USER_DEFINED

        tokenizer_config_file = self.dir_model / 'tokenizer_config.json'
        if tokenizer_config_file.is_file():
            with open(tokenizer_config_file, "r", encoding="utf-8") as f:
                tokenizer_config_json = json.load(f)
                added_tokens_decoder = tokenizer_config_json.get("added_tokens_decoder", {})
                for token_id, token_data in added_tokens_decoder.items():
                    token_id = int(token_id)
                    token: str = token_data["content"]
                    if toktypes[token_id] != SentencePieceTokenTypes.UNUSED:
                        if tokens[token_id] != token.encode("utf-8"):
                            logger.warning(f'replacing token {token_id}: {tokens[token_id].decode("utf-8")!r} -> {token!r}')
                    if token_data.get("special") or self.does_token_look_special(token):
                        toktypes[token_id] = SentencePieceTokenTypes.CONTROL
                    else:
                        token = token.replace(b"\xe2\x96\x81".decode("utf-8"), " ")  # pre-normalize user-defined spaces
                        toktypes[token_id] = SentencePieceTokenTypes.USER_DEFINED

                    scores[token_id] = -1000.0
                    tokens[token_id] = token.encode("utf-8")

        if vocab_size > len(tokens):
            pad_count = vocab_size - len(tokens)
            logger.debug(f"Padding vocab with {pad_count} token(s) - [PAD1] through [PAD{pad_count}]")
            for i in range(1, pad_count + 1):
                tokens.append(bytes(f"[PAD{i}]", encoding="utf-8"))
                scores.append(-1000.0)
                toktypes.append(SentencePieceTokenTypes.UNUSED)

        return tokens, scores, toktypes

    def _set_vocab_llama_hf(self):
        vocab = gguf.LlamaHfVocab(self.dir_model)
        tokens = []
        scores = []
        toktypes = []

        for text, score, toktype in vocab.all_tokens():
            tokens.append(text)
            scores.append(score)
            toktypes.append(toktype)

        assert len(tokens) == vocab.vocab_size

        self.gguf_writer.add_tokenizer_model("llama")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)

    def _set_vocab_builtin(self, model_name: Literal["gpt-neox", "llama-spm"], vocab_size: int):
        tokenizer_path = Path(sys.path[0]) / "models" / f"ggml-vocab-{model_name}.gguf"
        logger.warning(f"Using tokenizer from '{os.path.relpath(tokenizer_path, os.getcwd())}'")
        vocab_reader = gguf.GGUFReader(tokenizer_path, "r")

        default_pre = "mpt" if model_name == "gpt-neox" else "default"

        field = vocab_reader.get_field(gguf.Keys.Tokenizer.MODEL)
        assert field  # tokenizer model
        self.gguf_writer.add_tokenizer_model(bytes(field.parts[-1]).decode("utf-8"))

        field = vocab_reader.get_field(gguf.Keys.Tokenizer.PRE)
        self.gguf_writer.add_tokenizer_pre(bytes(field.parts[-1]).decode("utf-8") if field else default_pre)

        field = vocab_reader.get_field(gguf.Keys.Tokenizer.LIST)
        assert field  # token list
        self.gguf_writer.add_token_list([bytes(field.parts[i]) for i in field.data][:vocab_size])

        if model_name == "llama-spm":
            field = vocab_reader.get_field(gguf.Keys.Tokenizer.SCORES)
            assert field  # token scores
            self.gguf_writer.add_token_scores([field.parts[i].tolist()[0] for i in field.data][:vocab_size])

        field = vocab_reader.get_field(gguf.Keys.Tokenizer.TOKEN_TYPE)
        assert field  # token types
        self.gguf_writer.add_token_types([field.parts[i].tolist()[0] for i in field.data][:vocab_size])

        if model_name != "llama-spm":
            field = vocab_reader.get_field(gguf.Keys.Tokenizer.MERGES)
            assert field  # token merges
            self.gguf_writer.add_token_merges([bytes(field.parts[i]) for i in field.data])

        if (field := vocab_reader.get_field(gguf.Keys.Tokenizer.BOS_ID)) is not None:
            self.gguf_writer.add_bos_token_id(field.parts[-1].tolist()[0])
        if (field := vocab_reader.get_field(gguf.Keys.Tokenizer.EOS_ID)) is not None:
            self.gguf_writer.add_eos_token_id(field.parts[-1].tolist()[0])
        if (field := vocab_reader.get_field(gguf.Keys.Tokenizer.UNK_ID)) is not None:
            self.gguf_writer.add_unk_token_id(field.parts[-1].tolist()[0])
        if (field := vocab_reader.get_field(gguf.Keys.Tokenizer.PAD_ID)) is not None:
            self.gguf_writer.add_pad_token_id(field.parts[-1].tolist()[0])
        if (field := vocab_reader.get_field(gguf.Keys.Tokenizer.ADD_BOS)) is not None:
            self.gguf_writer.add_add_bos_token(field.parts[-1].tolist()[0])
        if (field := vocab_reader.get_field(gguf.Keys.Tokenizer.ADD_EOS)) is not None:
            self.gguf_writer.add_add_eos_token(field.parts[-1].tolist()[0])


@Model.register("GPTNeoXForCausalLM")
class GPTNeoXModel(Model):
    model_arch = gguf.MODEL_ARCH.GPTNEOX

    def set_gguf_parameters(self):
        block_count = self.hparams["num_hidden_layers"]

        self.gguf_writer.add_context_length(self.hparams["max_position_embeddings"])
        self.gguf_writer.add_embedding_length(self.hparams["hidden_size"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_feed_forward_length(self.hparams["intermediate_size"])
        self.gguf_writer.add_rope_dimension_count(
            int(self.hparams["rotary_pct"] * (self.hparams["hidden_size"] // self.hparams["num_attention_heads"])),
        )
        self.gguf_writer.add_head_count(self.hparams["num_attention_heads"])
        self.gguf_writer.add_parallel_residual(self.hparams.get("use_parallel_residual", True))
        self.gguf_writer.add_layer_norm_eps(self.hparams["layer_norm_eps"])

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        n_head = self.hparams.get("n_head", self.hparams.get("num_attention_heads"))
        n_embed = self.hparams.get("hidden_size", self.hparams.get("n_embed"))

        tensors: list[tuple[str, Tensor]] = []

        if re.match(r"gpt_neox\.layers\.\d+\.attention\.query_key_value\.weight", name):
            # Map bloom-style qkv_linear to gpt-style qkv_linear
            # bloom: https://github.com/huggingface/transformers/blob/main/src/transformers/models/bloom/modeling_bloom.py#L238-L252  # noqa
            # gpt-2: https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py#L312  # noqa
            qkv_weights = data_torch.reshape((n_head, 3, n_embed // n_head, n_embed))
            data_torch = torch.cat(
                (
                    qkv_weights[:, 0, :, :].reshape((-1, n_embed)),
                    qkv_weights[:, 1, :, :].reshape((-1, n_embed)),
                    qkv_weights[:, 2, :, :].reshape((-1, n_embed)),
                ),
                dim=0,
            )
            logger.info("re-format attention.linear_qkv.weight")
        elif re.match(r"gpt_neox\.layers\.\d+\.attention\.query_key_value\.bias", name):
            qkv_bias = data_torch.reshape((n_head, 3, n_embed // n_head))
            data_torch = torch.cat(
                (
                    qkv_bias[:, 0, :].reshape((n_embed,)),
                    qkv_bias[:, 1, :].reshape((n_embed,)),
                    qkv_bias[:, 2, :].reshape((n_embed,)),
                ),
                dim=0,
            )
            logger.info("re-format attention.linear_qkv.bias")

        tensors.append((self.map_tensor_name(name), data_torch))

        return tensors


@Model.register("BloomForCausalLM")
class BloomModel(Model):
    model_arch = gguf.MODEL_ARCH.BLOOM

    def set_gguf_parameters(self):
        n_embed = self.hparams.get("hidden_size", self.hparams.get("n_embed"))
        n_head = self.hparams.get("n_head", self.hparams.get("num_attention_heads"))
        self.gguf_writer.add_context_length(self.hparams.get("seq_length", n_embed))
        self.gguf_writer.add_embedding_length(n_embed)
        self.gguf_writer.add_feed_forward_length(4 * n_embed)
        self.gguf_writer.add_block_count(self.hparams["n_layer"])
        self.gguf_writer.add_head_count(n_head)
        self.gguf_writer.add_head_count_kv(n_head)
        self.gguf_writer.add_layer_norm_eps(self.hparams["layer_norm_epsilon"])
        self.gguf_writer.add_file_type(self.ftype)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        n_head = self.hparams.get("n_head", self.hparams.get("num_attention_heads"))
        n_embed = self.hparams.get("hidden_size", self.hparams.get("n_embed"))

        name = re.sub(r'transformer\.', '', name)

        tensors: list[tuple[str, Tensor]] = []

        if re.match(r"h\.\d+\.self_attention\.query_key_value\.weight", name):
            # Map bloom-style qkv_linear to gpt-style qkv_linear
            # bloom: https://github.com/huggingface/transformers/blob/main/src/transformers/models/bloom/modeling_bloom.py#L238-L252  # noqa
            # gpt-2: https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py#L312  # noqa
            qkv_weights = data_torch.reshape((n_head, 3, n_embed // n_head, n_embed))
            data_torch = torch.cat(
                (
                    qkv_weights[:, 0, :, :].reshape((-1, n_embed)),
                    qkv_weights[:, 1, :, :].reshape((-1, n_embed)),
                    qkv_weights[:, 2, :, :].reshape((-1, n_embed)),
                ),
                dim=0,
            )
            logger.info("re-format attention.linear_qkv.weight")
        elif re.match(r"h\.\d+\.self_attention\.query_key_value\.bias", name):
            qkv_bias = data_torch.reshape((n_head, 3, n_embed // n_head))
            data_torch = torch.cat(
                (
                    qkv_bias[:, 0, :].reshape((n_embed,)),
                    qkv_bias[:, 1, :].reshape((n_embed,)),
                    qkv_bias[:, 2, :].reshape((n_embed,)),
                ),
                dim=0,
            )
            logger.info("re-format attention.linear_qkv.bias")

        tensors.append((self.map_tensor_name(name), data_torch))

        if name == "word_embeddings.weight":
            assert self.tensor_names is not None

            # TODO: tie them at runtime, don't duplicate in the model file
            if all(s not in self.tensor_names for s in ("lm_head.weight", "output.weight")):
                tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT), data_torch))

        return tensors


@Model.register("MPTForCausalLM")
class MPTModel(Model):
    model_arch = gguf.MODEL_ARCH.MPT

    def set_vocab(self):
        try:
            self._set_vocab_gpt2()
        except Exception:
            # Fallback for SEA-LION model
            self._set_vocab_sentencepiece()
            self.gguf_writer.add_add_bos_token(False)
            self.gguf_writer.add_pad_token_id(3)
            self.gguf_writer.add_eos_token_id(1)
            self.gguf_writer.add_unk_token_id(0)

    def set_gguf_parameters(self):
        block_count = self.hparams["n_layers"]
        self.gguf_writer.add_context_length(self.hparams["max_seq_len"])
        self.gguf_writer.add_embedding_length(self.hparams["d_model"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_feed_forward_length(4 * self.hparams["d_model"])
        self.gguf_writer.add_head_count(self.hparams["n_heads"])
        if kv_n_heads := self.hparams["attn_config"].get("kv_n_heads"):
            self.gguf_writer.add_head_count_kv(kv_n_heads)
        self.gguf_writer.add_layer_norm_eps(1e-5)
        if self.hparams["attn_config"]["clip_qkv"] is not None:
            self.gguf_writer.add_clamp_kqv(self.hparams["attn_config"]["clip_qkv"])
        if self.hparams["attn_config"]["alibi"]:
            self.gguf_writer.add_max_alibi_bias(self.hparams["attn_config"]["alibi_bias_max"])
        else:
            self.gguf_writer.add_max_alibi_bias(0.0)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        if "scales" in name:
            new_name = self.map_tensor_name(name, try_suffixes=(".weight", ".bias", ".scales"))
            new_name = new_name.replace("scales", "act.scales")
        else:
            new_name = self.map_tensor_name(name, try_suffixes=(".weight", ".bias"))

        return [(new_name, data_torch)]


@Model.register("OrionForCausalLM")
class OrionModel(Model):
    model_arch = gguf.MODEL_ARCH.ORION

    def set_vocab(self):
        self._set_vocab_sentencepiece()

    def set_gguf_parameters(self):
        block_count = self.hparams["num_hidden_layers"]
        head_count = self.hparams["num_attention_heads"]
        head_count_kv = self.hparams.get("num_key_value_heads", head_count)

        ctx_length = 0
        if "max_sequence_length" in self.hparams:
            ctx_length = self.hparams["max_sequence_length"]
        elif "max_position_embeddings" in self.hparams:
            ctx_length = self.hparams["max_position_embeddings"]
        elif "model_max_length" in self.hparams:
            ctx_length = self.hparams["model_max_length"]
        else:
            raise ValueError("gguf: can not find ctx length parameter.")

        self.gguf_writer.add_file_type(self.ftype)
        self.gguf_writer.add_tensor_data_layout("Meta AI original pth")
        self.gguf_writer.add_context_length(ctx_length)
        self.gguf_writer.add_embedding_length(self.hparams["hidden_size"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_feed_forward_length(self.hparams["intermediate_size"])
        self.gguf_writer.add_head_count(head_count)
        self.gguf_writer.add_head_count_kv(head_count_kv)
        # note: config provides rms norm but it is actually layer norm
        # ref:  https://huggingface.co/OrionStarAI/Orion-14B-Chat/blob/276a17221ce42beb45f66fac657a41540e71f4f5/modeling_orion.py#L570-L571
        self.gguf_writer.add_layer_norm_eps(self.hparams["rms_norm_eps"])


@Model.register("BaichuanForCausalLM", "BaiChuanForCausalLM")
class BaichuanModel(Model):
    model_arch = gguf.MODEL_ARCH.BAICHUAN

    def set_vocab(self):
        self._set_vocab_sentencepiece()

    def set_gguf_parameters(self):
        block_count = self.hparams["num_hidden_layers"]
        head_count = self.hparams["num_attention_heads"]
        head_count_kv = self.hparams.get("num_key_value_heads", head_count)

        ctx_length = 0
        if "max_sequence_length" in self.hparams:
            ctx_length = self.hparams["max_sequence_length"]
        elif "max_position_embeddings" in self.hparams:
            ctx_length = self.hparams["max_position_embeddings"]
        elif "model_max_length" in self.hparams:
            ctx_length = self.hparams["model_max_length"]
        else:
            raise ValueError("gguf: can not find ctx length parameter.")

        self.gguf_writer.add_tensor_data_layout("Meta AI original pth")
        self.gguf_writer.add_context_length(ctx_length)
        self.gguf_writer.add_embedding_length(self.hparams["hidden_size"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_feed_forward_length(self.hparams["intermediate_size"])
        self.gguf_writer.add_rope_dimension_count(self.hparams["hidden_size"] // self.hparams["num_attention_heads"])
        self.gguf_writer.add_head_count(head_count)
        self.gguf_writer.add_head_count_kv(head_count_kv)
        self.gguf_writer.add_layer_norm_rms_eps(self.hparams["rms_norm_eps"])
        self.gguf_writer.add_file_type(self.ftype)

        if self.hparams.get("rope_scaling") is not None and "factor" in self.hparams["rope_scaling"]:
            if self.hparams["rope_scaling"].get("type") == "linear":
                self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
                self.gguf_writer.add_rope_scaling_factor(self.hparams["rope_scaling"]["factor"])

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        head_count = self.hparams["num_attention_heads"]
        head_count_kv = self.hparams.get("num_key_value_heads", head_count)

        tensors: list[tuple[str, Tensor]] = []

        if bid is not None and name == f"model.layers.{bid}.self_attn.W_pack.weight":
            logger.info(f"Unpacking and permuting layer {bid}")
            tensors = [
                (self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_Q, bid),
                    self._reverse_hf_permute_part(data_torch, 0, head_count, head_count)),
                (self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_K, bid),
                    self._reverse_hf_permute_part(data_torch, 1, head_count, head_count_kv)),
                (self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_V, bid),
                    self._reverse_hf_part(data_torch, 2)),
            ]
        else:
            tensors = [(self.map_tensor_name(name), data_torch)]

        return tensors

    def _reverse_hf_permute(self, weights: Tensor, n_head: int, n_kv_head: int | None = None) -> Tensor:
        if n_kv_head is not None and n_head != n_kv_head:
            n_head //= n_kv_head

        return (
            weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:])
            .swapaxes(1, 2)
            .reshape(weights.shape)
        )

    def _reverse_hf_permute_part(
        self, weights: Tensor, n_part: int, n_head: int, n_head_kv: int | None = None,
    ) -> Tensor:
        r = weights.shape[0] // 3
        return self._reverse_hf_permute(weights[r * n_part:r * n_part + r, ...], n_head, n_head_kv)

    def _reverse_hf_part(self, weights: Tensor, n_part: int) -> Tensor:
        r = weights.shape[0] // 3
        return weights[r * n_part:r * n_part + r, ...]


@Model.register("XverseForCausalLM")
class XverseModel(Model):
    model_arch = gguf.MODEL_ARCH.XVERSE

    def set_vocab(self):
        assert (self.dir_model / "tokenizer.json").is_file()
        dir_model = self.dir_model
        hparams = self.hparams

        tokens: list[bytes] = []
        toktypes: list[int] = []

        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(dir_model)
        vocab_size = hparams.get("vocab_size", len(tokenizer.vocab))
        # Since we are checking the maximum index, we need to ensure it's strictly less than vocab_size,
        # because vocab_size is the count of items, and indexes start at 0.
        max_vocab_index = max(tokenizer.get_vocab().values())
        if max_vocab_index >= vocab_size:
            raise ValueError("Vocabulary size exceeds expected maximum size.")

        reverse_vocab: dict[int, str] = {id_: encoded_tok for encoded_tok, id_ in tokenizer.vocab.items()}
        added_vocab = tokenizer.get_added_vocab()

        for token_id in range(vocab_size):
            token_text = reverse_vocab[token_id].encode('utf-8')
            # replace "\x00" to string with length > 0
            if token_text == b"\x00":
                toktype = gguf.TokenType.BYTE  # special
                token_text = f"<{token_text}>".encode('utf-8')
            elif re.fullmatch(br"<0x[0-9A-Fa-f]{2}>", token_text):
                toktype = gguf.TokenType.BYTE  # special
            elif reverse_vocab[token_id] in added_vocab:
                if tokenizer.added_tokens_decoder[token_id].special:
                    toktype = gguf.TokenType.CONTROL
                else:
                    toktype = gguf.TokenType.USER_DEFINED
            else:
                toktype = gguf.TokenType.NORMAL

            tokens.append(token_text)
            toktypes.append(toktype)

        self.gguf_writer.add_tokenizer_model("llama")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(dir_model, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        block_count = self.hparams["num_hidden_layers"]
        head_count = self.hparams["num_attention_heads"]
        head_count_kv = self.hparams.get("num_key_value_heads", head_count)

        ctx_length = 0
        if "max_sequence_length" in self.hparams:
            ctx_length = self.hparams["max_sequence_length"]
        elif "max_position_embeddings" in self.hparams:
            ctx_length = self.hparams["max_position_embeddings"]
        elif "model_max_length" in self.hparams:
            ctx_length = self.hparams["model_max_length"]
        else:
            raise ValueError("gguf: can not find ctx length parameter.")

        self.gguf_writer.add_tensor_data_layout("Meta AI original pth")
        self.gguf_writer.add_context_length(ctx_length)
        self.gguf_writer.add_embedding_length(self.hparams["hidden_size"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_feed_forward_length(self.hparams["intermediate_size"])
        self.gguf_writer.add_rope_dimension_count(self.hparams["hidden_size"] // self.hparams["num_attention_heads"])
        self.gguf_writer.add_head_count(head_count)
        self.gguf_writer.add_head_count_kv(head_count_kv)
        self.gguf_writer.add_layer_norm_rms_eps(self.hparams["rms_norm_eps"])
        self.gguf_writer.add_file_type(self.ftype)

        if self.hparams.get("rope_scaling") is not None and "factor" in self.hparams["rope_scaling"]:
            if self.hparams["rope_scaling"].get("type") == "linear":
                self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
                self.gguf_writer.add_rope_scaling_factor(self.hparams["rope_scaling"]["factor"])

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        head_count = self.hparams["num_attention_heads"]
        head_count_kv = self.hparams.get("num_key_value_heads", head_count)

        # HF models permute some of the tensors, so we need to undo that
        if name.endswith("q_proj.weight"):
            data_torch = self._reverse_hf_permute(data_torch, head_count, head_count)
        if name.endswith("k_proj.weight"):
            data_torch = self._reverse_hf_permute(data_torch, head_count, head_count_kv)

        return [(self.map_tensor_name(name), data_torch)]

    def _reverse_hf_permute(self, weights: Tensor, n_head: int, n_kv_head: int | None = None) -> Tensor:
        if n_kv_head is not None and n_head != n_kv_head:
            n_head //= n_kv_head

        return (
            weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:])
            .swapaxes(1, 2)
            .reshape(weights.shape)
        )


@Model.register("FalconForCausalLM", "RWForCausalLM")
class FalconModel(Model):
    model_arch = gguf.MODEL_ARCH.FALCON

    def set_gguf_parameters(self):
        block_count = self.hparams.get("num_hidden_layers")
        if block_count is None:
            block_count = self.hparams["n_layer"]  # old name

        n_head = self.hparams.get("num_attention_heads")
        if n_head is None:
            n_head = self.hparams["n_head"]  # old name

        n_head_kv = self.hparams.get("num_kv_heads")
        if n_head_kv is None:
            n_head_kv = self.hparams.get("n_head_kv", 1)  # old name

        self.gguf_writer.add_context_length(2048)  # not in config.json
        self.gguf_writer.add_tensor_data_layout("jploski")  # qkv tensor transform
        self.gguf_writer.add_embedding_length(self.hparams["hidden_size"])
        self.gguf_writer.add_feed_forward_length(4 * self.hparams["hidden_size"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_head_count(n_head)
        self.gguf_writer.add_head_count_kv(n_head_kv)
        self.gguf_writer.add_layer_norm_eps(self.hparams["layer_norm_epsilon"])
        self.gguf_writer.add_file_type(self.ftype)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        # QKV tensor transform
        # The original query_key_value tensor contains n_head_kv "kv groups",
        # each consisting of n_head/n_head_kv query weights followed by one key
        # and one value weight (shared by all query heads in the kv group).
        # This layout makes it a big pain to work with in GGML.
        # So we rearrange them here,, so that we have n_head query weights
        # followed by n_head_kv key weights followed by n_head_kv value weights,
        # in contiguous fashion.
        # ref: https://github.com/jploski/ggml/blob/falcon40b/examples/falcon/convert-hf-to-ggml.py

        if "query_key_value" in name:
            n_head = self.find_hparam(["num_attention_heads", "n_head"])
            n_head_kv = self.find_hparam(["num_kv_heads", "n_head_kv"], optional=True) or 1
            head_dim = self.hparams["hidden_size"] // n_head

            qkv = data_torch.view(n_head_kv, n_head // n_head_kv + 2, head_dim, head_dim * n_head)
            q = qkv[:, :-2].reshape(n_head * head_dim, head_dim * n_head)
            k = qkv[:, [-2]].reshape(n_head_kv * head_dim, head_dim * n_head)
            v = qkv[:, [-1]].reshape(n_head_kv * head_dim, head_dim * n_head)
            data_torch = torch.cat((q, k, v)).reshape_as(data_torch)

        return [(self.map_tensor_name(name), data_torch)]


@Model.register("GPTBigCodeForCausalLM")
class StarCoderModel(Model):
    model_arch = gguf.MODEL_ARCH.STARCODER

    def set_gguf_parameters(self):
        block_count = self.hparams["n_layer"]

        self.gguf_writer.add_context_length(self.hparams["n_positions"])
        self.gguf_writer.add_embedding_length(self.hparams["n_embd"])
        self.gguf_writer.add_feed_forward_length(4 * self.hparams["n_embd"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_head_count(self.hparams["n_head"])
        self.gguf_writer.add_head_count_kv(1)
        self.gguf_writer.add_layer_norm_eps(self.hparams["layer_norm_epsilon"])
        self.gguf_writer.add_file_type(self.ftype)


@Model.register("GPTRefactForCausalLM")
class RefactModel(Model):
    model_arch = gguf.MODEL_ARCH.REFACT

    def set_vocab(self):
        super().set_vocab()

        # TODO: how to determine special FIM tokens automatically?
        special_vocab = gguf.SpecialVocab(self.dir_model, load_merges=False,
                                          special_token_types = ['prefix', 'suffix', 'middle', 'eot'])
        special_vocab._set_special_token("prefix", 1)
        special_vocab._set_special_token("suffix", 3)
        special_vocab._set_special_token("middle", 2)
        special_vocab.chat_template = None  # do not add it twice
        special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        hidden_dim = self.hparams["n_embd"]
        inner_dim = 4 * hidden_dim
        hidden_dim = int(2 * inner_dim / 3)
        multiple_of = 256
        ff_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        block_count = self.hparams["n_layer"]

        # refact uses Alibi. So this is from config.json which might be used by training.
        self.gguf_writer.add_context_length(self.hparams["n_positions"])
        self.gguf_writer.add_embedding_length(self.hparams["n_embd"])

        self.gguf_writer.add_feed_forward_length(ff_dim)
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_head_count(self.hparams["n_head"])
        self.gguf_writer.add_head_count_kv(1)
        self.gguf_writer.add_layer_norm_rms_eps(self.hparams["layer_norm_epsilon"])
        self.gguf_writer.add_file_type(self.ftype)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        hidden_dim = self.hparams["n_embd"]
        inner_dim = 4 * hidden_dim
        hidden_dim = int(2 * inner_dim / 3)
        multiple_of = 256
        ff_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        n_head = self.hparams["n_head"]
        n_head_kv = 1
        head_dim = self.hparams["n_embd"] // n_head

        tensors: list[tuple[str, Tensor]] = []

        if bid is not None:
            if name == f"transformer.h.{bid}.attn.kv.weight":
                tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_K, bid), data_torch[:n_head_kv * head_dim]))
                tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_V, bid), data_torch[n_head_kv * head_dim:]))
            elif name == f"transformer.h.{bid}.attn.q.weight":
                tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_Q, bid), data_torch))
            elif name == f"transformer.h.{bid}.mlp.gate_up_proj.weight":
                tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE, bid), data_torch[:ff_dim]))
                tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_UP, bid), data_torch[ff_dim:]))

        if len(tensors) == 0:
            tensors.append((self.map_tensor_name(name), data_torch))

        return tensors


@Model.register("StableLmForCausalLM", "StableLMEpochForCausalLM", "LlavaStableLMEpochForCausalLM")
class StableLMModel(Model):
    model_arch = gguf.MODEL_ARCH.STABLELM

    def set_vocab(self):
        if (self.dir_model / "tokenizer.json").is_file():
            self._set_vocab_gpt2()
        else:
            # StableLM 2 1.6B used to have a vocab in a similar format to Qwen's vocab
            self._set_vocab_qwen()

    def set_gguf_parameters(self):
        hparams = self.hparams
        block_count = hparams["num_hidden_layers"]

        self.gguf_writer.add_context_length(hparams["max_position_embeddings"])
        self.gguf_writer.add_embedding_length(hparams["hidden_size"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_feed_forward_length(hparams["intermediate_size"])
        rotary_factor = self.find_hparam(["partial_rotary_factor", "rope_pct"])
        self.gguf_writer.add_rope_dimension_count(int(rotary_factor * (hparams["hidden_size"] // hparams["num_attention_heads"])))
        self.gguf_writer.add_head_count(hparams["num_attention_heads"])
        self.gguf_writer.add_head_count_kv(hparams["num_key_value_heads"])
        self.gguf_writer.add_parallel_residual(hparams["use_parallel_residual"] if "use_parallel_residual" in hparams else True)
        self.gguf_writer.add_layer_norm_eps(self.find_hparam(["layer_norm_eps", "norm_eps"]))
        self.gguf_writer.add_file_type(self.ftype)

    _q_norms: list[dict[str, Tensor]] | None = None
    _k_norms: list[dict[str, Tensor]] | None = None

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        n_head = self.hparams["num_attention_heads"]
        n_kv_head = self.hparams["num_key_value_heads"]

        if name.find("q_layernorm.norms") != -1:
            assert bid is not None

            if self._q_norms is None:
                self._q_norms = [{} for _ in range(self.block_count)]

            self._q_norms[bid][name] = data_torch

            if len(self._q_norms[bid]) >= n_head:
                return self._stack_qk_norm(bid, n_head, self._q_norms[bid], "q_layernorm")
            else:
                return []

        if name.find("k_layernorm.norms") != -1:
            assert bid is not None

            if self._k_norms is None:
                self._k_norms = [{} for _ in range(self.block_count)]

            self._k_norms[bid][name] = data_torch

            if len(self._k_norms[bid]) >= n_kv_head:
                return self._stack_qk_norm(bid, n_kv_head, self._k_norms[bid], "k_layernorm")
            else:
                return []

        return [(self.map_tensor_name(name), data_torch)]

    def _stack_qk_norm(self, bid: int, n_head: int, norms: dict[str, Tensor], layer_name: str = "q_layernorm"):
        datas: list[Tensor] = []
        # extract the norms in order
        for xid in range(n_head):
            ename = f"model.layers.{bid}.self_attn.{layer_name}.norms.{xid}.weight"
            datas.append(norms[ename])
            del norms[ename]
        data_torch = torch.stack(datas, dim=0)

        merged_name = f"model.layers.{bid}.self_attn.{layer_name}.weight"
        new_name = self.map_tensor_name(merged_name)

        return [(new_name, data_torch)]

    def prepare_tensors(self):
        super().prepare_tensors()

        if self._q_norms is not None or self._k_norms is not None:
            # flatten two `list[dict[str, Tensor]]` into a single `list[str]`
            norms = (
                [k for d in self._q_norms for k in d.keys()] if self._q_norms is not None else []
            ) + (
                [k for d in self._k_norms for k in d.keys()] if self._k_norms is not None else []
            )
            if len(norms) > 0:
                raise ValueError(f"Unprocessed norms: {norms}")


@Model.register("LlamaForCausalLM", "MistralForCausalLM", "MixtralForCausalLM")
class LlamaModel(Model):
    model_arch = gguf.MODEL_ARCH.LLAMA

    def set_vocab(self):
        try:
            self._set_vocab_sentencepiece()
        except FileNotFoundError:
            try:
                self._set_vocab_llama_hf()
            except (FileNotFoundError, TypeError):
                # Llama 3
                self._set_vocab_gpt2()

        # Apply to CodeLlama only (and ignore for Llama 3 with a vocab size of 128256)
        if self.hparams.get("vocab_size", 32000) == 32016:
            special_vocab = gguf.SpecialVocab(
                self.dir_model, load_merges=False,
                special_token_types = ['prefix', 'suffix', 'middle', 'eot']
            )
            special_vocab._set_special_token("prefix", 32007)
            special_vocab._set_special_token("suffix", 32008)
            special_vocab._set_special_token("middle", 32009)
            special_vocab._set_special_token("eot",    32010)
            special_vocab.add_to_gguf(self.gguf_writer)

        # Apply to Seed-Coder only (and ignore otherwise)
        if self.hparams.get("vocab_size", 32000) == 155136:
            special_vocab = gguf.SpecialVocab(
                self.dir_model, load_merges=False,
                special_token_types = ['prefix', 'suffix', 'middle', 'eot']
            )
            special_vocab._set_special_token("prefix", 124)
            special_vocab._set_special_token("suffix", 125)
            special_vocab._set_special_token("middle", 126)
            special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        # MoE-only keys (absent from dense configs).
        has_dense_prefix = "prefix_dense_intermediate_size" in self.hparams
        saved_intermediate_size = self.hparams.get("intermediate_size")
        saved_num_experts_per_tok = self.hparams.pop("num_experts_per_tok", None)
        if has_dense_prefix:
            self.hparams["intermediate_size"] = self.hparams["prefix_dense_intermediate_size"]
        super().set_gguf_parameters()
        if saved_intermediate_size is not None:
            self.hparams["intermediate_size"] = saved_intermediate_size
        if saved_num_experts_per_tok is not None:
            self.hparams["num_experts_per_tok"] = saved_num_experts_per_tok
        hparams = self.hparams
        self.gguf_writer.add_vocab_size(hparams["vocab_size"])

        if "head_dim" in hparams:
            rope_dim = hparams["head_dim"]
        else:
            rope_dim = hparams["hidden_size"] // hparams["num_attention_heads"]
        self.gguf_writer.add_rope_dimension_count(rope_dim)

        if self.hparams.get("rope_scaling") is not None and "factor" in self.hparams["rope_scaling"]:
            if self.hparams["rope_scaling"].get("type") == "linear":
                self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
                self.gguf_writer.add_rope_scaling_factor(self.hparams["rope_scaling"]["factor"])

        tokenizer_config_file = self.dir_model / 'tokenizer_config.json'
        if tokenizer_config_file.is_file():
            with open(tokenizer_config_file, "r", encoding="utf-8") as f:
                tokenizer_config_json = json.load(f)
                if "add_prefix_space" in tokenizer_config_json:
                    self.gguf_writer.add_add_space_prefix(tokenizer_config_json["add_prefix_space"])

        # Apply to granite small models only
        if self.hparams.get("vocab_size", 32000) == 49152:
            self.gguf_writer.add_add_bos_token(False)

    @staticmethod
    def permute(weights: Tensor, n_head: int, n_head_kv: int | None):
        if n_head_kv is not None and n_head != n_head_kv:
            n_head = n_head_kv
        return (weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:])
                .swapaxes(1, 2)
                .reshape(weights.shape))

    _experts: list[dict[str, Tensor]] | None = None

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        n_head = self.hparams["num_attention_heads"]
        n_kv_head = self.hparams.get("num_key_value_heads")

        if name.endswith(("q_proj.weight", "q_proj.bias")):
            data_torch = LlamaModel.permute(data_torch, n_head, n_head)
        if name.endswith(("k_proj.weight", "k_proj.bias")):
            data_torch = LlamaModel.permute(data_torch, n_head, n_kv_head)

        # process the experts separately
        if name.find("block_sparse_moe.experts") != -1:
            n_experts = self.hparams["num_local_experts"]

            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch

            if len(self._experts[bid]) >= n_experts * 3:
                tensors: list[tuple[str, Tensor]] = []

                # merge the experts into a single 3d tensor
                for wid in ["w1", "w2", "w3"]:
                    datas: list[Tensor] = []

                    for xid in range(n_experts):
                        ename = f"model.layers.{bid}.block_sparse_moe.experts.{xid}.{wid}.weight"
                        datas.append(self._experts[bid][ename])
                        del self._experts[bid][ename]

                    data_torch = FP8Tensor.stack(datas)

                    merged_name = f"layers.{bid}.feed_forward.experts.{wid}.weight"

                    new_name = self.map_tensor_name(merged_name)

                    tensors.append((new_name, data_torch))
                return tensors
            else:
                return []

        return [(self.map_tensor_name(name), data_torch)]

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        if rope_scaling := self.find_hparam(["rope_scaling"], optional=True):
            if rope_scaling.get("rope_type", '').lower() == "llama3":
                base = self.hparams.get("rope_theta", 10000.0)
                dim = self.hparams["hidden_size"] // self.hparams["num_attention_heads"]
                freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))

                factor = rope_scaling.get("factor", 8.0)
                low_freq_factor = rope_scaling.get("low_freq_factor", 1.0)
                high_freq_factor = rope_scaling.get("high_freq_factor", 4.0)
                old_context_len = self.hparams.get("original_max_position_embeddings", 8192)

                low_freq_wavelen = old_context_len / low_freq_factor
                high_freq_wavelen = old_context_len / high_freq_factor
                assert low_freq_wavelen != high_freq_wavelen

                rope_factors = []
                for freq in freqs:
                    wavelen = 2 * math.pi / freq
                    if wavelen < high_freq_wavelen:
                        rope_factors.append(1)
                    elif wavelen > low_freq_wavelen:
                        rope_factors.append(factor)
                    else:
                        smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
                        rope_factors.append(1 / ((1 - smooth) / factor + smooth))

                yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FREQS), torch.tensor(rope_factors, dtype=torch.float32))

    def prepare_tensors(self):
        super().prepare_tensors()

        if self._experts is not None:
            # flatten `list[dict[str, Tensor]]` into `list[str]`
            experts = [k for d in self._experts for k in d.keys()]
            if len(experts) > 0:
                raise ValueError(f"Unprocessed experts: {experts}")


@Model.register("NanbeigeForCausalLM")
class NanbeigeModel(LlamaModel):
    # Looped transformer: n_layer physical layers repeated num_loops times.
    model_arch = gguf.MODEL_ARCH.NANBEIGE

    def set_gguf_parameters(self):
        super().set_gguf_parameters()

        hparams = self.hparams
        for key in ("loop_share_kv", "enable_double_loop_split", "enable_depth_attention"):
            if hparams.get(key, False):
                raise NotImplementedError(f"Nanbeige models with '{key}=True' are not supported yet")

        n_loops = int(hparams.get("num_loops", 1) or 1)
        if n_loops < 1:
            n_loops = 1
        self.gguf_writer.add_num_loops(n_loops)
        self.gguf_writer.add_skip_loop_final_norm(bool(hparams.get("skip_loop_final_norm", False)))


@Model.register("DeciLMForCausalLM")
class DeciModel(Model):
    model_arch = gguf.MODEL_ARCH.DECI

    @staticmethod
    def _ffn_mult_to_intermediate_size(ffn_mult: float, n_embd: int) -> int:
        # DeciLM-specific code
        intermediate_size = int(2 * ffn_mult * n_embd / 3)
        return DeciModel._find_multiple(intermediate_size, 256)

    @staticmethod
    def _find_multiple(n: int, k: int) -> int:
        # DeciLM-specific code
        if n % k == 0:
            return n
        return n + k - (n % k)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if "block_configs" in self.hparams: # Llama-3_1-Nemotron-51B
            _block_configs: list[dict[str,Any]] = self.hparams["block_configs"]
            assert self.block_count == len(_block_configs)
            self._num_kv_heads = list()
            self._num_heads = list()
            _ffn_multipliers = list()
            # ***linear attention layer***
            # if n_heads_in_group is None and replace_with_linear is True
            # then _num_kv_heads[il] is 0 and _num_heads[il] is num_attention_heads
            # ***attention-free layer***
            # if n_heads_in_group is None and replace_with_linear is False
            # then _num_kv_heads[il] is 0 and _num_heads[il] is 0
            # ***normal attention-layer***
            # if n_heads_in_group is not None, then
            # _num_kv_heads[il] is num_attention_head // n_heads_in_group and
            # _num_heads[il] is num_attention_head
            # ***dummy layer*** for nemotron 253B
            # if n_heads_in_group is None and ffn_mult is None
            # then _num_kv_heads[il] is 0 and _num_heads[il] is 0 and _ffn_dims is 0
            for il in range(len(_block_configs)):
                if _block_configs[il]["attention"]["n_heads_in_group"] is None:
                    if _block_configs[il]["attention"]["replace_with_linear"] is True:
                        self._num_kv_heads.append(0)
                        self._num_heads.append(self.hparams["num_attention_heads"])
                    else:
                        self._num_kv_heads.append(0)
                        self._num_heads.append(0)
                else:
                    self._num_kv_heads.append(self.hparams["num_attention_heads"] // _block_configs[il]["attention"]["n_heads_in_group"])
                    self._num_heads.append(self.hparams["num_attention_heads"])
                if _block_configs[il]["ffn"]["ffn_mult"] is None: # dummy layer
                    _ffn_multipliers.append(0.0)
                else:
                    _ffn_multipliers.append(_block_configs[il]["ffn"]["ffn_mult"])
            assert self.block_count == len(self._num_kv_heads)
            assert self.block_count == len(self._num_heads)
            assert self.block_count == len(_ffn_multipliers)
            assert isinstance(self._num_kv_heads, list) and isinstance(self._num_kv_heads[0], int)
            assert isinstance(self._num_heads, list) and isinstance(self._num_heads[0], int)
            assert isinstance(_ffn_multipliers, list) and isinstance(_ffn_multipliers[0], float)
            self._ffn_dims: list[int] = [
                DeciModel._ffn_mult_to_intermediate_size(multiplier, self.hparams["hidden_size"])
                for multiplier in _ffn_multipliers
            ]

    def set_vocab(self):
        # Please change tokenizer_config.json of Llama-3_1-Nemotron-51B's
        # eos_token from '|eot_id|' to '|end_of_text|'
        if self.hparams.get("vocab_size", 128256) == 128256:
            tokens, toktypes, tokpre = self.get_vocab_base()
            self.gguf_writer.add_tokenizer_model("gpt2")
            self.gguf_writer.add_tokenizer_pre(tokpre)
            self.gguf_writer.add_token_list(tokens)
            self.gguf_writer.add_token_types(toktypes)

            special_vocab = gguf.SpecialVocab(self.dir_model, load_merges=True)
            special_vocab.add_to_gguf(self.gguf_writer)
        else:
            # DeciLM-7B
            self._set_vocab_llama_hf()

    def set_gguf_parameters(self):
        if "block_configs" in self.hparams: # Llama-3_1-Nemotron-51B
            assert self.block_count == len(self._num_kv_heads)
            assert self.block_count == len(self._num_heads)
            assert self.block_count == len(self._ffn_dims)
            if (rope_theta := self.hparams.get("rope_theta")) is not None:
                self.gguf_writer.add_rope_freq_base(rope_theta)
            self.gguf_writer.add_head_count_kv(self._num_kv_heads)
            self.gguf_writer.add_head_count(self._num_heads)
            self.gguf_writer.add_feed_forward_length(self._ffn_dims)
            self.gguf_writer.add_block_count(self.block_count)
            self.gguf_writer.add_context_length(self.hparams["max_position_embeddings"])
            self.gguf_writer.add_embedding_length(self.hparams["hidden_size"])
            self.gguf_writer.add_layer_norm_rms_eps(self.hparams["rms_norm_eps"])
            self.gguf_writer.add_key_length(self.hparams["hidden_size"] // self.hparams["num_attention_heads"])
            self.gguf_writer.add_value_length(self.hparams["hidden_size"] // self.hparams["num_attention_heads"])
            self.gguf_writer.add_file_type(self.ftype)
        else: # DeciLM-7B
            super().set_gguf_parameters()
            if "num_key_value_heads_per_layer" in self.hparams: # DeciLM-7B
                self._num_kv_heads: list[int] = self.hparams["num_key_value_heads_per_layer"]
                assert self.block_count == len(self._num_kv_heads)
                self.gguf_writer.add_head_count_kv(self._num_kv_heads)
        hparams = self.hparams
        self.gguf_writer.add_vocab_size(hparams["vocab_size"])

        if "head_dim" in hparams:
            rope_dim = hparams["head_dim"]
        else:
            rope_dim = hparams["hidden_size"] // hparams["num_attention_heads"]
        self.gguf_writer.add_rope_dimension_count(rope_dim)

        if self.hparams.get("rope_scaling") is not None and "factor" in self.hparams["rope_scaling"]:
            if self.hparams["rope_scaling"].get("type") == "linear":
                self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
                self.gguf_writer.add_rope_scaling_factor(self.hparams["rope_scaling"]["factor"])

    @staticmethod
    def permute(weights: Tensor, n_head: int, n_head_kv: int | None):
        if n_head_kv is not None and n_head != n_head_kv:
            n_head = n_head_kv
        return (weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:])
                .swapaxes(1, 2)
                .reshape(weights.shape))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        n_head = self.hparams["num_attention_heads"]
        if bid is not None:
            if "num_key_value_heads_per_layer" in self.hparams:
                n_kv_head = self.hparams["num_key_value_heads_per_layer"][bid]
            elif "block_configs" in self.hparams:
                n_kv_head = self._num_kv_heads[bid]
                n_head = self._num_heads[bid]
            else:
                n_kv_head = self.hparams.get("num_key_value_heads")
        else:
            n_kv_head = self.hparams.get("num_key_value_heads")

        if name.endswith(("q_proj.weight", "q_proj.bias")):
            data_torch = DeciModel.permute(data_torch, n_head, n_head)
        if name.endswith(("k_proj.weight", "k_proj.bias")):
            data_torch = DeciModel.permute(data_torch, n_head, n_kv_head)
        return [(self.map_tensor_name(name), data_torch)]

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        if rope_scaling := self.find_hparam(["rope_scaling"], optional=True):
            if rope_scaling.get("rope_type", '').lower() == "llama3":
                base = self.hparams.get("rope_theta", 10000.0)
                dim = self.hparams.get("head_dim", self.hparams["hidden_size"] // self.hparams["num_attention_heads"])
                freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))

                factor = rope_scaling.get("factor", 8.0)
                low_freq_factor = rope_scaling.get("low_freq_factor", 1.0)
                high_freq_factor = rope_scaling.get("high_freq_factor", 4.0)
                old_context_len = self.hparams.get("original_max_position_embeddings", 8192)

                low_freq_wavelen = old_context_len / low_freq_factor
                high_freq_wavelen = old_context_len / high_freq_factor
                assert low_freq_wavelen != high_freq_wavelen

                rope_factors = []
                for freq in freqs:
                    wavelen = 2 * math.pi / freq
                    if wavelen < high_freq_wavelen:
                        rope_factors.append(1)
                    elif wavelen > low_freq_wavelen:
                        rope_factors.append(factor)
                    else:
                        smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
                        rope_factors.append(1 / ((1 - smooth) / factor + smooth))

                yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FREQS), torch.tensor(rope_factors, dtype=torch.float32))

    def prepare_tensors(self):
        super().prepare_tensors()


@Model.register("BitnetForCausalLM")
@Model.register("BitNetForCausalLM")
class BitnetModel(Model):
    model_arch = gguf.MODEL_ARCH.BITNET

    def set_vocab(self):
        self._set_vocab_sentencepiece()

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
        self.gguf_writer.add_rope_scaling_factor(1.0)

    def weight_quant(self, weight):
        dtype = weight.dtype
        weight = weight.float()
        s = 1 / weight.abs().mean().clamp(min=1e-5)
        weight = (weight * s).round().clamp(-1, 1) / s
        scale = weight.abs().max().unsqueeze(0)
        weight = torch.where(weight.abs().less(1e-6), 0, weight).type(dtype)
        weight = torch.sign(weight).type(dtype)
        return weight.type(dtype), scale.type(torch.float32)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # transform weight into 1/0/-1 (in fp32)
        if name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight",
                          "down_proj.weight", "up_proj.weight", "gate_proj.weight",
                          "o_proj.weight")):
            weight_torch, scale_torch = self.weight_quant(data_torch)

        tensors: list[tuple[str, Tensor]] = []

        if name.endswith("q_proj.weight"):
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_Q, bid), weight_torch))
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_Q, bid, suffix=".scale"), scale_torch))
        elif name.endswith("k_proj.weight"):
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_K, bid), weight_torch))
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_K, bid, suffix=".scale"), scale_torch))
        elif name.endswith("v_proj.weight"):
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_V, bid), weight_torch))
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_V, bid, suffix=".scale"), scale_torch))
        elif name.endswith("o_proj.weight"):
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_OUT, bid), weight_torch))
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_OUT, bid, suffix=".scale"), scale_torch))
        elif name.endswith("up_proj.weight"):
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_UP, bid), weight_torch))
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_UP, bid, suffix=".scale"), scale_torch))
        elif name.endswith("down_proj.weight"):
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_DOWN, bid), weight_torch))
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_DOWN, bid, suffix=".scale"), scale_torch))
        elif name.endswith("gate_proj.weight"):
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE, bid), weight_torch))
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE, bid, suffix=".scale"), scale_torch))

        if len(tensors) == 0:
            tensors.append((self.map_tensor_name(name), data_torch))

        return tensors


@Model.register("GrokForCausalLM", "Grok1ForCausalLM")
class GrokModel(Model):
    model_arch = gguf.MODEL_ARCH.GROK

    def set_vocab(self):
        if (self.dir_model / 'tokenizer.model').is_file():
            self._set_vocab_sentencepiece()
            return

        if not (self.dir_model / 'tokenizer.json').is_file() or not (self.dir_model / 'chat_template.jinja').is_file():
            logger.error('Error: Missing vocab and chat template, download files from https://huggingface.co/alvarobartt/grok-2-tokenizer')
            sys.exit(1)

        self._set_vocab_gpt2()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()

        self.gguf_writer.add_attn_logit_softcapping(self.hparams.get("attn_logit_softcapping", 30.0))
        self.gguf_writer.add_router_logit_softcapping(self.hparams.get("router_logit_softcapping", 30.0))
        if (final_logit_softcap := self.hparams.get("final_logit_softcapping")):
            self.gguf_writer.add_final_logit_softcapping(final_logit_softcap)

        if (rope_dim := self.hparams.get("head_dim")) is None:
            rope_dim = self.hparams["hidden_size"] // self.hparams["num_attention_heads"]

        if (moe_intermediate_size := self.hparams.get("moe_intermediate_size")) is not None:
            self.gguf_writer.add_expert_feed_forward_length(moe_intermediate_size)

        # Treat "original" as "yarn", seems to have been a mistake
        if self.hparams.get("rope_type") in ("yarn", "original"):
            self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.YARN)
            self.gguf_writer.add_rope_scaling_factor(self.hparams["scaling_factor"])
            self.gguf_writer.add_rope_scaling_orig_ctx_len(self.hparams["original_max_position_embeddings"])
            self.gguf_writer.add_rope_scaling_yarn_ext_factor(self.hparams["extrapolation_factor"])
            self.gguf_writer.add_rope_scaling_yarn_attn_factor(self.hparams["attn_factor"])
            self.gguf_writer.add_rope_scaling_yarn_beta_fast(self.hparams["beta_fast"])
            self.gguf_writer.add_rope_scaling_yarn_beta_slow(self.hparams["beta_slow"])

        if temp_len := self.hparams.get("attn_temperature_len"):
            self.gguf_writer.add_attn_temperature_length(temp_len)

        self.gguf_writer.add_attn_output_scale(self.hparams.get("attn_output_multiplier", rope_dim**-0.5))
        self.gguf_writer.add_embedding_scale(self.hparams["embedding_multiplier_scale"])
        self.gguf_writer.add_logit_scale(self.hparams["output_multiplier_scale"])

    _experts: list[dict[str, list[Tensor]]] | None = None
    _cur_expert = ""

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        tensors: list[tuple[str, Tensor]] = []
        is_expert = ".moe." in name or ".block_sparse_moe.experts." in name

        if not is_expert:
            tensors.append((self.map_tensor_name(name), data_torch))

        # process the experts separately
        if is_expert or self._cur_expert:
            n_experts = self.hparams["num_local_experts"]

            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            # concatenate split tensors
            if name in self._experts[bid]:
                self._cur_expert = name
                self._experts[bid][name].append(data_torch)
                return []
            elif is_expert:
                self._cur_expert = name
                self._experts[bid][name] = [data_torch]
                return []
            else:
                self._cur_expert = ""

            for bid in range(self.block_count):
                if len(self._experts[bid]) >= n_experts * 3:
                    # merge the experts into a single 3d tensor
                    for wid in [("linear", "w1", 0), ("linear_1", "w2", 1), ("linear_v", "w3", 0)]:
                        datas: list[Tensor] = []

                        for xid in range(n_experts):
                            ename = f"transformer.decoder_layer.{bid}.moe.{xid}.{wid[0]}.weight"
                            if ename not in self._experts[bid]:
                                ename = f"model.layers.{bid}.block_sparse_moe.experts.{xid}.{wid[1]}.weight"
                            tensor_list = self._experts[bid][ename]
                            datas.append(torch.cat(tensor_list, dim=wid[2]) if len(tensor_list) > 1 else tensor_list[0])
                            del self._experts[bid][ename]

                        data_torch = torch.stack(datas, dim=0)

                        merged_name = f"transformer.decoder_layer.{bid}.moe.{wid[0]}.weight"

                        new_name = self.map_tensor_name(merged_name)

                        yield (new_name, data_torch)

        yield from tensors


@Model.register("DbrxForCausalLM")
class DbrxModel(Model):
    model_arch = gguf.MODEL_ARCH.DBRX

    def set_gguf_parameters(self):
        ffn_config = self.hparams["ffn_config"]
        attn_config = self.hparams["attn_config"]
        self.gguf_writer.add_block_count(self.hparams["n_layers"])

        self.gguf_writer.add_context_length(self.hparams["max_seq_len"])
        self.gguf_writer.add_embedding_length(self.hparams["d_model"])
        self.gguf_writer.add_feed_forward_length(ffn_config["ffn_hidden_size"])

        self.gguf_writer.add_head_count(self.hparams["n_heads"])
        self.gguf_writer.add_head_count_kv(attn_config["kv_n_heads"])

        self.gguf_writer.add_rope_freq_base(attn_config["rope_theta"])

        self.gguf_writer.add_clamp_kqv(attn_config["clip_qkv"])

        self.gguf_writer.add_expert_count(ffn_config["moe_num_experts"])
        self.gguf_writer.add_expert_used_count(ffn_config["moe_top_k"])

        self.gguf_writer.add_layer_norm_eps(1e-5)

        self.gguf_writer.add_file_type(self.ftype)
        logger.info(f"gguf: file type = {self.ftype}")

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        n_expert = self.hparams["ffn_config"]["moe_num_experts"]
        n_ff = self.hparams["ffn_config"]["ffn_hidden_size"]
        n_embd = self.hparams["d_model"]

        # Specific behavior for experts tensors: suffix .weight, view as 3D and transpose
        # original implementation expects (n_expert, n_ff, n_embd) for all experts weights
        # But llama.cpp moe graph works differently
        # AND the dimensions in ggml are typically in the reverse order of the pytorch dimensions
        # so (n_expert, n_ff, n_embd) in pytorch is {n_embd, n_ff, n_expert} in ggml_tensor
        exp_tensor_names = {"ffn.experts.mlp.w1": None,       # LLM_TENSOR_FFN_GATE_EXPS ggml_tensor->ne{n_embd, n_ff,   n_expert}
                            "ffn.experts.mlp.w2": (0, 2, 1),  # LLM_TENSOR_FFN_DOWN_EXPS ggml_tensor->ne{n_ff,   n_embd, n_expert}
                            "ffn.experts.mlp.v1": None}       # LLM_TENSOR_FFN_UP_EXPS   ggml_tensor->ne{n_embd, n_ff,   n_expert}
        experts = False

        for exp_tensor_name in exp_tensor_names.keys():
            if name.find(exp_tensor_name) != -1 and name.find(".weight") == -1:
                experts = True
                data_torch = data_torch.view(n_expert, n_ff, n_embd)
                if (permute_tensor := exp_tensor_names[exp_tensor_name]) is not None:
                    data_torch = data_torch.permute(*permute_tensor)
                break

        # map tensor names
        # In MoE models the ffn tensors are typically most of the model weights,
        # and need to be quantizable. Quantize expects tensor names to be suffixed by .weight.
        # Every other model has the weight names ending in .weight,
        # let's assume that is the convention which is not the case for dbrx:
        # https://huggingface.co/databricks/dbrx-instruct/blob/main/model.safetensors.index.json#L15
        new_name = self.map_tensor_name(name if not experts else name + ".weight", try_suffixes=(".weight",))

        return [(new_name, data_torch)]

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        del name, new_name, bid  # unused

        return n_dims > 1


@Model.register("MiniCPMForCausalLM")
class MiniCPMModel(Model):
    model_arch = gguf.MODEL_ARCH.MINICPM

    def set_gguf_parameters(self):
        block_count = self.hparams["num_hidden_layers"]
        self.gguf_writer.add_context_length(self.hparams["max_position_embeddings"])
        self.gguf_writer.add_embedding_length(self.hparams["hidden_size"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_feed_forward_length(self.hparams["intermediate_size"])
        self.gguf_writer.add_rope_dimension_count(self.hparams["hidden_size"] // self.hparams["num_attention_heads"])
        self.gguf_writer.add_head_count(self.hparams["num_attention_heads"])
        self.gguf_writer.add_head_count_kv(self.hparams["num_key_value_heads"])
        self.gguf_writer.add_layer_norm_rms_eps(self.hparams["rms_norm_eps"])
        self.gguf_writer.add_file_type(self.ftype)

    def set_vocab(self):
        self._set_vocab_llama_hf()

    def _reverse_hf_permute(self, weights: Tensor, n_head: int, n_kv_head: int | None = None) -> Tensor:
        if n_kv_head is not None and n_head != n_kv_head:
            n_head //= n_kv_head

        return (
            weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:])
            .swapaxes(1, 2)
            .reshape(weights.shape)
        )

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        n_head = self.hparams["num_attention_heads"]
        n_kv_head = self.hparams.get("num_key_value_heads")

        # HF models permute some of the tensors, so we need to undo that
        if name.endswith(("q_proj.weight")):
            data_torch = self._reverse_hf_permute(data_torch, n_head, n_head)
        if name.endswith(("k_proj.weight")):
            data_torch = self._reverse_hf_permute(data_torch, n_head, n_kv_head)

        return [(self.map_tensor_name(name), data_torch)]


@Model.register("MiniCPM5MoEForCausalLM")
class MiniCPM5MoEModel(Model):
    model_arch = gguf.MODEL_ARCH.MINICPM5_MOE

    # merge experts into the grouped 3d layout
    _experts: list[dict[str, Tensor]] | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.hparams.get("use_gated_attention", False):
            raise ValueError("MiniCPM5 MoE requires gated attention")

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_vocab_size(self.hparams["vocab_size"])
        head_dim = self.hparams.get("head_dim", self.hparams["hidden_size"] // self.hparams["num_attention_heads"])
        self.gguf_writer.add_rope_dimension_count(head_dim)
        self.gguf_writer.add_expert_count(self.hparams["n_routed_experts"])
        self.gguf_writer.add_expert_feed_forward_length(self.hparams["moe_intermediate_size"])
        self.gguf_writer.add_expert_shared_count(self.hparams["n_shared_experts"])
        self.gguf_writer.add_leading_dense_block_count(self.hparams["first_k_dense_replace"])
        self.gguf_writer.add_expert_weights_norm(self.hparams.get("norm_topk_prob", True))
        self.gguf_writer.add_expert_weights_scale(self.hparams["routed_scaling_factor"])

    def set_vocab(self):
        self._set_vocab_gpt2()

    def get_vocab_base_pre(self, tokenizer) -> str:
        del tokenizer  # unused
        return "minicpm5"

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.endswith("self_attn.q_proj.weight"):
            n_head = self.hparams["num_attention_heads"]
            head_dim = self.hparams.get("head_dim", self.hparams["hidden_size"] // n_head)
            # split per-head Q and gate
            query, gate = data_torch.reshape(n_head, 2 * head_dim, -1).chunk(2, dim=1)
            query = query.reshape(n_head * head_dim, -1)
            gate = gate.reshape(n_head * head_dim, -1)
            return [
                (self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_Q,    bid), query),
                (self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_GATE, bid), gate),
            ]

        if ".mlp.experts." in name:
            n_experts = self.hparams["n_routed_experts"]
            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch
            if len(self._experts[bid]) >= n_experts * 3:
                tensors: list[tuple[str, Tensor]] = []
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    datas = [
                        self._experts[bid].pop(f"model.layers.{bid}.mlp.experts.{eid}.{projection}.weight")
                        for eid in range(n_experts)
                    ]
                    merged_name = f"model.layers.{bid}.mlp.experts.{projection}.weight"
                    tensors.append((self.map_tensor_name(merged_name), torch.stack(datas, dim=0)))
                return tensors
            return []

        return [(self.map_tensor_name(name), data_torch)]

    def prepare_tensors(self):
        super().prepare_tensors()

        if self._experts is not None:
            experts = [k for d in self._experts for k in d.keys()]
            if len(experts) > 0:
                raise ValueError(f"Unprocessed experts: {experts}")


@Model.register("QWenLMHeadModel")
class QwenModel(Model):
    model_arch = gguf.MODEL_ARCH.QWEN

    @staticmethod
    def token_bytes_to_string(b):
        from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
        byte_encoder = bytes_to_unicode()
        return ''.join([byte_encoder[ord(char)] for char in b.decode('latin-1')])

    @staticmethod
    def bpe(mergeable_ranks: dict[bytes, int], token: bytes, max_rank: int | None = None) -> list[bytes]:
        parts = [bytes([b]) for b in token]
        while True:
            min_idx = None
            min_rank = None
            for i, pair in enumerate(zip(parts[:-1], parts[1:])):
                rank = mergeable_ranks.get(pair[0] + pair[1])
                if rank is not None and (min_rank is None or rank < min_rank):
                    min_idx = i
                    min_rank = rank
            if min_rank is None or (max_rank is not None and min_rank >= max_rank):
                break
            assert min_idx is not None
            parts = parts[:min_idx] + [parts[min_idx] + parts[min_idx + 1]] + parts[min_idx + 2:]
        return parts

    def set_vocab(self):
        self._set_vocab_qwen()

    def set_gguf_parameters(self):
        self.gguf_writer.add_context_length(self.hparams["max_position_embeddings"])
        self.gguf_writer.add_block_count(self.hparams["num_hidden_layers"])
        self.gguf_writer.add_embedding_length(self.hparams["hidden_size"])
        self.gguf_writer.add_feed_forward_length(self.hparams["intermediate_size"])
        self.gguf_writer.add_rope_freq_base(self.hparams["rotary_emb_base"])
        self.gguf_writer.add_rope_dimension_count(self.hparams["hidden_size"] // self.hparams["num_attention_heads"])
        self.gguf_writer.add_head_count(self.hparams["num_attention_heads"])
        self.gguf_writer.add_layer_norm_rms_eps(self.hparams["layer_norm_epsilon"])
        self.gguf_writer.add_file_type(self.ftype)


@Model.register("Qwen2ForCausalLM")
class Qwen2Model(Model):
    model_arch = gguf.MODEL_ARCH.QWEN2

    def set_vocab(self):
        try:
            self._set_vocab_sentencepiece()
        except FileNotFoundError:
            self._set_vocab_gpt2()


@Model.register("Qwen2MoeForCausalLM")
class Qwen2MoeModel(Model):
    model_arch = gguf.MODEL_ARCH.QWEN2MOE

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        if (n_experts := self.hparams.get("num_experts")) is not None:
            self.gguf_writer.add_expert_count(n_experts)
        if (moe_intermediate_size := self.hparams.get("moe_intermediate_size")) is not None:
            self.gguf_writer.add_expert_feed_forward_length(moe_intermediate_size)
            logger.info(f"gguf: expert feed forward length = {moe_intermediate_size}")
        if (shared_expert_intermediate_size := self.hparams.get('shared_expert_intermediate_size')) is not None:
            self.gguf_writer.add_expert_shared_feed_forward_length(shared_expert_intermediate_size)
            logger.info(f"gguf: expert shared feed forward length = {shared_expert_intermediate_size}")

    _experts: list[dict[str, Tensor]] | None = None

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # process the experts separately
        if name.find("experts") != -1:
            n_experts = self.hparams["num_experts"]
            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch

            if len(self._experts[bid]) >= n_experts * 3:
                tensors: list[tuple[str, Tensor]] = []

                # merge the experts into a single 3d tensor
                for w_name in ["down_proj", "gate_proj", "up_proj"]:
                    datas: list[Tensor] = []

                    for xid in range(n_experts):
                        ename = f"model.layers.{bid}.mlp.experts.{xid}.{w_name}.weight"
                        datas.append(self._experts[bid][ename])
                        del self._experts[bid][ename]

                    data_torch = FP8Tensor.stack(datas)

                    merged_name = f"model.layers.{bid}.mlp.experts.{w_name}.weight"

                    new_name = self.map_tensor_name(merged_name)

                    tensors.append((new_name, data_torch))
                return tensors
            else:
                return []

        return [(self.map_tensor_name(name), data_torch)]

    def prepare_tensors(self):
        super().prepare_tensors()

        if self._experts is not None:
            # flatten `list[dict[str, Tensor]]` into `list[str]`
            experts = [k for d in self._experts for k in d.keys()]
            if len(experts) > 0:
                raise ValueError(f"Unprocessed experts: {experts}")


@Model.register("Qwen3ForCausalLM")
class Qwen3Model(Qwen2Model):
    model_arch = gguf.MODEL_ARCH.QWEN3


@Model.register("Qwen3MoeForCausalLM")
class Qwen3MoeModel(Qwen2MoeModel):
    model_arch = gguf.MODEL_ARCH.QWEN3MOE


class ModelOptModel(Model):
    model_arch = gguf.MODEL_ARCH.QWEN35
    supports_mtp_export = True

    load_hparams = staticmethod(Model.load_text_hparams)

    def __init__(self, *args, **kwargs):
        self.model_tensors = {}
        self._source_tensor_names = {}
        self._prec_a4 = {}
        self._fp8_block_weights = set()
        super().__init__(*args, **kwargs)
        if not self.model_tensors:
            self._index_modelopt_tensors()
        self.rope_parameters = self.hparams.get("rope_parameters", self.hparams.get("rope_scaling")) or {}
        self.block_count += self.hparams.get("mtp_num_hidden_layers", 0)
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)
        self._modelopt_experts = {}
        quant = self.hparams.get("quantization_config") or {}
        path = self.dir_model / "hf_quant_config.json"
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                quant = {**quant, **json.load(f).get("quantization", {})}
        self._nvfp4_global_algo = quant.get("quant_algo")
        self._nvfp4_layer_algo = {k: v.get("quant_algo") for k, v in quant.get("quantized_layers", {}).items()}
        self._is_nvfp4 = str(self._nvfp4_global_algo).endswith("NVFP4") or any(
            str(v).endswith("NVFP4") for v in self._nvfp4_layer_algo.values())

    def _filter_modelopt_name(self, name):
        if name.startswith(("model.visual.", "visual.")):
            return None
        name = name.replace("model.language_model.", "model.").removeprefix("language_model.")
        if name.startswith("model.mtp."):
            name = name.removeprefix("model.")
        if name.startswith("mtp."):
            remapper = {"fc": "eh_proj", "pre_fc_norm_embedding": "enorm", "pre_fc_norm_hidden": "hnorm",
                        "norm": "shared_head.norm", "fc_embedding": "nextn_fc_embedding",
                        "fc_hidden": "nextn_fc_hidden", "hyper_connection_mixer": "nextn_hc_head"}
            parts = name.split(".", 3)
            n = self.hparams["num_hidden_layers"]
            if parts[1] == "layers":
                return f"model.layers.{n + int(parts[2])}.{parts[3]}"
            return f"model.layers.{n}.{remapper[parts[1]]}.{name.split('.', 2)[2]}"
        if self.mtp_only and not name.startswith(("model.embed_tokens.", "model.norm.", "lm_head.")):
            return None
        return name

    def _index_modelopt_tensors(self):
        from safetensors import safe_open
        parts = list(self.part_names)
        sidecar = "mtp.safetensors"
        if (self.hparams.get("mtp_num_hidden_layers", 0) and sidecar not in parts
                and (self.dir_model / sidecar).is_file()):
            logger.info(f"gguf: loading the MTP sidecar {sidecar}")
            parts.append(sidecar)
        for part in parts:
            with safe_open(self.dir_model / part, framework="pt", device="cpu") as f:
                for source in f.keys():
                    name = self._filter_modelopt_name(source)
                    if name is not None:
                        data = f.get_slice(source)
                        self.model_tensors[name] = lambda data=data: LazyTorchTensor.from_safetensors_slice(data)
                        self._source_tensor_names[name] = source

    def get_tensors(self):
        if not self.model_tensors:
            self._index_modelopt_tensors()
        for name, gen in self.model_tensors.items():
            yield name, gen()

    @staticmethod
    def _nvfp4_pack(weight, scale, scale2, big_endian=False):
        out_features = weight.shape[0]
        n_blocks = scale.shape[1]
        w = weight.reshape(out_features, n_blocks, 8)
        vals = torch.stack([w & 0x0F, w >> 4], dim=-1).reshape(out_features, n_blocks, 16)
        d_ue = scale.view(torch.uint8).numpy().reshape(out_features, n_blocks) & 0x7F
        qs = (vals[:, :, :8] | (vals[:, :, 8:] << 4)).to(torch.uint8).numpy()
        n_super = n_blocks // 4
        rows = np.empty((out_features, n_super * 36 + 4), dtype=np.uint8)
        rows[:, :4] = scale2.float().reshape(1).numpy().astype('>f4' if big_endian else '<f4').view(np.uint8)
        payload = rows[:, 4:].reshape(out_features, n_super, 36)
        payload[:, :, :4] = d_ue.reshape(out_features, n_super, 4)
        payload[:, :, 4:] = qs.reshape(out_features, n_super, 32)
        return rows

    def _pack_nvfp4(self, name, weight, scale, scale2):
        shape = (weight.shape[0], weight.shape[1] // 32 * 36 + 4)
        def pack(w, s, s2):
            w, s = self._transform_nvfp4_weight(name, w, s)
            return self._nvfp4_pack(w, s, s2, self.is_big_endian)
        return gguf.LazyNumpyTensor(meta=gguf.LazyNumpyTensor.meta_with_dtype_and_shape(np.uint8, shape),
                                   args=(weight, scale, scale2), func=pack)

    _mtp_fc_halves = (".nextn_fc_embedding.weight", ".nextn_fc_hidden.weight")

    def _write_fp8_projection(self, name, weight, scale):
        bid = next((int(p) for p in name.split('.') if p.isdecimal()), None)
        data = weight.view(torch.uint8)
        if self._expert_part(name)[0]:
            data = self._convert_fp8(name, weight, scale, None, transforms_done=True)
        for new_name, data in self.modify_tensors(data, name, bid):
            packed = data if isinstance(data, FP8Tensor) else self._convert_fp8(
                new_name, data.view(torch.float8_e4m3fn), scale, None, transforms_done=True)
            self.gguf_writer.add_tensor(new_name, packed.numpy(self.is_big_endian), raw_dtype=packed.qtype)
            self._fp8_types.add(packed.qtype)

    def _write_fp8_ple(self, shards, scale):
        if len(shards) != self.hparams["split_ngram_parts"]:
            raise ValueError(f"Got {len(shards)} PLE shards, expected {self.hparams['split_ngram_parts']}")
        shapes = [self.model_tensors[name]().shape for name in shards]
        self._ple_row_dim = shapes[0][-1]
        shape = (sum(shape[0] for shape in shapes), self._ple_row_dim)
        scale = LazyTorchTensor.to_eager(scale()) if scale else None
        if self.fp8_dequant or scale is None:
            factor = 1 if scale is None else scale.float()
            chunks = [lambda gen=self.model_tensors[name]: (LazyTorchTensor.to_eager(gen()).float() * factor).numpy()
                      for name in shards]
            qtype = gguf.GGMLQuantizationType[self.ftype.name.partition("_")[2]]
            data = gguf.LazyChunkedTensor(chunks, shape, np.float32).quantize(qtype)
        else:
            def pack(gen):
                tensor = self._convert_fp8("per_layer_token_embd.weight", LazyTorchTensor.to_eager(gen()), scale,
                                           None, transforms_done=True)
                return tensor.numpy(self.is_big_endian)
            chunks = [lambda gen=self.model_tensors[name]: pack(gen) for name in shards]
            qtype = gguf.GGMLQuantizationType.F8_E4M3_KS
            data = gguf.LazyChunkedTensor(chunks, gguf.quant_shape_to_byte_shape(shape, qtype), np.uint8)
            self._fp8_types.add(qtype)
        self.gguf_writer.add_tensor("per_layer_token_embd.weight", data, raw_dtype=qtype)

    def _convert_fp8_mtp(self, name, weight, scale):
        return self._convert_fp8(name, weight, scale, (128, 128), transforms_done=True)

    def _tag_prec_a4(self, name, new_name):
        algo = self._nvfp4_global_algo
        source = self._source_tensor_names[name]
        while source:
            source = source.rpartition('.')[0]
            if source in self._nvfp4_layer_algo:
                algo = self._nvfp4_layer_algo[source]
                break
        if algo == "W4A16_NVFP4":
            self._prec_a4[new_name] = False

    def prepare_tensors(self):
        if type(self).get_tensors is not ModelOptModel.get_tensors:
            return super().prepare_tensors()
        consumed = set()
        expert_parts = {}
        ple_shards = []
        for name, gen in list(self.model_tensors.items()):
            if ".ngram_embedding.shard_" in name:
                ple_shards.append(name)
                continue
            if not name.endswith(".weight"):
                continue
            base = name.removesuffix(".weight")
            scale_name = base + ".weight_scale"
            inv_name = base + ".weight_scale_inv"
            weight = gen()
            if inv_name in self.model_tensors:
                self._fp8_block_weights.add(name)
                scale = self.model_tensors[inv_name]
                self.model_tensors[name] = lambda name=name, gen=gen, scale=scale: self._convert_fp8_mtp(name, gen(), scale())
                consumed.add(inv_name)
                continue
            if scale_name not in self.model_tensors:
                continue
            scale = self.model_tensors[scale_name]()
            if weight.dtype == torch.float8_e4m3fn:
                if math.prod(scale.shape) != 1:
                    raise ValueError(f"Expected per-tensor FP8 scale for {name}: {tuple(scale.shape)}")
                if self.fp8_dequant or name.endswith(self._mtp_fc_halves):
                    self.model_tensors[name] = lambda gen=gen, scale=scale: gen().float() * scale.float()
                    consumed.update((scale_name, base + ".input_scale"))
                    continue
                self._write_fp8_projection(name, weight, scale)
                input_scale = self.model_tensors.get(base + ".input_scale")
                if input_scale is not None and not self._expert_part(name)[0] and math.prod(input_scale().shape) == 1:
                    self.gguf_writer.add_tensor(self.map_tensor_name(name).removesuffix(".weight") + ".input_scale",
                                                input_scale().float().reshape(-1).numpy())
            elif self._is_nvfp4:
                if weight.ndim != 2 or scale.shape != (weight.shape[0], weight.shape[1] // 8):
                    raise ValueError(f"NVFP4 weight {name!r} has incompatible shapes: {list(weight.shape)}, {list(scale.shape)}")
                scale2 = self.model_tensors.get(base + ".weight_scale_2", lambda: torch.tensor(1.0))()
                input_scale = self.model_tensors.get(base + ".input_scale", lambda: torch.tensor(1.0))()
                raw = self._pack_nvfp4(name, weight, scale, scale2)
                merged_name, expert = self._expert_part(name)
                if merged_name:
                    parts = expert_parts.setdefault(merged_name, {})
                    parts[expert] = (lambda name=name, gen=gen, sgen=self.model_tensors[scale_name], scale2=scale2:
                                     self._pack_nvfp4(name, gen(), sgen(), scale2), input_scale)
                    self._tag_prec_a4(name, self.map_tensor_name(merged_name))
                    if len(parts) != self.hparams["num_experts"]:
                        consumed.update((name, scale_name, base + ".weight_scale_2", base + ".input_scale"))
                        continue
                    chunks = [lambda pack=parts[i][0]: gguf.LazyNumpyTensor.to_eager(pack())
                              for i in range(self.hparams["num_experts"])]
                    raw = gguf.LazyChunkedTensor(chunks, (len(chunks), *raw.shape), np.uint8)
                    input_scale = torch.cat([parts[i][1].float().reshape(-1) for i in range(self.hparams["num_experts"])])
                    del expert_parts[merged_name]
                    new_name = self.map_tensor_name(merged_name)
                else:
                    new_name = self.map_tensor_name(name)
                    self._tag_prec_a4(name, new_name)
                self.gguf_writer.add_tensor(new_name, raw, raw_dtype=gguf.GGMLQuantizationType.NVFP4_KS)
                self.gguf_writer.add_tensor(new_name.removesuffix(".weight") + ".input_scale", input_scale.float().reshape(-1).numpy())
            else:
                raise ValueError(f"Unsupported ModelOpt weight {name}: {weight.dtype}")
            consumed.update((name, scale_name, base + ".weight_scale_2", base + ".input_scale"))
        if expert_parts:
            raise ValueError(f"Incomplete NVFP4 expert groups: {list(expert_parts)}")
        if ple_shards:
            ple_shards.sort(key=lambda n: int(n.rpartition('.shard_')[2].split('.')[0]))
            scale_name = ple_shards[0].split('.shard_')[0] + '.weight_scale'
            self._write_fp8_ple(ple_shards, self.model_tensors.get(scale_name))
            consumed.update(ple_shards)
            consumed.add(scale_name)
        for name in list(self.model_tensors):
            if name in consumed or name.endswith(".input_scale"):
                del self.model_tensors[name]
        super().prepare_tensors()
        if self._modelopt_experts:
            raise ValueError(f"Incomplete expert groups: {list(self._modelopt_experts)}")

    @staticmethod
    def _expert_part(name):
        m = re.search(r'\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$', name)
        return (name[:m.start()] + f".experts.{m[2]}.weight", int(m[1])) if m else (None, None)

    def modify_tensors(self, data_torch, name, bid):
        merged_name, expert = self._expert_part(name)
        if merged_name:
            parts = self._modelopt_experts.setdefault(merged_name, {})
            parts[expert] = data_torch
            n_experts = self.hparams["num_experts"]
            if len(parts) == n_experts:
                yield self.map_tensor_name(merged_name), FP8Tensor.stack([parts[i] for i in range(n_experts)])
                del self._modelopt_experts[merged_name]
            return
        yield self.map_tensor_name(name), data_torch

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if name in self._fp8_block_weights and not self.fp8_dequant:
            return gguf.GGMLQuantizationType.BF16
        if self.match_model_tensor_name(new_name, gguf.MODEL_TENSOR.SSM_CONV1D, bid):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def set_vocab(self):
        super().set_vocab()
        with (self.dir_model / "tokenizer.json").open(encoding="utf-8") as f:
            tokenizer = json.load(f)
        normalizer = tokenizer.get("normalizer") or {}
        if normalizer.get("type") == "NFC":
            self.gguf_writer.add_bool("tokenizer.ggml.normalizer.nfc", True)
        processor = tokenizer.get("post_processor") or {}
        for part in processor.get("processors", [processor]):
            if part.get("type") == "ByteLevel":
                self.gguf_writer.add_add_bos_token(False)
                self.gguf_writer.add_add_eos_token(False)
        with (self.dir_model / "tokenizer_config.json").open(encoding="utf-8") as f:
            config = json.load(f)
        if isinstance(config.get("clean_up_tokenization_spaces"), bool):
            self.gguf_writer.add_bool("tokenizer.ggml.clean_spaces", config["clean_up_tokenization_spaces"])
        if self.hparams.get("bos_token_id") is not None:
            self.gguf_writer.add_bos_token_id(self.hparams["bos_token_id"])

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hp = self.hparams
        if "num_experts" in hp:
            self.gguf_writer.add_expert_count(hp["num_experts"])
            self.gguf_writer.add_expert_feed_forward_length(hp["moe_intermediate_size"])
            self.gguf_writer.add_expert_shared_feed_forward_length(hp["shared_expert_intermediate_size"])
        if self.block_count > hp["num_hidden_layers"]:
            self.gguf_writer.add_nextn_predict_layers(self.block_count - hp["num_hidden_layers"])
        rope = self.rope_parameters
        self.gguf_writer.add_rope_freq_base(rope.get("rope_theta", hp.get("rope_theta", 10000.0)))
        self.gguf_writer.add_rope_dimension_sections((rope.get("mrope_section", [11, 11, 10]) + [0] * 4)[:4])

    def prepare_metadata(self, vocab_only):
        if self._is_nvfp4:
            self.ftype = gguf.LlamaFileType.MOSTLY_NVFP4_KS
            if self._fp8_types:
                self._add_fp8_activations()
            self._fp8_types.clear()
        super().prepare_metadata(vocab_only)
        generation = self.dir_model / "generation_config.json"
        if generation.is_file():
            with generation.open(encoding="utf-8") as f:
                config = json.load(f)
            for source, target in (("top_k", "top_k"), ("top_p", "top_p"), ("temperature", "temp")):
                if source in config:
                    if source == "top_k":
                        self.gguf_writer.add_uint32("general.sampling." + target, config[source])
                    else:
                        self.gguf_writer.add_float32("general.sampling." + target, config[source])
        if self._prec_a4:
            names = sorted(self._prec_a4)
            self.gguf_writer.add_tensor_extra_prec_a4(names, [self._prec_a4[n] for n in names])


class Qwen3NextModel(ModelOptModel):
    model_arch = gguf.MODEL_ARCH.QWEN35

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_ssm_conv_kernel(self.hparams["linear_conv_kernel_dim"])
        self.gguf_writer.add_ssm_state_size(self.hparams["linear_key_head_dim"])
        self.gguf_writer.add_ssm_group_count(self.hparams["linear_num_key_heads"])
        self.gguf_writer.add_ssm_time_step_rank(self.hparams["linear_num_value_heads"])
        self.gguf_writer.add_ssm_inner_size(self.hparams["linear_value_head_dim"] * self.hparams["linear_num_value_heads"])
        if (layer_types := self.hparams.get("layer_types")) is not None:
            n_layer = self.hparams["num_hidden_layers"]
            if len(layer_types) != n_layer:
                raise ValueError(f"layer_types has {len(layer_types)} entries, expected num_hidden_layers ({n_layer})")
            recurrent = [t == "linear_attention" for t in layer_types]
            recurrent += [False] * (self.block_count - n_layer)
            self.gguf_writer.add_recurrent_layers(recurrent)
        self.gguf_writer.add_full_attention_interval(self.hparams.get("full_attention_interval", 4))
        if (rope_dim := self.hparams.get("head_dim")) is None:
            rope_dim = self.hparams["hidden_size"] // self.hparams["num_attention_heads"]
        self.gguf_writer.add_rope_dimension_count(int(rope_dim * self.rope_parameters.get("partial_rotary_factor", 0.25)))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.endswith(".A_log"):
            data_torch = -torch.exp(data_torch)
        elif name.endswith(".dt_bias"):
            name = name.rpartition(".dt_bias")[0] + ".dt_proj.bias"
        elif "conv1d" in name:
            data_torch = data_torch.squeeze()
        elif name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight"):
            data_torch = data_torch + 1

        yield from super().modify_tensors(data_torch, name, bid)

class _LinearAttentionVReorderBase(Qwen3NextModel):
    model_arch = gguf.MODEL_ARCH.QWEN35

    @staticmethod
    def _reorder_v_heads(tensor: Tensor, dim: int, num_k_heads: int, num_v_per_k: int, head_dim: int) -> Tensor:
        shape = list(tensor.shape)
        if dim < 0:
            dim += len(shape)

        if hasattr(tensor, 'get_lora_A_B'):
            n = shape[dim]
            idx = torch.arange(n).reshape(num_k_heads, num_v_per_k, head_dim)
            idx = idx.permute(1, 0, 2).contiguous().reshape(n)
            lora_A, lora_B = tensor.get_lora_A_B()
            if dim == len(shape) - 1:
                return type(tensor)(lora_A[:, idx], lora_B)
            elif dim == 0:
                return type(tensor)(lora_A, lora_B[idx])
            else:
                raise NotImplementedError(f"_reorder_v_heads on dim={dim} not supported for LoRA tensors")

        new_shape = shape[:dim] + [num_k_heads, num_v_per_k, head_dim] + shape[dim + 1:]
        tensor = tensor.reshape(*new_shape)
        perm = list(range(len(new_shape)))
        perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
        return tensor.permute(*perm).contiguous().reshape(*shape)

    def _transform_nvfp4_weight(self, name: str, weight: Tensor, scale: Tensor) -> tuple[Tensor, Tensor]:
        if not name.endswith((
            ".linear_attn.in_proj_qkv.weight",
            ".linear_attn.in_proj_z.weight",
            ".linear_attn.in_proj_a.weight",
            ".linear_attn.in_proj_b.weight",
            ".linear_attn.out_proj.weight",
        )):
            return weight, scale

        num_k_heads = self.hparams["linear_num_key_heads"]
        num_v_heads = self.hparams["linear_num_value_heads"]
        head_k_dim = self.hparams["linear_key_head_dim"]
        head_v_dim = self.hparams["linear_value_head_dim"]
        num_v_per_k = num_v_heads // num_k_heads

        def reorder(tensor: Tensor, dim: int, head_dim: int) -> Tensor:
            return self._reorder_v_heads(tensor, dim, num_k_heads, num_v_per_k, head_dim)

        if name.endswith(".linear_attn.in_proj_qkv.weight"):
            qk_dim = 2 * head_k_dim * num_k_heads
            return (torch.cat([weight[:qk_dim], reorder(weight[qk_dim:], 0, head_v_dim)], dim=0),
                    torch.cat([scale[:qk_dim], reorder(scale[qk_dim:], 0, head_v_dim)], dim=0))
        if name.endswith(".linear_attn.in_proj_z.weight"):
            return reorder(weight, 0, head_v_dim), reorder(scale, 0, head_v_dim)
        if name.endswith(".linear_attn.out_proj.weight"):
            groups = weight.reshape(*weight.shape[:-1], -1, 8)
            return reorder(groups, -2, head_v_dim // 16).reshape(weight.shape), reorder(scale, -1, head_v_dim // 16)
        return reorder(weight, 0, 1), reorder(scale, 0, 1)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        num_k_heads = self.hparams.get("linear_num_key_heads", 0)
        num_v_heads = self.hparams.get("linear_num_value_heads", 0)

        if num_k_heads > 0 and num_v_heads > 0 and num_k_heads != num_v_heads and "linear_attn." in name:
            head_k_dim = self.hparams["linear_key_head_dim"]
            head_v_dim = self.hparams["linear_value_head_dim"]
            num_v_per_k = num_v_heads // num_k_heads

            if ".in_proj_qkv." in name:

                q_dim = head_k_dim * num_k_heads
                k_dim = head_k_dim * num_k_heads
                q = data_torch[:q_dim]
                k = data_torch[q_dim:q_dim + k_dim]
                v = data_torch[q_dim + k_dim:]
                v = self._reorder_v_heads(v, 0, num_k_heads, num_v_per_k, head_v_dim)
                data_torch = torch.cat([q, k, v], dim=0)

            elif ".in_proj_z." in name:

                data_torch = self._reorder_v_heads(data_torch, 0, num_k_heads, num_v_per_k, head_v_dim)

            elif ".in_proj_b." in name or ".in_proj_a." in name:

                data_torch = self._reorder_v_heads(data_torch, 0, num_k_heads, num_v_per_k, 1)

            elif ".A_log" in name or ".dt_bias" in name or ".dt_proj" in name:

                if data_torch.ndim == 1:
                    data_torch = self._reorder_v_heads(
                        data_torch.unsqueeze(-1), 0, num_k_heads, num_v_per_k, 1
                    ).squeeze(-1)
                else:
                    data_torch = self._reorder_v_heads(data_torch, -1, num_k_heads, num_v_per_k, 1)

            elif ".conv1d" in name:

                data = data_torch.squeeze()
                qk_channels = head_k_dim * num_k_heads * 2
                qk_part = data[:qk_channels]
                v_part = data[qk_channels:]
                v_part = self._reorder_v_heads(v_part, 0, num_k_heads, num_v_per_k, head_v_dim)
                data_torch = torch.cat([qk_part, v_part], dim=0)

            elif ".out_proj." in name:
                data_torch = self._reorder_v_heads(data_torch, 1, num_k_heads, num_v_per_k, head_v_dim)

        yield from super().modify_tensors(data_torch, name, bid)


@Model.register("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM", "Qwen3_5TextModel")
class Qwen3_5TextModel(_LinearAttentionVReorderBase):
    model_arch = gguf.MODEL_ARCH.QWEN35


@Model.register("SenseNovaLoopForConditionalGeneration", "SenseNovaLoopModel", "Qwen3_5LoopForConditionalGeneration")
class SenseNovaLoopModel(Qwen3_5TextModel):
    model_arch = gguf.MODEL_ARCH.SENSENOVA_LOOP

    @staticmethod
    def load_hparams(dir_model):
        hparams = Model.load_text_hparams(dir_model)
        for key, value in (hparams.get("rope_parameters") or {}).items():
            hparams.setdefault(key, value)
        return hparams

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hparams = self.hparams
        loop = hparams.get("loop_settings")
        mhc  = hparams.get("mhc")
        if not isinstance(loop, dict) or not isinstance(mhc, dict):
            raise ValueError("SenseNova-Loop: loop_settings and mhc are required")

        start, end = int(loop["start"]), int(loop["end"])
        count = int(loop["eval_count"])
        n_layer = int(hparams["num_hidden_layers"])
        if loop.get("use_gate", False):
            raise ValueError("SenseNova-Loop: loop gate is not supported")
        if loop.get("counts") != [count] or not 0 <= start < end <= n_layer:
            raise ValueError("SenseNova-Loop: unsupported loop schedule")
        if n_layer + (end - start) * (count - 1) > 512:
            raise ValueError("SenseNova-Loop: execution plan exceeds the layer limit")
        mhc_start, mhc_end = int(mhc["start"]), int(mhc["end"])
        if not 0 <= mhc_start < mhc_end <= n_layer:
            raise ValueError("SenseNova-Loop: invalid mHC range")
        if not (mhc_end <= start or (mhc_start >= start and mhc_end <= end) or mhc_start >= end):
            raise ValueError("SenseNova-Loop: mHC range crosses a loop boundary")
        if not 2 <= int(mhc["streams"]) <= 8 or int(mhc["iterations"]) < 1:
            raise ValueError("SenseNova-Loop: invalid mHC streams or iterations")
        if mhc.get("fixed_identity"):
            raise ValueError("SenseNova-Loop: fixed_identity mHC is not supported")

        n_mtp = self.block_count - n_layer
        if not 0 <= n_mtp <= 1:
            raise ValueError("SenseNova-Loop: at most one MTP layer is supported")

        self.loop = loop
        self.mhc  = mhc
        self.mhc_start = mhc_start
        self.mhc_end   = mhc_end
        self.n_mtp = n_mtp
        self.plan = list(range(start)) + list(range(start, end)) * count + list(range(end, n_layer))
        self.first_visit = {p: self.plan.index(p) for p in range(n_layer)}

        self.block_count = len(self.plan) + n_mtp
        self.hparams = {**hparams, "num_hidden_layers": len(self.plan)}
        if isinstance(hparams.get("layer_types"), list):
            types = hparams["layer_types"]
            if len(types) != n_layer:
                raise ValueError("SenseNova-Loop: layer_types must describe every physical layer")
            self.hparams["layer_types"] = [types[p] for p in self.plan]
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        rope = self.rope_parameters
        rope_type = rope.get("rope_type", rope.get("type"))
        rope_factor = rope.get("factor")
        if rope_type == "yarn" and rope_factor is not None:
            self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.YARN)
            self.gguf_writer.add_rope_scaling_factor(rope_factor)
            if (orig := rope.get("original_max_position_embeddings")) is not None:
                self.gguf_writer.add_rope_scaling_orig_ctx_len(int(orig))
            if (ext := rope.get("extrapolation_factor")) is not None:
                self.gguf_writer.add_rope_scaling_yarn_ext_factor(ext)
            if (attn := rope.get("attention_factor", rope.get("attn_factor"))) is not None:
                self.gguf_writer.add_rope_scaling_yarn_attn_factor(attn)
            if (bf := rope.get("beta_fast")) is not None:
                self.gguf_writer.add_rope_scaling_yarn_beta_fast(bf)
            if (bs := rope.get("beta_slow")) is not None:
                self.gguf_writer.add_rope_scaling_yarn_beta_slow(bs)
        elif rope_type == "linear" and rope_factor is not None:
            self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
            self.gguf_writer.add_rope_scaling_factor(rope_factor)
        self.gguf_writer.add_loop_start(int(self.loop["start"]))
        self.gguf_writer.add_loop_end(int(self.loop["end"]))
        self.gguf_writer.add_loop_count(int(self.loop["eval_count"]))
        self.gguf_writer.add_mhc_start(self.mhc_start)
        self.gguf_writer.add_mhc_end(self.mhc_end)
        self.gguf_writer.add_mhc_streams(int(self.mhc["streams"]))
        self.gguf_writer.add_mhc_iterations(int(self.mhc["iterations"]))
        self.gguf_writer.add_mhc_fixed_identity(bool(self.mhc.get("fixed_identity", False)))
        self.gguf_writer.add_mhc_pre_scale(float(self.mhc.get("pre_scale", 1.0)))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        name = name.replace("model.language_model.", "model.", 1)
        if name.startswith("model.visual.") or "loop_gate." in name:
            return  # text-only export; loop_gate is unused
        match = re.match(r"model\.layers\.(\d+)\.(.+)", name)
        if match:
            physical = int(match[1])
            if physical < len(self.first_visit):
                bid = self.first_visit[physical]
            elif self.n_mtp:
                bid = len(self.plan) + physical - len(self.first_visit)
            else:
                return
            name = f"model.layers.{bid}.{match[2]}"
        yield from super().modify_tensors(data_torch, name, bid)

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if ".mhc_" in name or ".ssm_conv1d." in new_name:
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)


@Model.register("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM",
                "Qwen4ForConditionalGeneration", "Qwen4ForCausalLM",
                "Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM")
class Qwen4ExpTextModel(_LinearAttentionVReorderBase):
    model_arch = gguf.MODEL_ARCH.QWEN4EXP

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._ple_row_dim: int | None = None
        self._mtp_fc: dict[str, Tensor] = {}

        self._merge_parts: dict[tuple[int, gguf.MODEL_TENSOR], dict[int, Tensor]] = {}

    def _read_hash_constants(self, suffix: str) -> list[int]:
        for name, gen in self.model_tensors.items():
            if name.endswith(suffix):
                t = LazyTorchTensor.to_eager(gen())
                if t.dtype != torch.int64:
                    t = t.to(torch.int64)
                return [int(x) for x in t.tolist()]
        raise ValueError(f"PLE constant {suffix!r} missing from the checkpoint")

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hp = self.hparams

        self.gguf_writer.add_hyper_connection_count(hp["hc_count"])
        self.gguf_writer.add_hyper_connection_low_rank(hp["hc_lowrank"])
        gate = hp.get("output_gate_type") or hp.get("hidden_act")
        if gate == "silu":
            self.gguf_writer.add_ssm_output_gate_silu(True)
        elif gate != "sigmoid":
            raise ValueError(f"linear attention output gate {gate!r} is not supported")

        n_layer = hp["num_hidden_layers"]
        self.gguf_writer.add_attention_indexer_head_count(hp["indexer_n_heads"])
        self.gguf_writer.add_attention_indexer_key_length(hp["indexer_head_dim"])
        self.gguf_writer.add_attention_indexer_top_k(hp["indexer_budget"])
        ratio = hp["indexer_compress_ratio"]
        layer_types = hp["layer_types"]

        self.gguf_writer.add_attention_compress_ratios(
            [0 if layer_types[i] == "linear_attention" else ratio for i in range(n_layer)]
            + [ratio] * (self.block_count - n_layer)
        )

        ple_layers = [i - 1 for i in hp.get("ple_layer_ids") or []]
        if not ple_layers or self.mtp_only:
            return
        self.gguf_writer.add_ple_layers(ple_layers)
        self.gguf_writer.add_ple_ngram_size(hp["ngram_size"])
        self.gguf_writer.add_ple_heads_per_ngram(hp["heads_per_ngram"])
        self.gguf_writer.add_ple_conv_kernel(hp["ple_conv_kernel_size"])
        self.gguf_writer.add_ple_eos_token_id(self._eos_token_id())

        _img = self._image_token_id()
        if _img is not None:
            self.gguf_writer.add_ple_image_token_id(int(_img))
        if self._ple_row_dim is not None:
            self.gguf_writer.add_embedding_length_per_layer_input(self._ple_row_dim)

        self.gguf_writer.add_ple_layer_multipliers(
            self._read_hash_constants("ple_embedding.layer_multipliers"))
        self.gguf_writer.add_ple_head_offsets(
            self._read_hash_constants("ple_embedding.ngram_heads_offsets"))
        self.gguf_writer.add_ple_head_vocab_sizes(
            self._read_hash_constants("ple_embedding.ngram_heads_vocab_sizes"))

    @staticmethod
    def tokenizer_dir(dir_model: Path) -> Path:
        compat = dir_model / "tokenizer-compat"
        if (dir_model / "tokenizer.json").is_file() or not (compat / "tokenizer.json").is_file():
            return dir_model
        return compat

    @staticmethod
    def vocab_pre(res: str, tokenizer) -> str:
        if res == "qwen35" and json.loads(tokenizer.backend_tokenizer.to_str())["model"].get("ignore_merges"):
            return "qwen4"
        return res

    def set_vocab(self):
        dir_model, self.dir_model = self.dir_model, self.tokenizer_dir(self.dir_model)
        try:
            super().set_vocab()
        finally:
            self.dir_model = dir_model

    def get_vocab_base_pre(self, tokenizer) -> str:
        return self.vocab_pre(super().get_vocab_base_pre(tokenizer), tokenizer)

    def _image_token_id(self) -> int | None:
        img = self.hparams.get("image_token_id")
        return None if img is None else int(img)

    def _eos_token_id(self) -> int:
        eos = self.hparams.get("eos_token_id")
        if isinstance(eos, list):

            return int(eos[-1])
        if eos is None:
            raise ValueError("eos_token_id is required: the PLE hash resets its n-grams on it")
        return int(eos)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:

        if name.endswith("ple_embedding.layer_multipliers"):
            return
        if name.endswith("ple_embedding.ngram_heads_offsets"):
            return
        if name.endswith("ple_embedding.ngram_heads_vocab_sizes"):
            return

        if name.endswith(".mlp.experts.gate_up_proj"):
            n_ff_exp = self.hparams["moe_intermediate_size"]
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE_EXP, bid), data_torch[:, :n_ff_exp])
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.FFN_UP_EXP, bid), data_torch[:, n_ff_exp:])
            return
        if name.endswith(".mlp.experts.down_proj"):
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.FFN_DOWN_EXP, bid), data_torch)
            return

        if name.endswith(self._mtp_fc_halves):
            self._mtp_fc[name.rsplit(".", 2)[1]] = data_torch
            if len(self._mtp_fc) < 2:
                return
            eh = torch.cat([self._mtp_fc.pop("nextn_fc_embedding"), self._mtp_fc.pop("nextn_fc_hidden")], dim=1)
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.NEXTN_EH_PROJ, bid, ".weight"), eh)
            return

        if ".indexer.index_qk_proj.weight" in name:
            n_q = self.hparams["indexer_n_heads"] * self.hparams["indexer_head_dim"]
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.INDEXER_Q_PROJ, bid, ".weight"), data_torch[:n_q])
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.INDEXER_K_PROJ, bid, ".weight"), data_torch[n_q:])
            return

        if name.endswith((".ple.norm_key.weight", ".ple.norm_query.weight", ".ple.norm_conv.weight",
                          ".indexer.q_layernorm.weight", ".indexer.k_layernorm.weight")):
            yield (self.map_tensor_name(name), data_torch + 1)
            return

        if name.endswith(".ple.conv1d.weight"):
            yield (self.map_tensor_name(name), data_torch.squeeze())
            return

        for new_name, data in super().modify_tensors(data_torch, name, bid):
            yield from self._merge_shared_input(new_name, data, bid)

    def _merge_shared_input(self, new_name: str, data: Tensor, bid: int | None) -> Iterable[tuple[str, Tensor]]:

        if bid is None or self._is_nvfp4 or self._nvfp4_global_algo or self.hparams.get("quantization_config"):
            yield (new_name, data)
            return

        layer_types = self.hparams.get("layer_types") or []
        is_linear = bid < len(layer_types) and layer_types[bid] == "linear_attention"

        match = next(((merged, parts.index(part)) for merged, parts, linear_only in self._SHARED_INPUT_MERGES
                      for part in parts
                      if (is_linear or not linear_only) and self.match_model_tensor_name(new_name, part, bid)), None)
        if match is None:
            yield (new_name, data)
            return

        merged, idx = match
        halves = self._merge_parts.setdefault((bid, merged), {})
        halves[idx] = data
        if len(halves) == 2:
            del self._merge_parts[(bid, merged)]
            yield (self.format_tensor_name(merged, bid), torch.cat([halves[0], halves[1]], dim=0))

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        qtype = super().tensor_force_quant(name, new_name, bid, n_dims)
        if qtype is False and any(self.match_model_tensor_name(new_name, t, bid) for t in (
                gguf.MODEL_TENSOR.FFN_GATE_EXP, gguf.MODEL_TENSOR.FFN_UP_EXP, gguf.MODEL_TENSOR.FFN_DOWN_EXP)):
            return True
        return qtype

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._mtp_fc:
            raise ValueError(f"MTP projection missing its other half: {sorted(self._mtp_fc)}")
        if self._merge_parts:
            raise ValueError(f"merged weights missing a half: {sorted((bid, t.name) for bid, t in self._merge_parts)}")

    _SHARED_INPUT_MERGES = (
        (gguf.MODEL_TENSOR.HC_ATTN_DOWN_INJECT, (gguf.MODEL_TENSOR.HC_ATTN_DOWN, gguf.MODEL_TENSOR.HC_ATTN_INJECT), False),
        (gguf.MODEL_TENSOR.HC_FFN_DOWN_INJECT,  (gguf.MODEL_TENSOR.HC_FFN_DOWN,  gguf.MODEL_TENSOR.HC_FFN_INJECT),  False),
        (gguf.MODEL_TENSOR.ATTN_QKV_GATE,       (gguf.MODEL_TENSOR.ATTN_QKV,     gguf.MODEL_TENSOR.ATTN_GATE),      True),
        (gguf.MODEL_TENSOR.SSM_BETA_ALPHA_CAT,  (gguf.MODEL_TENSOR.SSM_BETA,     gguf.MODEL_TENSOR.SSM_ALPHA),      True),
    )


@Model.register("FlintForCausalLM")
class FlintModel(Qwen2MoeModel):
    model_arch = gguf.MODEL_ARCH.FLINT

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        dense = self.hparams.get("mlp_only_layers", [])
        if dense != list(range(len(dense))):
            raise ValueError("Flint dense layers must precede the MoE layers")
        self.gguf_writer.add_leading_dense_block_count(len(dense))
        shared_size = self.hparams.get("shared_expert_intermediate_size", 0)
        moe_size    = self.hparams.get("moe_intermediate_size")
        if shared_size:
            if not moe_size:
                raise ValueError("Flint shared expert without moe_intermediate_size")
            self.gguf_writer.add_expert_shared_count(shared_size // moe_size)
        else:
            self.gguf_writer.add_expert_shared_count(0)
        self.gguf_writer.add_expert_weights_norm(self.hparams.get("norm_topk_prob", True))
        self.gguf_writer.add_expert_weights_scale(1.0)
        score_func = self.hparams.get("router_score_function", "softmax")
        gating = {
            "softmax":      gguf.ExpertGatingFuncType.SOFTMAX,
            "sigmoid":      gguf.ExpertGatingFuncType.SIGMOID,
            "sqrtsoftplus": gguf.ExpertGatingFuncType.SQRTSOFTPLUS,
        }
        if score_func not in gating:
            raise ValueError(f"Unsupported Flint router_score_function={score_func!r}")
        self.gguf_writer.add_expert_gating_func(gating[score_func])
        sliding = self.hparams.get("sliding_window")
        if sliding:
            layer_types = self.hparams.get("layer_types")
            if not layer_types:
                raise ValueError("Flint sliding window without layer_types")
            self.gguf_writer.add_sliding_window(sliding)
            self.gguf_writer.add_sliding_window_pattern([
                kind == "sliding_attention" for kind in layer_types
            ])
        no_rope = set(self.hparams.get("no_rope_layer_indices", []))
        self.gguf_writer.add_rope_pattern([
            i not in no_rope for i in range(self.block_count)
        ])

    def modify_tensors(self, data_torch, name, bid):
        if name.endswith(".softmax_offset"):
            name += ".weight"
        if name.endswith(".gate.expert_bias"):
            if not self.hparams.get("router_expert_bias", False):
                return
            name += ".bias"
        yield from super().modify_tensors(data_torch, name, bid)


@Model.register("DFlashDraftModel")
class DFlashDraftModel(Qwen3Model):
    model_arch = gguf.MODEL_ARCH.DFLASH_DRAFT

    _target_hparams: dict[str, Any] | None = None
    _target_raw_hparams: dict[str, Any] | None = None
    _saw_token_embd = False
    _saw_output = False

    def _causal_attention(self) -> bool:
        return False

    def _require_target_model_dir(self) -> Path:
        if self.target_model_dir is None:
            raise ValueError("DFlashDraftModel conversion requires --target-model-dir <matching target model directory>")
        return self.target_model_dir

    def _get_target_hparams(self) -> dict[str, Any]:
        if self._target_hparams is None:
            self._target_hparams = Model.load_text_hparams(self._require_target_model_dir())
        return self._target_hparams

    def _get_target_raw_hparams(self) -> dict[str, Any]:
        if self._target_raw_hparams is None:
            self._target_raw_hparams = Model.load_hparams(self._require_target_model_dir())
        return self._target_raw_hparams

    def _target_uses_gemma4_vocab(self) -> bool:
        raw_hparams = self._get_target_raw_hparams()
        model_type = str(raw_hparams.get("model_type", ""))
        if model_type.startswith("gemma4"):
            return True
        architectures = raw_hparams.get("architectures")
        if isinstance(architectures, list):
            return any(str(arch).startswith("Gemma4") for arch in architectures)
        return False

    def _get_target_hidden_size(self) -> int | None:
        raw_hparams = self._get_target_raw_hparams()
        if (hidden_size := raw_hparams.get("hidden_size")) is not None:
            return int(hidden_size)
        if (hidden_size := raw_hparams.get("backbone_hidden_size")) is not None:
            return int(hidden_size)
        text_hparams = raw_hparams.get("text_config")
        if isinstance(text_hparams, dict) and (hidden_size := text_hparams.get("hidden_size")) is not None:
            return int(hidden_size)
        return None

    def _set_vocab_gemma4(self, dir_model: Path, vocab_size: int | None = None) -> None:
        vocab = gguf.LlamaHfVocab(dir_model)
        tokens = []
        scores = []
        toktypes = []
        visible_tokens = {
            "<|channel>",
            "<channel|>",
            "<|tool_call>",
            "<tool_call|>",
            "<|tool_response>",
            "<tool_response|>",
            "<|\"|>",
        }

        for text, score, toktype in vocab.all_tokens():
            tokens.append(text)
            scores.append(score)
            text_str = text.decode()
            if text_str in visible_tokens:
                toktypes.append(gguf.TokenType.USER_DEFINED)
                logger.info(f"Token {text_str!r} is set to USER_DEFINED")
            else:
                toktypes.append(toktype)

        if vocab_size is not None and len(tokens) != int(vocab_size):
            raise ValueError(
                f"DFlashDraftModel: Gemma4 tokenizer size {len(tokens)} does not match expected vocab_size={int(vocab_size)}"
            )

        self.gguf_writer.add_tokenizer_model("gemma4")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(dir_model, load_merges=True)
        special_vocab.add_to_gguf(self.gguf_writer)
        self.gguf_writer.add_add_space_prefix(False)
        self.gguf_writer.add_add_bos_token(True)

    def set_vocab(self):
        target_hparams = self._get_target_hparams()
        target_model_dir = self._require_target_model_dir()
        if self._target_uses_gemma4_vocab():
            self._set_vocab_gemma4(
                dir_model=target_model_dir,
                vocab_size=target_hparams.get("vocab_size"),
            )
            return
        self._set_vocab_gpt2(
            dir_model=target_model_dir,
            vocab_size=target_hparams.get("vocab_size"),
        )

    def set_gguf_parameters(self):
        super().set_gguf_parameters()

        self.gguf_writer.add_causal_attention(self._causal_attention())
        # MiMo DFlash draft uses partial rotary (partial_rotary_factor=0.5): RoPE is applied to
        # only head_dim*partial_rotary_factor dims, the rest are NoPE. Honoring it is required;
        # otherwise the upper half of every head gets spurious position rotation it was never
        # trained for, which roughly halves draft acceptance.
        head_dim = self.hparams.get("head_dim", 128)
        partial_rotary_factor = self.hparams.get("partial_rotary_factor", 1.0)
        self.gguf_writer.add_rope_dimension_count(int(partial_rotary_factor * head_dim))

        rope_scaling = self.hparams.get("rope_scaling")
        if isinstance(rope_scaling, dict):
            rope_type = rope_scaling.get("rope_type", rope_scaling.get("type"))
            rope_factor = rope_scaling.get("factor")

            if rope_type == "linear" and rope_factor is not None:
                self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
                self.gguf_writer.add_rope_scaling_factor(rope_factor)
            elif rope_type == "yarn" and rope_factor is not None:
                self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.YARN)
                self.gguf_writer.add_rope_scaling_factor(rope_factor)

                if (orig_ctx_len := rope_scaling.get("original_max_position_embeddings")) is not None:
                    self.gguf_writer.add_rope_scaling_orig_ctx_len(orig_ctx_len)
                if (yarn_ext_factor := rope_scaling.get("extrapolation_factor")) is not None:
                    self.gguf_writer.add_rope_scaling_yarn_ext_factor(yarn_ext_factor)
                if (yarn_attn_factor := rope_scaling.get("attention_factor", rope_scaling.get("attn_factor"))) is not None:
                    self.gguf_writer.add_rope_scaling_yarn_attn_factor(yarn_attn_factor)
                if (yarn_beta_fast := rope_scaling.get("beta_fast")) is not None:
                    self.gguf_writer.add_rope_scaling_yarn_beta_fast(yarn_beta_fast)
                if (yarn_beta_slow := rope_scaling.get("beta_slow")) is not None:
                    self.gguf_writer.add_rope_scaling_yarn_beta_slow(yarn_beta_slow)

        arch = self.gguf_writer.arch
        dflash_cfg = self.hparams.get("dflash_config")
        dflash_cfg = dflash_cfg if isinstance(dflash_cfg, dict) else {}

        if (backbone_rotary_base := dflash_cfg.get("backbone_rotary_base")) is not None:
            self.gguf_writer.add_float32(f"{arch}.dflash.backbone_rotary_base", float(backbone_rotary_base))
            logger.info("DFlashDraftModel: backbone_rotary_base=%s", backbone_rotary_base)

        attention_value_scale = dflash_cfg.get("attention_value_scale", self.hparams.get("attention_value_scale"))
        if attention_value_scale is not None:
            self.gguf_writer.add_attention_value_scale(float(attention_value_scale))
            logger.info("DFlashDraftModel: attention_value_scale=%s", attention_value_scale)

        def dflash_required_value(name: str) -> Any:
            if name in dflash_cfg:
                return dflash_cfg[name]
            if name in self.hparams:
                return self.hparams[name]
            raise ValueError(f"DFlashDraftModel conversion requires explicit {name} metadata")

        block_size = int(dflash_required_value("block_size"))
        self.gguf_writer.add_uint32(f"{arch}.dflash.block_size", block_size)

        mask_token_id = int(dflash_required_value("mask_token_id"))
        self.gguf_writer.add_uint32(f"{arch}.dflash.mask_token_id", mask_token_id)

        target_layer_ids = [int(layer_id) for layer_id in dflash_required_value("target_layer_ids")]
        if len(target_layer_ids) == 0:
            raise ValueError("DFlashDraftModel conversion requires at least one target_layer_id")
        self.gguf_writer.add_array(f"{arch}.dflash.target_layer_ids", target_layer_ids)

        if "n_target_features" in dflash_cfg:
            n_target_features = int(dflash_cfg["n_target_features"])
        elif "n_target_features" in self.hparams:
            n_target_features = int(self.hparams["n_target_features"])
        else:
            target_hidden_size = self._get_target_hidden_size()
            if target_hidden_size is None:
                raise ValueError("DFlashDraftModel: target config is missing hidden_size")

            draft_hidden_size = self.hparams.get("hidden_size")
            if draft_hidden_size is None:
                raise ValueError("DFlashDraftModel: draft config is missing hidden_size")

            n_target_features = int(target_hidden_size) * len(target_layer_ids)

            if target_hidden_size is not None and int(target_hidden_size) != int(draft_hidden_size):
                logger.warning(
                    "DFlashDraftModel: target hidden_size=%d differs from draft hidden_size=%d; using target hidden width for n_target_features",
                    int(target_hidden_size),
                    int(draft_hidden_size),
                )

            logger.info(
                "DFlashDraftModel: inferred n_target_features=%d from target hidden_size=%d and n_target_layers=%d",
                n_target_features,
                int(target_hidden_size),
                len(target_layer_ids),
            )

        self.gguf_writer.add_uint32(f"{arch}.dflash.n_target_features", n_target_features)

        # DFlash drafts may be trained with sliding-window attention (for long-context). When the
        # source config enables it, emit the window size + the per-layer SWA pattern so the runtime
        # activates the kq_mask_swa path. These drafts are typically all sliding-window except a
        # final full-attention (global) layer, so honor layer_types when present; fall back to
        # all-SWA only when it is absent. Absent/false use_sliding_window => dense draft (unchanged).
        use_sliding_window = self.hparams.get("use_sliding_window")
        sliding_window = self.hparams.get("sliding_window")
        if use_sliding_window is None and "use_swa" in dflash_cfg:
            use_sliding_window = bool(dflash_cfg["use_swa"])
        if sliding_window is None and "swa_window_size" in dflash_cfg:
            sliding_window = int(dflash_cfg["swa_window_size"])
        if use_sliding_window and sliding_window:
            n_swa_layers = int(self.hparams.get("num_hidden_layers", self.block_count))
            layer_types = self.hparams.get("layer_types")
            if layer_types:
                swa_pattern = [str(t) == "sliding_attention" for t in layer_types]
            else:
                swa_pattern = [True] * n_swa_layers
            self.gguf_writer.add_sliding_window(int(sliding_window))
            self.gguf_writer.add_sliding_window_pattern(swa_pattern)
            logger.info("DFlashDraftModel: sliding_window=%d, SWA pattern=%s", int(sliding_window), swa_pattern)

        logger.info(
            "DFlashDraftModel metadata: block_size=%s mask_token_id=%s target_layer_ids=%s n_target_features=%s",
            block_size,
            mask_token_id,
            target_layer_ids,
            n_target_features,
        )

    def prepare_tensors(self):
        super().prepare_tensors()

        if sum(len(tensors) for tensors in self.gguf_writer.tensors) == 0:
            raise ValueError(
                "DFlashDraftModel conversion did not find any tensors. "
                "DFlash drafts may share target token_embd/output tensors, but the draft "
                "model must still provide its own block weights. Make sure the draft "
                "directory contains downloaded model weights that this converter can discover, "
                "such as model*.safetensors or pytorch_model*.bin; a metadata-only GGUF is not usable."
            )

        if self._saw_output and not self._saw_token_embd:
            raise ValueError(
                "DFlashDraftModel conversion requires token_embd.weight when output.weight is present"
            )

        if self._saw_token_embd and self._saw_output:
            io_mode = "self-contained"
        elif self._saw_token_embd:
            io_mode = "self-contained-tied"
        else:
            io_mode = "shared-target"

        logger.info(
            "DFlashDraftModel IO contract: io=%s token_embd=%s output=%s target_model_dir=%s",
            io_mode,
            self._saw_token_embd,
            self._saw_output,
            self._require_target_model_dir(),
        )

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        top_level_name = name[6:] if name.startswith("model.") else name

        if top_level_name == "fc.weight":
            return [(f"{gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.DFLASH_FC]}.weight", data_torch)]
        if top_level_name == "hidden_norm.weight":
            return [(f"{gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.DFLASH_HIDDEN_NORM]}.weight", data_torch)]
        if top_level_name.endswith(".self_attn.attention_sink_bias"):
            if bid is None:
                raise ValueError(f"DFlashDraftModel: can not infer block id for tensor {name!r}")
            return [(f"{gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.ATTN_SINKS].format(bid=bid)}.weight", data_torch)]
        if name == "norm.weight":
            name = "model.norm.weight"
        elif name == "embed_tokens.weight":
            name = "model.embed_tokens.weight"
        elif name.startswith("layers."):
            name = f"model.{name}"

        tensors = list(super().modify_tensors(data_torch, name, bid))
        token_embd_name = f"{gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.TOKEN_EMBD]}.weight"
        output_name = f"{gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.OUTPUT]}.weight"

        for tensor_name, _ in tensors:
            if tensor_name == token_embd_name:
                self._saw_token_embd = True
            elif tensor_name == output_name:
                self._saw_output = True

        return tensors


@Model.register("DFlash2DraftModel")
class DFlash2DraftModel(DFlashDraftModel):
    """DFlash 2 sidecar with dynamic convolution and candidate selector tensors."""

    model_arch = gguf.MODEL_ARCH.DFLASH2

    def _causal_attention(self) -> bool:
        return bool(self.hparams.get("is_causal", False))

    def _target_architectures(self) -> list[str]:
        return [str(arch) for arch in self._get_target_raw_hparams().get("architectures", [])]

    def _target_is_qwen4exp(self) -> bool:
        return any(Model._model_classes.get(arch) is Qwen4ExpTextModel for arch in self._target_architectures())

    def get_vocab_base_pre(self, tokenizer) -> str:
        res = super().get_vocab_base_pre(tokenizer)
        return Qwen4ExpTextModel.vocab_pre(res, tokenizer) if self._target_is_qwen4exp() else res

    def _set_vocab_tokenizer_json(self, dir_model: Path, vocab_size: int) -> None:
        tokenizer_path = dir_model / "tokenizer.json"
        with open(tokenizer_path, "r", encoding="utf-8") as f:
            tokenizer_json = json.load(f)

        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

        class TokenizerShim:
            def encode(self, text: str) -> list[int]:
                return tokenizer.encode(text).ids

        vocab: dict[str, int] = tokenizer_json["model"]["vocab"]
        reverse_vocab = {id_: token for token, id_ in vocab.items()}
        added_vocab = {
            item["id"]: item
            for item in tokenizer_json.get("added_tokens", [])
            if isinstance(item.get("id"), int) and isinstance(item.get("content"), str)
        }
        reverse_vocab.update({id_: item["content"] for id_, item in added_vocab.items()})
        assert max(reverse_vocab) < vocab_size

        tokpre = self.get_vocab_base_pre(TokenizerShim())
        tokens: list[str] = []
        toktypes: list[int] = []
        for i in range(vocab_size):
            token = reverse_vocab.get(i)
            if token is None:
                tokens.append(f"[PAD{i}]")
                toktypes.append(gguf.TokenType.UNUSED)
                continue

            added_token = added_vocab.get(i)
            if added_token is not None:
                if not added_token.get("normalized", True):
                    token = tokenizer.decode(tokenizer.encode(token, add_special_tokens=False).ids)
                if added_token.get("special", False) or self.does_token_look_special(token):
                    toktypes.append(gguf.TokenType.CONTROL)
                else:
                    token = token.replace("\u2581", " ")
                    toktypes.append(gguf.TokenType.USER_DEFINED)
            else:
                toktypes.append(gguf.TokenType.NORMAL)
            tokens.append(token)

        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre(tokpre)
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(dir_model, load_merges=True)
        special_vocab.add_to_gguf(self.gguf_writer)
        eot_id = next(
            (id_ for id_, item in added_vocab.items() if item["content"] == "<|eot|>"),
            None,
        )
        if eot_id is not None:
            self.gguf_writer.add_eot_token_id(eot_id)

    def set_vocab(self):
        target_dir = self._require_target_model_dir()
        target_hparams = self._get_target_hparams()
        target_raw_hparams = self._get_target_raw_hparams()
        target_architectures = target_raw_hparams.get("architectures", [])
        if "Inkling2LoopForConditionalGeneration" in target_architectures:
            self._set_vocab_inkling(target_dir, target_hparams)
        elif "MuseGlimmerForConditionalGeneration" in target_architectures:
            self._set_vocab_tokenizer_json(target_dir, int(target_hparams["vocab_size"]))
        else:
            if self._target_is_qwen4exp():
                self._set_vocab_gpt2(dir_model=Qwen4ExpTextModel.tokenizer_dir(target_dir),
                                     vocab_size=target_hparams.get("vocab_size"))
            else:
                super().set_vocab()
            if (bos_token_id := target_hparams.get("bos_token_id")) is not None:
                self.gguf_writer.add_bos_token_id(int(bos_token_id))

    def set_gguf_parameters(self):
        dflash_cfg = self.hparams.get("dflash_config")
        dflash_cfg = dflash_cfg if isinstance(dflash_cfg, dict) else {}

        Qwen3Model.set_gguf_parameters(self)
        self.gguf_writer.add_causal_attention(self._causal_attention())

        rope_parameters = self.hparams.get("rope_parameters")
        if isinstance(rope_parameters, dict) and (rope_theta := rope_parameters.get("rope_theta")) is not None:
            self.gguf_writer.add_rope_freq_base(float(rope_theta))

        def required(name: str) -> int:
            value = dflash_cfg.get(name, self.hparams.get(name))
            if value is None:
                raise ValueError(f"DFlash2DraftModel conversion requires explicit {name} metadata")
            return int(value)

        block_size = required("block_size")
        mask_token_id = required("mask_token_id")
        target_layer_ids = dflash_cfg.get("target_layer_ids")
        if target_layer_ids is None:
            raise ValueError("DFlash2DraftModel conversion requires target_layer_ids metadata")
        inkling = "Inkling2LoopForConditionalGeneration" in self._get_target_raw_hparams().get("architectures", [])
        if inkling:
            self.gguf_writer.add_vocab_size(self.hparams["vocab_size"])
            self.gguf_writer.add_uint32(f"{self.gguf_writer.arch}.vocab_size_unpadded",
                                        self._get_target_hparams()["unpadded_vocab_size"])
        target_layers = [int(value) + (0 if inkling else 1) for value in target_layer_ids]
        sources = self.hparams.get("target_feature_sources") or dflash_cfg.get("target_feature_sources") or []
        if any(str(source) == "final_postnorm" for source in sources):
            target_layers.append(1000)  # final output norm, not an execution layer
        if (mode := dflash_cfg.get("selector_softcap_mode")) is not None:
            self.gguf_writer.add_string(f"{self.gguf_writer.arch}.selector_softcap_mode", mode)
        if not target_layers or any(value < 0 for value in target_layers) or target_layers.count(1000) > 1:
            raise ValueError("DFlash2DraftModel conversion requires target_layer_ids metadata")
        if len(set(target_layers)) != len(target_layers):
            raise ValueError("DFlash2DraftModel conversion requires unique target_layer_ids metadata")

        tap = self.dflash_target_tap or ("attn_input" if any(
            arch.startswith(("Qwen4For", "Qwen4MoeFor")) for arch in self._target_architectures()) else "output")
        if tap == "attn_input" and not self._target_is_qwen4exp():
            raise ValueError("DFlash2DraftModel: target tap attn_input needs a Qwen4 or Qwen4Exp target")
        if tap != "output":
            self.gguf_writer.add_string(f"{self.gguf_writer.arch}.target_tap", tap)
        logger.info("DFlash2DraftModel: target tap=%s", tap)

        self.gguf_writer.add_uint32(f"{self.gguf_writer.arch}.block_size", block_size)
        self.gguf_writer.add_mask_token_id(mask_token_id)
        self.gguf_writer.add_array(f"{self.gguf_writer.arch}.target_layers", target_layers)
        self.gguf_writer.add_conv_kernel_size(required("conv_kernel_size"))
        self.gguf_writer.add_conv_group_size(required("conv_group_size"))
        self.gguf_writer.add_selector_rank(required("selector_rank"))
        self.gguf_writer.add_selector_top_k(required("selector_top_k"))

        for name, method in (
            ("output_multiplier", self.gguf_writer.add_logit_scale),
            ("final_logit_softcapping", self.gguf_writer.add_final_logit_softcapping),
            ("input_embedding_scale", self.gguf_writer.add_embedding_scale),
        ):
            value = dflash_cfg.get(name, self.hparams.get(name))
            if value is not None and (name != "final_logit_softcapping" or float(value) > 0):
                method(float(value))

        use_sliding_window = self.hparams.get("use_sliding_window")
        sliding_window = self.hparams.get("sliding_window")
        if use_sliding_window and sliding_window:
            layer_types = self.hparams.get("layer_types")
            swa_pattern = ([str(value) == "sliding_attention" for value in layer_types]
                           if layer_types else [True] * self.block_count)
            self.gguf_writer.add_sliding_window(int(sliding_window))
            self.gguf_writer.add_sliding_window_pattern(swa_pattern)

        if no_rope := self.hparams.get("no_rope_layers"):
            self.gguf_writer.add_rope_pattern([i not in no_rope for i in range(self.block_count)])

    @staticmethod
    def normalize_tensor_name(name: str) -> str:
        if name.startswith("candidate_selector."):
            name = f"model.{name}"
        if name in (
            "model.candidate_selector.predecessor_codebook",
            "model.candidate_selector.successor_codebook",
        ):
            name += ".weight"
        return name

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        top_level_name = name[6:] if name.startswith("model.") else name
        if top_level_name == "fc.weight":
            return [("fc.weight", data_torch)]
        if top_level_name == "hidden_norm.weight":
            return [("enc.output_norm.weight", data_torch)]
        return super().modify_tensors(data_torch, self.normalize_tensor_name(name), bid)


@Model.register("Spark2_5ForCausalLM")
class Spark2_5Model(Model):
    model_arch = gguf.MODEL_ARCH.SPARK2_5

    def set_gguf_parameters(self) -> None:
        super().set_gguf_parameters()

        hparams = self.hparams
        layer_types = hparams["layer_types"]
        if len(layer_types) != self.block_count:
            raise ValueError(
                f"Spark2_5 layer_types length {len(layer_types)} != num_hidden_layers {self.block_count}"
            )
        if any(layer_type not in ("sliding_attention", "full_attention") for layer_type in layer_types):
            raise ValueError(f"Spark2_5 has unsupported layer_types: {layer_types}")
        if hparams.get("gate_attn_act_mode") != "sigmoid" or hparams.get("headwise_attn_output_gate") is not True:
            raise ValueError("Spark2_5 conversion requires head-wise sigmoid attention gates")
        if hparams.get("hidden_act") != "gelu":
            raise ValueError(f"Spark2_5 conversion requires GELU, got {hparams.get('hidden_act')!r}")

        self.gguf_writer.add_vocab_size(hparams["vocab_size"])
        if (sliding_window := hparams.get("sliding_window")) is not None:
            self.gguf_writer.add_sliding_window(sliding_window)
        self.gguf_writer.add_sliding_window_pattern(
            [layer_type == "sliding_attention" for layer_type in layer_types]
        )

        # Layer-type-dependent RoPE (full vs sliding).
        rope_parameters = hparams.get("rope_parameters") or {}
        head_dim = hparams["head_dim"]
        if (full_rope := rope_parameters.get("full_attention")) is not None:
            if (rope_theta := full_rope.get("rope_theta")) is not None:
                self.gguf_writer.add_rope_freq_base(rope_theta)
            self.gguf_writer.add_rope_dimension_count(
                int(head_dim * float(full_rope.get("partial_rotary_factor", 1.0)))
            )
        if (swa_rope := rope_parameters.get("sliding_attention")) is not None:
            if (rope_theta_swa := swa_rope.get("rope_theta")) is not None:
                self.gguf_writer.add_rope_freq_base_swa(rope_theta_swa)
            n_rot_swa = int(head_dim * float(swa_rope.get("partial_rotary_factor", 1.0)))
            self.gguf_writer.add_rope_dimension_count_swa(n_rot_swa)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # Tensor names are mapped by gguf-py; validate the gate width.
        if name.endswith(".self_attn.g_proj.weight"):
            if bid is None:
                raise ValueError(f"Spark2_5 attention gate tensor has no block id: {name}")
            expected = self.hparams["num_attention_heads"]
            if data_torch.shape[0] != expected:
                raise ValueError(
                    f"Spark2_5 layer {bid} attention gate width {data_torch.shape[0]} != head count {expected}"
                )

        yield from super().modify_tensors(data_torch, name, bid)


@Model.register("Qwen3DSparkModel")
class DSparkModel(DFlashDraftModel):
    """Qwen3 DSpark sidecar: DFlash backbone plus a Markov head."""

    model_arch = gguf.MODEL_ARCH.DFLASH_DRAFT

    _saw_markov_w1 = False
    _saw_markov_w2 = False
    _markov_shape: tuple[int, ...] | None = None

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        top_level_name = name[6:] if name.startswith("model.") else name

        # DSpark shares vocabulary tensors with the exact target model supplied
        # through --target-model-dir, matching the DFlash IO contract.
        if top_level_name in ("embed_tokens.weight", "lm_head.weight"):
            return []

        if top_level_name in ("markov_head.markov_w1.weight", "markov_head.markov_w2.weight"):
            if data_torch.ndim != 2:
                raise ValueError(f"Qwen3DSparkModel: {top_level_name} must be rank-2, got {tuple(data_torch.shape)}")
            shape = tuple(int(dim) for dim in data_torch.shape)
            if self._markov_shape is None:
                self._markov_shape = shape
            elif shape != self._markov_shape:
                raise ValueError(
                    "Qwen3DSparkModel: markov_w1 and markov_w2 shapes must match "
                    f"(got {self._markov_shape} and {shape})"
                )
            tensor_id = (
                gguf.MODEL_TENSOR.DSPARK_MARKOV_W1
                if top_level_name.endswith("markov_w1.weight")
                else gguf.MODEL_TENSOR.DSPARK_MARKOV_W2
            )
            if tensor_id == gguf.MODEL_TENSOR.DSPARK_MARKOV_W1:
                self._saw_markov_w1 = True
            else:
                self._saw_markov_w2 = True
            return [(f"{gguf.TENSOR_NAMES[tensor_id]}.weight", data_torch)]

        if top_level_name in ("confidence_head.proj.weight", "confidence_head.proj.bias"):
            suffix = "bias" if top_level_name.endswith(".bias") else "weight"
            return [(f"{gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.DSPARK_CONF_PROJ]}.{suffix}", data_torch)]

        return super().modify_tensors(data_torch, name, bid)

    def prepare_tensors(self):
        super().prepare_tensors()
        if not self._saw_markov_w1 or not self._saw_markov_w2:
            raise ValueError(
                "Qwen3DSparkModel conversion requires both "
                "markov_head.markov_w1.weight and markov_head.markov_w2.weight"
            )
        if self._markov_shape is None or self._markov_shape[0] != int(self.hparams.get("vocab_size", 0)):
            raise ValueError(
                "Qwen3DSparkModel: Markov tensors must have first dimension equal to "
                f"vocab_size={self.hparams.get('vocab_size')} (shape={self._markov_shape})"
            )


@Model.register("DFlashLagunaForCausalLM")
class DFlashLagunaModel(DFlashDraftModel):
    model_arch = gguf.MODEL_ARCH.DFLASH_DRAFT

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._laguna_qkv_ids: set[int] = set()
        self._laguna_gate_ids: set[int] = set()
        self._laguna_aux_norm_ids: set[int] = set()

    def _causal_attention(self) -> bool:
        return True

    def set_gguf_parameters(self):
        dflash_cfg = self.hparams.get("dflash_config")
        if not isinstance(dflash_cfg, dict) or dflash_cfg.get("causal") is not True:
            raise ValueError("DFlashLagunaForCausalLM requires dflash_config.causal=true")
        if self.hparams.get("gating") != "per-head":
            raise ValueError("DFlashLagunaForCausalLM currently requires gating='per-head'")
        target_hidden_size = self._get_target_hidden_size()
        draft_hidden_size = int(self.hparams["hidden_size"])
        if target_hidden_size != draft_hidden_size:
            raise ValueError(
                "DFlashLagunaForCausalLM requires matching target and draft hidden sizes, "
                f"got target={target_hidden_size} and draft={draft_hidden_size}"
            )
        layer_types = self.hparams.get("layer_types")
        if not isinstance(layer_types, list) or len(layer_types) != self.block_count:
            raise ValueError(
                "DFlashLagunaForCausalLM requires one layer_types entry per draft layer"
            )
        if any(str(layer_type) != "sliding_attention" for layer_type in layer_types):
            raise ValueError(
                "DFlashLagunaForCausalLM currently requires every draft layer to use sliding_attention"
            )
        if not self.hparams.get("sliding_window"):
            raise ValueError("DFlashLagunaForCausalLM requires sliding_window metadata")

        self.hparams["use_sliding_window"] = True
        super().set_gguf_parameters()
        self.gguf_writer.add_bool(f"{self.gguf_writer.arch}.dflash.laguna", True)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        top_level_name = name[6:] if name.startswith("model.") else name
        hidden_size = int(self.hparams["hidden_size"])

        if top_level_name.startswith("aux_hidden_norms.") and top_level_name.endswith(".weight"):
            parts = top_level_name.split(".")
            if len(parts) != 3 or not parts[1].isdigit():
                raise ValueError(f"DFlashLagunaForCausalLM: invalid auxiliary norm name {name!r}")
            aux_id = int(parts[1])
            if data_torch.ndim != 1 or data_torch.shape[0] != hidden_size:
                raise ValueError(
                    f"DFlashLagunaForCausalLM: auxiliary norm {name!r} has shape "
                    f"{tuple(data_torch.shape)}, expected [{hidden_size}]"
                )
            self._laguna_aux_norm_ids.add(aux_id)
            tensor_name = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.DFLASH_AUX_HIDDEN_NORM].format(bid=aux_id)
            return [(f"{tensor_name}.weight", data_torch)]

        if top_level_name.endswith(".self_attn.qkv_proj.weight"):
            if bid is None:
                raise ValueError(f"DFlashLagunaForCausalLM: can not infer block id for tensor {name!r}")
            n_head = int(self.hparams["num_attention_heads"])
            n_head_kv = int(self.hparams["num_key_value_heads"])
            head_dim = int(self.hparams.get("head_dim", self.hparams["hidden_size"] // n_head))
            q_width = n_head * head_dim
            k_width = n_head_kv * head_dim
            v_width = n_head_kv * head_dim
            expected_width = q_width + k_width + v_width
            if data_torch.ndim != 2 or data_torch.shape != (expected_width, hidden_size):
                raise ValueError(
                    f"DFlashLagunaForCausalLM: packed QKV tensor {name!r} has shape "
                    f"{tuple(data_torch.shape)}, expected [{expected_width}, {hidden_size}]"
                )
            q_weight, k_weight, v_weight = data_torch.split([q_width, k_width, v_width], dim=0)
            self._laguna_qkv_ids.add(bid)
            result: list[tuple[str, Tensor]] = []
            for suffix, weight in (("q_proj", q_weight), ("k_proj", k_weight), ("v_proj", v_weight)):
                split_name = name.replace("qkv_proj", suffix)
                result.extend(super().modify_tensors(weight, split_name, bid))
            return result

        if top_level_name.endswith(".self_attn.g_proj.weight"):
            if bid is None:
                raise ValueError(f"DFlashLagunaForCausalLM: can not infer block id for tensor {name!r}")
            gate = data_torch.squeeze().contiguous()
            n_head = int(self.hparams["num_attention_heads"])
            if gate.ndim != 2 or gate.shape != (n_head, hidden_size):
                raise ValueError(
                    f"DFlashLagunaForCausalLM: attention gate {name!r} has shape "
                    f"{tuple(gate.shape)}, expected [{n_head}, {hidden_size}]"
                )
            self._laguna_gate_ids.add(bid)
            tensor_name = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.ATTN_GATE].format(bid=bid)
            return [(f"{tensor_name}.weight", gate)]

        return super().modify_tensors(data_torch, name, bid)

    def prepare_tensors(self):
        super().prepare_tensors()

        expected_layers = set(range(self.block_count))
        dflash_cfg = self.hparams.get("dflash_config")
        if not isinstance(dflash_cfg, dict):
            raise ValueError("DFlashLagunaForCausalLM requires dflash_config metadata")
        target_layer_ids = dflash_cfg.get("target_layer_ids", [])
        if not isinstance(target_layer_ids, list) or not target_layer_ids:
            raise ValueError("DFlashLagunaForCausalLM requires non-empty target_layer_ids metadata")
        expected_aux = set(range(len(target_layer_ids)))
        if self._laguna_qkv_ids != expected_layers:
            raise ValueError(
                f"DFlashLagunaForCausalLM: packed QKV layers {sorted(self._laguna_qkv_ids)} "
                f"do not match expected {sorted(expected_layers)}"
            )
        if self._laguna_gate_ids != expected_layers:
            raise ValueError(
                f"DFlashLagunaForCausalLM: attention gate layers {sorted(self._laguna_gate_ids)} "
                f"do not match expected {sorted(expected_layers)}"
            )
        if self._laguna_aux_norm_ids != expected_aux:
            raise ValueError(
                f"DFlashLagunaForCausalLM: auxiliary norm ids {sorted(self._laguna_aux_norm_ids)} "
                f"do not match expected {sorted(expected_aux)}"
            )


@Model.register("MellumForCausalLM")
class MellumModel(Model):
    model_arch = gguf.MODEL_ARCH.MELLUM

    def set_vocab(self):
        tokenizer_path = self.dir_model / "tokenizer.json"
        with open(tokenizer_path, "r", encoding="utf-8") as f:
            tokenizer_json = json.load(f)

        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

        class TokenizerShim:
            def encode(self, text: str) -> list[int]:
                return tokenizer.encode(text).ids

        vocab: dict[str, int] = tokenizer_json["model"]["vocab"]
        vocab_size = self.hparams.get("vocab_size", len(vocab))
        assert max(vocab.values()) < vocab_size

        tokpre = self.get_vocab_base_pre(TokenizerShim())
        reverse_vocab = {id_: encoded_tok for encoded_tok, id_ in vocab.items()}
        added_vocab = {
            item["content"]: item
            for item in tokenizer_json.get("added_tokens", [])
            if isinstance(item.get("content"), str)
        }

        tokens: list[str] = []
        toktypes: list[int] = []
        for i in range(vocab_size):
            if i not in reverse_vocab:
                tokens.append(f"[PAD{i}]")
                toktypes.append(gguf.TokenType.UNUSED)
                continue

            token = reverse_vocab[i]
            added_token = added_vocab.get(token)
            if added_token is not None:
                if added_token.get("special", False) or self.does_token_look_special(token):
                    toktypes.append(gguf.TokenType.CONTROL)
                else:
                    token = token.replace("\u2581", " ")
                    toktypes.append(gguf.TokenType.USER_DEFINED)
            else:
                toktypes.append(gguf.TokenType.NORMAL)
            tokens.append(token)

        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre(tokpre)
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(self.dir_model, load_merges=True)
        special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        if self.hparams.get("num_local_experts") is None and (n_experts := self.hparams.get("num_experts")) is not None:
            self.gguf_writer.add_expert_count(n_experts)

        if (moe_intermediate_size := self.hparams.get("moe_intermediate_size")) is not None:
            self.gguf_writer.add_expert_feed_forward_length(moe_intermediate_size)
            logger.info(f"gguf: expert feed forward length = {moe_intermediate_size}")

        use_sliding_window = self.hparams.get("use_sliding_window")
        sliding_window = self.hparams.get("sliding_window")
        if (use_sliding_window is True or use_sliding_window is None) and sliding_window is not None:
            self.gguf_writer.add_sliding_window(sliding_window)
            logger.info(f"gguf: sliding window = {sliding_window}")
            self.gguf_writer.add_sliding_window_pattern([t == "sliding_attention" for t in self.hparams["layer_types"]])
            logger.info(f"gguf: sliding window pattern length = {len(self.hparams['layer_types'])}")

        rope_parameters = self.hparams.get("rope_parameters", {})
        if full_attention_rope := rope_parameters.get("full_attention"):
            if rope_theta := full_attention_rope.get("rope_theta"):
                self.gguf_writer.add_rope_freq_base(rope_theta)
                logger.info(f"gguf: rope freq base = {rope_theta}")

            if full_attention_rope.get("rope_type") == "yarn":
                self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.YARN)

                if factor := full_attention_rope.get("factor"):
                    self.gguf_writer.add_rope_scaling_factor(factor)
                if original_context_length := full_attention_rope.get("original_max_position_embeddings"):
                    self.gguf_writer.add_rope_scaling_orig_ctx_len(original_context_length)
                if attention_factor := full_attention_rope.get("attention_factor"):
                    self.gguf_writer.add_rope_scaling_yarn_attn_factor(attention_factor)
                if beta_fast := full_attention_rope.get("beta_fast"):
                    self.gguf_writer.add_rope_scaling_yarn_beta_fast(beta_fast)
                if beta_slow := full_attention_rope.get("beta_slow"):
                    self.gguf_writer.add_rope_scaling_yarn_beta_slow(beta_slow)

        if sliding_attention_rope := rope_parameters.get("sliding_attention"):
            if rope_theta_swa := sliding_attention_rope.get("rope_theta"):
                self.gguf_writer.add_rope_freq_base_swa(rope_theta_swa)
                logger.info(f"gguf: rope freq base swa = {rope_theta_swa}")

    _experts: list[dict[str, Tensor]] | None = None

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if "experts" in name:
            n_experts = self.find_hparam(["num_local_experts", "num_experts"])
            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch

            if len(self._experts[bid]) >= n_experts * 3:
                tensors: list[tuple[str, Tensor]] = []

                for w_name in ["down_proj", "gate_proj", "up_proj"]:
                    datas: list[Tensor] = []

                    for xid in range(n_experts):
                        ename = f"model.layers.{bid}.mlp.experts.{xid}.{w_name}.weight"
                        datas.append(self._experts[bid][ename])
                        del self._experts[bid][ename]

                    data_torch = torch.stack(datas, dim=0)
                    merged_name = f"model.layers.{bid}.mlp.experts.{w_name}.weight"
                    tensors.append((self.map_tensor_name(merged_name), data_torch))
                return tensors
            return []

        return [(self.map_tensor_name(name), data_torch)]

    def prepare_tensors(self):
        super().prepare_tensors()

        if self._experts is not None:
            experts = [k for d in self._experts for k in d.keys()]
            if len(experts) > 0:
                raise ValueError(f"Unprocessed experts: {experts}")


@Model.register("Ernie4_5_ForCausalLM", "Ernie4_5ForCausalLM")
class Ernie4_5Model(Model):
    model_arch = gguf.MODEL_ARCH.ERNIE4_5

    def set_vocab(self):
        self._set_vocab_sentencepiece()

    def set_gguf_parameters(self):
        super().set_gguf_parameters()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        num_heads = self.hparams["num_attention_heads"]
        num_kv_heads = self.hparams["num_key_value_heads"]
        if (head_dim := self.hparams.get("head_dim")) is None:
            head_dim = self.hparams["hidden_size"] // num_heads

        if "ernie." in name:
            name = name.replace("ernie.", "model.")
        # split the qkv weights
        # qkv_proj shape: [(num_heads + 2 * num_kv_heads) * head_dim, hidden_size]
        if "qkv_proj" in name:
            name_q = name.replace("qkv_proj.weight", "q_proj.weight")
            name_k = name.replace("qkv_proj.weight", "k_proj.weight")
            name_v = name.replace("qkv_proj.weight", "v_proj.weight")
            total_q_dim = num_heads * head_dim
            total_k_dim = num_kv_heads * head_dim
            total_v_dim = num_kv_heads * head_dim
            q_proj_weight, k_proj_weight, v_proj_weight = data_torch.split([total_q_dim, total_k_dim, total_v_dim], dim=0)
            return [
                (self.map_tensor_name(name_q), q_proj_weight),
                (self.map_tensor_name(name_k), k_proj_weight),
                (self.map_tensor_name(name_v), v_proj_weight)
            ]
        # split the up_gate_proj into gate and up
        # up_gate_proj shape: [2 * intermediate_size, hidden_size]
        if "up_gate_proj" in name:
            name_up = name.replace("up_gate_proj.weight", "up_proj.weight")
            name_gate = name.replace("up_gate_proj.weight", "gate_proj.weight")
            dim_half = data_torch.shape[0] // 2
            gate_proj_weight, up_proj_weight = data_torch.split(dim_half, dim=0)
            return [
                (self.map_tensor_name(name_gate), gate_proj_weight),
                (self.map_tensor_name(name_up), up_proj_weight)
            ]
        return [(self.map_tensor_name(name), data_torch)]


@Model.register("Ernie4_5_MoeForCausalLM")
class Ernie4_5MoeModel(Ernie4_5Model):
    model_arch = gguf.MODEL_ARCH.ERNIE4_5_MOE
    _experts: list[dict[str, Tensor]] | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._experts = [{} for _ in range(self.block_count)]

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_expert_count(self.hparams["moe_num_experts"])
        self.gguf_writer.add_expert_used_count(self.hparams["moe_k"])
        self.gguf_writer.add_interleave_moe_layer_step(self.hparams["moe_layer_interval"])
        self.gguf_writer.add_leading_dense_block_count(self.hparams["moe_layer_start_index"])
        if (moe_intermediate_size := self.hparams.get("moe_intermediate_size")) is not None:
            self.gguf_writer.add_expert_feed_forward_length(moe_intermediate_size)
        if (shared_expert_count := self.hparams.get('moe_num_shared_experts')) is not None:
            self.gguf_writer.add_expert_shared_count(shared_expert_count)
            if shared_expert_count > 0 and (shared_expert_intermediate_size := self.hparams.get('intermediate_size')) is not None and (num_key_value_heads := self.hparams.get('num_key_value_heads')) is not None:
                self.gguf_writer.add_expert_shared_feed_forward_length(shared_expert_intermediate_size // num_key_value_heads)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # Modify correction bias name as in DeepseekV2
        if name.endswith("e_score_correction_bias"):
            name = name.replace("e_score_correction_bias", "e_score_correction.bias")

        # skip Multi-Token Prediction (MTP) layers (again, same as DeepseekV2)
        match = re.match(r"model.mtp_block.(\d+)", name)
        if match:
            return []

        # skip all other MTP tensors for now
        match = re.match(r"model.mtp_emb_norm.(\d+)", name)
        if match:
            return []

        match = re.match(r"model.mtp_hidden_norm.(\d+)", name)
        if match:
            return []

        match = re.match(r"model.mtp_linear_proj.(\d+)", name)
        if match:
            return []

        # process the experts separately
        if name.find("mlp.experts") != -1:
            n_experts = self.hparams["moe_num_experts"]
            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch

            if len(self._experts[bid]) >= n_experts * 3:
                tensors: list[tuple[str, Tensor]] = []

                # merge the experts into a single 3d tensor
                for w_name in ["gate_proj", "up_proj", "down_proj"]:
                    datas: list[Tensor] = []

                    for xid in range(n_experts):
                        ename_to_retrieve = f"model.layers.{bid}.mlp.experts.{xid}.{w_name}.weight"
                        datas.append(self._experts[bid][ename_to_retrieve])
                        del self._experts[bid][ename_to_retrieve]

                    data_torch = torch.stack(datas, dim=0)
                    merged_name = f"model.layers.{bid}.mlp.experts.{w_name}.weight"
                    new_name = self.map_tensor_name(merged_name)
                    tensors.append((new_name, data_torch))

                return tensors
            else:
                return []
        return [(self.map_tensor_name(name), data_torch)]

    def prepare_tensors(self):
        super().prepare_tensors()

        if self._experts is not None:
            # flatten `list[dict[str, Tensor]]` into `list[str]`
            experts = [k for d in self._experts for k in d.keys()]
            if len(experts) > 0:
                raise ValueError(f"Unprocessed experts: {experts}")


@Model.register("GPT2LMHeadModel")
class GPT2Model(Model):
    model_arch = gguf.MODEL_ARCH.GPT2

    def set_gguf_parameters(self):
        self.gguf_writer.add_block_count(self.hparams["n_layer"])
        self.gguf_writer.add_context_length(self.hparams["n_ctx"])
        self.gguf_writer.add_embedding_length(self.hparams["n_embd"])
        self.gguf_writer.add_feed_forward_length(4 * self.hparams["n_embd"])
        self.gguf_writer.add_head_count(self.hparams["n_head"])
        self.gguf_writer.add_layer_norm_eps(self.hparams["layer_norm_epsilon"])
        self.gguf_writer.add_file_type(self.ftype)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        tensors: list[tuple[str, Tensor]] = []

        # we don't need these
        if name.endswith((".attn.bias", ".attn.masked_bias")):
            return tensors

        if name.endswith((".c_attn.weight", ".c_proj.weight", ".c_fc.weight", ".c_proj.weight")):
            data_torch = data_torch.transpose(1, 0)

        new_name = self.map_tensor_name(name)

        tensors.append((new_name, data_torch))

        # note: GPT2 output is tied to (same as) wte in original model
        if new_name == self.format_tensor_name(gguf.MODEL_TENSOR.TOKEN_EMBD):
            tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT), data_torch))

        return tensors


@Model.register("PhiForCausalLM")
class Phi2Model(Model):
    model_arch = gguf.MODEL_ARCH.PHI2

    def set_gguf_parameters(self):
        block_count = self.find_hparam(["num_hidden_layers", "n_layer"])

        rot_pct = self.find_hparam(["partial_rotary_factor"])
        n_embd = self.find_hparam(["hidden_size", "n_embd"])
        n_head = self.find_hparam(["num_attention_heads", "n_head"])

        self.gguf_writer.add_context_length(self.find_hparam(["n_positions", "max_position_embeddings"]))

        self.gguf_writer.add_embedding_length(n_embd)
        self.gguf_writer.add_feed_forward_length(4 * n_embd)
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_head_count(n_head)
        self.gguf_writer.add_head_count_kv(n_head)
        self.gguf_writer.add_layer_norm_eps(self.find_hparam(["layer_norm_epsilon", "layer_norm_eps"]))
        self.gguf_writer.add_rope_dimension_count(int(rot_pct * n_embd) // n_head)
        self.gguf_writer.add_file_type(self.ftype)
        self.gguf_writer.add_add_bos_token(False)


@Model.register("Phi3ForCausalLM")
class Phi3MiniModel(Model):
    model_arch = gguf.MODEL_ARCH.PHI3

    def set_vocab(self):
        from sentencepiece import SentencePieceProcessor

        tokenizer_path = self.dir_model / 'tokenizer.model'

        if not tokenizer_path.is_file():
            raise ValueError(f'Error: Missing {tokenizer_path}')

        tokenizer = SentencePieceProcessor()
        tokenizer.LoadFromFile(str(tokenizer_path))

        vocab_size = self.hparams.get('vocab_size', tokenizer.vocab_size())

        tokens: list[bytes] = [f"[PAD{i}]".encode("utf-8") for i in range(vocab_size)]
        scores: list[float] = [-10000.0] * vocab_size
        toktypes: list[int] = [SentencePieceTokenTypes.UNUSED] * vocab_size

        for token_id in range(tokenizer.vocab_size()):

            piece = tokenizer.IdToPiece(token_id)
            text = piece.encode("utf-8")
            score = tokenizer.GetScore(token_id)

            toktype = SentencePieceTokenTypes.NORMAL
            if tokenizer.IsUnknown(token_id):
                toktype = SentencePieceTokenTypes.UNKNOWN
            elif tokenizer.IsControl(token_id):
                toktype = SentencePieceTokenTypes.CONTROL
            elif tokenizer.IsUnused(token_id):
                toktype = SentencePieceTokenTypes.UNUSED
            elif tokenizer.IsByte(token_id):
                toktype = SentencePieceTokenTypes.BYTE

            tokens[token_id] = text
            scores[token_id] = score
            toktypes[token_id] = toktype

        added_tokens_file = self.dir_model / 'added_tokens.json'
        if added_tokens_file.is_file():
            with open(added_tokens_file, "r", encoding="utf-8") as f:
                added_tokens_json = json.load(f)

                for key in added_tokens_json:
                    token_id = added_tokens_json[key]
                    if token_id >= vocab_size:
                        logger.debug(f'ignore token {token_id}: id is out of range, max={vocab_size - 1}')
                        continue

                    tokens[token_id] = key.encode("utf-8")
                    scores[token_id] = -1000.0
                    toktypes[token_id] = SentencePieceTokenTypes.USER_DEFINED

        tokenizer_config_file = self.dir_model / 'tokenizer_config.json'
        if tokenizer_config_file.is_file():
            with open(tokenizer_config_file, "r", encoding="utf-8") as f:
                tokenizer_config_json = json.load(f)
                added_tokens_decoder = tokenizer_config_json.get("added_tokens_decoder", {})
                for token_id, foken_data in added_tokens_decoder.items():
                    token_id = int(token_id)
                    token = foken_data["content"].encode("utf-8")
                    if toktypes[token_id] != SentencePieceTokenTypes.UNUSED:
                        if tokens[token_id] != token:
                            logger.warning(f'replacing token {token_id}: {tokens[token_id].decode("utf-8")!r} -> {token.decode("utf-8")!r}')
                    tokens[token_id] = token
                    scores[token_id] = -1000.0
                    toktypes[token_id] = SentencePieceTokenTypes.USER_DEFINED
                    if foken_data.get("special"):
                        toktypes[token_id] = SentencePieceTokenTypes.CONTROL

        tokenizer_file = self.dir_model / 'tokenizer.json'
        if tokenizer_file.is_file():
            with open(tokenizer_file, "r", encoding="utf-8") as f:
                tokenizer_json = json.load(f)
                added_tokens = tokenizer_json.get("added_tokens", [])
                for foken_data in added_tokens:
                    token_id = int(foken_data["id"])
                    token = foken_data["content"].encode("utf-8")
                    if toktypes[token_id] != SentencePieceTokenTypes.UNUSED:
                        if tokens[token_id] != token:
                            logger.warning(f'replacing token {token_id}: {tokens[token_id].decode("utf-8")!r} -> {token.decode("utf-8")!r}')
                    tokens[token_id] = token
                    scores[token_id] = -1000.0
                    toktypes[token_id] = SentencePieceTokenTypes.USER_DEFINED
                    if foken_data.get("special"):
                        toktypes[token_id] = SentencePieceTokenTypes.CONTROL

        self.gguf_writer.add_tokenizer_model("llama")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        block_count = self.find_hparam(["num_hidden_layers", "n_layer"])

        n_embd = self.find_hparam(["hidden_size", "n_embd"])
        n_head = self.find_hparam(["num_attention_heads", "n_head"])
        n_head_kv = self.find_hparam(["num_key_value_heads", "n_head_kv"])
        rms_eps = self.find_hparam(["rms_norm_eps"])
        max_pos_embds = self.find_hparam(["n_positions", "max_position_embeddings"])
        orig_max_pos_embds = self.find_hparam(["original_max_position_embeddings"])
        rope_dims = n_embd // n_head

        self.gguf_writer.add_context_length(max_pos_embds)
        self.gguf_writer.add_rope_scaling_orig_ctx_len(orig_max_pos_embds)
        self.gguf_writer.add_embedding_length(n_embd)
        self.gguf_writer.add_feed_forward_length(self.find_hparam(["intermediate_size"]))
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_head_count(n_head)
        self.gguf_writer.add_head_count_kv(n_head_kv)
        self.gguf_writer.add_layer_norm_rms_eps(rms_eps)
        self.gguf_writer.add_rope_dimension_count(rope_dims)
        self.gguf_writer.add_rope_freq_base(self.find_hparam(["rope_theta"]))
        self.gguf_writer.add_file_type(self.ftype)
        self.gguf_writer.add_sliding_window(self.find_hparam(["sliding_window"]))

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        n_embd = self.find_hparam(["hidden_size", "n_embd"])
        n_head = self.find_hparam(["num_attention_heads", "n_head"])
        max_pos_embds = self.find_hparam(["n_positions", "max_position_embeddings"])
        orig_max_pos_embds = self.find_hparam(["original_max_position_embeddings"])
        rope_dims = n_embd // n_head

        # write rope scaling for long context (128k) model
        rope_scaling = self.find_hparam(['rope_scaling'], True)
        if rope_scaling is None:
            return

        scale = max_pos_embds / orig_max_pos_embds

        rope_scaling_type = rope_scaling.get('type', '').lower()
        if len(rope_scaling_type) == 0:
            raise KeyError('Missing the required key rope_scaling.type')

        if rope_scaling_type == 'su' or rope_scaling_type == 'longrope':
            attn_factor = math.sqrt(1 + math.log(scale) / math.log(orig_max_pos_embds)) if scale > 1.0 else 1.0
        elif rope_scaling_type == 'yarn':
            attn_factor = 0.1 * math.log(scale) + 1.0 if scale > 1.0 else 1.0
        else:
            raise NotImplementedError(f'The rope scaling type {rope_scaling_type} is not supported yet')

        self.gguf_writer.add_rope_scaling_attn_factors(attn_factor)

        long_factors = rope_scaling.get('long_factor', None)
        short_factors = rope_scaling.get('short_factor', None)

        if long_factors is None or short_factors is None:
            raise KeyError('Missing the required key rope_scaling.long_factor or rope_scaling_short_factor')

        if len(long_factors) != len(short_factors) or len(long_factors) != rope_dims / 2:
            raise ValueError(f'The length of rope long and short factors must be {rope_dims / 2}')

        yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FACTORS_LONG), torch.tensor(long_factors, dtype=torch.float32))
        yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FACTORS_SHORT), torch.tensor(short_factors, dtype=torch.float32))


@Model.register("PlamoForCausalLM")
class PlamoModel(Model):
    model_arch = gguf.MODEL_ARCH.PLAMO

    def set_vocab(self):
        self._set_vocab_sentencepiece()

    def set_gguf_parameters(self):
        hparams = self.hparams
        block_count = hparams["num_hidden_layers"]

        self.gguf_writer.add_context_length(4096)  # not in config.json
        self.gguf_writer.add_embedding_length(hparams["hidden_size"])
        self.gguf_writer.add_feed_forward_length(hparams["intermediate_size"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_head_count(hparams["num_attention_heads"])
        self.gguf_writer.add_head_count_kv(5)  # hparams["num_key_value_heads"]) is wrong
        self.gguf_writer.add_layer_norm_rms_eps(hparams["rms_norm_eps"])
        self.gguf_writer.add_file_type(self.ftype)

    def shuffle_attn_q_weight(self, data_torch):
        assert data_torch.size() == (5120, 5120)
        data_torch = data_torch.reshape(8, 5, 128, 5120)
        data_torch = torch.permute(data_torch, (1, 0, 2, 3))
        data_torch = torch.reshape(data_torch, (5120, 5120))
        return data_torch

    def shuffle_attn_output_weight(self, data_torch):
        assert data_torch.size() == (5120, 5120)
        data_torch = data_torch.reshape(5120, 8, 5, 128)
        data_torch = torch.permute(data_torch, (0, 2, 1, 3))
        data_torch = torch.reshape(data_torch, (5120, 5120))
        return data_torch

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        new_name = self.map_tensor_name(name)

        # shuffle for broadcasting of gqa in ggml_mul_mat
        if new_name.endswith("attn_q.weight"):
            data_torch = self.shuffle_attn_q_weight(data_torch)
        elif new_name.endswith("attn_output.weight"):
            data_torch = self.shuffle_attn_output_weight(data_torch)

        return [(new_name, data_torch)]


@Model.register("CodeShellForCausalLM")
class CodeShellModel(Model):
    model_arch = gguf.MODEL_ARCH.CODESHELL

    def set_gguf_parameters(self):
        block_count = self.hparams["n_layer"]

        self.gguf_writer.add_context_length(self.hparams["n_positions"])
        self.gguf_writer.add_embedding_length(self.hparams["n_embd"])
        self.gguf_writer.add_feed_forward_length(4 * self.hparams["n_embd"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_head_count(self.hparams["n_head"])
        self.gguf_writer.add_head_count_kv(self.hparams["num_query_groups"])
        self.gguf_writer.add_layer_norm_eps(self.hparams["layer_norm_epsilon"])
        self.gguf_writer.add_file_type(self.ftype)
        self.gguf_writer.add_rope_freq_base(10000.0)
        self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
        self.gguf_writer.add_rope_scaling_factor(1.0)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        new_name = self.map_tensor_name(name)

        tensors: list[tuple[str, Tensor]] = [(new_name, data_torch)]

        if new_name == self.format_tensor_name(gguf.MODEL_TENSOR.TOKEN_EMBD):
            assert self.tensor_names is not None

            if all(s not in self.tensor_names for s in ("lm_head.weight", "output.weight")):
                # copy tok_embd.weight to output.weight
                tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT), data_torch))

        return tensors


@Model.register("InternLM2ForCausalLM")
class InternLM2Model(Model):
    model_arch = gguf.MODEL_ARCH.INTERNLM2

    def set_vocab(self):
        # (TODO): Is there a better way?
        # Copy from _set_vocab_sentencepiece, The only difference is that we will treat the character
        # \x00 specially and convert it into an emoji character to prevent it from being mistakenly
        # recognized as an empty string in C++.
        from sentencepiece import SentencePieceProcessor
        from sentencepiece import sentencepiece_model_pb2 as model

        tokenizer_path = self.dir_model / 'tokenizer.model'

        tokens: list[bytes] = []
        scores: list[float] = []
        toktypes: list[int] = []

        if not tokenizer_path.is_file():
            logger.error(f'Error: Missing {tokenizer_path}')
            sys.exit(1)

        sentencepiece_model = model.ModelProto()  # pyright: ignore[reportAttributeAccessIssue]
        sentencepiece_model.ParseFromString(open(tokenizer_path, "rb").read())
        add_prefix = sentencepiece_model.normalizer_spec.add_dummy_prefix

        tokenizer = SentencePieceProcessor()
        tokenizer.LoadFromFile(str(tokenizer_path))

        vocab_size = self.hparams.get('vocab_size', tokenizer.vocab_size())

        for token_id in range(vocab_size):
            piece = tokenizer.IdToPiece(token_id)
            text = piece.encode("utf-8")
            score = tokenizer.GetScore(token_id)
            if text == b"\x00":
                # (TODO): fixme
                # Hack here and replace the \x00 characters.
                logger.warning(f"InternLM2 convert token '{text}' to '🐉'!")
                text = "🐉".encode("utf-8")

            toktype = SentencePieceTokenTypes.NORMAL
            if tokenizer.IsUnknown(token_id):
                toktype = SentencePieceTokenTypes.UNKNOWN
            elif tokenizer.IsControl(token_id):
                toktype = SentencePieceTokenTypes.CONTROL
            elif tokenizer.IsUnused(token_id):
                toktype = SentencePieceTokenTypes.UNUSED
            elif tokenizer.IsByte(token_id):
                toktype = SentencePieceTokenTypes.BYTE
            # take care of unused raw token
            if piece.startswith('[UNUSED'):
                toktype = SentencePieceTokenTypes.UNUSED

            tokens.append(text)
            scores.append(score)
            toktypes.append(toktype)

        added_tokens_file = self.dir_model / 'added_tokens.json'
        if added_tokens_file.is_file():
            with open(added_tokens_file, "r", encoding="utf-8") as f:
                added_tokens_json = json.load(f)

                for key in added_tokens_json:
                    tokens.append(key.encode("utf-8"))
                    scores.append(-1000.0)
                    toktypes.append(SentencePieceTokenTypes.USER_DEFINED)

        chat_eos_token = '<|im_end|>'
        chat_eos_token_id = None

        tokenizer_config_file = self.dir_model / 'tokenizer_config.json'
        if tokenizer_config_file.is_file():
            with open(tokenizer_config_file, "r", encoding="utf-8") as f:
                tokenizer_config_json = json.load(f)
                added_tokens_decoder = tokenizer_config_json.get("added_tokens_decoder", {})
                for token_id, foken_data in added_tokens_decoder.items():
                    token_id = int(token_id)
                    token = foken_data["content"]
                    if token == chat_eos_token:
                        chat_eos_token_id = token_id
                    token = token.encode("utf-8")
                    if toktypes[token_id] != SentencePieceTokenTypes.UNUSED:
                        if tokens[token_id] != token:
                            logger.warning(f'replacing token {token_id}: {tokens[token_id].decode("utf-8")!r} -> {token.decode("utf-8")!r}')
                    tokens[token_id] = token
                    scores[token_id] = -1000.0
                    toktypes[token_id] = SentencePieceTokenTypes.USER_DEFINED
                    if foken_data.get("special"):
                        toktypes[token_id] = SentencePieceTokenTypes.CONTROL

        tokenizer_file = self.dir_model / 'tokenizer.json'
        if tokenizer_file.is_file():
            with open(tokenizer_file, "r", encoding="utf-8") as f:
                tokenizer_json = json.load(f)
                added_tokens = tokenizer_json.get("added_tokens", [])
                for foken_data in added_tokens:
                    token_id = int(foken_data["id"])
                    token = foken_data["content"]
                    if token == chat_eos_token:
                        chat_eos_token_id = token_id
                    token = token.encode("utf-8")
                    if toktypes[token_id] != SentencePieceTokenTypes.UNUSED:
                        if tokens[token_id] != token:
                            logger.warning(f'replacing token {token_id}: {tokens[token_id].decode("utf-8")!r} -> {token.decode("utf-8")!r}')
                    tokens[token_id] = token
                    scores[token_id] = -1000.0
                    toktypes[token_id] = SentencePieceTokenTypes.USER_DEFINED
                    if foken_data.get("special"):
                        toktypes[token_id] = SentencePieceTokenTypes.CONTROL

        self.gguf_writer.add_tokenizer_model("llama")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)
        self.gguf_writer.add_add_space_prefix(add_prefix)

        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        old_eos = special_vocab.special_token_ids["eos"]
        if chat_eos_token_id is not None:
            # For the chat model, we replace the eos with '<|im_end|>'.
            # TODO: this is a hack, should be fixed
            #       https://github.com/ggerganov/llama.cpp/pull/6745#issuecomment-2067687048
            special_vocab.special_token_ids["eos"] = chat_eos_token_id
            logger.warning(f"Replace eos:{old_eos} with a special token:{chat_eos_token_id}"
                           " in chat mode so that the conversation can end normally.")

        special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        self.gguf_writer.add_context_length(self.hparams["max_position_embeddings"])
        self.gguf_writer.add_block_count(self.hparams["num_hidden_layers"])
        self.gguf_writer.add_embedding_length(self.hparams["hidden_size"])
        self.gguf_writer.add_feed_forward_length(self.hparams["intermediate_size"])
        self.gguf_writer.add_rope_freq_base(self.hparams["rope_theta"])
        self.gguf_writer.add_head_count(self.hparams["num_attention_heads"])
        self.gguf_writer.add_layer_norm_rms_eps(self.hparams["rms_norm_eps"])
        self.gguf_writer.add_head_count_kv(self.hparams["num_key_value_heads"])
        self.gguf_writer.add_file_type(self.ftype)
        if self.hparams.get("rope_scaling") is not None and "factor" in self.hparams["rope_scaling"]:
            if self.hparams["rope_scaling"].get("type") == "linear":
                self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
                self.gguf_writer.add_rope_scaling_factor(self.hparams["rope_scaling"]["factor"])

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        num_heads = self.hparams["num_attention_heads"]
        num_kv_heads = self.hparams["num_key_value_heads"]
        n_embd = self.hparams["hidden_size"]
        q_per_kv = num_heads // num_kv_heads
        head_dim = n_embd // num_heads
        num_groups = num_heads // q_per_kv

        if bid is not None and f"model.layers.{bid}.attention.wqkv" in name:
            qkv = data_torch

            qkv = qkv.reshape((num_groups, q_per_kv + 2, head_dim, n_embd))
            q, k, v = qkv[:, : q_per_kv], qkv[:, -2], qkv[:, -1]

            # The model weights of q and k require additional reshape.
            q = LlamaModel.permute(q.reshape((-1, q.shape[-1])), num_heads, num_heads)
            k = LlamaModel.permute(k.reshape((-1, k.shape[-1])), num_heads, num_kv_heads)
            v = v.reshape((-1, v.shape[-1]))

            return [
                (self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_Q, bid), q),
                (self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_K, bid), k),
                (self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_V, bid), v),
            ]
        else:
            return [(self.map_tensor_name(name), data_torch)]


@Model.register("BertModel", "CamembertModel")
class BertModel(Model):
    model_arch = gguf.MODEL_ARCH.BERT

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vocab_size = None

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_causal_attention(False)

        # get pooling path
        pooling_path = None
        module_path = self.dir_model / "modules.json"
        if module_path.is_file():
            with open(module_path, encoding="utf-8") as f:
                modules = json.load(f)
            for mod in modules:
                if mod["type"] == "sentence_transformers.models.Pooling":
                    pooling_path = mod["path"]
                    break

        # get pooling type
        if pooling_path is not None:
            with open(self.dir_model / pooling_path / "config.json", encoding="utf-8") as f:
                pooling = json.load(f)
            if pooling["pooling_mode_mean_tokens"]:
                pooling_type = gguf.PoolingType.MEAN
            elif pooling["pooling_mode_cls_token"]:
                pooling_type = gguf.PoolingType.CLS
            else:
                raise NotImplementedError("Only MEAN and CLS pooling types supported")
            self.gguf_writer.add_pooling_type(pooling_type)

    def set_vocab(self):
        tokens, toktypes, tokpre = self.get_vocab_base()
        self.vocab_size = len(tokens)

        # we need this to validate the size of the token_type embeddings
        # though currently we are passing all zeros to the token_type embeddings
        self.gguf_writer.add_token_type_count(2)  # "Sequence A" or "Sequence B"

        # convert to phantom space vocab
        def phantom(tok):
            if tok.startswith("[") and tok.endswith("]"):
                return tok
            if tok.startswith("##"):
                return tok[2:]
            return "\u2581" + tok
        tokens = list(map(phantom, tokens))

        # add vocab to gguf
        self.gguf_writer.add_tokenizer_model("bert")
        self.gguf_writer.add_tokenizer_pre(tokpre)
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_types(toktypes)

        # handle special tokens
        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        # we are only using BERT for embeddings so we don't need the pooling layer
        if name in ("embeddings.position_ids", "pooler.dense.weight", "pooler.dense.bias"):
            return [] # we don't need these

        return [(self.map_tensor_name(name), data_torch)]


@Model.register("NomicBertModel")
class NomicBertModel(BertModel):
    model_arch = gguf.MODEL_ARCH.NOMIC_BERT

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # the HF config claims n_ctx=8192, but it uses RoPE scaling
        self.hparams["n_ctx"] = 2048

        # SwigLU activation
        assert self.hparams["activation_function"] == "swiglu"
        # this doesn't do anything in the HF version
        assert self.hparams["causal"] is False
        # no bias tensors
        assert self.hparams["qkv_proj_bias"] is False
        assert self.hparams["mlp_fc1_bias"] is False
        assert self.hparams["mlp_fc2_bias"] is False
        # norm at end of layer
        assert self.hparams["prenorm"] is False
        # standard RoPE
        assert self.hparams["rotary_emb_fraction"] == 1.0
        assert self.hparams["rotary_emb_interleaved"] is False
        assert self.hparams["rotary_emb_scale_base"] is None

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_rope_freq_base(self.hparams["rotary_emb_base"])


@Model.register("XLMRobertaModel")
class XLMRobertaModel(BertModel):
    model_arch = gguf.MODEL_ARCH.BERT

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # we need the pad_token_id to know how to chop down position_embd matrix
        if (pad_token_id := self.hparams.get("pad_token_id")) is not None:
            self._position_offset = 1 + pad_token_id
            if "max_position_embeddings" in self.hparams:
                self.hparams["max_position_embeddings"] -= self._position_offset
        else:
            self._position_offset = None

    def set_vocab(self):
        # to avoid TypeError: Descriptors cannot be created directly
        # exception when importing sentencepiece_model_pb2
        os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
        from sentencepiece import SentencePieceProcessor
        from sentencepiece import sentencepiece_model_pb2 as model

        tokenizer_path = self.dir_model / 'sentencepiece.bpe.model'
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"File not found: {tokenizer_path}")

        sentencepiece_model = model.ModelProto()  # pyright: ignore[reportAttributeAccessIssue]
        sentencepiece_model.ParseFromString(open(tokenizer_path, "rb").read())
        assert sentencepiece_model.trainer_spec.model_type == 1  # UNIGRAM

        add_prefix = sentencepiece_model.normalizer_spec.add_dummy_prefix
        remove_whitespaces = sentencepiece_model.normalizer_spec.remove_extra_whitespaces
        precompiled_charsmap = sentencepiece_model.normalizer_spec.precompiled_charsmap

        tokenizer = SentencePieceProcessor()
        tokenizer.LoadFromFile(str(tokenizer_path))

        vocab_size = self.hparams.get('vocab_size', tokenizer.vocab_size())

        tokens: list[bytes] = [f"[PAD{i}]".encode("utf-8") for i in range(vocab_size)]
        scores: list[float] = [-10000.0] * vocab_size
        toktypes: list[int] = [SentencePieceTokenTypes.UNUSED] * vocab_size

        for token_id in range(tokenizer.vocab_size()):
            piece = tokenizer.IdToPiece(token_id)
            text = piece.encode("utf-8")
            score = tokenizer.GetScore(token_id)

            toktype = SentencePieceTokenTypes.NORMAL
            if tokenizer.IsUnknown(token_id):
                toktype = SentencePieceTokenTypes.UNKNOWN
            elif tokenizer.IsControl(token_id):
                toktype = SentencePieceTokenTypes.CONTROL
            elif tokenizer.IsUnused(token_id):
                toktype = SentencePieceTokenTypes.UNUSED
            elif tokenizer.IsByte(token_id):
                toktype = SentencePieceTokenTypes.BYTE

            tokens[token_id] = text
            scores[token_id] = score
            toktypes[token_id] = toktype

        if vocab_size > len(tokens):
            pad_count = vocab_size - len(tokens)
            logger.debug(f"Padding vocab with {pad_count} token(s) - [PAD1] through [PAD{pad_count}]")
            for i in range(1, pad_count + 1):
                tokens.append(bytes(f"[PAD{i}]", encoding="utf-8"))
                scores.append(-1000.0)
                toktypes.append(SentencePieceTokenTypes.UNUSED)

        # realign tokens (see HF tokenizer code)
        tokens = [b'<s>', b'<pad>', b'</s>', b'<unk>'] + tokens[3:-1]
        scores = [0.0, 0.0, 0.0, 0.0] + scores[3:-1]
        toktypes = [
            SentencePieceTokenTypes.CONTROL,
            SentencePieceTokenTypes.CONTROL,
            SentencePieceTokenTypes.CONTROL,
            SentencePieceTokenTypes.UNKNOWN,
        ] + toktypes[3:-1]

        self.gguf_writer.add_tokenizer_model("t5")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)
        self.gguf_writer.add_add_space_prefix(add_prefix)
        self.gguf_writer.add_token_type_count(1)
        self.gguf_writer.add_remove_extra_whitespaces(remove_whitespaces)
        if precompiled_charsmap:
            self.gguf_writer.add_precompiled_charsmap(precompiled_charsmap)

        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)

        self.gguf_writer.add_add_bos_token(True)
        self.gguf_writer.add_add_eos_token(True)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # position embeddings start at pad_token_id + 1, so just chop down the weight tensor
        if name == "embeddings.position_embeddings.weight":
            if self._position_offset is not None:
                data_torch = data_torch[self._position_offset:,:]

        return super().modify_tensors(data_torch, name, bid)


@Model.register("GemmaForCausalLM")
class GemmaModel(Model):
    model_arch = gguf.MODEL_ARCH.GEMMA

    def set_vocab(self):
        self._set_vocab_sentencepiece()

        # TODO: these special tokens should be exported only for the CodeGemma family
        special_vocab = gguf.SpecialVocab(self.dir_model, load_merges=False,
                                          special_token_types = ['prefix', 'suffix', 'middle', 'fsep', 'eot'])
        special_vocab._set_special_token("prefix", 67)
        special_vocab._set_special_token("suffix", 69)
        special_vocab._set_special_token("middle", 68)
        special_vocab._set_special_token("fsep",   70)
        special_vocab._set_special_token("eot",    107)
        special_vocab.chat_template = None  # do not add it twice
        special_vocab.add_to_gguf(self.gguf_writer)

        self.gguf_writer.add_add_space_prefix(False)

    def set_gguf_parameters(self):
        hparams = self.hparams
        block_count = hparams["num_hidden_layers"]

        self.gguf_writer.add_context_length(hparams["max_position_embeddings"])
        self.gguf_writer.add_embedding_length(hparams["hidden_size"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_feed_forward_length(hparams["intermediate_size"])
        self.gguf_writer.add_head_count(hparams["num_attention_heads"])
        self.gguf_writer.add_head_count_kv(self.hparams["num_key_value_heads"] if "num_key_value_heads" in hparams else hparams["num_attention_heads"])
        self.gguf_writer.add_layer_norm_rms_eps(self.hparams["rms_norm_eps"])
        self.gguf_writer.add_key_length(hparams["head_dim"])
        self.gguf_writer.add_value_length(hparams["head_dim"])
        self.gguf_writer.add_file_type(self.ftype)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        # lm_head is not used in llama.cpp, while autoawq will include this tensor in model
        # To prevent errors, skip loading lm_head.weight.
        if name == "lm_head.weight":
            logger.debug(f"Skipping get tensor {name!r} in safetensors so that convert can end normally.")
            return []

        # ref: https://github.com/huggingface/transformers/blob/fc37f38915372c15992b540dfcbbe00a916d4fc6/src/transformers/models/gemma/modeling_gemma.py#L89
        if name.endswith("norm.weight"):
            data_torch = data_torch + 1

        return [(self.map_tensor_name(name), data_torch)]


@Model.register("Gemma2ForCausalLM")
class Gemma2Model(Model):
    model_arch = gguf.MODEL_ARCH.GEMMA2

    def set_vocab(self):
        self._set_vocab_sentencepiece()

        self.gguf_writer.add_add_space_prefix(False)

    def set_gguf_parameters(self):
        hparams = self.hparams
        block_count = hparams["num_hidden_layers"]

        self.gguf_writer.add_context_length(hparams["max_position_embeddings"])
        self.gguf_writer.add_embedding_length(hparams["hidden_size"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_feed_forward_length(hparams["intermediate_size"])
        self.gguf_writer.add_head_count(hparams["num_attention_heads"])
        self.gguf_writer.add_head_count_kv(self.hparams["num_key_value_heads"] if "num_key_value_heads" in hparams else hparams["num_attention_heads"])
        self.gguf_writer.add_layer_norm_rms_eps(self.hparams["rms_norm_eps"])
        self.gguf_writer.add_key_length(hparams["head_dim"])
        self.gguf_writer.add_value_length(hparams["head_dim"])
        self.gguf_writer.add_file_type(self.ftype)
        self.gguf_writer.add_attn_logit_softcapping(
            self.hparams["attn_logit_softcapping"]
        )
        self.gguf_writer.add_final_logit_softcapping(
            self.hparams["final_logit_softcapping"]
        )
        self.gguf_writer.add_sliding_window(self.hparams["sliding_window"])

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        # lm_head is not used in llama.cpp, while autoawq will include this tensor in model
        # To prevent errors, skip loading lm_head.weight.
        if name == "lm_head.weight":
            logger.debug(f"Skipping get tensor {name!r} in safetensors so that convert can end normally.")
            return []

        # ref: https://github.com/huggingface/transformers/blob/fc37f38915372c15992b540dfcbbe00a916d4fc6/src/transformers/models/gemma/modeling_gemma.py#L89
        if name.endswith("norm.weight"):
            data_torch = data_torch + 1

        return [(self.map_tensor_name(name), data_torch)]


class Gemma4BaseModel(Model):
    model_arch = gguf.MODEL_ARCH.GEMMA4

    def _text_hparams(self) -> dict[str, Any]:
        text_hparams = self.hparams.get("text_config")
        if isinstance(text_hparams, dict):
            return text_hparams
        return self.hparams

    def _arch_name(self) -> str:
        return gguf.MODEL_ARCH_NAMES[self.model_arch]

    def find_hparam(self, keys: Iterable[str], optional: bool = False) -> Any:
        text_hparams = self.hparams.get("text_config")
        if isinstance(text_hparams, dict):
            for key in keys:
                if key in text_hparams:
                    return text_hparams[key]
        return super().find_hparam(keys, optional)

    def set_vocab(self):
        vocab = gguf.LlamaHfVocab(self.dir_model)
        tokens = []
        scores = []
        toktypes = []
        visible_tokens = {
            "<|channel>",
            "<channel|>",
            "<|tool_call>",
            "<tool_call|>",
            "<|tool_response>",
            "<tool_response|>",
            "<|\"|>",
        }

        for text, score, toktype in vocab.all_tokens():
            tokens.append(text)
            scores.append(score)
            text_str = text.decode()
            if text_str in visible_tokens:
                toktypes.append(gguf.TokenType.USER_DEFINED)
                logger.info(f"Token {text_str!r} is set to USER_DEFINED")
            else:
                toktypes.append(toktype)

        assert len(tokens) == vocab.vocab_size

        self.gguf_writer.add_tokenizer_model("gemma4")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(self.dir_model, load_merges=True)
        special_vocab.add_to_gguf(self.gguf_writer)
        self.gguf_writer.add_add_space_prefix(False)
        self.gguf_writer.add_add_bos_token(True)


@Model.register("Gemma4ForConditionalGeneration")
class Gemma4Model(Gemma4BaseModel):
    model_arch = gguf.MODEL_ARCH.GEMMA4

    def set_gguf_parameters(self):
        hparams = self._text_hparams()
        block_count = hparams["num_hidden_layers"]
        arch = self._arch_name()

        self.gguf_writer.add_context_length(hparams["max_position_embeddings"])
        self.gguf_writer.add_embedding_length(hparams["hidden_size"])
        self.gguf_writer.add_block_count(block_count)
        self.gguf_writer.add_head_count(hparams["num_attention_heads"])
        self.gguf_writer.add_layer_norm_rms_eps(hparams["rms_norm_eps"])
        self.gguf_writer.add_file_type(self.ftype)

        swa_layers = [layer_type == "sliding_attention" for layer_type in hparams["layer_types"]]
        self.gguf_writer.add_sliding_window(hparams["sliding_window"])
        self.gguf_writer.add_sliding_window_pattern(swa_layers)

        num_kv_shared_layers = hparams.get("num_kv_shared_layers", 0)
        self.gguf_writer.add_shared_kv_layers(num_kv_shared_layers)

        n_ff = hparams["intermediate_size"]
        if hparams.get("use_double_wide_mlp", False):
            first_kv_shared_layer_idx = block_count - num_kv_shared_layers
            n_ff_arr = [n_ff if il < first_kv_shared_layer_idx else n_ff * 2 for il in range(block_count)]
            self.gguf_writer.add_feed_forward_length(n_ff_arr)
        else:
            self.gguf_writer.add_feed_forward_length(n_ff)

        expert_intermediate_size = hparams.get("expert_intermediate_size") or hparams.get("moe_intermediate_size")
        if expert_intermediate_size is not None:
            self.gguf_writer.add_expert_feed_forward_length(expert_intermediate_size)

        n_pl_embd = hparams.get("hidden_size_per_layer_input") or 0
        self.gguf_writer.add_embedding_length_per_layer_input(n_pl_embd)

        head_dim_full = int(hparams["global_head_dim"])
        head_dim_swa = int(hparams["head_dim"])
        self.gguf_writer.add_key_length(head_dim_full)
        self.gguf_writer.add_value_length(head_dim_full)
        self.gguf_writer.add_uint32(f"{arch}.attention.key_length_swa", head_dim_swa)
        self.gguf_writer.add_uint32(f"{arch}.attention.value_length_swa", head_dim_swa)

        num_kv_full = hparams.get("num_global_key_value_heads")
        num_kv_swa = hparams.get("num_key_value_heads")
        if num_kv_full is not None and num_kv_swa is not None:
            kv_heads = [num_kv_swa if is_swa else num_kv_full for is_swa in swa_layers]
            self.gguf_writer.add_head_count_kv(kv_heads)
        elif num_kv_swa is not None:
            self.gguf_writer.add_head_count_kv(num_kv_swa)

        rope_parameters = hparams.get("rope_parameters", {})
        rope_full = rope_parameters.get("full_attention", {})
        rope_swa = rope_parameters.get("sliding_attention", {})
        self.gguf_writer.add_rope_dimension_count(head_dim_full)
        partial_rotary_factor_swa = float(rope_swa.get("partial_rotary_factor", hparams.get("partial_rotary_factor", 1.0)))
        self.gguf_writer.add_uint32(f"{arch}.rope.dimension_count_swa", int(head_dim_swa * partial_rotary_factor_swa))
        self.gguf_writer.add_rope_freq_base(float(rope_full.get("rope_theta", 1000000.0)))
        self.gguf_writer.add_float32(f"{arch}.rope.freq_base_swa", float(rope_swa.get("rope_theta", 10000.0)))

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        hparams = self._text_hparams()
        rope_params_full = hparams["rope_parameters"]["full_attention"]
        assert rope_params_full["rope_type"] == "proportional"

        head_dim_full = int(hparams["global_head_dim"])
        partial_rotary_factor_full = rope_params_full["partial_rotary_factor"]
        n_rot_full = int(head_dim_full * partial_rotary_factor_full / 2)
        n_unrot_full = int(head_dim_full / 2) - n_rot_full
        values = [1.0] * n_rot_full + [1e30] * n_unrot_full
        rope_freqs_full = torch.tensor(values, dtype=torch.float32)
        yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FREQS), rope_freqs_full)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.endswith("per_dim_scale") or name.endswith("layer_scalar"):
            name = name + ".weight"

        if "language_model." not in name and "rope_freqs" not in name:
            return []

        name = name.replace("language_model.", "")

        if name == "lm_head.weight":
            logger.debug(f"Skipping get tensor {name!r} in safetensors so that convert can end normally.")
            return []

        if name.endswith("router.scale"):
            return [(self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE_INP, bid, ".scale"), data_torch)]

        if ".per_expert_scale" in name:
            return [(self.format_tensor_name(gguf.MODEL_TENSOR.FFN_DOWN_EXP, bid, ".scale"), data_torch)]

        if ".experts." in name and not name.endswith(".weight"):
            name += ".weight"

        return [(self.map_tensor_name(name), data_torch)]


@Model.register("Gemma4AssistantForCausalLM", "Gemma4UnifiedAssistantForCausalLM")
class Gemma4AssistantModel(Gemma4BaseModel):
    model_arch = gguf.MODEL_ARCH.GEMMA4_MTP

    _root_tensor_map = {
        "model.embed_tokens.weight": "token_embd.weight",
        "model.norm.weight": "output_norm.weight",
        "pre_projection.weight": "mtp_pre_proj.weight",
        "post_projection.weight": "mtp_post_proj.weight",
        "masked_embedding.centroids.weight": "mtp_centroids.weight",
        "masked_embedding.token_ordering": "mtp_token_ordering.weight",
        "token_ordering": "mtp_token_ordering.weight",
        "token_ordering.weight": "mtp_token_ordering.weight",
        "model.token_ordering": "mtp_token_ordering.weight",
        "model.token_ordering.weight": "mtp_token_ordering.weight",
        "centroids": "mtp_centroids.weight",
        "centroids.weight": "mtp_centroids.weight",
        "model.centroids": "mtp_centroids.weight",
        "model.centroids.weight": "mtp_centroids.weight",
    }

    _layer_tensor_map = {
        "input_layernorm.weight": "attn_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "post_attention_layernorm.weight": "post_attention_norm.weight",
        "pre_feedforward_layernorm.weight": "ffn_norm.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
        "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
        "layer_scalar": "layer_output_scale.weight",
        "layer_scalar.weight": "layer_output_scale.weight",
    }

    def set_gguf_parameters(self):
        hparams = self._text_hparams()
        arch = self._arch_name()
        sliding_pattern = [layer_type == "sliding_attention" for layer_type in hparams["layer_types"]]

        head_dim_swa = int(hparams["head_dim"])
        head_dim_full = int(hparams.get("global_head_dim") or head_dim_swa)
        n_kv_swa = int(hparams["num_key_value_heads"])
        n_kv_full = int(hparams.get("num_global_key_value_heads") or n_kv_swa)
        n_kv = [n_kv_swa if is_sliding else n_kv_full for is_sliding in sliding_pattern]

        self.gguf_writer.add_context_length(int(hparams["max_position_embeddings"]))
        self.gguf_writer.add_embedding_length(int(hparams["hidden_size"]))
        self.gguf_writer.add_block_count(int(hparams["num_hidden_layers"]))
        self.gguf_writer.add_feed_forward_length(int(hparams["intermediate_size"]))
        self.gguf_writer.add_head_count(int(hparams["num_attention_heads"]))
        self.gguf_writer.add_head_count_kv(n_kv)
        self.gguf_writer.add_key_length(head_dim_full)
        self.gguf_writer.add_value_length(head_dim_full)
        self.gguf_writer.add_uint32(f"{arch}.attention.key_length_swa", head_dim_swa)
        self.gguf_writer.add_uint32(f"{arch}.attention.value_length_swa", head_dim_swa)
        self.gguf_writer.add_layer_norm_rms_eps(float(hparams["rms_norm_eps"]))
        self.gguf_writer.add_sliding_window(int(hparams["sliding_window"]))
        self.gguf_writer.add_array(f"{arch}.attention.sliding_window_pattern", sliding_pattern)
        self.gguf_writer.add_rope_dimension_count(head_dim_full)
        self.gguf_writer.add_uint32(f"{arch}.rope.dimension_count_swa", head_dim_swa)

        rope_parameters = hparams.get("rope_parameters", {})
        rope_full = rope_parameters.get("full_attention", {})
        rope_swa = rope_parameters.get("sliding_attention", {})
        self.gguf_writer.add_rope_freq_base(float(rope_full.get("rope_theta", 1000000.0)))
        self.gguf_writer.add_float32(f"{arch}.rope.freq_base_swa", float(rope_swa.get("rope_theta", 10000.0)))

        self.gguf_writer.add_uint32(f"{arch}.backbone_embedding_length", int(self.hparams["backbone_hidden_size"]))
        self.gguf_writer.add_bool(f"{arch}.use_ordered_embeddings", bool(self.hparams.get("use_ordered_embeddings", False)))
        self.gguf_writer.add_uint32(f"{arch}.centroid_count", int(self.hparams.get("num_centroids", 0)))
        self.gguf_writer.add_uint32(f"{arch}.centroid_top_k", int(self.hparams.get("centroid_intermediate_top_k", 0)))
        self.gguf_writer.add_file_type(self.ftype)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        mapped_name = self._root_tensor_map.get(name)
        if mapped_name is not None:
            if mapped_name == "mtp_token_ordering.weight":
                n_vocab = int(data_torch.shape[0])
                n_centroids = int(self.hparams.get("num_centroids", 2048))
                tokens_per_centroid = n_vocab // n_centroids
                inv_ordering = torch.zeros(n_vocab, dtype=torch.int32)
                tok_ord_i32 = data_torch.to(dtype=torch.int64)
                inv_ordering[tok_ord_i32] = torch.arange(n_vocab, dtype=torch.int32)
                token_to_centroid = (inv_ordering // tokens_per_centroid).to(dtype=torch.int32)
                return [(mapped_name, token_to_centroid)]
            return [(mapped_name, data_torch)]

        prefix = "model.layers."
        if not name.startswith(prefix):
            raise ValueError(f"Unsupported Gemma 4 assistant tensor: {name}")

        layer_id, suffix = name[len(prefix):].split(".", 1)
        mapped_suffix = self._layer_tensor_map.get(suffix)
        if mapped_suffix is None:
            raise ValueError(f"Unsupported Gemma 4 assistant tensor: {name}")

        return [(f"blk.{layer_id}.{mapped_suffix}", data_torch)]


@Model.register("Starcoder2ForCausalLM")
class StarCoder2Model(Model):
    model_arch = gguf.MODEL_ARCH.STARCODER2


@Model.register("MambaForCausalLM", "MambaLMHeadModel")
class MambaModel(Model):
    model_arch = gguf.MODEL_ARCH.MAMBA

    def set_vocab(self):
        vocab_size = self.hparams["vocab_size"]
        # Round vocab size to next multiple of 8
        pad_vocab = self.hparams.get("pad_vocab_size_multiple", 8)
        # pad using ceiling division
        # ref: https://stackoverflow.com/a/17511341/22827863
        vocab_size = -(vocab_size // -pad_vocab) * pad_vocab
        self.hparams["vocab_size"] = vocab_size

        if (self.dir_model / "tokenizer.json").is_file():
            self._set_vocab_gpt2()
        elif (self.dir_model / "tokenizer.model").is_file():
            self._set_vocab_sentencepiece()
        else:
            # Use the GPT-NeoX tokenizer when no tokenizer files are present
            self._set_vocab_builtin("gpt-neox", vocab_size)

    def set_gguf_parameters(self):
        d_model = self.find_hparam(["hidden_size",       "d_model"])
        d_conv  = self.find_hparam(["conv_kernel",       "d_conv"],  optional=True) or 4
        d_inner = self.find_hparam(["intermediate_size", "d_inner"], optional=True) or 2 * d_model
        d_state = self.find_hparam(["state_size",        "d_state"], optional=True) or 16
        # ceiling division
        # ref: https://stackoverflow.com/a/17511341/22827863
        # ref: https://github.com/state-spaces/mamba/blob/ce59daea3a090d011d6476c6e5b97f6d58ddad8b/mamba_ssm/modules/mamba_simple.py#L58
        dt_rank      = self.find_hparam(["time_step_rank",     "dt_rank"],      optional=True) or -(d_model // -16)
        rms_norm_eps = self.find_hparam(["layer_norm_epsilon", "rms_norm_eps"], optional=True) or 1e-5

        # Fail early for models which don't have a block expansion factor of 2
        assert d_inner == 2 * d_model

        self.gguf_writer.add_context_length(2**20) # arbitrary value; for those who use the default
        self.gguf_writer.add_embedding_length(d_model)
        self.gguf_writer.add_feed_forward_length(0) # unused, but seemingly required when loading
        self.gguf_writer.add_head_count(0) # unused, but seemingly required when loading
        self.gguf_writer.add_block_count(self.hparams["n_layer"])
        self.gguf_writer.add_ssm_conv_kernel(d_conv)
        self.gguf_writer.add_ssm_inner_size(d_inner)
        self.gguf_writer.add_ssm_state_size(d_state)
        self.gguf_writer.add_ssm_time_step_rank(dt_rank)
        self.gguf_writer.add_layer_norm_rms_eps(rms_norm_eps)
        self.gguf_writer.add_file_type(self.ftype)

    _tok_embd = None

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        output_name = self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT)
        tok_embd_name = self.format_tensor_name(gguf.MODEL_TENSOR.TOKEN_EMBD)

        new_name = self.map_tensor_name(name)

        if name.endswith(".A_log"):
            logger.debug("A_log --> A ==> " + new_name)
            data_torch = -torch.exp(data_torch)

        # assuming token_embd.weight is seen before output.weight
        if self._tok_embd is not None and new_name == output_name:
            if torch.equal(self._tok_embd, data_torch):
                logger.debug(f"{output_name} is equivalent to {tok_embd_name}, omitting")
                return []
        elif new_name == tok_embd_name:
            self._tok_embd = data_torch

        return [(new_name, data_torch)]

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        if bid is not None and new_name in (
            self.format_tensor_name(
                n, bid, ".weight" if name.endswith(".weight") else ""
            )
            for n in [
                gguf.MODEL_TENSOR.SSM_CONV1D,
                gguf.MODEL_TENSOR.SSM_X,
                gguf.MODEL_TENSOR.SSM_DT,
                gguf.MODEL_TENSOR.SSM_A,
                gguf.MODEL_TENSOR.SSM_D,
            ]
        ):
            return gguf.GGMLQuantizationType.F32

        return super().tensor_force_quant(name, new_name, bid, n_dims)


@Model.register("CohereForCausalLM")
class CommandR2Model(Model):
    model_arch = gguf.MODEL_ARCH.COMMAND_R

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # max_position_embeddings = 8192 in config.json but model was actually
        # trained on 128k context length
        # aya-23 models don't have model_max_length specified
        self.hparams["max_position_embeddings"] = self.find_hparam(["model_max_length", "max_position_embeddings"])

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_logit_scale(self.hparams["logit_scale"])
        self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.NONE)


@Model.register("Cohere2MoeForCausalLM")
class Cohere2MoeModel(Model):
    model_arch = gguf.MODEL_ARCH.COHERE2_MOE

    _experts: list[dict[str, Tensor]] | None = None

    def set_gguf_parameters(self):
        saved_intermediate_size = self.hparams["intermediate_size"]
        saved_num_experts_per_tok = self.hparams.pop("num_experts_per_tok")
        self.hparams["intermediate_size"] = self.hparams["prefix_dense_intermediate_size"]
        super().set_gguf_parameters()
        self.hparams["intermediate_size"] = saved_intermediate_size
        self.hparams["num_experts_per_tok"] = saved_num_experts_per_tok
        hparams = self.hparams

        self.gguf_writer.add_vocab_size(hparams["vocab_size"])
        self.gguf_writer.add_logit_scale(hparams.get("logit_scale", 1.0))
        self.gguf_writer.add_sliding_window(hparams["sliding_window"])
        self.gguf_writer.add_sliding_window_pattern([
            layer_type == "sliding_attention"
            for layer_type in hparams["layer_types"]
        ])
        self.gguf_writer.add_rope_dimension_count(hparams.get("head_dim", hparams["hidden_size"] // hparams["num_attention_heads"]))
        self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.NONE)

        self.gguf_writer.add_expert_feed_forward_length(hparams["intermediate_size"])
        self.gguf_writer.add_leading_dense_block_count(hparams["first_k_dense_replace"])
        self.gguf_writer.add_expert_count(hparams["num_experts"])
        self.gguf_writer.add_expert_used_count(hparams["num_experts_per_tok"])
        self.gguf_writer.add_expert_weights_norm(bool(hparams.get("norm_topk_prob", False)))

        expert_selection_fn = hparams.get("expert_selection_fn", "softmax")
        if expert_selection_fn != "sigmoid":
            raise ValueError(f"Unsupported Cohere2-MoE expert_selection_fn={expert_selection_fn!r}")
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)

        if hparams.get("num_shared_experts", 0) != 0:
            raise ValueError("Cohere2-MoE shared experts are not supported in this GGUF converter yet")

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # Cohere2-MoE HF tensors already use the interleaved RoPE layout expected here.

        if ".mlp.experts." in name:
            n_experts = self.hparams["num_experts"]
            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch

            if len(self._experts[bid]) < n_experts * 3:
                return []

            tensors: list[tuple[str, Tensor]] = []
            for src, dst in [
                ("gate_proj", "gate_proj"),
                ("down_proj", "down_proj"),
                ("up_proj", "up_proj"),
            ]:
                datas: list[Tensor] = []
                for xid in range(n_experts):
                    ename = f"model.layers.{bid}.mlp.experts.{xid}.{src}.weight"
                    datas.append(self._experts[bid][ename])
                    del self._experts[bid][ename]

                merged_name = f"model.layers.{bid}.mlp.experts.{dst}.weight"
                tensors.append((self.map_tensor_name(merged_name), torch.stack(datas, dim=0)))
            yield from tensors
            return

        if name == "model.embed_tokens.weight":
            yield self.map_tensor_name(name), data_torch
            if self.tensor_names is None or "lm_head.weight" not in self.tensor_names:
                yield self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT, suffix=".weight"), data_torch
            return

        yield self.map_tensor_name(name), data_torch


@Model.register("OlmoForCausalLM")
@Model.register("OLMoForCausalLM")
class OlmoModel(Model):
    model_arch = gguf.MODEL_ARCH.OLMO

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_layer_norm_eps(1e-5)
        clip_qkv = self.hparams.get("clip_qkv")
        if clip_qkv is not None:
            self.gguf_writer.add_clamp_kqv(clip_qkv)

    # Same as super class, but permuting q_proj, k_proj
    # Copied from: LlamaModel
    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        n_head = self.hparams["num_attention_heads"]
        n_kv_head = self.hparams.get("num_key_value_heads")

        if name.endswith("q_proj.weight"):
            data_torch = LlamaModel.permute(data_torch, n_head, n_head)
        if name.endswith("k_proj.weight"):
            data_torch = LlamaModel.permute(data_torch, n_head, n_kv_head)

        return [(self.map_tensor_name(name), data_torch)]


@Model.register("JinaBertModel", "JinaBertForMaskedLM")
class JinaBertV2Model(BertModel):
    model_arch = gguf.MODEL_ARCH.JINA_BERT_V2

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.intermediate_size = self.hparams["intermediate_size"]

    def get_tensors(self):
        for name, data in super().get_tensors():
            if 'gated_layer' in name:
                d1 = data[:self.intermediate_size, :]
                name1 = name.replace('gated_layers', 'gated_layers_w')
                name1 = name1.replace('up_gated_layer', 'gated_layers_v')
                d2 = data[self.intermediate_size:, :]
                name2 = name.replace('gated_layers', 'gated_layers_v')
                name2 = name2.replace('up_gated_layer', 'gated_layers_w')
                yield name1, d1
                yield name2, d2
                continue

            yield name, data

    def set_vocab(self):
        tokenizer_class = 'BertTokenizer'
        with open(self.dir_model / "tokenizer_config.json", "r", encoding="utf-8") as f:
            tokenizer_class = json.load(f)['tokenizer_class']

        if tokenizer_class == 'BertTokenizer':
            super().set_vocab()
        elif tokenizer_class == 'RobertaTokenizer':
            self._set_vocab_gpt2()
            self.gguf_writer.add_token_type_count(2)
        else:
            raise NotImplementedError(f'Tokenizer {tokenizer_class} is not supported for JinaBertModel')
        self.gguf_writer.add_add_bos_token(True)
        self.gguf_writer.add_add_eos_token(True)


@Model.register("OpenELMForCausalLM")
class OpenELMModel(Model):
    model_arch = gguf.MODEL_ARCH.OPENELM

    @staticmethod
    def _make_divisible(v: float | int, divisor: int) -> int:
        # ref: https://huggingface.co/apple/OpenELM-270M-Instruct/blob/eb111ff2e6724348e5b905984063d4064d4bc579/configuration_openelm.py#L34-L38
        new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
        # Make sure that round down does not go down by more than 10%.
        if new_v < 0.9 * v:
            new_v += divisor
        return new_v

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        ffn_multipliers: list[float] = self.hparams["ffn_multipliers"]
        ffn_dim_divisor: int = self.hparams["ffn_dim_divisor"]
        self._n_embd: int = self.hparams["model_dim"]
        self._num_kv_heads: list[int] = self.hparams["num_kv_heads"]
        self._num_query_heads: list[int] = self.hparams["num_query_heads"]
        self._ffn_dims: list[int] = [
            OpenELMModel._make_divisible(multiplier * self._n_embd, ffn_dim_divisor)
            for multiplier in ffn_multipliers
        ]
        assert isinstance(self._num_kv_heads, list) and isinstance(self._num_kv_heads[0], int)
        assert isinstance(self._num_query_heads, list) and isinstance(self._num_query_heads[0], int)

    # Uses the tokenizer from meta-llama/Llama-2-7b-hf
    def set_vocab(self):
        try:
            self._set_vocab_sentencepiece()
        except FileNotFoundError:
            self._set_vocab_builtin("llama-spm", self.hparams["vocab_size"])

    def set_gguf_parameters(self):
        n_embd = self._n_embd
        head_dim = self.hparams["head_dim"]
        rot_pct = 1.0
        assert self.block_count == len(self._num_kv_heads)
        assert self.block_count == len(self._num_query_heads)
        assert self.block_count == len(self._ffn_dims)

        self.gguf_writer.add_block_count(self.block_count)
        self.gguf_writer.add_context_length(self.hparams["max_context_length"])
        self.gguf_writer.add_embedding_length(n_embd)
        self.gguf_writer.add_feed_forward_length(self._ffn_dims)
        self.gguf_writer.add_head_count(self._num_query_heads)
        self.gguf_writer.add_head_count_kv(self._num_kv_heads)
        self.gguf_writer.add_rope_freq_base(self.hparams["rope_freq_constant"])
        # https://huggingface.co/apple/OpenELM-270M-Instruct/blob/c401df2/modeling_openelm.py#L30
        self.gguf_writer.add_layer_norm_rms_eps(1e-6)
        self.gguf_writer.add_rope_dimension_count(int(rot_pct * head_dim))
        self.gguf_writer.add_key_length(head_dim)
        self.gguf_writer.add_value_length(head_dim)
        self.gguf_writer.add_file_type(self.ftype)

    def find_hparam(self, keys: Iterable[str], optional: bool = False) -> Any:
        if "n_layers" in keys:
            return self.hparams["num_transformer_layers"]

        return super().find_hparam(keys, optional)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:

        # split ff
        if bid is not None and name == f"transformer.layers.{bid}.ffn.proj_1.weight":
            ff_dim = self._ffn_dims[bid]
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE, bid), data_torch[:ff_dim])
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.FFN_UP, bid), data_torch[ff_dim:])
            return

        yield (self.map_tensor_name(name), data_torch)


@Model.register("ArcticForCausalLM")
class ArcticModel(Model):
    model_arch = gguf.MODEL_ARCH.ARCTIC

    def set_vocab(self):
        # The reason for using a custom implementation here is that the
        # snowflake-arctic-instruct model redefined tokens 31998 and 31999 from
        # tokenizer.model and used them as BOS and EOS instead of adding new tokens.
        from sentencepiece import SentencePieceProcessor

        tokenizer_path = self.dir_model / 'tokenizer.model'

        if not tokenizer_path.is_file():
            logger.error(f'Error: Missing {tokenizer_path}')
            sys.exit(1)

        # Read the whole vocabulary from the tokenizer.model file
        tokenizer = SentencePieceProcessor()
        tokenizer.LoadFromFile(str(tokenizer_path))

        vocab_size = self.hparams.get('vocab_size', tokenizer.vocab_size())

        tokens: list[bytes] = [f"[PAD{i}]".encode("utf-8") for i in range(vocab_size)]
        scores: list[float] = [-10000.0] * vocab_size
        toktypes: list[int] = [SentencePieceTokenTypes.UNUSED] * vocab_size

        for token_id in range(tokenizer.vocab_size()):

            piece = tokenizer.IdToPiece(token_id)
            text = piece.encode("utf-8")
            score = tokenizer.GetScore(token_id)

            toktype = SentencePieceTokenTypes.NORMAL
            if tokenizer.IsUnknown(token_id):
                toktype = SentencePieceTokenTypes.UNKNOWN
            elif tokenizer.IsControl(token_id):
                toktype = SentencePieceTokenTypes.CONTROL
            elif tokenizer.IsUnused(token_id):
                toktype = SentencePieceTokenTypes.UNUSED
            elif tokenizer.IsByte(token_id):
                toktype = SentencePieceTokenTypes.BYTE

            tokens[token_id] = text
            scores[token_id] = score
            toktypes[token_id] = toktype

        # Use the added_tokens_decoder field from tokeniser_config.json as the source
        # of information about added/redefined tokens and modify them accordingly.
        tokenizer_config_file = self.dir_model / 'tokenizer_config.json'
        if tokenizer_config_file.is_file():
            with open(tokenizer_config_file, "r", encoding="utf-8") as f:
                tokenizer_config_json = json.load(f)

                if "added_tokens_decoder" in tokenizer_config_json:
                    added_tokens_decoder = tokenizer_config_json["added_tokens_decoder"]
                    for token_id, token_json in added_tokens_decoder.items():
                        token_id = int(token_id)
                        if token_id >= vocab_size:
                            logger.debug(f'ignore token {token_id}: id is out of range, max={vocab_size - 1}')
                            continue

                        token_content = token_json["content"]
                        token_type = SentencePieceTokenTypes.USER_DEFINED
                        token_score = -10000.0

                        # Map unk_token to UNKNOWN, other special tokens to CONTROL
                        # Set the score to 0.0 as in the original tokenizer.model
                        if ("special" in token_json) and token_json["special"]:
                            if token_content == tokenizer_config_json["unk_token"]:
                                token_type = SentencePieceTokenTypes.UNKNOWN
                            else:
                                token_type = SentencePieceTokenTypes.CONTROL
                            token_score = 0.0

                        logger.info(f"Setting added token {token_id} to '{token_content}' (type: {token_type}, score: {token_score:.2f})")
                        tokens[token_id] = token_content.encode("utf-8")
                        toktypes[token_id] = token_type
                        scores[token_id] = token_score

        self.gguf_writer.add_tokenizer_model("llama")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hparams = self.hparams
        self.gguf_writer.add_vocab_size(hparams["vocab_size"])
        self.gguf_writer.add_rope_dimension_count(hparams["hidden_size"] // hparams["num_attention_heads"])

    _experts: list[dict[str, Tensor]] | None = None

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        n_head = self.hparams["num_attention_heads"]
        n_kv_head = self.hparams.get("num_key_value_heads")

        if name.endswith("q_proj.weight"):
            data_torch = LlamaModel.permute(data_torch, n_head, n_head)
        if name.endswith("k_proj.weight"):
            data_torch = LlamaModel.permute(data_torch, n_head, n_kv_head)

        # process the experts separately
        if name.find("block_sparse_moe.experts") != -1:
            n_experts = self.hparams["num_local_experts"]

            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch

            if len(self._experts[bid]) >= n_experts * 3:
                tensors: list[tuple[str, Tensor]] = []

                # merge the experts into a single 3d tensor
                for wid in ["w1", "w2", "w3"]:
                    datas: list[Tensor] = []

                    for xid in range(n_experts):
                        ename = f"model.layers.{bid}.block_sparse_moe.experts.{xid}.{wid}.weight"
                        datas.append(self._experts[bid][ename])
                        del self._experts[bid][ename]

                    data_torch = torch.stack(datas, dim=0)

                    merged_name = f"layers.{bid}.feed_forward.experts.{wid}.weight"

                    new_name = self.map_tensor_name(merged_name)

                    tensors.append((new_name, data_torch))
                return tensors
            else:
                return []

        return [(self.map_tensor_name(name), data_torch)]

    def prepare_tensors(self):
        super().prepare_tensors()

        if self._experts is not None:
            # flatten `list[dict[str, Tensor]]` into `list[str]`
            experts = [k for d in self._experts for k in d.keys()]
            if len(experts) > 0:
                raise ValueError(f"Unprocessed experts: {experts}")


@Model.register("DeepseekV2ForCausalLM")
@Model.register("DeepseekV3ForCausalLM")
class DeepseekV2Model(Model):
    model_arch = gguf.MODEL_ARCH.DEEPSEEK2

    def set_vocab(self):

        if self.hparams["vocab_size"] == 163840:  # Kimi-K2 model
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                self.dir_model, trust_remote_code=True
            )
            tokpre = self.get_vocab_base_pre(tokenizer)

            # Build merges list using the approach similar to HunYuanMoE
            merges = []
            vocab = {}
            mergeable_ranks = tokenizer.model._mergeable_ranks
            for token, rank in mergeable_ranks.items():
                vocab[QwenModel.token_bytes_to_string(token)] = rank
                if len(token) == 1:
                    continue
                merged = QwenModel.bpe(mergeable_ranks, token, max_rank=rank)
                if len(merged) == 2:
                    merges.append(
                        " ".join(map(QwenModel.token_bytes_to_string, merged))
                    )

            # Build token list
            vocab_size = self.hparams["vocab_size"]
            special_tokens = tokenizer.special_tokens
            reverse_vocab = {
                id_: encoded_tok
                for encoded_tok, id_ in {**vocab, **special_tokens}.items()
            }
            tokens: list[str] = []
            toktypes: list[int] = []

            for i in range(vocab_size):
                if i not in reverse_vocab:
                    tokens.append(f"[PAD{i}]")
                    toktypes.append(gguf.TokenType.UNUSED)
                else:
                    token = reverse_vocab[i]
                    tokens.append(token)
                    if i in special_tokens.values():
                        toktypes.append(gguf.TokenType.CONTROL)
                    else:
                        toktypes.append(gguf.TokenType.NORMAL)

            self.gguf_writer.add_tokenizer_model("gpt2")
            self.gguf_writer.add_tokenizer_pre(tokpre)
            self.gguf_writer.add_token_list(tokens)
            self.gguf_writer.add_token_types(toktypes)
            self.gguf_writer.add_token_merges(merges)

            special_vocab = gguf.SpecialVocab(self.dir_model, load_merges=False)
            special_vocab.add_to_gguf(self.gguf_writer)
        else:
            self._set_vocab_gpt2()

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hparams = self.hparams

        self.gguf_writer.add_leading_dense_block_count(hparams.get("first_k_dense_replace", 0))
        self.gguf_writer.add_vocab_size(hparams["vocab_size"])
        if "q_lora_rank" in hparams and hparams["q_lora_rank"] is not None:
            self.gguf_writer.add_q_lora_rank(hparams["q_lora_rank"])
        if hparams.get("kv_lora_rank") is not None:
            self.gguf_writer.add_kv_lora_rank(hparams["kv_lora_rank"])
        key_length = hparams.get("head_dim")
        if key_length is None:
            key_length = hparams["qk_nope_head_dim"] + hparams["qk_rope_head_dim"]
        self.gguf_writer.add_key_length(key_length)
        self.gguf_writer.add_value_length(hparams.get("v_head_dim", key_length))
        self.gguf_writer.add_expert_feed_forward_length(hparams["moe_intermediate_size"])
        self.gguf_writer.add_expert_count(hparams["n_routed_experts"])
        self.gguf_writer.add_expert_shared_count(hparams["n_shared_experts"])
        self.gguf_writer.add_expert_weights_scale(hparams["routed_scaling_factor"])
        self.gguf_writer.add_expert_weights_norm(hparams["norm_topk_prob"])

        if hparams["scoring_func"] == "sigmoid":
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        elif hparams["scoring_func"] == "softmax":
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
        elif hparams["scoring_func"] == "sqrtsoftplus":
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SQRTSOFTPLUS)
        else:
            raise ValueError(f"Unsupported scoring_func value: {hparams['scoring_func']}")

        self.gguf_writer.add_rope_dimension_count(hparams["qk_rope_head_dim"])

        rope_scaling = self.hparams.get("rope_scaling")
        if rope_scaling is not None and "factor" in rope_scaling:
            if rope_scaling.get("type") == "yarn" and "mscale_all_dim" in rope_scaling:
                self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.YARN)
                self.gguf_writer.add_rope_scaling_factor(rope_scaling["factor"])
                self.gguf_writer.add_rope_scaling_orig_ctx_len(rope_scaling["original_max_position_embeddings"])
                self.gguf_writer.add_rope_scaling_yarn_log_mul(0.1 * rope_scaling["mscale_all_dim"])

    _experts: list[dict[str, Tensor]] | None = None

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # rename e_score_correction_bias tensors
        if name.endswith("e_score_correction_bias"):
            name = name.replace("e_score_correction_bias", "e_score_correction.bias")

        # skip Multi-Token Prediction (MTP) layers
        block_count = self.hparams["num_hidden_layers"]
        match = re.match(r"model.layers.(\d+)", name)
        if match and int(match.group(1)) >= block_count:
            return []

        # process the experts separately
        if name.find("mlp.experts") != -1:
            n_experts = self.hparams["n_routed_experts"]
            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch

            if len(self._experts[bid]) >= n_experts * 3:
                tensors: list[tuple[str, Tensor]] = []

                # merge the experts into a single 3d tensor
                for w_name in ["down_proj", "gate_proj", "up_proj"]:
                    datas: list[Tensor] = []

                    for xid in range(n_experts):
                        ename = f"model.layers.{bid}.mlp.experts.{xid}.{w_name}.weight"
                        datas.append(self._experts[bid][ename])
                        del self._experts[bid][ename]

                    data_torch = FP8Tensor.stack(datas)

                    merged_name = f"model.layers.{bid}.mlp.experts.{w_name}.weight"

                    new_name = self.map_tensor_name(merged_name)

                    tensors.append((new_name, data_torch))
                return tensors
            else:
                return []
        if name.endswith("kv_b_proj.weight"):
            name_kb = name.replace("kv_b_proj", "k_b_proj")
            name_vb = name.replace("kv_b_proj", "v_b_proj")

            n_head_kv = self.hparams["num_key_value_heads"]
            v_head_dim = self.hparams["v_head_dim"]
            qk_nope_head_dim = self.hparams["qk_nope_head_dim"]

            assert data_torch.shape[0] == n_head_kv * (v_head_dim + qk_nope_head_dim)

            kv_b = data_torch.view(n_head_kv, v_head_dim + qk_nope_head_dim, data_torch.shape[-1])
            k_b, v_b = torch.split(kv_b, [qk_nope_head_dim, v_head_dim], dim=1)
            k_b = k_b.transpose(1, 2)
            k_b = k_b.reshape(n_head_kv * data_torch.shape[-1], qk_nope_head_dim)
            v_b = v_b.reshape(n_head_kv * v_head_dim, data_torch.shape[-1])

            return [
                (self.map_tensor_name(name),    data_torch),
                (self.map_tensor_name(name_kb), k_b),
                (self.map_tensor_name(name_vb), v_b)
            ]

        return [(self.map_tensor_name(name), data_torch)]

    def prepare_tensors(self):
        super().prepare_tensors()

        if self._experts is not None:
            # flatten `list[dict[str, Tensor]]` into `list[str]`
            experts = [k for d in self._experts for k in d.keys()]
            if len(experts) > 0:
                raise ValueError(f"Unprocessed experts: {experts}")


@Model.register("DeepseekV4ForCausalLM")
@Model.register("DeepseekV4FlashForCausalLM")
@Model.register("DeepseekV4ProForCausalLM")
class DeepseekV4Model(DeepseekV2Model):
    model_arch = gguf.MODEL_ARCH.DEEPSEEK4
    supports_mtp_export = True
    mtp_only = False

    _mtp_projection_parts: dict[str, Tensor]
    _mtp_experts: dict[tuple[int, str], dict[int, Tensor]]
    _mtp_scales: dict[str, Tensor]
    _mtp_pending_weights: dict[str, Tensor]
    _mtp_expected_scales: set[str]
    _mtp_raw_tensors: dict[str, Tensor]

    def __init__(self, *args, **kwargs):
        type(self).mtp_only = bool(type(self).mtp_only)
        super().__init__(*args, **kwargs)

        main_layers = int(self.hparams["num_hidden_layers"])
        nextn_layers = int(self.hparams.get("num_nextn_predict_layers", 0) or 0)
        if self.mtp_only:
            if nextn_layers != 1:
                raise ValueError(f"DeepSeek-V4 MTP export requires one predictor layer, got {nextn_layers}")
        self.block_count = main_layers + nextn_layers
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)

        self._mtp_projection_parts = {}
        self._mtp_experts = {}
        self._mtp_scales = {}
        self._mtp_pending_weights = {}
        self._mtp_expected_scales = set()
        self._mtp_raw_tensors = {}

    def _mtp_source_selection(self) -> tuple[set[str], list[str]]:
        index_name = "model.safetensors.index.json" if self.is_safetensors else "pytorch_model.bin.index.json"
        index_path = self.dir_model / index_name
        def is_mtp_tensor(name: str) -> bool:
            return (
                name in {"embed.weight", "norm.weight", "head.weight", "head.scale"}
                or name.startswith("mtp.0.")
            )

        if index_path.is_file():
            with open(index_path, "r", encoding="utf-8") as f:
                index: dict[str, Any] = json.load(f)
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict):
                raise ValueError(f"Can't load 'weight_map' from {index_name!r}")

            selected = {name for name in weight_map if is_mtp_tensor(name)}
            parts = sorted({str(weight_map[name]) for name in selected})
            missing_parts = [name for name in parts if not (self.dir_model / name).is_file()]
            if missing_parts:
                raise FileNotFoundError(
                    "DeepSeek-V4 MTP conversion requires missing index-derived shard(s): "
                    + ", ".join(missing_parts)
                )
        else:
            selected = set()
            parts = []
            for part_name in self.part_names:
                if self.is_safetensors:
                    from safetensors import safe_open
                    with safe_open(self.dir_model / part_name, framework="pt", device="cpu") as model_part:
                        part_selected = {name for name in model_part.keys() if is_mtp_tensor(name)}
                else:
                    model_part = torch.load(
                        str(self.dir_model / part_name),
                        map_location="cpu",
                        mmap=True,
                        weights_only=True,
                    )
                    part_selected = {name for name in model_part if is_mtp_tensor(name)}

                if part_selected:
                    selected.update(part_selected)
                    parts.append(part_name)

        required_roots = {"embed.weight", "norm.weight", "head.weight"}
        missing_roots = required_roots - selected
        if missing_roots:
            source = index_name if index_path.is_file() else "model shards"
            raise ValueError(
                f"DeepSeek-V4 MTP conversion is missing root tensor(s) in {source}: {sorted(missing_roots)}"
            )
        if not selected:
            raise ValueError("DeepSeek-V4 MTP conversion found no standalone MTP tensors in the model shards")

        self._mtp_expected_scales = {
            self._map_mtp_source_name(name).removesuffix(".scale") + ".weight"
            for name in selected if name.endswith(".scale")
        }
        return selected, parts

    def _map_mtp_source_name(self, name: str) -> str:
        if not name.startswith("mtp."):
            return name
        parts = name.split(".", 2)
        if len(parts) != 3 or not parts[1].isdecimal():
            raise ValueError(f"Unexpected DeepSeek-V4 MTP tensor {name!r}")
        if int(parts[1]) != 0:
            raise ValueError(f"DeepSeek-V4 MTP export supports predictor 0 only, got {parts[1]}")

        bid = int(self.hparams["num_hidden_layers"])
        suffix = parts[2]
        if suffix in {"hc_head_fn", "hc_head_base", "hc_head_scale"}:
            return suffix
        if suffix in {"e_proj.weight", "e_proj.scale", "h_proj.weight", "h_proj.scale"}:
            return f"layers.{bid}.nextn.{suffix}"
        if suffix == "enorm.weight":
            return f"layers.{bid}.nextn.enorm.weight"
        if suffix == "hnorm.weight":
            return f"layers.{bid}.nextn.hnorm.weight"
        if suffix == "norm.weight":
            return f"layers.{bid}.nextn.shared_head_norm.weight"
        return f"layers.{bid}.{suffix}"

    def get_tensors(self) -> Iterator[tuple[str, Tensor]]:
        if not self.mtp_only:
            yield from super().get_tensors()
            return

        selected, parts = self._mtp_source_selection()
        seen: set[str] = set()
        for part_name in parts:
            logger.info(f"gguf: loading selected MTP model part '{part_name}'")
            ctx: ContextManager[Any]
            if self.is_safetensors:
                from safetensors import safe_open
                ctx = cast(ContextManager[Any], safe_open(self.dir_model / part_name, framework="pt", device="cpu"))
            else:
                ctx = contextlib.nullcontext(torch.load(str(self.dir_model / part_name), map_location="cpu", mmap=True, weights_only=True))

            with ctx as model_part:
                for name in model_part.keys():
                    if name not in selected:
                        continue
                    seen.add(name)
                    if self.is_safetensors:
                        if self.lazy:
                            data = LazyTorchTensor.from_safetensors_slice(model_part.get_slice(name))
                        else:
                            data = model_part.get_tensor(name)
                    else:
                        data = model_part[name]
                        if self.lazy:
                            data = LazyTorchTensor.from_eager(data)
                    yield self._map_mtp_source_name(name), data

        if missing := selected - seen:
            raise ValueError(f"DeepSeek-V4 MTP index names missing from selected model parts: {sorted(missing)}")

    def _format_dsv4_tensor_name(self, key: gguf.MODEL_TENSOR, bid: int | None, suffix: str = ".weight") -> str:
        return self.format_tensor_name(key, bid, suffix)

    def _map_dsv4_tensor_name(self, name: str, bid: int | None) -> tuple[gguf.MODEL_TENSOR, str]:
        root_map: dict[str, tuple[gguf.MODEL_TENSOR, str]] = {
            "embed.weight": (gguf.MODEL_TENSOR.TOKEN_EMBD, ".weight"),
            "norm.weight": (gguf.MODEL_TENSOR.OUTPUT_NORM, ".weight"),
            "head.weight": (gguf.MODEL_TENSOR.OUTPUT, ".weight"),
            "hc_head_fn": (gguf.MODEL_TENSOR.HC_HEAD_FN, ".weight"),
            "hc_head_base": (gguf.MODEL_TENSOR.HC_HEAD_BASE, ".weight"),
            "hc_head_scale": (gguf.MODEL_TENSOR.HC_HEAD_SCALE, ".weight"),
        }
        if name in root_map:
            return root_map[name]

        match = re.match(r"layers\.(\d+)\.(.+)$", name)
        if match is None:
            raise ValueError(f"Unsupported DeepSeek-V4 tensor {name!r}")
        layer = int(match.group(1))
        if bid != layer:
            raise ValueError(f"Tensor {name!r} parsed bid {bid} but layer name has {layer}")
        layer_name = match.group(2)

        layer_map: dict[str, tuple[gguf.MODEL_TENSOR, str]] = {
            "hc_attn_fn": (gguf.MODEL_TENSOR.HC_ATTN_FN, ".weight"),
            "hc_attn_base": (gguf.MODEL_TENSOR.HC_ATTN_BASE, ".weight"),
            "hc_attn_scale": (gguf.MODEL_TENSOR.HC_ATTN_SCALE, ".weight"),
            "hc_ffn_fn": (gguf.MODEL_TENSOR.HC_FFN_FN, ".weight"),
            "hc_ffn_base": (gguf.MODEL_TENSOR.HC_FFN_BASE, ".weight"),
            "hc_ffn_scale": (gguf.MODEL_TENSOR.HC_FFN_SCALE, ".weight"),
            "attn.attn_sink": (gguf.MODEL_TENSOR.ATTN_SINKS, ".weight"),
            "attn.wq_a.weight": (gguf.MODEL_TENSOR.ATTN_Q_A, ".weight"),
            "attn.wq_b.weight": (gguf.MODEL_TENSOR.ATTN_Q_B, ".weight"),
            "attn.q_norm.weight": (gguf.MODEL_TENSOR.ATTN_Q_A_NORM, ".weight"),
            "attn.wkv.weight": (gguf.MODEL_TENSOR.ATTN_KV, ".weight"),
            "attn.kv_norm.weight": (gguf.MODEL_TENSOR.ATTN_KV_NORM, ".weight"),
            "attn.wo_a.weight": (gguf.MODEL_TENSOR.ATTN_OUT_A, ".weight"),
            "attn.wo_b.weight": (gguf.MODEL_TENSOR.ATTN_OUT_B, ".weight"),
            "attn_norm.weight": (gguf.MODEL_TENSOR.ATTN_NORM, ".weight"),
            "ffn_norm.weight": (gguf.MODEL_TENSOR.FFN_NORM, ".weight"),
            "ffn.gate.weight": (gguf.MODEL_TENSOR.FFN_GATE_INP, ".weight"),
            "ffn.gate.bias": (gguf.MODEL_TENSOR.FFN_EXP_PROBS_B, ".bias"),
            "ffn.shared_experts.w1.weight": (gguf.MODEL_TENSOR.FFN_GATE_SHEXP, ".weight"),
            "ffn.shared_experts.w2.weight": (gguf.MODEL_TENSOR.FFN_DOWN_SHEXP, ".weight"),
            "ffn.shared_experts.w3.weight": (gguf.MODEL_TENSOR.FFN_UP_SHEXP, ".weight"),
            "nextn.eh_proj.weight": (gguf.MODEL_TENSOR.NEXTN_EH_PROJ, ".weight"),
            "nextn.enorm.weight": (gguf.MODEL_TENSOR.NEXTN_ENORM, ".weight"),
            "nextn.hnorm.weight": (gguf.MODEL_TENSOR.NEXTN_HNORM, ".weight"),
            "nextn.shared_head_norm.weight": (gguf.MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM, ".weight"),
        }
        if layer_name in layer_map:
            return layer_map[layer_name]
        raise ValueError(f"Unsupported DeepSeek-V4 tensor {name!r}")

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if not self.mtp_only:
            return super().modify_tensors(data_torch, name, bid)

        if name == "head.scale":
            return []

        expert_match = re.match(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.(weight|scale)$", name)

        if name.endswith(".scale"):
            weight_name = name.removesuffix(".scale") + ".weight"
            self._mtp_scales[weight_name] = data_torch
            if weight_name not in self._mtp_pending_weights:
                return []
            weight = self._mtp_pending_weights.pop(weight_name)
            scale = self._mtp_scales.pop(weight_name)
            if expert_match is not None:
                return self._record_mtp_expert(weight_name, self._pack_mxfp4_blocks(weight, scale))
            data_torch = self._dequantize_mtp_weight(weight, scale)
            name = weight_name
        elif name.endswith(".weight") and name in self._mtp_expected_scales:
            if name not in self._mtp_scales:
                self._mtp_pending_weights[name] = data_torch
                return []
            scale = self._mtp_scales.pop(name)
            if expert_match is not None:
                return self._record_mtp_expert(name, self._pack_mxfp4_blocks(data_torch, scale))
            data_torch = self._dequantize_mtp_weight(data_torch, scale)

        if data_torch.dtype not in (torch.float16, torch.float32):
            data_torch = data_torch.to(torch.float32)

        # A source scale is stored as one scale per 128x128 FP8 tile, or as
        # one scale per 16-column I8 expert block. Normalize both forms here;
        # the GGUF writer then applies the requested output quantization.

        projection_match = re.match(r"layers\.(\d+)\.nextn\.(e_proj|h_proj)\.weight$", name)
        if projection_match:
            self._mtp_projection_parts[name] = data_torch
            layer = int(projection_match.group(1))
            e_name = f"layers.{layer}.nextn.e_proj.weight"
            h_name = f"layers.{layer}.nextn.h_proj.weight"
            if e_name not in self._mtp_projection_parts or h_name not in self._mtp_projection_parts:
                return []
            e_proj = self._mtp_projection_parts.pop(e_name)
            h_proj = self._mtp_projection_parts.pop(h_name)
            out_name = self._format_dsv4_tensor_name(gguf.MODEL_TENSOR.NEXTN_EH_PROJ, layer)
            return [(out_name, torch.cat((e_proj, h_proj), dim=1).contiguous())]

        expert_match = re.match(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.weight$", name)
        if expert_match:
            layer = int(expert_match.group(1))
            expert = int(expert_match.group(2))
            proj = expert_match.group(3)
            key = (layer, proj)
            self._mtp_experts.setdefault(key, {})[expert] = data_torch
            n_experts = int(self.hparams.get("n_routed_experts", self.hparams.get("num_experts", 0)) or 0)
            if n_experts <= 0 or len(self._mtp_experts[key]) < n_experts:
                return []
            experts = self._mtp_experts.pop(key)
            if set(experts) != set(range(n_experts)):
                raise ValueError(f"Incomplete DeepSeek-V4 MTP expert set for layer {layer}, projection w{proj}")
            stacked = torch.stack([experts[eid] for eid in range(n_experts)], dim=0)
            expert_key = {
                "1": gguf.MODEL_TENSOR.FFN_GATE_EXP,
                "2": gguf.MODEL_TENSOR.FFN_DOWN_EXP,
                "3": gguf.MODEL_TENSOR.FFN_UP_EXP,
            }[proj]
            return [(self._format_dsv4_tensor_name(expert_key, layer), stacked)]

        tensor_key, suffix = self._map_dsv4_tensor_name(name, bid)
        return [(self._format_dsv4_tensor_name(tensor_key, bid, suffix), data_torch)]

    def _record_mtp_expert(self, weight_name: str, packed: Tensor) -> Iterable[tuple[str, Tensor]]:
        match = re.match(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.weight$", weight_name)
        if match is None:
            raise ValueError(f"Unexpected packed DeepSeek-V4 expert tensor {weight_name!r}")

        layer = int(match.group(1))
        expert = int(match.group(2))
        proj = match.group(3)
        key = (layer, proj)
        self._mtp_experts.setdefault(key, {})[expert] = packed
        n_experts = int(self.hparams.get("n_routed_experts", self.hparams.get("num_experts", 0)) or 0)
        if n_experts <= 0 or len(self._mtp_experts[key]) < n_experts:
            return []
        experts = self._mtp_experts.pop(key)
        if set(experts) != set(range(n_experts)):
            raise ValueError(f"Incomplete DeepSeek-V4 MTP expert set for layer {layer}, projection w{proj}")

        expert_key = {
            "1": gguf.MODEL_TENSOR.FFN_GATE_EXP,
            "2": gguf.MODEL_TENSOR.FFN_DOWN_EXP,
            "3": gguf.MODEL_TENSOR.FFN_UP_EXP,
        }[proj]
        out_name = self._format_dsv4_tensor_name(expert_key, layer)
        self._mtp_raw_tensors[out_name] = torch.stack([experts[eid] for eid in range(n_experts)], dim=0).contiguous()
        return []

    @staticmethod
    def _pack_mxfp4_blocks(weight: Tensor, scale: Tensor) -> Tensor:
        weight = LazyTorchTensor.to_eager(weight)
        scale = LazyTorchTensor.to_eager(scale)
        packed = weight.contiguous().view(torch.uint8)
        scale_u8 = scale.contiguous().view(torch.uint8)

        out_features, packed_cols = packed.shape
        logical_cols = packed_cols * 2
        if logical_cols % 32 != 0:
            raise ValueError(f"MXFP4 source row has {logical_cols} values, expected a multiple of 32")

        n_blocks = logical_cols // 32
        if tuple(scale_u8.shape) != (out_features, n_blocks):
            raise ValueError(f"MXFP4 scale shape {tuple(scale_u8.shape)} does not match {(out_features, n_blocks)}")

        src = packed.reshape(out_features, n_blocks, 16)
        low = src & 0x0F
        high = (src >> 4) & 0x0F
        vals = torch.stack((low, high), dim=-1).reshape(out_features, n_blocks, 32)
        qs = vals[:, :, :16] | (vals[:, :, 16:] << 4)
        raw = torch.cat((scale_u8.unsqueeze(-1), qs.to(torch.uint8)), dim=-1)
        return raw.reshape(out_features, n_blocks * 17)

    @staticmethod
    def _dequantize_mtp_weight(weight: Tensor, scale: Tensor, block_size: Sequence[int] | None = None) -> Tensor:
        if scale.dtype in (torch.float32, torch.bfloat16, torch.float16):
            scale_f, block_cols = Model._fp8_scale_rows(weight, scale, block_size)
            return Model._dequantize_fp8(weight, scale_f, block_cols)
        if len(weight.shape) != 2 or len(scale.shape) != 2:
            return weight

        scale_f = scale.view(torch.uint8).float()
        scale_f = torch.exp2(scale_f - 127.0)
        row_repeat = max(1, (weight.shape[0] + scale.shape[0] - 1) // scale.shape[0])
        col_repeat = max(1, (weight.shape[1] + scale.shape[1] - 1) // scale.shape[1])
        scale_f = scale_f.repeat_interleave(row_repeat, 0)[:weight.shape[0]]
        scale_f = scale_f.repeat_interleave(col_repeat, 1)[:, :weight.shape[1]]
        return weight.float() * scale_f

    def prepare_tensors(self):
        super().prepare_tensors()
        if self.mtp_only:
            for name, data in self._mtp_raw_tensors.items():
                self.gguf_writer.add_tensor(
                    name,
                    data.cpu().numpy(),
                    raw_dtype=gguf.GGMLQuantizationType.MXFP4,
                )
            if self._mtp_projection_parts:
                raise ValueError(f"Unpaired DeepSeek-V4 MTP projection tensors: {sorted(self._mtp_projection_parts)}")
            if self._mtp_experts:
                raise ValueError(f"Unprocessed DeepSeek-V4 MTP expert tensors: {sorted(self._mtp_experts)}")
            if self._mtp_pending_weights:
                raise ValueError(f"Unpaired DeepSeek-V4 MTP weight scales: {sorted(self._mtp_pending_weights)}")

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hparams = self.hparams
        arch = gguf.MODEL_ARCH_NAMES[self.model_arch]

        # DeepSeek-V4 structural metadata is required even before its graph exists.
        self.gguf_writer.add_array(f"{arch}.swiglu_clamp_exp", [float(hparams["swiglu_limit"])] * self.block_count)
        self.gguf_writer.add_array(f"{arch}.swiglu_clamp_shexp", [float(hparams["swiglu_limit"])] * self.block_count)
        self.gguf_writer.add_sliding_window(int(hparams["sliding_window"]))
        self.gguf_writer.add_uint32(f"{arch}.attention.output_group_count", int(hparams["o_groups"]))
        self.gguf_writer.add_uint32(f"{arch}.attention.output_lora_rank", int(hparams["o_lora_rank"]))
        self.gguf_writer.add_array(f"{arch}.attention.compress_ratios", hparams["compress_ratios"])
        self.gguf_writer.add_float32(f"{arch}.attention.compress_rope_freq_base", float(hparams["compress_rope_theta"]))
        self.gguf_writer.add_uint32(f"{arch}.hyper_connection.count", int(hparams["hc_mult"]))
        self.gguf_writer.add_uint32(f"{arch}.hyper_connection.sinkhorn_iterations", int(hparams["hc_sinkhorn_iters"]))
        self.gguf_writer.add_float32(f"{arch}.hyper_connection.epsilon", float(hparams["hc_eps"]))
        if (hash_layers := hparams.get("num_hash_layers")) is not None:
            self.gguf_writer.add_uint32(f"{arch}.hash_layer_count", int(hash_layers))

        if self.mtp_only:
            self.gguf_writer.add_embedding_length_out(int(hparams["hidden_size"]) * int(hparams["hc_mult"]))

        if (indexer_heads := self.hparams.get("num_indexer_heads", self.hparams.get("index_n_heads"))) is not None:
            self.gguf_writer.add_attention_indexer_head_count(indexer_heads)
        if (indexer_dim := self.hparams.get("indexer_head_dim", self.hparams.get("index_head_dim"))) is not None:
            self.gguf_writer.add_attention_indexer_key_length(indexer_dim)
        if (indexer_top_k := self.hparams.get("indexer_topk", self.hparams.get("index_topk"))) is not None:
            self.gguf_writer.add_attention_indexer_top_k(indexer_top_k)
        # the key describes an MTP tail stored in this file: only claim it when block_count includes the tail
        if (nextn_layers := self.hparams.get("num_nextn_predict_layers")) is not None and \
                self.block_count == int(self.hparams["num_hidden_layers"]) + nextn_layers:
            self.gguf_writer.add_nextn_predict_layers(nextn_layers)


@Model.register("DeepseekV41ForCausalLM")
class DeepseekV41Model(DeepseekV4Model):
    model_arch = gguf.MODEL_ARCH.DEEPSEEK41
    # keep int8/fp8 source dtypes; this class converts what it needs itself
    keep_source_dtypes = True

    _ENGRAM_CHUNK_ROWS = 1_000_000  # rows per pass over an engram table (~1 GB fp32 scratch)

    _V41_ROOT_NAMES: dict[str, str] = {
        "embed.weight": "token_embd.weight",
        "norm.weight":  "output_norm.weight",
        "head.weight":  "output.weight",
    }

    _V41_LAYER_NAMES: dict[str, str] = {
        "attn_norm.weight":                  "attn_norm.weight",
        "ffn_norm.weight":                   "ffn_norm.weight",
        "attn.attn_sink":                    "attn_sinks.weight",
        "attn.wq_a.weight":                  "attn_q_a.weight",
        "attn.wq_b.weight":                  "attn_q_b.weight",
        "attn.q_norm.weight":                "attn_q_a_norm.weight",
        "attn.wkv.weight":                   "attn_kv.weight",
        "attn.kv_norm.weight":               "attn_kv_a_norm.weight",
        "attn.wo_a.weight":                  "attn_output_a.weight",
        "attn.wo_b.weight":                  "attn_output_b.weight",
        "attn.compressor.wkv.weight":        "attn_compressor_kv.weight",
        "attn.compressor.wgate.weight":      "attn_compressor_gate.weight",
        "attn.compressor.norm.weight":       "attn_compressor_norm.weight",
        "attn.indexer.wq_b.weight":          "indexer.attn_q_b.weight",
        "attn.indexer.weights_proj.weight":  "indexer.proj.weight",
        "attn.indexer.wk.weight":            "indexer.attn_k.weight",
        "attn.indexer.k_norm.weight":        "indexer.k_norm.weight",
        "ffn.gate.weight":                   "ffn_gate_inp.weight",
        "ffn.gate.bias":                     "exp_probs_b.bias",
        "ffn.gate.bias_vl":                  "exp_probs_b_vl.bias",
        "ffn.shared_experts.w1.weight":      "ffn_gate_shexp.weight",
        "ffn.shared_experts.w2.weight":      "ffn_down_shexp.weight",
        "ffn.shared_experts.w3.weight":      "ffn_up_shexp.weight",
        "hc_attn_base":                      "hc_attn_base.weight",
        "hc_attn_fn":                        "hc_attn_fn.weight",
        "hc_attn_scale":                     "hc_attn_scale.weight",
        "hc_ffn_base":                       "hc_ffn_base.weight",
        "hc_ffn_fn":                         "hc_ffn_fn.weight",
        "hc_ffn_scale":                      "hc_ffn_scale.weight",
        "engram.k_weight":                   "engram_k.weight",
        "engram.q_weight":                   "engram_q.weight",
        "engram.wkv.weight":                 "engram_wkv.weight",
    }

    _V41_EXPERT_PROJ_NAMES = {
        "1": "ffn_gate_exps.weight",
        "2": "ffn_down_exps.weight",
        "3": "ffn_up_exps.weight",
    }

    @staticmethod
    def load_hparams(dir_model: Path) -> dict[str, Any]:
        with open(dir_model / "config.json", "r", encoding="utf-8") as f:
            hparams = json.load(f)
        # V4.1 nests the text parameters under text_config; the inherited
        # V4/V2 code expects them at the top level.
        for key, value in (hparams.get("text_config") or {}).items():
            hparams.setdefault(key, value)
        # absent in V4.1; the V4 metadata path reads it
        hparams.setdefault("num_hash_layers", 0)
        # transformers v5 renamed rope_scaling "type" to "rope_type"
        rope_scaling = hparams.get("rope_scaling")
        if isinstance(rope_scaling, dict) and "type" not in rope_scaling and "rope_type" in rope_scaling:
            rope_scaling["type"] = rope_scaling["rope_type"]
        return hparams

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # V4.1 tiles FP8 weights with [32, 32] blocks where V4 used [128, 128].
        quant_cfg = self.hparams.get("quantization_config") or {}
        block = quant_cfg.get("weight_block_size") or [128, 128]
        self._v41_block_rows = int(block[0])
        self._v41_block_cols = int(block[1] if len(block) > 1 else block[0])
        if (self._v41_block_rows, self._v41_block_cols) != (32, 32):
            logger.warning(
                "DeepSeek-V4.1: unexpected fp8 weight_block_size %dx%d (expected 32x32)",
                self._v41_block_rows, self._v41_block_cols,
            )

        self.block_count = int(self.hparams["num_hidden_layers"])
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)
        self._v41_engram_layers = [int(b) for b in (self.hparams.get("engram_layer_ids") or [])]
        logger.info(
            "DeepSeek-V4.1: %d backbone layers, fp8 block %dx%d, engram layers %s",
            self.block_count, self._v41_block_rows, self._v41_block_cols, self._v41_engram_layers,
        )

        # tensors that carry a sibling .scale in the checkpoint (fp8 pairing)
        index_path = self.dir_model / "model.safetensors.index.json"
        if index_path.is_file():
            with open(index_path, "r", encoding="utf-8") as f:
                weight_map = json.load(f).get("weight_map") or {}
            self._v41_expected_scales = {
                n[:-len(".scale")] + ".weight" for n in weight_map if n.endswith(".scale")
            }
        else:
            self._v41_expected_scales = set()

        self._v41_scales: dict[str, Tensor] = {}
        self._v41_pending_weights: dict[str, Tensor] = {}
        self._v41_experts: dict[tuple[int, str], dict[int, Tensor]] = {}
        self._v41_fp8_dequantized: set[str] = set()
        self._v41_bf16_tensors: set[str] = set()
        self._v41_f32_tensors: set[str] = set()

    def _v41_skip_tensor(self, name: str) -> bool:
        # vision tower / aligner: separate mmproj export; DSpark: separate draft export
        if name.startswith(("vision.", "aligner.", "image_", "mtp.")):
            return True
        # engram embedding tables are far too large for the streaming flow;
        # _v41_write_engram_table handles them in row chunks
        if re.match(r"layers\.\d+\.engram\.embed\.(weight|scale)$", name):
            return True
        return False

    def get_tensors(self) -> Iterator[tuple[str, Tensor]]:
        for name, data_torch in super().get_tensors():
            if self._v41_skip_tensor(name):
                continue
            yield name, data_torch

    def _v41_map_name(self, name: str, bid: int | None) -> str:
        if name in self._V41_ROOT_NAMES:
            return self._V41_ROOT_NAMES[name]
        match = re.match(r"layers\.(\d+)\.(.+)$", name)
        if match is None or match.group(2) not in self._V41_LAYER_NAMES:
            raise ValueError(f"Unsupported DeepSeek-V4.1 tensor {name!r}")
        layer = int(match.group(1))
        if bid is not None and bid != layer:
            raise ValueError(f"Tensor {name!r} has block id {bid}, expected {layer}")
        return f"blk.{layer}." + self._V41_LAYER_NAMES[match.group(2)]

    @staticmethod
    def _v41_e8m0_to_float(scale: Tensor) -> Tensor:
        torch_float8_e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if torch_float8_e8m0 is not None and scale.dtype == torch_float8_e8m0:
            return scale.float()
        bits = scale.view(torch.uint8).float()
        return torch.exp2(bits - 127.0)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if self.mtp_only:
            return super().modify_tensors(data_torch, name, bid)

        expert_match = re.match(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.(weight|scale)$", name)
        is_scale = name.endswith(".scale")
        weight_name = name.removesuffix(".scale") + ".weight" if is_scale else name

        if expert_match is not None:
            # MXFP4 experts: pair weight+scale, repack, and stream out each
            # (layer, projection) stack as soon as all experts have arrived.
            if is_scale:
                self._v41_scales[weight_name] = data_torch
                if weight_name not in self._v41_pending_weights:
                    return []
                weight = self._v41_pending_weights.pop(weight_name)
            else:
                if weight_name not in self._v41_scales:
                    self._v41_pending_weights[weight_name] = data_torch
                    return []
                weight = data_torch
            scale = self._v41_scales.pop(weight_name)
            return self._v41_record_expert(weight_name, weight, scale)

        if is_scale:
            if weight_name not in self._v41_expected_scales:
                raise ValueError(f"DeepSeek-V4.1: unexpected scale tensor {name!r}")
            self._v41_scales[weight_name] = data_torch
            if weight_name in self._v41_pending_weights:
                # weight arrived first; complete the pair now
                weight = self._v41_pending_weights.pop(weight_name)
                self._v41_fp8_dequantized.add(weight_name)
                return [(self._v41_map_name(weight_name, bid), self._dequantize_mtp_weight(weight, data_torch))]
            return []

        if weight_name in self._v41_expected_scales:
            # FP8 weight: pair with its .scale and dequantize to F32
            if weight_name not in self._v41_scales:
                self._v41_pending_weights[weight_name] = data_torch
                return []
            scale = self._v41_scales.pop(weight_name)
            self._v41_fp8_dequantized.add(weight_name)
            return [(self._v41_map_name(weight_name, bid), self._dequantize_mtp_weight(data_torch, scale))]

        # plain tensor: track the source dtype for tensor_force_quant, normalize to F32
        dtype = data_torch.dtype
        if dtype == torch.bfloat16:
            self._v41_bf16_tensors.add(name)
        elif dtype == torch.float32:
            self._v41_f32_tensors.add(name)
        if dtype not in (torch.float16, torch.float32):
            data_torch = data_torch.to(torch.float32)
        return [(self._v41_map_name(name, bid), data_torch)]

    def _v41_record_expert(self, weight_name: str, weight: Tensor, scale: Tensor) -> Iterable[tuple[str, Tensor]]:
        match = re.match(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.weight$", weight_name)
        assert match is not None
        layer, expert, proj = int(match.group(1)), int(match.group(2)), match.group(3)

        packed = self._pack_mxfp4_blocks(weight, scale)
        key = (layer, proj)
        self._v41_experts.setdefault(key, {})[expert] = packed

        n_experts = int(self.hparams["n_routed_experts"])
        if len(self._v41_experts[key]) < n_experts:
            return []
        experts = self._v41_experts.pop(key)
        if set(experts) != set(range(n_experts)):
            raise ValueError(f"Incomplete DeepSeek-V4.1 expert set for layer {layer}, projection w{proj}")

        stacked = torch.stack([experts[eid] for eid in range(n_experts)], dim=0).contiguous()
        new_name = f"blk.{layer}.{self._V41_EXPERT_PROJ_NAMES[proj]}"
        self.gguf_writer.add_tensor(new_name, stacked.numpy(), raw_dtype=gguf.GGMLQuantizationType.MXFP4)
        logger.info(f"{new_name}, MXFP4 experts {n_experts} x {tuple(stacked.shape[1:])}")
        return []

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        # Mirror the upstream V4.1 export: dequantized FP8 -> Q8_0, source
        # BF16 -> BF16, source F32 -> F32 (1D is forced to F32 by the base).
        if name in self._v41_fp8_dequantized and n_dims >= 2:
            return gguf.GGMLQuantizationType.Q8_0
        if name in self._v41_bf16_tensors and n_dims >= 2:
            return gguf.GGMLQuantizationType.BF16
        if name in self._v41_f32_tensors:
            return gguf.GGMLQuantizationType.F32
        return False

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hparams = self.hparams
        arch = gguf.MODEL_ARCH_NAMES[self.model_arch]

        # written unconditionally, matching upstream DEEPSEEK4 exports
        self.gguf_writer.add_embedding_length_out(int(hparams["hidden_size"]) * int(hparams["hc_mult"]))

        # The inherited V2 yarn branch requires mscale_all_dim, which V4.1 does
        # not have, so it never fires; write the yarn keys explicitly instead.
        rope_scaling = hparams.get("rope_scaling") or {}
        if rope_scaling.get("type") == "yarn":
            self.gguf_writer.add_string(f"{arch}.rope.scaling.type", "yarn")
            self.gguf_writer.add_float32(f"{arch}.rope.scaling.factor", float(rope_scaling["factor"]))
            self.gguf_writer.add_uint32(
                f"{arch}.rope.scaling.original_context_length",
                int(rope_scaling["original_max_position_embeddings"]),
            )
            self.gguf_writer.add_float32(f"{arch}.rope.scaling.yarn_beta_fast", float(rope_scaling.get("beta_fast", 32.0)))
            self.gguf_writer.add_float32(f"{arch}.rope.scaling.yarn_beta_slow", float(rope_scaling.get("beta_slow", 1.0)))

        if (engram_ids := hparams.get("engram_layer_ids")) is not None:
            self.gguf_writer.add_uint32(f"{arch}.engram.head_count", int(hparams["engram_n_heads"]))
            self.gguf_writer.add_uint32(f"{arch}.engram.key_length", int(hparams["engram_head_dim"]))
            self.gguf_writer.add_uint32(f"{arch}.engram.max_ngram_size", int(hparams["engram_max_ngram_size"]))
            self.gguf_writer.add_array(f"{arch}.engram.layer_ids", engram_ids)
            self._v41_write_engram_constants(arch, hparams)

    def _v41_write_engram_constants(self, arch: str, hparams) -> None:
        # emit multipliers/primes/offsets/token_map/pad_id, flattened across layers
        import numpy as np
        from tokenizers import Regex, Tokenizer, normalizers

        layer_ids    = [int(b) for b in hparams["engram_layer_ids"]]
        max_ngram    = int(hparams["engram_max_ngram_size"])
        engram_vocab = int(hparams["engram_vocab_size"])
        n_heads      = int(hparams["engram_n_heads"])
        pad_token_id = int(hparams["engram_pad_token_id"])
        n_vocab      = int(hparams["vocab_size"])

        # (a) compressed token map: dedup the vocab under the reference normalization
        tokenizer = Tokenizer.from_file(str(self.dir_model / "tokenizer.json"))
        sentinel = "\ue000"
        normalizer = normalizers.Sequence([
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ])
        key_to_new: dict[str, int] = {}
        token_map = [0] * n_vocab
        for tid in range(n_vocab):
            text = tokenizer.decode([tid], skip_special_tokens=False)
            if "\ufffd" in text:
                key = tokenizer.id_to_token(tid) or text
            else:
                norm = normalizer.normalize_str(text)
                key = norm if norm else text
            nid = key_to_new.get(key)
            if nid is None:
                nid = len(key_to_new)
                key_to_new[key] = nid
            token_map[tid] = nid
        compressed_vocab = len(key_to_new)

        # (b) hash multipliers (deterministic per layer)
        bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
        multipliers: list[int] = []
        for layer_id in layer_ids:
            vals = np.random.default_rng(10007 * layer_id).integers(0, bound, size=(max_ngram,), dtype=np.int64)
            multipliers.extend(int(v) * 2 + 1 for v in vals)

        # (c) primes + offsets (never reused across the whole layout)
        def is_prime(n: int) -> bool:
            if n < 2:
                return False
            if n % 2 == 0:
                return n == 2
            d = 3
            while d * d <= n:
                if n % d == 0:
                    return False
                d += 2
            return True

        seen: set[int] = set()
        primes: list[int] = []
        offsets: list[int] = []
        for _ in layer_ids:
            per: list[int] = []
            for _ in range(max_ngram - 1):
                current = engram_vocab - 1
                for _ in range(n_heads):
                    candidate = current + 1
                    while not is_prime(candidate) or candidate in seen:
                        candidate += 1
                    seen.add(candidate)
                    per.append(candidate)
                    current = candidate
            primes.extend(per)
            off = 0
            for s in per[:-1]:
                offsets.append(off)
                off += s
            offsets.append(off)

        kv = self.gguf_writer
        kv.add_key_value(f"{arch}.engram.multipliers", [int(x) for x in multipliers], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
        kv.add_key_value(f"{arch}.engram.primes",      [int(x) for x in primes],      gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
        kv.add_key_value(f"{arch}.engram.offsets",     [int(x) for x in offsets],     gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
        kv.add_key_value(f"{arch}.engram.token_map",   [int(x) for x in token_map],   gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
        kv.add_uint32(f"{arch}.engram.pad_id", int(token_map[pad_token_id]))
        logger.info(
            "DeepSeek-V4.1 engram constants: %d layers, %d primes/offsets, compressed vocab %d, pad_id %d",
            len(layer_ids), len(primes), compressed_vocab, token_map[pad_token_id],
        )

    def prepare_tensors(self):
        super().prepare_tensors()

        if self._v41_pending_weights:
            raise ValueError(f"Unpaired DeepSeek-V4.1 weight scales: {sorted(self._v41_pending_weights)}")
        if self._v41_scales:
            raise ValueError(f"Unpaired DeepSeek-V4.1 scales: {sorted(self._v41_scales)}")
        if self._v41_experts:
            raise ValueError(f"Unprocessed DeepSeek-V4.1 experts: {sorted(self._v41_experts)}")

        for bid in self._v41_engram_layers:
            self._v41_write_engram_table(bid)

    def _v41_write_engram_table(self, bid: int) -> None:
        from safetensors import safe_open

        weight_name = f"layers.{bid}.engram.embed.weight"
        scale_name = f"layers.{bid}.engram.embed.scale"

        index_path = self.dir_model / "model.safetensors.index.json"
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        shard_path = self.dir_model / weight_map[weight_name]

        qtype = gguf.GGMLQuantizationType.Q8_0
        block_elems = gguf.GGML_QUANT_SIZES[qtype][0]

        with safe_open(str(shard_path), framework="pt") as f:
            weight_slice = f.get_slice(weight_name)
            n_rows, n_cols = (int(x) for x in weight_slice.get_shape())
            has_scale = scale_name in f.keys()
            scale_slice = f.get_slice(scale_name) if has_scale else None
            scale_groups = int(scale_slice.get_shape()[1]) if has_scale else 0

            if n_cols % block_elems:
                raise ValueError(f"DeepSeek-V4.1 engram table has {n_cols} columns, not a multiple of {block_elems}")
            if has_scale and (n_cols % scale_groups or int(scale_slice.get_shape()[0]) != n_rows):
                raise ValueError(
                    f"DeepSeek-V4.1 engram scale shape {tuple(scale_slice.get_shape())} does not tile "
                    f"a [{n_rows}, {n_cols}] table with {scale_groups} groups per row"
                )
            # engram scales tile per row (one per 32 cols), not the [rows/32, cols/32] linear-weight layout
            per_group = n_cols // scale_groups if has_scale else 0

            row_bytes = gguf.quants.quantize(np.zeros((1, n_cols), dtype=np.float32), qtype).nbytes
            rows_per_chunk = min(int(self._ENGRAM_CHUNK_ROWS), n_rows)

            tmp_dir = os.environ.get("V41_ENGRAM_TMPDIR") or str(self.fname_out.parent)
            os.makedirs(tmp_dir, exist_ok=True)
            tmp_path = os.path.join(tmp_dir, f".{weight_name.replace('.', '_')}.q8_0.tmp")
            logger.info(
                f"DeepSeek-V4.1: quantizing engram table {weight_name} [{n_rows}, {n_cols}] to {qtype.name} "
                f"({n_rows * row_bytes / 1e9:.1f} GB scratch at {tmp_path})"
            )

            out = np.memmap(tmp_path, dtype=np.uint8, mode="w+", shape=(n_rows, row_bytes))
            try:
                for start in range(0, n_rows, rows_per_chunk):
                    stop = min(start + rows_per_chunk, n_rows)
                    chunk = weight_slice[start:stop, :].float()
                    if has_scale:
                        scales = self._v41_e8m0_to_float(scale_slice[start:stop, :])
                        chunk = chunk * scales.repeat_interleave(per_group, 1)[:, :n_cols]
                    out[start:stop] = gguf.quants.quantize(
                        chunk.cpu().numpy().astype(np.float32), qtype,
                    ).reshape(stop - start, row_bytes)
                    del chunk
                    logger.info(f"DeepSeek-V4.1: engram {weight_name} rows {start}-{stop} of {n_rows}")
                out.flush()
            except BaseException:
                del out
                os.remove(tmp_path)
                raise

        try:
            self.gguf_writer.add_tensor(f"blk.{bid}.engram_embd.weight", out, raw_dtype=qtype)
        finally:
            # the writer has streamed the bytes into its temp data file
            del out
            os.remove(tmp_path)


@Model.register("OpenPanguV2ForCausalLM")
class OpenPanguV2Model(DeepseekV2Model):
    # openPangu-2.0-Flash: MLA + DSA/SWA hybrid + MoE + mHC(Hyper-Connections) + MoME convs.
    # Emits a complete, self-contained GGUF: weights (incl. pre-split attn_k_b/attn_v_b for
    # the latent-attention graph) plus the DSA/SWA schedule and mHC/MoME/sink metadata.
    model_arch = gguf.MODEL_ARCH.OPENPANGU

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # MTP/NextN layers (num_hidden_layers .. +num_nextn_predict_layers-1) are real blocks
        # in ik_llama's layout (n_layer includes NextN; n_layer_kv_from_start excludes them).
        self._nextn = int(self.hparams.get("num_nextn_predict_layers", 0) or 0)
        self.block_count = int(self.hparams["num_hidden_layers"]) + self._nextn
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)

    def set_vocab(self):
        # OpenPanguV2Tokenizer is a GPT2/BPE-style tokenizer. The pre-tokenizer hash is
        # registered in Model.get_vocab_base_pre (see the openpangu entry).
        self._set_vocab_gpt2()
        # HF prepends <|pangu_text_start|> via the tokenizer post-processor; tokenizer_config
        # has no add_bos_token key, so state it explicitly for the GGUF.
        self.gguf_writer.add_add_bos_token(True)

    def set_gguf_parameters(self):
        # Base transformer params (block_count now includes NextN layers).
        Model.set_gguf_parameters(self)
        hparams = self.hparams
        arch = gguf.MODEL_ARCH_NAMES[self.model_arch]

        self.gguf_writer.add_leading_dense_block_count(hparams["first_k_dense_replace"])
        self.gguf_writer.add_vocab_size(hparams["vocab_size"])
        self.gguf_writer.add_q_lora_rank(hparams["q_lora_rank"])
        self.gguf_writer.add_kv_lora_rank(hparams["kv_lora_rank"])
        self.gguf_writer.add_key_length(hparams["qk_nope_head_dim"] + hparams["qk_rope_head_dim"])
        self.gguf_writer.add_value_length(hparams["v_head_dim"])

        # MoE
        self.gguf_writer.add_expert_feed_forward_length(hparams["moe_intermediate_size"])
        self.gguf_writer.add_expert_count(hparams["n_routed_experts"])
        self.gguf_writer.add_expert_used_count(hparams["num_experts_per_tok"])
        self.gguf_writer.add_expert_shared_count(hparams["n_shared_experts"])
        self.gguf_writer.add_expert_weights_scale(hparams["routed_scaling_factor"])
        self.gguf_writer.add_expert_weights_norm(hparams["norm_topk_prob"])
        # router_enable_expert_bias => sigmoid gating with e_score_correction bias
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)

        # RoPE
        self.gguf_writer.add_rope_dimension_count(hparams["qk_rope_head_dim"])
        self.gguf_writer.add_rope_freq_base(hparams["rope_theta"])

        # NextN / MTP
        self.gguf_writer.add_uint32(
            gguf.Keys.LLM.NEXTN_PREDICT_LAYERS.format(arch=arch), self._nextn
        )

        # DSA lightning indexer
        self.gguf_writer.add_uint32(
            gguf.Keys.Attention.INDEXER_HEAD_COUNT.format(arch=arch), hparams["index_n_heads"]
        )
        self.gguf_writer.add_uint32(
            gguf.Keys.Attention.INDEXER_KEY_LENGTH.format(arch=arch), hparams["index_head_dim"]
        )
        self.gguf_writer.add_uint32(
            gguf.Keys.Attention.INDEXER_TOP_K.format(arch=arch), hparams["index_topk"]
        )

        # SWA (window; last few layers widen to 2048 per sliding_window_list)
        if hparams.get("sliding_window") is not None:
            self.gguf_writer.add_sliding_window(hparams["sliding_window"])

        # Pangu-specific structural metadata (consumed by the OPENPANGU graph). The runtime
        # derives everything else from these plus tensor presence: DSA layers are the
        # windowless base layers (dsa_layers is redundant with swa_layers, so it is not
        # written), and block_post_norm placement follows the tensors themselves.
        self.gguf_writer.add_uint32(f"{arch}.mhc_num_stream", hparams["mhc_num_stream"])
        self.gguf_writer.add_uint32(f"{arch}.mhc_recur_norm", hparams["mhc_recur_norm"])
        self.gguf_writer.add_uint32(f"{arch}.param_sink_number", hparams["param_sink_number"])
        self.gguf_writer.add_array(f"{arch}.swa_layers", hparams["swa_layers"])
        if hparams.get("sliding_window_list") is not None:
            self.gguf_writer.add_array(f"{arch}.sliding_window_list", hparams["sliding_window_list"])

    _experts: list[dict[str, Tensor]] | None = None

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # Sigmoid router bias: rename to the deepseek-style ".bias" the tensor map expects.
        if name.endswith("e_score_correction_bias"):
            name = name.replace("e_score_correction_bias", "e_score_correction.bias")

        # NOTE: unlike DeepseekV2, we do NOT skip MTP layers — they are real blocks here.

        # Merge routed experts into stacked 3D tensors (same layout as deepseek/glm4moe).
        if name.find("mlp.experts") != -1:
            n_experts = self.hparams["n_routed_experts"]
            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch

            if len(self._experts[bid]) >= n_experts * 3:
                tensors: list[tuple[str, Tensor]] = []
                for w_name in ["down_proj", "gate_proj", "up_proj"]:
                    datas: list[Tensor] = []
                    for xid in range(n_experts):
                        ename = f"model.layers.{bid}.mlp.experts.{xid}.{w_name}.weight"
                        datas.append(self._experts[bid][ename])
                        del self._experts[bid][ename]
                    data_torch = torch.stack(datas, dim=0)
                    merged_name = f"model.layers.{bid}.mlp.experts.{w_name}.weight"
                    tensors.append((self.map_tensor_name(merged_name), data_torch))
                return tensors
            else:
                return []

        # Split the fused MLA kv_b into k_b / v_b (deepseek MLA layout). OpenPangu's
        # graph consumes the pre-split tensors directly, so do not emit the fused copy.
        if name.endswith("kv_b_proj.weight"):
            name_kb = name.replace("kv_b_proj", "k_b_proj")
            name_vb = name.replace("kv_b_proj", "v_b_proj")

            n_head_kv = self.hparams["num_attention_heads"]
            v_head_dim = self.hparams["v_head_dim"]
            qk_nope_head_dim = self.hparams["qk_nope_head_dim"]

            assert data_torch.shape[0] == n_head_kv * (v_head_dim + qk_nope_head_dim)

            kv_b = data_torch.view(n_head_kv, v_head_dim + qk_nope_head_dim, data_torch.shape[-1])
            k_b, v_b = torch.split(kv_b, [qk_nope_head_dim, v_head_dim], dim=1)
            k_b = k_b.transpose(1, 2)
            k_b = k_b.reshape(n_head_kv * data_torch.shape[-1], qk_nope_head_dim)
            v_b = v_b.reshape(n_head_kv * v_head_dim, data_torch.shape[-1])

            return [
                (self.map_tensor_name(name_kb), k_b),
                (self.map_tensor_name(name_vb), v_b),
            ]

        # Everything else maps by name.
        return [(self.map_tensor_name(name), data_torch)]


@Model.register("T5WithLMHeadModel")
@Model.register("T5ForConditionalGeneration")
@Model.register("MT5ForConditionalGeneration")
@Model.register("UMT5ForConditionalGeneration")
class T5Model(Model):
    model_arch = gguf.MODEL_ARCH.T5

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shared_token_embeddings_found = False

    def set_vocab(self):
        # to avoid TypeError: Descriptors cannot be created directly
        # exception when importing sentencepiece_model_pb2
        os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
        from sentencepiece import SentencePieceProcessor
        from sentencepiece import sentencepiece_model_pb2 as model

        tokenizer_path = self.dir_model / 'tokenizer.model'

        # many older models use spiece.model tokenizer model filename
        if not tokenizer_path.is_file():
            tokenizer_path = self.dir_model / 'spiece.model'

        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"File not found: {tokenizer_path}")

        sentencepiece_model = model.ModelProto()  # pyright: ignore[reportAttributeAccessIssue]
        sentencepiece_model.ParseFromString(open(tokenizer_path, "rb").read())

        # some models like Pile-T5 family use BPE tokenizer instead of Unigram
        if sentencepiece_model.trainer_spec.model_type == 2:  # BPE
            # assure the tokenizer model file name is correct
            assert tokenizer_path.name == 'tokenizer.model'
            return self._set_vocab_sentencepiece()
        else:
            assert sentencepiece_model.trainer_spec.model_type == 1  # UNIGRAM

        add_prefix = sentencepiece_model.normalizer_spec.add_dummy_prefix
        remove_whitespaces = sentencepiece_model.normalizer_spec.remove_extra_whitespaces
        precompiled_charsmap = sentencepiece_model.normalizer_spec.precompiled_charsmap

        tokenizer = SentencePieceProcessor()
        tokenizer.LoadFromFile(str(tokenizer_path))

        vocab_size = self.hparams.get('vocab_size', tokenizer.vocab_size())

        tokens: list[bytes] = [f"[PAD{i}]".encode("utf-8") for i in range(vocab_size)]
        scores: list[float] = [-10000.0] * vocab_size
        toktypes: list[int] = [SentencePieceTokenTypes.UNUSED] * vocab_size

        for token_id in range(tokenizer.vocab_size()):
            piece = tokenizer.IdToPiece(token_id)
            text = piece.encode("utf-8")
            score = tokenizer.GetScore(token_id)

            toktype = SentencePieceTokenTypes.NORMAL
            if tokenizer.IsUnknown(token_id):
                toktype = SentencePieceTokenTypes.UNKNOWN
            elif tokenizer.IsControl(token_id):
                toktype = SentencePieceTokenTypes.CONTROL
            elif tokenizer.IsUnused(token_id):
                toktype = SentencePieceTokenTypes.UNUSED
            elif tokenizer.IsByte(token_id):
                toktype = SentencePieceTokenTypes.BYTE

            tokens[token_id] = text
            scores[token_id] = score
            toktypes[token_id] = toktype

        added_tokens_file = self.dir_model / 'added_tokens.json'
        if added_tokens_file.is_file():
            with open(added_tokens_file, "r", encoding="utf-8") as f:
                added_tokens_json = json.load(f)
                for key in added_tokens_json:
                    token_id = added_tokens_json[key]
                    if token_id >= vocab_size:
                        logger.warning(f'ignore token {token_id}: id is out of range, max={vocab_size - 1}')
                        continue

                    tokens[token_id] = key.encode("utf-8")
                    scores[token_id] = -1000.0
                    toktypes[token_id] = SentencePieceTokenTypes.USER_DEFINED

        if vocab_size > len(tokens):
            pad_count = vocab_size - len(tokens)
            logger.debug(f"Padding vocab with {pad_count} token(s) - [PAD1] through [PAD{pad_count}]")
            for i in range(1, pad_count + 1):
                tokens.append(bytes(f"[PAD{i}]", encoding="utf-8"))
                scores.append(-1000.0)
                toktypes.append(SentencePieceTokenTypes.UNUSED)

        self.gguf_writer.add_tokenizer_model("t5")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)
        self.gguf_writer.add_add_space_prefix(add_prefix)
        self.gguf_writer.add_remove_extra_whitespaces(remove_whitespaces)
        if precompiled_charsmap:
            self.gguf_writer.add_precompiled_charsmap(precompiled_charsmap)

        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)

        self.gguf_writer.add_add_bos_token(False)
        self.gguf_writer.add_add_eos_token(True)

    def set_gguf_parameters(self):
        if (n_ctx := self.find_hparam(["n_positions"], optional=True)) is None:
            logger.warning("Couldn't find context length in config.json, assuming default value of 512")
            n_ctx = 512
        self.gguf_writer.add_context_length(n_ctx)
        self.gguf_writer.add_embedding_length(self.hparams["d_model"])
        self.gguf_writer.add_feed_forward_length(self.hparams["d_ff"])
        self.gguf_writer.add_block_count(self.hparams["num_layers"])
        self.gguf_writer.add_head_count(self.hparams["num_heads"])
        self.gguf_writer.add_key_length(self.hparams["d_kv"])
        self.gguf_writer.add_value_length(self.hparams["d_kv"])
        self.gguf_writer.add_layer_norm_eps(self.hparams["layer_norm_epsilon"])
        self.gguf_writer.add_relative_attn_buckets_count(self.hparams["relative_attention_num_buckets"])
        self.gguf_writer.add_layer_norm_rms_eps(self.hparams["layer_norm_epsilon"])
        self.gguf_writer.add_decoder_start_token_id(self.hparams["decoder_start_token_id"])
        self.gguf_writer.add_file_type(self.ftype)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        # T5 based models contain shared token embeddings tensors saved randomly as either "encoder.embed_tokens.weight",
        # "decoder.embed_tokens.weight" or "shared.weight" tensor. In some models there are even multiple of them stored
        # in the safetensors files. We use the first tensor from these three as the token embeddings for both encoder
        # and decoder and ignore the remaining ones.
        if name in ["decoder.embed_tokens.weight", "encoder.embed_tokens.weight", "shared.weight"]:
            if not self.shared_token_embeddings_found:
                name = "shared.weight"
                self.shared_token_embeddings_found = True
            else:
                logger.debug(f"Skipping shared tensor {name!r} in safetensors so that convert can end normally.")
                return []

        return [(self.map_tensor_name(name), data_torch)]


@Model.register("T5EncoderModel")
class T5EncoderModel(Model):
    model_arch = gguf.MODEL_ARCH.T5ENCODER

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shared_token_embeddings_found = False

    def set_vocab(self):
        # to avoid TypeError: Descriptors cannot be created directly
        # exception when importing sentencepiece_model_pb2
        os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
        from sentencepiece import SentencePieceProcessor
        from sentencepiece import sentencepiece_model_pb2 as model

        tokenizer_path = self.dir_model / 'tokenizer.model'

        # many older models use spiece.model tokenizer model filename
        if not tokenizer_path.is_file():
            tokenizer_path = self.dir_model / 'spiece.model'

        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"File not found: {tokenizer_path}")

        sentencepiece_model = model.ModelProto()  # pyright: ignore[reportAttributeAccessIssue]
        sentencepiece_model.ParseFromString(open(tokenizer_path, "rb").read())

        # some models like Pile-T5 family use BPE tokenizer instead of Unigram
        if sentencepiece_model.trainer_spec.model_type == 2:  # BPE
            # assure the tokenizer model file name is correct
            assert tokenizer_path.name == 'tokenizer.model'
            return self._set_vocab_sentencepiece()
        else:
            assert sentencepiece_model.trainer_spec.model_type == 1  # UNIGRAM

        add_prefix = sentencepiece_model.normalizer_spec.add_dummy_prefix
        remove_whitespaces = sentencepiece_model.normalizer_spec.remove_extra_whitespaces
        precompiled_charsmap = sentencepiece_model.normalizer_spec.precompiled_charsmap

        tokenizer = SentencePieceProcessor()
        tokenizer.LoadFromFile(str(tokenizer_path))

        vocab_size = self.hparams.get('vocab_size', tokenizer.vocab_size())

        tokens: list[bytes] = [f"[PAD{i}]".encode("utf-8") for i in range(vocab_size)]
        scores: list[float] = [-10000.0] * vocab_size
        toktypes: list[int] = [SentencePieceTokenTypes.UNUSED] * vocab_size

        for token_id in range(tokenizer.vocab_size()):
            piece = tokenizer.IdToPiece(token_id)
            text = piece.encode("utf-8")
            score = tokenizer.GetScore(token_id)

            toktype = SentencePieceTokenTypes.NORMAL
            if tokenizer.IsUnknown(token_id):
                toktype = SentencePieceTokenTypes.UNKNOWN
            elif tokenizer.IsControl(token_id):
                toktype = SentencePieceTokenTypes.CONTROL
            elif tokenizer.IsUnused(token_id):
                toktype = SentencePieceTokenTypes.UNUSED
            elif tokenizer.IsByte(token_id):
                toktype = SentencePieceTokenTypes.BYTE

            tokens[token_id] = text
            scores[token_id] = score
            toktypes[token_id] = toktype

        added_tokens_file = self.dir_model / 'added_tokens.json'
        if added_tokens_file.is_file():
            with open(added_tokens_file, "r", encoding="utf-8") as f:
                added_tokens_json = json.load(f)
                for key in added_tokens_json:
                    token_id = added_tokens_json[key]
                    if token_id >= vocab_size:
                        logger.warning(f'ignore token {token_id}: id is out of range, max={vocab_size - 1}')
                        continue

                    tokens[token_id] = key.encode("utf-8")
                    scores[token_id] = -1000.0
                    toktypes[token_id] = SentencePieceTokenTypes.USER_DEFINED

        if vocab_size > len(tokens):
            pad_count = vocab_size - len(tokens)
            logger.debug(f"Padding vocab with {pad_count} token(s) - [PAD1] through [PAD{pad_count}]")
            for i in range(1, pad_count + 1):
                tokens.append(bytes(f"[PAD{i}]", encoding="utf-8"))
                scores.append(-1000.0)
                toktypes.append(SentencePieceTokenTypes.UNUSED)

        self.gguf_writer.add_tokenizer_model("t5")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)
        self.gguf_writer.add_add_space_prefix(add_prefix)
        self.gguf_writer.add_remove_extra_whitespaces(remove_whitespaces)
        if precompiled_charsmap:
            self.gguf_writer.add_precompiled_charsmap(precompiled_charsmap)

        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)

        self.gguf_writer.add_add_bos_token(False)
        self.gguf_writer.add_add_eos_token(True)

    def set_gguf_parameters(self):
        if (n_ctx := self.find_hparam(["n_positions"], optional=True)) is None:
            logger.warning("Couldn't find context length in config.json, assuming default value of 512")
            n_ctx = 512
        self.gguf_writer.add_context_length(n_ctx)
        self.gguf_writer.add_embedding_length(self.hparams["d_model"])
        self.gguf_writer.add_feed_forward_length(self.hparams["d_ff"])
        self.gguf_writer.add_block_count(self.hparams["num_layers"])
        self.gguf_writer.add_head_count(self.hparams["num_heads"])
        self.gguf_writer.add_key_length(self.hparams["d_kv"])
        self.gguf_writer.add_value_length(self.hparams["d_kv"])
        self.gguf_writer.add_layer_norm_eps(self.hparams["layer_norm_epsilon"])
        self.gguf_writer.add_relative_attn_buckets_count(self.hparams["relative_attention_num_buckets"])
        self.gguf_writer.add_layer_norm_rms_eps(self.hparams["layer_norm_epsilon"])
        self.gguf_writer.add_file_type(self.ftype)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        # T5 based models contain shared token embeddings tensors saved randomly as either "encoder.embed_tokens.weight",
        # "decoder.embed_tokens.weight" or "shared.weight" tensor. In some models there are even multiple of them stored
        # in the safetensors files. We use the first tensor from these three as the token embeddings for both encoder
        # and decoder and ignore the remaining ones.
        if name in ["decoder.embed_tokens.weight", "encoder.embed_tokens.weight", "shared.weight"]:
            if not self.shared_token_embeddings_found:
                name = "shared.weight"
                self.shared_token_embeddings_found = True
            else:
                logger.debug(f"Skipping shared tensor {name!r} in safetensors so that convert can end normally.")
                return []

        return [(self.map_tensor_name(name), data_torch)]


@Model.register("JAISLMHeadModel")
class JaisModel(Model):
    model_arch = gguf.MODEL_ARCH.JAIS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # SwigLU activation
        assert self.hparams["activation_function"] == "swiglu"
        # ALiBi position embedding
        assert self.hparams["position_embedding_type"] == "alibi"

        # Embeddings scale
        self.embeddings_scale = 1.0
        # note: For some JAIS flavors, output is tied to (same as) wte in original model
        self.output_is_wte = False
        if 'mup_embeddings_scale' in self.hparams:
            self.output_is_wte = True   # Hack (?)
            self.embeddings_scale = self.hparams['mup_embeddings_scale']
        elif 'embeddings_scale' in self.hparams:
            self.embeddings_scale = self.hparams['embeddings_scale']
        else:
            assert False

        self.width_scale = 1.0
        if 'mup_output_alpha' in self.hparams:
            assert 'mup_width_scale' in self.hparams
            self.width_scale = self.hparams['mup_output_alpha'] * self.hparams['mup_width_scale']
        elif 'width_scale' in self.hparams:
            self.width_scale = self.hparams['width_scale']
        else:
            assert False

        self.max_alibi_bias = 8.0

    def set_vocab(self):
        self._set_vocab_gpt2()

    def set_gguf_parameters(self):
        self.gguf_writer.add_block_count(self.hparams["n_layer"])
        self.gguf_writer.add_context_length(self.hparams["n_positions"])
        self.gguf_writer.add_embedding_length(self.hparams["n_embd"])
        self.gguf_writer.add_feed_forward_length(self.hparams["n_inner"])
        self.gguf_writer.add_head_count(self.hparams["n_head"])
        self.gguf_writer.add_layer_norm_eps(self.hparams["layer_norm_epsilon"])
        self.gguf_writer.add_file_type(self.ftype)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        tensors: list[tuple[str, Tensor]] = []

        # we don't need these
        if name.endswith((".attn.bias")):
            return tensors

        if name.endswith(("relative_pe.slopes")):
            # Calculate max ALiBi bias (this is the inverse of the ALiBi calculation)
            # Some other models has max_alibi_bias spelled out explicitly in the hyperparams,
            # but Jais's PyTorch model simply precalculates the slope values and places them
            # in relative_pes.slopes
            n_head_closest_log2 = 2 ** math.floor(math.log2(self.hparams["n_head"]))
            first_val = float(data_torch[0].item())
            self.max_alibi_bias = -round(math.log2(first_val) * n_head_closest_log2)

            return tensors

        if name.endswith((".c_attn.weight", ".c_proj.weight", ".c_fc.weight", ".c_fc2.weight")):
            data_torch = data_torch.transpose(1, 0)

        new_name = self.map_tensor_name(name)

        if new_name == self.format_tensor_name(gguf.MODEL_TENSOR.TOKEN_EMBD):
            tensors.append((new_name, data_torch * self.embeddings_scale))
            if self.output_is_wte:
                tensors.append((self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT), data_torch * self.width_scale))
        elif new_name == self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT):
            assert not self.output_is_wte
            tensors.append((new_name, data_torch * self.width_scale))
        else:
            tensors.append((new_name, data_torch))

        return tensors

    def prepare_tensors(self):
        super().prepare_tensors()
        self.gguf_writer.add_max_alibi_bias(self.max_alibi_bias)


@Model.register("MiniMaxM2ForCausalLM")
class MiniMaxM2Model(Model):
    model_arch = gguf.MODEL_ARCH.MINIMAXM2
    _experts_cache: dict[int, dict[str, Tensor]] = {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hparams["num_experts"] = self.hparams["num_local_experts"]

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        if self.hparams["scoring_func"] == "sigmoid":
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        elif self.hparams["scoring_func"] == "softmax":
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
        else:
            raise ValueError(f"Unsupported scoring_func value: {self.hparams['scoring_func']}")

        self.gguf_writer.add_expert_feed_forward_length(self.find_hparam(["intermediate_size"]))
        self.gguf_writer.add_rope_dimension_count(self.find_hparam(["rotary_dim"]))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None):
        if name.endswith("e_score_correction_bias"):
            name = name.replace("e_score_correction_bias", "e_score_correction.bias")

        # merge expert weights
        if 'experts' in name:
            n_experts = self.hparams["num_experts"]
            assert bid is not None

            expert_cache = self._experts_cache.setdefault(bid, {})
            expert_cache[name] = data_torch
            expert_weights = ["w1", "w2", "w3"]

            # not enough expert weights to merge
            if len(expert_cache) < n_experts * len(expert_weights):
                return []

            tensors: list[tuple[str, Tensor]] = []
            for w_name in expert_weights:
                datas: list[Tensor] = []

                for xid in range(n_experts):
                    ename = f"model.layers.{bid}.block_sparse_moe.experts.{xid}.{w_name}.weight"
                    datas.append(expert_cache[ename])
                    del expert_cache[ename]

                data_torch = torch.stack(datas, dim=0)
                merged_name = f"model.layers.{bid}.block_sparse_moe.experts.{w_name}.weight"
                new_name = self.map_tensor_name(merged_name)
                tensors.append((new_name, data_torch))

            del self._experts_cache[bid]
            return tensors

        return super().modify_tensors(data_torch, name, bid)


@Model.register("MiniMaxM3SparseForCausalLM", "MiniMaxM3SparseForConditionalGeneration")
class MiniMaxM3Model(Model):
    model_arch = gguf.MODEL_ARCH.MINIMAXM3
    _experts_cache: dict[int, dict[str, Tensor]] = {}
    _e2m1_values = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

    @staticmethod
    def load_hparams(dir_model: Path) -> dict[str, Any]:
        return Model.load_text_hparams(dir_model)

    def set_vocab(self):
        super().set_vocab()
        # the HF tokenizer normalizes with NFC before pre-tokenization
        self.gguf_writer.add_bool("tokenizer.ggml.normalizer.nfc", True)

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        # the indexer projections are exact in BF16; F16 is not, and lower types change the selected blocks
        if n_dims > 1 and ".indexer." in new_name and self.ftype != gguf.LlamaFileType.ALL_F32:
            return gguf.GGMLQuantizationType.BF16
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def set_gguf_parameters(self):
        # the base writes intermediate_size as feed_forward_length, which only the leading dense layers use
        n_ff_exp = self.hparams["intermediate_size"]
        self.hparams["intermediate_size"] = self.hparams["dense_intermediate_size"]
        super().set_gguf_parameters()
        self.gguf_writer.add_expert_feed_forward_length(n_ff_exp)
        self.gguf_writer.add_rope_dimension_count(self.hparams["rotary_dim"])
        self.gguf_writer.add_expert_shared_count(self.hparams["n_shared_experts"])
        self.gguf_writer.add_expert_weights_scale(self.hparams["routed_scaling_factor"])
        self.gguf_writer.add_expert_weights_norm(True)
        if self.hparams["scoring_func"] == "sigmoid":
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        elif self.hparams["scoring_func"] == "softmax":
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
        else:
            raise ValueError(f"Unsupported scoring_func value: {self.hparams['scoring_func']}")
        self.gguf_writer.add_leading_dense_block_count(self.hparams["moe_layer_freq"].index(1))

        sac = self.hparams["sparse_attention_config"]
        self.gguf_writer.add_attention_indexer_head_count(sac["sparse_num_index_heads"])
        self.gguf_writer.add_attention_indexer_key_length(sac["sparse_index_dim"])
        self.gguf_writer.add_attention_indexer_top_k(sac["sparse_topk_blocks"])
        self.gguf_writer.add_attention_indexer_block_size(sac["sparse_block_size"])
        self.gguf_writer.add_attention_indexer_local_blocks(sac["sparse_local_block"])

    @staticmethod
    def _dequant_nvfp4(packed: Tensor, scale: Tensor, global_scale: Tensor) -> Tensor:
        rows, cols = packed.shape[0], packed.shape[1] * 2
        # the even column is in the low nibble; the stored global scale divides, as in compressed-tensors
        codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(rows, cols // 16, 16).long()
        values = torch.tensor(MiniMaxM3Model._e2m1_values)[codes]
        return (values * (scale.float() / global_scale.float()).unsqueeze(-1)).reshape(rows, cols)

    def get_tensors(self) -> Iterator[tuple[str, Tensor]]:
        # M3.1 ships MXFP8 projections and NVFP4 routed experts. Pair each weight with its scales by
        # name and dequantize to F32 once the set is complete.
        pending: dict[str, dict[str, Tensor]] = {}
        for name, data in super().get_tensors():
            # activation scale, only used by W4A4 kernels
            if name.endswith(".input_global_scale"):
                continue
            if name.endswith(".weight") and data.dtype == torch.float8_e4m3fn:
                weight_name, part = name, "weight"
            elif name.endswith((".weight_scale_inv", ".weight_packed", ".weight_scale", ".weight_global_scale")):
                base, _, part = name.rpartition(".")
                weight_name = base + ".weight"
            else:
                yield name, data
                continue

            parts = pending.setdefault(weight_name, {})
            parts[part] = data
            if parts.keys() == {"weight", "weight_scale_inv"}:
                fn, args = DeepseekV4Model._dequantize_mtp_weight, (parts["weight"], parts["weight_scale_inv"])
                shape = tuple(parts["weight"].shape)
            elif parts.keys() == {"weight_packed", "weight_scale", "weight_global_scale"}:
                fn, args = self._dequant_nvfp4, (parts["weight_packed"], parts["weight_scale"], parts["weight_global_scale"])
                shape = (parts["weight_packed"].shape[0], parts["weight_packed"].shape[1] * 2)
            else:
                continue
            del pending[weight_name]

            if isinstance(data, LazyTorchTensor):
                meta = LazyTorchTensor.meta_with_dtype_and_shape(torch.float32, shape)
                yield weight_name, cast(torch.Tensor, LazyTorchTensor(meta=meta, args=args, func=fn))
            else:
                yield weight_name, fn(*args)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None):
        if name.startswith(("vision_tower.", "multi_modal_projector.", "patch_merge_mlp.")):
            return []
        name = name.removeprefix("language_model.")

        # Gemma-style (1 + w) RMSNorm: bake the +1 in so llama.cpp can use plain RMSNorm
        if name.endswith("norm.weight"):
            data_torch = data_torch + 1.0

        if name.endswith("e_score_correction_bias"):
            name = name.replace("e_score_correction_bias", "e_score_correction.bias")

        if "block_sparse_moe.experts." in name:
            n_experts = self.hparams["num_local_experts"]
            assert bid is not None

            expert_cache = self._experts_cache.setdefault(bid, {})
            expert_cache[name] = data_torch
            expert_weights = ["w1", "w2", "w3"]

            if len(expert_cache) < n_experts * len(expert_weights):
                return []

            tensors: list[tuple[str, Tensor]] = []
            for w_name in expert_weights:
                datas: list[Tensor] = []

                for xid in range(n_experts):
                    ename = f"model.layers.{bid}.block_sparse_moe.experts.{xid}.{w_name}.weight"
                    datas.append(expert_cache[ename])
                    del expert_cache[ename]

                data_torch = torch.stack(datas, dim=0)
                merged_name = f"model.layers.{bid}.block_sparse_moe.experts.{w_name}.weight"
                new_name = self.map_tensor_name(merged_name)
                tensors.append((new_name, data_torch))

            del self._experts_cache[bid]
            return tensors

        return super().modify_tensors(data_torch, name, bid)


@Model.register("SmolLM3ForCausalLM")
class SmolLM3Model(LlamaModel):
    model_arch = gguf.MODEL_ARCH.SMOLLM3

    def set_vocab(self):
        super().set_vocab()
        # remove unsupported array slicing in chat template
        # ref: https://huggingface.co/ggml-org/SmolLM3-3B-GGUF/discussions/1
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.dir_model)
        if tokenizer.chat_template is not None:
            chat_template = tokenizer.chat_template.replace("[:]", "")
            self.gguf_writer.add_chat_template(chat_template)


@Model.register("SeedOssForCausalLM")
class SeedOssModel(Model):
    model_arch = gguf.MODEL_ARCH.SEED_OSS


@Model.register("Dots1ForCausalLM")
class Dots1Model(Qwen2MoeModel):
    model_arch = gguf.MODEL_ARCH.DOTS1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hparams["num_experts"] = self.hparams["n_routed_experts"]

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_leading_dense_block_count(self.hparams["first_k_dense_replace"])
        self.gguf_writer.add_expert_shared_count(self.hparams["n_shared_experts"])
        self.gguf_writer.add_expert_weights_scale(self.hparams["routed_scaling_factor"])
        self.gguf_writer.add_expert_weights_norm(self.hparams["norm_topk_prob"])

        if self.hparams["scoring_func"] == "sigmoid":
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        else:
            raise ValueError(f"Unsupported scoring_func value: {self.hparams['scoring_func']}")

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None):
        if name.endswith("e_score_correction_bias"):
            name = name.replace("e_score_correction_bias", "e_score_correction.bias")
        if "shared_experts" in name:
            return [(self.map_tensor_name(name), data_torch)]
        return super().modify_tensors(data_torch, name, bid)


@Model.register("MapleForCausalLM")
class MapleModel(Model):
    model_arch = gguf.MODEL_ARCH.MAPLE

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hparams = self.hparams

        assert hparams["hidden_act"] == "silu"
        assert hparams.get("num_shared_experts", 0) == 0
        assert hparams.get("norm_topk_prob", True)
        assert hparams.get("nope_on_global_attention", False)

        head_dim = hparams.get("head_dim", hparams["hidden_size"] // hparams["num_attention_heads"])
        partial_rotary_factor = hparams.get("partial_rotary_factor", 1.0)

        self.gguf_writer.add_vocab_size(hparams["vocab_size"])
        self.gguf_writer.add_rope_dimension_count(int(head_dim * partial_rotary_factor))
        self.gguf_writer.add_sliding_window(hparams["sliding_window"])
        self.gguf_writer.add_sliding_window_pattern([layer_type == "sliding_attention" for layer_type in hparams["layer_types"]])
        self.gguf_writer.add_expert_feed_forward_length(hparams["moe_intermediate_size"])
        clamp_val = float(hparams.get("swiglu_limit", hparams.get("swiglu_clamp", 7.0)))
        self.gguf_writer.add_swiglu_clamp_exp([clamp_val] * self.block_count)

    _experts: list[dict[str, Tensor]] | None = None

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if "mlp.experts" in name:
            n_experts = self.hparams["num_experts"]
            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch

            if len(self._experts[bid]) >= n_experts * 3:
                tensors: list[tuple[str, Tensor]] = []

                for w_name in ["down_proj", "gate_proj", "up_proj"]:
                    datas: list[Tensor] = []

                    for xid in range(n_experts):
                        ename = f"model.layers.{bid}.mlp.experts.{xid}.{w_name}.weight"
                        datas.append(self._experts[bid][ename])
                        del self._experts[bid][ename]

                    merged = torch.stack(datas, dim=0)
                    merged_name = f"model.layers.{bid}.mlp.experts.{w_name}.weight"
                    tensors.append((self.map_tensor_name(merged_name), merged))

                return tensors
            return []

        return [(self.map_tensor_name(name), data_torch)]

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._experts is not None:
            experts = [name for layer in self._experts for name in layer]
            if len(experts) > 0:
                raise ValueError(f"Unprocessed experts: {experts}")


@Model.register("Glm4MoeForCausalLM")
class Glm4MoeModel(Model):
    model_arch = gguf.MODEL_ARCH.GLM4_MOE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # GLM4_MOE has num_hidden_layers + 1 actual layers (including NextN layer)
        self.block_count = self.hparams["num_hidden_layers"] + self.hparams.get("num_nextn_predict_layers", 0)
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)

    def set_vocab(self):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.dir_model)
        special_vocab = gguf.SpecialVocab(self.dir_model, load_merges=True)
        tokens, toktypes, tokpre = self.get_vocab_base()
        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre(tokpre)
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_types(toktypes)

        # Special tokens
        # Note: Using <|endoftext|> (151329) for eot causes endless generation
        special_vocab._set_special_token("bos", tokenizer.get_added_vocab()["[gMASK]"])  # 151331
        special_vocab._set_special_token("eot", tokenizer.get_added_vocab()["<|user|>"])  # 151336
        special_vocab._set_special_token("unk", tokenizer.get_added_vocab()["<|endoftext|>"]) # 151329
        special_vocab._set_special_token("eom", tokenizer.get_added_vocab()["<|observation|>"])  # 151338

        # Patch broken chat template
        if isinstance(special_vocab.chat_template, str) and "visible_text(m.content).endswith" in special_vocab.chat_template:
            special_vocab.chat_template = special_vocab.chat_template.replace(
                """{{ visible_text(m.content) }}\n{{- '/nothink' if (enable_thinking is defined and not enable_thinking and not visible_text(m.content).endswith("/nothink")) else '' -}}""",
                """{% set content = visible_text(m.content) %}{{ content }}\n{{- '/nothink' if (enable_thinking is defined and not enable_thinking and not content.endswith("/nothink")) else '' -}}""")

        special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        if (rope_dim := self.hparams.get("head_dim")) is None:
            rope_dim = (
                self.hparams["hidden_size"] // self.hparams["num_attention_heads"]
            )
        self.gguf_writer.add_rope_dimension_count(
            int(rope_dim * self.hparams.get("partial_rotary_factor", 0.5))
        )

        # MoE parameters - Use only routed expert count (shared experts handled separately)
        if (n_routed_experts := self.hparams.get("n_routed_experts")) is not None:
            self.gguf_writer.add_expert_count(n_routed_experts)
        if (moe_intermediate_size := self.hparams.get("moe_intermediate_size")) is not None:
            self.gguf_writer.add_expert_feed_forward_length(moe_intermediate_size)
        if (n_shared_experts := self.hparams.get("n_shared_experts")) is not None:
            self.gguf_writer.add_expert_shared_count(n_shared_experts)
        if (first_k_dense_replace := self.hparams.get("first_k_dense_replace")) is not None:
            self.gguf_writer.add_leading_dense_block_count(first_k_dense_replace)

        # Expert gating function (sigmoid for GLM4_MOE)
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)

        # Routed scaling factor
        if (routed_scaling_factor := self.hparams.get("routed_scaling_factor")) is not None:
            self.gguf_writer.add_expert_weights_scale(routed_scaling_factor)

        # Normalise topk probabilities
        if (norm_topk_prob := self.hparams.get("norm_topk_prob")) is not None:
            self.gguf_writer.add_expert_weights_norm(norm_topk_prob)

        # NextN/MTP prediction layers
        if (num_nextn_predict_layers := self.hparams.get("num_nextn_predict_layers")) is not None:
            self.gguf_writer.add_nextn_predict_layers(num_nextn_predict_layers)

    _experts: list[dict[str, Tensor]] | None = None

    def modify_tensors(
        self, data_torch: Tensor, name: str, bid: int | None
    ) -> Iterable[tuple[str, Tensor]]:
        if name.startswith("model.visual."):  # ignore visual part
            return []
        elif name.startswith("model.language_model."):
            name = name.replace("language_model.", "")  # for multimodal variants

        # Handle main token embedding (but not layer-specific NextN embeddings)
        if name == "model.embed_tokens.weight" and ".layers." not in name:
            return [(self.map_tensor_name("token_embd.weight"), data_torch)]

        # Handle routed experts
        if name.find("mlp.experts") != -1:
            n_experts = self.hparams["n_routed_experts"]
            assert bid is not None

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch

            if len(self._experts[bid]) >= n_experts * 3:
                tensors: list[tuple[str, Tensor]] = []

                # merge the experts into a single 3d tensor
                for w_name in ["down_proj", "gate_proj", "up_proj"]:
                    datas: list[Tensor] = []

                    for xid in range(n_experts):
                        ename = f"model.layers.{bid}.mlp.experts.{xid}.{w_name}.weight"
                        datas.append(self._experts[bid][ename])
                        del self._experts[bid][ename]

                    data_torch = torch.stack(datas, dim=0)

                    merged_name = f"model.layers.{bid}.mlp.experts.{w_name}.weight"

                    new_name = self.map_tensor_name(merged_name)
                    tensors.append((new_name, data_torch))
                return tensors
            else:
                return []

        if name.endswith("e_score_correction_bias"):
            name = name.replace("e_score_correction_bias", "e_score_correction.bias")

        new_name = self.map_tensor_name(name)

        return [(new_name, data_torch)]

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._experts is not None:
            # flatten `list[dict[str, Tensor]]` into `list[str]`
            experts = [k for d in self._experts for k in d.keys()]
            if len(experts) > 0:
                raise ValueError(f"Unprocessed experts: {experts}")


@Model.register("GlmLoopForConditionalGeneration")
@Model.register("GlmLoopForCausalLM")
class GlmLoopModel(DeepseekV2Model):
    model_arch = gguf.MODEL_ARCH.GLM_LOOP

    @staticmethod
    def load_hparams(dir_model):
        return Model.load_text_hparams(dir_model)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.block_count = self.hparams["num_hidden_layers"]
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)

    def set_vocab(self):
        self._set_vocab_gpt2()

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hp = self.hparams
        start = hp["loop_prelude_layers"]
        end = start + hp["loop_layers"]
        if end + hp["loop_coda_layers"] != self.block_count:
            raise ValueError("Inconsistent GLM loop layer counts")
        self.gguf_writer.add_loop_start(start)
        self.gguf_writer.add_loop_end(end)
        self.gguf_writer.add_loop_count(hp["loop_cycles"])
        self.gguf_writer.add_sliding_window(hp["loop_swa_window"])
        self.gguf_writer.add_attention_indexer_head_count(hp["index_n_heads"])
        self.gguf_writer.add_attention_indexer_key_length(hp["index_head_dim"])
        self.gguf_writer.add_attention_indexer_top_k(hp["index_topk"])
        indexer_types = hp.get("indexer_types")
        if indexer_types is not None:
            if any(t not in ("full", "shared") for t in indexer_types):
                raise ValueError("Unsupported GLM loop indexer type")
            self.gguf_writer.add_attention_indexer_types([t == "full" for t in indexer_types])
        rope_parameters = hp.get("rope_parameters", {})
        sections = rope_parameters.get("mrope_section", [8, 12, 12])
        self.gguf_writer.add_rope_dimension_sections(list(sections) + [0] * (4 - len(sections)))
        self.gguf_writer.add_rope_freq_base(rope_parameters.get("rope_theta", 10000000.0))
        self.gguf_writer.add_key_length(hp["kv_lora_rank"] + hp["qk_rope_head_dim"])
        self.gguf_writer.add_value_length(hp["kv_lora_rank"])
        self.gguf_writer.add_key_length_mla(hp["qk_nope_head_dim"] + hp["qk_rope_head_dim"])
        self.gguf_writer.add_value_length_mla(hp["v_head_dim"])
        self.gguf_writer.add_rope_dimension_count(hp["qk_rope_head_dim"])

    def modify_tensors(self, data_torch, name, bid):
        if name.startswith("model.visual."):
            return []
        if name.startswith("model.language_model."):
            name = name.replace("language_model.", "", 1)
        m = re.match(r"model\.layers\.(\d+)\.", name)
        if m and int(m.group(1)) >= self.hparams["num_hidden_layers"]:
            return []
        m = re.match(r"loop_region_gate_1_(\d+)\.(weight|bias)$", name)
        if m:
            return [(f"loop_gate_{m.group(1)}.{m.group(2)}", data_torch)]
        m = re.match(r"model\.loop_damp_gates\.(\d+)\.(weight|bias)$", name)
        if m:
            return [(f"loop_gate_{m.group(1)}.{m.group(2)}", data_torch)]
        if name.endswith("kv_b_proj.weight"):
            n_head_kv = self.hparams["num_key_value_heads"]
            v_head_dim = self.hparams["v_head_dim"]
            qk_nope_head_dim = self.hparams["qk_nope_head_dim"]
            kv_b = data_torch.view(n_head_kv, v_head_dim + qk_nope_head_dim, data_torch.shape[-1])
            k_b, v_b = torch.split(kv_b, [qk_nope_head_dim, v_head_dim], dim=1)
            k_b = k_b.transpose(1, 2)
            return [
                (self.map_tensor_name(name.replace("kv_b_proj", "k_b_proj")), k_b),
                (self.map_tensor_name(name.replace("kv_b_proj", "v_b_proj")), v_b),
            ]
        return super().modify_tensors(data_torch, name, bid)


@Model.register("ChatGLMModel", "ChatGLMForConditionalGeneration")
class ChatGLMModel(Model):
    model_arch = gguf.MODEL_ARCH.CHATGLM

    def set_vocab_chatglm3(self):
        dir_model = self.dir_model
        hparams = self.hparams
        tokens: list[bytes] = []
        toktypes: list[int] = []
        scores: list[float] = []

        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(dir_model, trust_remote_code=True)
        vocab_size = hparams.get("padded_vocab_size", len(tokenizer.get_vocab()))
        assert max(tokenizer.get_vocab().values()) < vocab_size
        role_special_tokens = ["<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"]
        special_tokens = ["[MASK]", "[gMASK]", "[sMASK]", "sop", "eop"] + role_special_tokens
        for token_id in range(vocab_size):
            piece = tokenizer._convert_id_to_token(token_id)
            if token_id == 0:
                piece = "<unk>"
            elif token_id == 1:
                piece = "<bos>"
            elif token_id == 2:
                piece = "<eos>"

            text = piece.encode("utf-8")
            score = 0.0
            # Referencing the tokenizer Python implementation(https://huggingface.co/THUDM/chatglm3-6b/blob/main/tokenization_chatglm.py),
            # it is only valid if it is less than tokenizer.tokenizer.sp_model.vocab_size()
            if len(piece) != 0 and token_id < tokenizer.tokenizer.sp_model.vocab_size():
                score = tokenizer.tokenizer.sp_model.get_score(token_id)

            if token_id >= tokenizer.tokenizer.sp_model.vocab_size():
                if piece in special_tokens:
                    toktype = SentencePieceTokenTypes.CONTROL
                elif len(piece) == 0:
                    text = f"[PAD{token_id}]".encode("utf-8")
                    toktype = SentencePieceTokenTypes.UNUSED
                else:
                    toktype = SentencePieceTokenTypes.USER_DEFINED
                tokens.append(text)
                scores.append(score)
                toktypes.append(toktype)
                continue

            toktype = SentencePieceTokenTypes.NORMAL
            if tokenizer.tokenizer.sp_model.is_unknown(token_id):
                toktype = SentencePieceTokenTypes.UNKNOWN
            elif tokenizer.tokenizer.sp_model.is_control(token_id):
                toktype = SentencePieceTokenTypes.CONTROL
            elif tokenizer.tokenizer.sp_model.is_unused(token_id):
                toktype = SentencePieceTokenTypes.UNUSED
            elif tokenizer.tokenizer.sp_model.is_byte(token_id):
                toktype = SentencePieceTokenTypes.BYTE

            tokens.append(text)
            scores.append(score)
            toktypes.append(toktype)

        self.gguf_writer.add_tokenizer_model("llama")
        # glm3 needs prefix and suffix formatted as:
        # prompt = "[gMASK]sop<|user|>\n" + prompt + "<|assistant|>"
        self.gguf_writer.add_tokenizer_pre("chatglm-spm")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)

    @staticmethod
    def token_bytes_to_string(b):
        from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
        byte_encoder = bytes_to_unicode()
        return ''.join([byte_encoder[ord(char)] for char in b.decode('latin-1')])

    @staticmethod
    def bpe(mergeable_ranks: dict[bytes, int], token: bytes, max_rank: int | None = None) -> list[bytes]:
        parts = [bytes([b]) for b in token]
        while True:
            min_idx = None
            min_rank = None
            for i, pair in enumerate(zip(parts[:-1], parts[1:])):
                rank = mergeable_ranks.get(pair[0] + pair[1])
                if rank is not None and (min_rank is None or rank < min_rank):
                    min_idx = i
                    min_rank = rank
            if min_rank is None or (max_rank is not None and min_rank >= max_rank):
                break
            assert min_idx is not None
            parts = parts[:min_idx] + [parts[min_idx] + parts[min_idx + 1]] + parts[min_idx + 2:]
        return parts

    def set_vocab(self):
        if "THUDM/chatglm3-6b" in self.hparams.get("_name_or_path", ""):
            self.set_vocab_chatglm3()
            return

        dir_model = self.dir_model
        hparams = self.hparams
        tokens: list[str] = []
        toktypes: list[int] = []

        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(dir_model, trust_remote_code=True)
        vocab_size = hparams["padded_vocab_size"]
        assert max(tokenizer.get_vocab().values()) < vocab_size

        tokpre = self.get_vocab_base_pre(tokenizer)

        merges = []
        vocab = {}
        mergeable_ranks = tokenizer.mergeable_ranks
        for token, rank in mergeable_ranks.items():
            vocab[ChatGLMModel.token_bytes_to_string(token)] = rank
            if len(token) == 1:
                continue
            merged = ChatGLMModel.bpe(mergeable_ranks, token, max_rank=rank)
            assert len(merged) >= 2 and len(merged) <= 7
            merges.append(' '.join(map(ChatGLMModel.token_bytes_to_string, merged)))

        # for this kind of tokenizer, added_vocab is not a subset of vocab, so they need to be combined
        added_vocab = tokenizer.get_added_vocab()
        reverse_vocab = {id_ : encoded_tok for encoded_tok, id_ in {**vocab, **added_vocab}.items()}

        for i in range(vocab_size):
            if i not in reverse_vocab:
                tokens.append(f"[PAD{i}]")
                toktypes.append(gguf.TokenType.UNUSED)
            elif reverse_vocab[i] in added_vocab:
                tokens.append(reverse_vocab[i])
                if tokenizer.added_tokens_decoder[i].special:
                    toktypes.append(gguf.TokenType.CONTROL)
                else:
                    toktypes.append(gguf.TokenType.USER_DEFINED)
            else:
                tokens.append(reverse_vocab[i])
                toktypes.append(gguf.TokenType.NORMAL)

        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre(tokpre)
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(dir_model, load_merges=False)
        special_vocab.merges = merges
        # only add special tokens when they were not already loaded from config.json
        special_vocab._set_special_token("eos", tokenizer.get_added_vocab()["<|endoftext|>"])
        special_vocab._set_special_token("eot", tokenizer.get_added_vocab()["<|user|>"])
        # this one is usually not in config.json anyway
        special_vocab._set_special_token("unk", tokenizer.get_added_vocab()["<|endoftext|>"])
        special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        n_embed = self.hparams.get("hidden_size", self.hparams.get("n_embed"))
        n_head = self.hparams.get("n_head", self.hparams.get("num_attention_heads"))
        n_head_kv = self.hparams.get("multi_query_group_num", n_head)
        self.gguf_writer.add_context_length(self.hparams.get("seq_length", n_embed))
        self.gguf_writer.add_embedding_length(n_embed)
        self.gguf_writer.add_feed_forward_length(self.hparams.get("ffn_hidden_size", 4 * n_embed))
        self.gguf_writer.add_block_count(self.hparams["num_layers"])
        self.gguf_writer.add_head_count(n_head)
        self.gguf_writer.add_head_count_kv(n_head_kv)
        self.gguf_writer.add_layer_norm_rms_eps(self.hparams["layernorm_epsilon"])
        self.gguf_writer.add_file_type(self.ftype)
        self.gguf_writer.add_rope_dimension_count(64)
        self.gguf_writer.add_add_bos_token(False)
        rope_freq = 10000
        if "rope_ratio" in self.hparams:
            rope_freq = rope_freq * self.hparams["rope_ratio"]
        self.gguf_writer.add_rope_freq_base(rope_freq)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        del bid  # unused

        if name.endswith(".rotary_pos_emb.inv_freq"):
            return []

        name = name.removeprefix("transformer.")
        return [(self.map_tensor_name(name), data_torch)]


@Model.register("BailingMoeV2ForCausalLM")
class BailingMoeV2Model(Model):
    model_arch = gguf.MODEL_ARCH.BAILINGMOE2

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if nextn_layers := self.hparams.get("num_nextn_predict_layers", 0):
            self.block_count = self.hparams["num_hidden_layers"] + nextn_layers
            self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)

    def set_vocab(self):
        self._set_vocab_gpt2()

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hparams = self.hparams
        if (rope_dim := hparams.get("head_dim")) is None:
            rope_dim = hparams["hidden_size"] // hparams["num_attention_heads"]

        self.gguf_writer.add_rope_dimension_count(int(rope_dim * self.hparams.get("partial_rotary_factor", 0.5)))
        rope_scaling = self.hparams.get("rope_scaling") or {}
        if rope_scaling.get("rope_type", rope_scaling.get("type")) == "yarn" and "factor" in rope_scaling:
            self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.YARN)
            self.gguf_writer.add_rope_scaling_factor(rope_scaling["factor"])
            self.gguf_writer.add_rope_scaling_orig_ctx_len(rope_scaling["original_max_position_embeddings"])
        else:
            self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.NONE)
        self.gguf_writer.add_leading_dense_block_count(hparams["first_k_dense_replace"])
        self.gguf_writer.add_vocab_size(hparams["vocab_size"])
        self.gguf_writer.add_expert_feed_forward_length(hparams["moe_intermediate_size"])
        self.gguf_writer.add_expert_shared_feed_forward_length(hparams.get("moe_shared_expert_intermediate_size", hparams["moe_intermediate_size"] * hparams["num_shared_experts"]))
        self.gguf_writer.add_expert_weights_scale(hparams["routed_scaling_factor"])
        self.gguf_writer.add_expert_count(hparams["num_experts"])
        self.gguf_writer.add_expert_shared_count(hparams["num_shared_experts"])
        self.gguf_writer.add_expert_group_count(hparams["n_group"])
        self.gguf_writer.add_expert_group_used_count(hparams["topk_group"])
        self.gguf_writer.add_expert_weights_norm(hparams["norm_topk_prob"])

        if hparams["score_function"] == "sigmoid":
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        elif hparams["score_function"] == "softmax":
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
        else:
            raise ValueError(f"Unsupported score_function value: {hparams['score_function']}")

        if (nextn_layers := self.hparams.get("num_nextn_predict_layers")) is not None:
            self.gguf_writer.add_nextn_predict_layers(nextn_layers)

    _experts: list[dict[str, Tensor]] | None = None

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if "mlp.experts" in name:
            n_experts = self.hparams["num_experts"]
            assert bid is not None

            tensors: list[tuple[str, Tensor]] = []

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch

            if len(self._experts[bid]) >= n_experts * 3:
                # merge the experts into a single 3d tensor
                for w_name in ["down_proj", "gate_proj", "up_proj"]:
                    datas: list[Tensor] = []

                    for xid in range(n_experts):
                        ename = f"model.layers.{bid}.mlp.experts.{xid}.{w_name}.weight"
                        datas.append(self._experts[bid][ename])
                        del self._experts[bid][ename]

                    data_torch = torch.stack(datas, dim=0)

                    merged_name = f"model.layers.{bid}.mlp.experts.{w_name}.weight"

                    new_name = self.map_tensor_name(merged_name)

                    tensors.append((new_name, data_torch))

            return tensors

        if name.endswith(".expert_bias"):
            name = name.replace(".expert_bias", ".expert_bias.bias")

        return [(self.map_tensor_name(name), data_torch)]

    def prepare_tensors(self):
        super().prepare_tensors()

        if self._experts is not None:
            # flatten `list[dict[str, Tensor]]` into `list[str]`
            experts = [k for d in self._experts for k in d.keys()]
            if len(experts) > 0:
                raise ValueError(f"Unprocessed experts: {experts}")


@Model.register("HYV3ForCausalLM")
class HyV3Model(Qwen2MoeModel):
    model_arch = gguf.MODEL_ARCH.HY_V3

    def get_vocab_base_pre(self, tokenizer) -> str:
        # Hunyuan BPE pre-tokenizer
        return "hunyuan-dense"

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hparams = self.hparams
        n_shared = int(hparams.get("num_shared_experts", 1))
        self.gguf_writer.add_expert_shared_feed_forward_length(
            int(hparams["moe_intermediate_size"]) * n_shared)
        self.gguf_writer.add_expert_weights_norm(bool(hparams.get("route_norm", True)))
        self.gguf_writer.add_expert_weights_scale(float(hparams.get("router_scaling_factor", 1.0)))
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)

@Model.register("LagunaForCausalLM")
class LagunaModel(Model):
    model_arch = gguf.MODEL_ARCH.LAGUNA

    _experts: list[dict[str, Tensor]] | None = None

    def set_gguf_parameters(self):
        hparams = self.hparams
        arch = gguf.MODEL_ARCH_NAMES[self.model_arch]
        n_layers = int(hparams["num_hidden_layers"])
        n_head_base = int(hparams["num_attention_heads"])
        n_kv_base = int(hparams.get("num_key_value_heads", n_head_base))
        head_dim = int(hparams.get("head_dim", hparams["hidden_size"] // n_head_base))

        heads_per_layer = hparams.get("num_attention_heads_per_layer")
        kv_per_layer = hparams.get("num_key_value_heads_per_layer")

        head_arr: list[int] = []
        kv_arr: list[int] = []
        for i in range(n_layers):
            head_arr.append(int(heads_per_layer[i]) if heads_per_layer is not None else n_head_base)
            kv_arr.append(int(kv_per_layer[i]) if kv_per_layer is not None else n_kv_base)

        rope_params = hparams.get("rope_parameters", {})
        full_rope = rope_params.get("full_attention", rope_params)
        swa_rope = rope_params.get("sliding_attention", {})
        # Laguna can specify different rotary widths for full-attention and SWA layers.
        # M.1 uses the full-attention value from rope_parameters; XS.2 SWA omits the key
        # because those layers rotate the whole head.
        partial_rotary_factor = float(hparams.get("partial_rotary_factor", 1.0))
        partial_rotary_factor_full = float(full_rope.get("partial_rotary_factor", partial_rotary_factor))
        partial_rotary_factor_swa = float(swa_rope.get("partial_rotary_factor", 1.0))

        self.gguf_writer.add_context_length(int(hparams["max_position_embeddings"]))
        self.gguf_writer.add_embedding_length(int(hparams["hidden_size"]))
        self.gguf_writer.add_block_count(n_layers)
        self.gguf_writer.add_feed_forward_length(int(hparams["intermediate_size"]))
        self.gguf_writer.add_head_count(head_arr)
        if all(n_kv == kv_arr[0] for n_kv in kv_arr):
            self.gguf_writer.add_head_count_kv(kv_arr[0])
        else:
            self.gguf_writer.add_head_count_kv(kv_arr)
        self.gguf_writer.add_key_length(head_dim)
        self.gguf_writer.add_value_length(head_dim)
        self.gguf_writer.add_layer_norm_rms_eps(float(hparams["rms_norm_eps"]))
        self.gguf_writer.add_file_type(self.ftype)

        self.gguf_writer.add_sliding_window(int(hparams["sliding_window"]))
        # GGUF's rope.dimension_count is the number of scalar Q/K dimensions
        # that ggml_rope_ext should rotate. It is not the number of RoPE pairs;
        # the frequency table uses dimension_count / 2 entries later.
        self.gguf_writer.add_rope_dimension_count(int(head_dim * partial_rotary_factor_full))
        self.gguf_writer.add_uint32(f"{arch}.rope.dimension_count_swa", int(head_dim * partial_rotary_factor_swa))
        self.gguf_writer.add_rope_freq_base(float(full_rope.get("rope_theta", 500000.0)))
        self.gguf_writer.add_float32(f"{arch}.rope.freq_base_swa", float(swa_rope.get("rope_theta", 10000.0)))
        if full_rope.get("rope_type") == "yarn":
            self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.YARN)
            self.gguf_writer.add_rope_scaling_factor(float(full_rope.get("factor", 1.0)))
            self.gguf_writer.add_rope_scaling_orig_ctx_len(int(full_rope.get(
                "original_max_position_embeddings",
                rope_params.get("original_max_position_embeddings", hparams["max_position_embeddings"]),
            )))
            # GGUF's YaRN ext_factor is the config's extrapolation_factor. The main
            # factor above is the context-extension scale and should not be mirrored here.
            self.gguf_writer.add_rope_scaling_yarn_ext_factor(float(full_rope.get("extrapolation_factor", 1.0)))
            self.gguf_writer.add_rope_scaling_yarn_attn_factor(float(full_rope.get("attention_factor", 1.0)))
            self.gguf_writer.add_rope_scaling_yarn_beta_fast(float(full_rope.get("beta_fast", 32.0)))
            self.gguf_writer.add_rope_scaling_yarn_beta_slow(float(full_rope.get("beta_slow", 1.0)))

        self.gguf_writer.add_expert_count(int(hparams["num_experts"]))
        self.gguf_writer.add_expert_used_count(int(hparams["num_experts_per_tok"]))
        self.gguf_writer.add_expert_feed_forward_length(int(hparams["moe_intermediate_size"]))
        if (shared_dim := hparams.get("shared_expert_intermediate_size")) is not None and int(shared_dim) > 0:
            self.gguf_writer.add_expert_shared_feed_forward_length(int(shared_dim))
        if (routing_scale := hparams.get("moe_routed_scaling_factor")) is not None:
            self.gguf_writer.add_expert_weights_scale(float(routing_scale))
        self.gguf_writer.add_expert_weights_norm(True)
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)

        leading_dense = 0
        for mlp_type in hparams.get("mlp_layer_types", []):
            if mlp_type != "dense":
                break
            leading_dense += 1
        self.gguf_writer.add_uint32(f"{arch}.leading_dense_block_count", leading_dense)

        if hparams.get("moe_apply_router_weight_on_input", False):
            raise ValueError("moe_apply_router_weight_on_input=True is not supported for Laguna")

    def set_vocab(self) -> None:
        super().set_vocab()
        if isinstance(eos_token_id := self.hparams.get("eos_token_id"), list) and len(eos_token_id) > 1:
            # Poolside uses token 24 (</assistant>) as a turn boundary.
            self.gguf_writer.add_eot_token_id(int(eos_token_id[1]))
        template_file = self.dir_model / "chat_template.jinja"
        if template_file.is_file():
            self.gguf_writer.add_chat_template(template_file.read_text(encoding="utf-8"))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if bid is not None and name in (
            f"model.layers.{bid}.mlp.experts.e_score_correction_bias",
            f"model.layers.{bid}.mlp.experts.e_score_correction",
        ):
            # The C++ loader asks for this tensor through the ".bias" suffix.
            # Keep the Laguna converter aligned with existing community GGUFs.
            yield f"blk.{bid}.exp_probs_b.bias", data_torch
            return

        if name.endswith(".self_attn.g_proj.weight"):
            # HF stores the head-wise attention gate with a singleton dimension.
            data_torch = data_torch.squeeze().contiguous()

        if bid is not None and re.match(r"model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight$", name):
            n_experts = int(self.find_hparam(["num_experts"]))
            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]

            self._experts[bid][name] = data_torch
            if len(self._experts[bid]) < n_experts * 3:
                return

            for w_name in ("down_proj", "gate_proj", "up_proj"):
                datas: list[Tensor] = []
                for xid in range(n_experts):
                    ename = f"model.layers.{bid}.mlp.experts.{xid}.{w_name}.weight"
                    datas.append(self._experts[bid][ename])
                    del self._experts[bid][ename]

                merged = torch.stack(datas, dim=0)
                merged_name = f"model.layers.{bid}.mlp.experts.{w_name}.weight"
                yield from super().modify_tensors(merged, merged_name, bid)
            return

        yield from super().modify_tensors(data_torch, name, bid)

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._experts is not None:
            experts = [k for d in self._experts for k in d.keys()]
            if experts:
                raise ValueError(f"Unprocessed experts: {experts}")


@Model.register("Step5ForCausalLM", "Step5ForConditionalGeneration", "MMGPTStepRoboticsForCausalLM")
class Step5Model(Model):
    """BF16 Step-5 text backbone, using the reference's dense attention fallback."""
    model_arch = gguf.MODEL_ARCH.STEP5

    @staticmethod
    def load_hparams(dir_model: Path) -> dict[str, Any]:
        config = Model.load_hparams(dir_model)
        return {**config, **config.get("text_config", {})}

    def get_tensors(self) -> Iterator[tuple[str, Tensor]]:
        # Some releases repeat tensors across shards; the index is authoritative.
        index = self.dir_model / "model.safetensors.index.json"
        if not self.is_safetensors or not index.is_file():
            yield from super().get_tensors()
            return
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        from safetensors import safe_open
        for part in self.part_names:
            with safe_open(self.dir_model / part, framework="pt", device="cpu") as shard:
                for name in shard.keys():
                    if weight_map.get(name) != part:
                        continue
                    data = (LazyTorchTensor.from_safetensors_slice(shard.get_slice(name))
                            if self.lazy else shard.get_tensor(name))
                    yield name, data

    def set_gguf_parameters(self):
        hp = self.hparams
        n = self.block_count
        d = int(hp["head_dim"])
        layer_types = hp["layer_types"][:n]
        rope_dims = [round(d * float(f)) for f in hp["partial_rotary_factors"][:n]]
        theta = hp["rope_theta"][:n]
        if len(layer_types) != n or len(rope_dims) != n or len(theta) != n:
            raise ValueError("Step5 requires per-layer attention and RoPE configuration")
        scaling = hp.get("rope_scaling") or {}
        if float(scaling.get("factor", 1.0)) != 1.0:
            raise ValueError("Step5 dense converter currently supports identity RoPE scaling only")
        arch = gguf.MODEL_ARCH_NAMES[self.model_arch]
        self.gguf_writer.add_block_count(n)  # omit the appended MTP blocks
        self.gguf_writer.add_context_length(int(hp["max_position_embeddings"]))
        self.gguf_writer.add_embedding_length(int(hp["hidden_size"]))
        self.gguf_writer.add_feed_forward_length(int(hp["intermediate_size"]))
        self.gguf_writer.add_head_count(int(hp["num_attention_heads"]))
        self.gguf_writer.add_head_count_kv(int(hp["num_attention_groups"]))
        self.gguf_writer.add_key_length(d)
        self.gguf_writer.add_value_length(d)
        self.gguf_writer.add_layer_norm_rms_eps(float(hp["rms_norm_eps"]))
        self.gguf_writer.add_file_type(self.ftype)
        self.gguf_writer.add_sliding_window(int(hp["sliding_window"]))
        self.gguf_writer.add_sliding_window_pattern([t == "sliding_attention" for t in layer_types])
        self.gguf_writer.add_rope_dimension_count(max(rope_dims))
        self.gguf_writer.add_array(f"{arch}.rope.dimension_count_per_layer", rope_dims)
        self.gguf_writer.add_rope_freq_base(float(max(theta)))
        self.gguf_writer.add_array(f"{arch}.rope.freq_base_per_layer", [float(t) for t in theta])
        apply = hp.get("yarn_only_types")
        self.gguf_writer.add_uint32(f"{arch}.rope.scaling.apply_mask",
                3 if not apply else (1 if "full_attention" in apply else 0) | (2 if "sliding_attention" in apply else 0))
        self.gguf_writer.add_expert_count(int(hp["moe_num_experts"]))
        self.gguf_writer.add_expert_used_count(int(hp["num_experts_per_tok"]))
        self.gguf_writer.add_expert_feed_forward_length(int(hp["moe_intermediate_size"]))
        self.gguf_writer.add_expert_shared_feed_forward_length(int(hp["share_expert_dim"]))
        self.gguf_writer.add_expert_weights_scale(float(hp["moe_router_scaling_factor"]))
        self.gguf_writer.add_expert_weights_norm(bool(hp["norm_expert_weight"]))
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        self.gguf_writer.add_array(f"{arch}.swiglu_limits", [float(v) for v in hp["swiglu_limits"][:n]])
        self.gguf_writer.add_array(f"{arch}.swiglu_limits_shared", [float(v) for v in hp["swiglu_limits_shared"][:n]])

        sc = hp.get("sparse_config") or {}
        if sc:
            p = f"{arch}.sparse."
            self.gguf_writer.add_bool(p + "enabled", bool(sc.get("enabled", True)))
            self.gguf_writer.add_string(p + "attention_impl", sc.get("attention_impl", "sparse_gqa"))
            self.gguf_writer.add_array(p + "apply_to_layer_types", sc.get("apply_to_layer_types", ["full_attention"]))
            self.gguf_writer.add_uint32(p + "region_block_size", int(sc.get("region_block_size", 8)))
            self.gguf_writer.add_uint32(p + "topk", int(sc.get("topk", 512)))
            self.gguf_writer.add_uint32(p + "proxy_dim", int(sc.get("proxy_dim", 256)))
            self.gguf_writer.add_uint32(p + "num_provider_groups", int(sc.get("num_provider_groups", 4)))
            self.gguf_writer.add_string(p + "compression_method", sc.get("compression_method", "csa_block_compress"))
            p += "indexer."
            self.gguf_writer.add_uint32(p + "num_heads", int(sc.get("sparse_indexer_num_heads", 16)))
            self.gguf_writer.add_uint32(p + "num_k_heads", int(sc.get("sparse_indexer_num_k_heads", 1)))
            self.gguf_writer.add_uint32(p + "rope_dim", int(sc.get("sparse_indexer_rope_dim", 32)))
            self.gguf_writer.add_bool(p + "use_rope", bool(sc.get("sparse_indexer_use_rope", True)))
            self.gguf_writer.add_string(p + "q_norm_type", sc.get("sparse_indexer_q_norm_type", "rmsnorm"))
            self.gguf_writer.add_string(p + "k_norm_type", sc.get("sparse_indexer_k_norm_type", "layernorm"))
            self.gguf_writer.add_string(p + "csa_z_norm_type", sc.get("sparse_indexer_csa_z_norm_type", "none"))
            self.gguf_writer.add_string(p + "softmax_variant", sc.get("sparse_indexer_softmax_variant", "ssmax"))
            self.gguf_writer.add_string(p + "ssmax_s_granularity", sc.get("sparse_indexer_ssmax_s_granularity", "q_head"))

    def get_vocab_base_pre(self, tokenizer) -> str:
        return "deepseek-v3"  # Step5 uses this byte-level BPE pre-tokenizer

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        top = {"model.embed_tokens.weight": "token_embd.weight",
               "model.norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}
        if name in top:
            return [(top[name], data_torch + 1.0 if name == "model.norm.weight" else data_torch)]
        if not name.startswith("model.layers."):
            if name.startswith(("vision_model.", "vit", "mm_projector.")):
                return []
            raise ValueError(f"Unexpected Step5 tensor: {name}")
        assert bid is not None
        if bid >= self.block_count:
            return []
        indexer = re.fullmatch(
            r"model\.layers\.\d+\.self_attn\.(?:sparse_indexer_(q|k|z|w|q_norm|k_norm)(\.weight|\.bias)|ssmax_s)", name)
        if indexer:
            part = indexer.group(1) or "ssmax_s"
            suffix = indexer.group(2) or ""
            # q_norm is zero-centered RMSNorm; k_norm is plain LayerNorm.
            if part == "q_norm":
                data_torch = data_torch + 1.0
            return [(f"blk.{bid}.indexer.{part}{suffix}", data_torch)]
        part = name.split(".", 3)[3]
        names = {
            "input_layernorm.weight": "attn_norm.weight",
            "post_attention_layernorm.weight": "ffn_norm.weight",
            "self_attn.q_norm.weight": "attn_q_norm.weight",
            "self_attn.k_norm.weight": "attn_k_norm.weight",
            "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
            "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
            "self_attn.g_proj.weight": "attn_gate.weight",
            "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
            "mlp.down_proj.weight": "ffn_down.weight", "moe.gate.weight": "ffn_gate_inp.weight",
            "moe.router_bias": "exp_probs_b.bias", "moe.gate_proj.weight": "ffn_gate_exps.weight",
            "moe.up_proj.weight": "ffn_up_exps.weight", "moe.down_proj.weight": "ffn_down_exps.weight",
            "share_expert.gate_proj.weight": "ffn_gate_shexp.weight",
            "share_expert.up_proj.weight": "ffn_up_shexp.weight",
            "share_expert.down_proj.weight": "ffn_down_shexp.weight",
        }
        if part not in names:
            raise ValueError(f"Unexpected Step5 text tensor: {name}")
        target = names[part]
        if target.endswith("norm.weight"):
            data_torch = data_torch + 1.0  # zero-centered RMSNorm -> engine scale
        return [(f"blk.{bid}.{target}", data_torch)]


@Model.register("Lfm2ForCausalLM", "LFM2ForCausalLM")
class LFM2Model(Model):
    """Converter for Liquid AI's dense LFM2 hybrid shortconv/GQA models."""

    model_arch = gguf.MODEL_ARCH.LFM2

    def set_vocab(self):
        self._set_vocab_gpt2()

    def _set_attention_layer_types(self):
        # zero KV heads mark short-conv layers; old configs use full_attn_idxs,
        # newer ones the layer_types list
        if "layer_types" in self.hparams:
            full_attention = [t != "conv" for t in self.hparams["layer_types"]]
        else:
            full_idxs = set(self.hparams.get("full_attn_idxs", []))
            full_attention = [i in full_idxs for i in range(self.block_count)]
        n_kv = self.hparams["num_key_value_heads"]
        if isinstance(n_kv, list):
            return
        self.hparams["num_key_value_heads"] = [
            n_kv if is_full else 0
            for is_full in full_attention
        ]

    def _set_rope_theta(self):
        # transformers >= 5 moves rope_theta into the rope_parameters dict
        if self.hparams.get("rope_theta") is None:
            rope_parameters = self.hparams.get("rope_parameters")
            if isinstance(rope_parameters, dict) and rope_parameters.get("rope_theta") is not None:
                self.hparams["rope_theta"] = rope_parameters["rope_theta"]

    def _head_dim(self) -> int:
        return self.hparams.get(
            "head_dim", self.hparams["hidden_size"] // self.hparams["num_attention_heads"])

    def set_gguf_parameters(self):
        self._set_attention_layer_types()
        self._set_rope_theta()

        ff_dim = self.find_hparam(["block_ff_dim", "intermediate_size"])
        if self.hparams.get("block_auto_adjust_ff_dim", False):
            ff_dim = int(2 * ff_dim / 3)
            multiplier = self.hparams.get("block_ffn_dim_multiplier")
            if multiplier is not None:
                ff_dim = int(multiplier * ff_dim)
            multiple_of = self.hparams["block_multiple_of"]
            ff_dim = multiple_of * ((ff_dim + multiple_of - 1) // multiple_of)

        saved_ff = self.hparams.get("intermediate_size")
        saved_eps = self.hparams.get("rms_norm_eps")
        self.hparams["intermediate_size"] = ff_dim
        self.hparams["rms_norm_eps"] = self.hparams["norm_eps"]
        super().set_gguf_parameters()
        if saved_ff is None:
            self.hparams.pop("intermediate_size", None)
        else:
            self.hparams["intermediate_size"] = saved_ff
        if saved_eps is None:
            self.hparams.pop("rms_norm_eps", None)
        else:
            self.hparams["rms_norm_eps"] = saved_eps

        self.gguf_writer.add_vocab_size(self.hparams["vocab_size"])
        self.gguf_writer.add_shortconv_l_cache(self.hparams["conv_L_cache"])
        self.gguf_writer.add_feed_forward_length(ff_dim)
        self.gguf_writer.add_rope_dimension_count(self._head_dim())
        self.gguf_writer.add_key_length(self._head_dim())
        self.gguf_writer.add_value_length(self._head_dim())
        self.gguf_writer.add_layer_norm_rms_eps(self.hparams["norm_eps"])

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # HF stores the depthwise kernel as [channels, 1, kernel].
        if name.endswith("conv.conv.weight"):
            data_torch = data_torch.squeeze(1)
        return [(self.map_tensor_name(name), data_torch)]

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        if bid is not None and self.match_model_tensor_name(
                new_name, gguf.MODEL_TENSOR.SHORTCONV_CONV, bid):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)


@Model.register("Lfm3ForCausalLM", "LFM3ForCausalLM")
class LFM3Model(LFM2Model):
    """Converter for Liquid AI's dense LFM3 models."""

    model_arch = gguf.MODEL_ARCH.LFM3

    def set_vocab(self):
        super().set_vocab()
        # The LFM3 tokenizer does not prepend BOS to raw prompts, but keep an
        # explicit value from the source tokenizer configuration if present.
        if not any(gguf.Keys.Tokenizer.ADD_BOS in kv for kv in self.gguf_writer.kv_data):
            self.gguf_writer.add_add_bos_token(False)

    def _rope_param_for(self, layer_type: str) -> dict:
        rope_parameters = self.hparams.get("rope_parameters")
        if isinstance(rope_parameters, dict):
            params = rope_parameters.get(layer_type)
            if isinstance(params, dict):
                return params
            if "rope_theta" in rope_parameters:
                return rope_parameters
        return {}

    def _set_rope_theta(self):
        if self.hparams.get("rope_theta") is None:
            rope_theta = self._rope_param_for("full_attention").get("rope_theta")
            if rope_theta is not None:
                self.hparams["rope_theta"] = rope_theta

    def set_gguf_parameters(self):
        self.hparams.setdefault("norm_eps", self.hparams.get("rms_norm_eps"))
        super().set_gguf_parameters()

        layer_types = self.hparams["layer_types"]
        self.gguf_writer.add_sliding_window(int(self.hparams["sliding_window"]))
        self.gguf_writer.add_sliding_window_pattern(
            [layer_type == "sliding_attention" for layer_type in layer_types])

        rope_theta_swa = self._rope_param_for("sliding_attention").get("rope_theta")
        if rope_theta_swa is not None:
            self.gguf_writer.add_rope_freq_base_swa(float(rope_theta_swa))

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        head_dim = self._head_dim()
        partial_rotary_factor = float(
            self._rope_param_for("full_attention").get("partial_rotary_factor", 1.0))
        rope_angles = int(head_dim * partial_rotary_factor) // 2
        n_pairs = head_dim // 2
        values = [1.0] * rope_angles + [1e30] * (n_pairs - rope_angles)
        yield (self.format_tensor_name(gguf.MODEL_TENSOR.ROPE_FREQS),
               torch.tensor(values, dtype=torch.float32))


@Model.register("Lfm2MoeForCausalLM", "LFM2MoeForCausalLM")
class LFM2MoeModel(LFM2Model):
    """Converter for Liquid AI's LFM2 MoE models (LFM2-8B-A1B, LFM2-24B-A2B, ...)."""

    model_arch = gguf.MODEL_ARCH.LFM2MOE

    # per-layer cache of the individual expert tensors, merged once complete
    _experts: list[dict[str, Tensor]] | None = None

    def set_gguf_parameters(self):
        # LFM2-MoE configs use num_experts; the base converter expects num_local_experts
        saved_num_local_experts = self.hparams.pop("num_local_experts", None)
        super().set_gguf_parameters()
        if saved_num_local_experts is not None:
            self.hparams["num_local_experts"] = saved_num_local_experts

        n_expert = self.find_hparam(["num_experts", "num_local_experts"])
        self.gguf_writer.add_expert_count(n_expert)
        # num_experts_per_tok is already handled by the base converter
        self.gguf_writer.add_expert_feed_forward_length(self.hparams["moe_intermediate_size"])
        self.gguf_writer.add_leading_dense_block_count(self.hparams["num_dense_layers"])
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        self.gguf_writer.add_expert_weights_norm(self.hparams.get("norm_topk_prob", True))
        self.gguf_writer.add_expert_weights_scale(self.hparams.get("routed_scaling_factor", 1.0))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # the routing bias is stored without a .weight / .bias suffix
        if name.endswith("feed_forward.expert_bias"):
            return [(self.map_tensor_name(name + ".bias"), data_torch)]

        # transformers >= 5 stores the experts fused: gate_up_proj is
        # [n_expert, 2 * moe_intermediate_size, n_embd] (gate half first),
        # down_proj is [n_expert, n_embd, moe_intermediate_size]
        if name.endswith("feed_forward.experts.gate_up_proj"):
            assert bid is not None
            n_ff_exp = self.hparams["moe_intermediate_size"]
            return [
                (self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE_EXP, bid), data_torch[:, :n_ff_exp, :]),
                (self.format_tensor_name(gguf.MODEL_TENSOR.FFN_UP_EXP,   bid), data_torch[:, n_ff_exp:,  :]),
            ]
        if name.endswith("feed_forward.experts.down_proj"):
            assert bid is not None
            return [(self.format_tensor_name(gguf.MODEL_TENSOR.FFN_DOWN_EXP, bid), data_torch)]

        # merge the per-expert tensors into the 3d tensors llama.cpp expects
        if "feed_forward.experts." in name:
            assert bid is not None
            n_expert = self.find_hparam(["num_experts", "num_local_experts"])

            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]
            self._experts[bid][name] = data_torch

            if len(self._experts[bid]) < n_expert * 3:
                return []

            tensors: list[tuple[str, Tensor]] = []
            proj = {"gate_proj": gguf.MODEL_TENSOR.FFN_GATE_EXP, "down_proj": gguf.MODEL_TENSOR.FFN_DOWN_EXP,
                    "up_proj": gguf.MODEL_TENSOR.FFN_UP_EXP}
            split = f"model.layers.{bid}.feed_forward.experts.0.gate_proj.weight" in self._experts[bid]
            for w_name in (proj if split else ("w1", "w2", "w3")):
                datas: list[Tensor] = []
                for xid in range(n_expert):
                    ename = f"model.layers.{bid}.feed_forward.experts.{xid}.{w_name}.weight"
                    datas.append(self._experts[bid][ename])
                    del self._experts[bid][ename]

                merged = FP8Tensor.stack(datas)
                if split:
                    tensors.append((self.format_tensor_name(proj[w_name], bid), merged))
                else:
                    merged_name = f"layers.{bid}.feed_forward.experts.{w_name}.weight"
                    tensors.append((self.map_tensor_name(merged_name), merged))
            return tensors

        return super().modify_tensors(data_torch, name, bid)

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._experts is not None:
            experts = [k for d in self._experts for k in d.keys()]
            if experts:
                raise ValueError(f"Unprocessed experts: {experts}")


###### CONVERSION LOGIC ######


# tree of lazy tensors
class LazyTorchTensor(gguf.LazyBase):
    _tensor_type = torch.Tensor
    # to keep the type-checker happy
    dtype: torch.dtype
    shape: torch.Size

    # only used when converting a torch.Tensor to a np.ndarray
    _dtype_map: dict[torch.dtype, type] = {
        torch.float16: np.float16,
        torch.float32: np.float32,
        torch.uint8: np.uint8,
    }

    # used for safetensors slices
    # ref: https://github.com/huggingface/safetensors/blob/079781fd0dc455ba0fe851e2b4507c33d0c0d407/bindings/python/src/lib.rs#L1046
    # TODO: uncomment U64, U32, and U16, ref: https://github.com/pytorch/pytorch/issues/58734
    _dtype_str_map: dict[str, torch.dtype] = {
        "F64": torch.float64,
        "F32": torch.float32,
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        # "U64": torch.uint64,
        "I64": torch.int64,
        # "U32": torch.uint32,
        "I32": torch.int32,
        # "U16": torch.uint16,
        "I16": torch.int16,
        "U8": torch.uint8,
        "I8": torch.int8,
        "BOOL": torch.bool,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E5M2": torch.float8_e5m2,
        "F8_E8M0": getattr(torch, "float8_e8m0fnu", torch.uint8),
    }

    def numpy(self) -> gguf.LazyNumpyTensor:
        dtype = self._dtype_map[self.dtype]
        return gguf.LazyNumpyTensor(
            meta=gguf.LazyNumpyTensor.meta_with_dtype_and_shape(dtype, self.shape),
            args=(self,),
            func=(lambda s: s.numpy())
        )

    @classmethod
    def meta_with_dtype_and_shape(cls, dtype: torch.dtype, shape: tuple[int, ...]) -> Tensor:
        return torch.empty(size=shape, dtype=dtype, device="meta")

    @classmethod
    def from_safetensors_slice(cls, st_slice: Any) -> Tensor:
        dtype = cls._dtype_str_map[st_slice.get_dtype()]
        shape: tuple[int, ...] = tuple(st_slice.get_shape())
        lazy = cls(meta=cls.meta_with_dtype_and_shape(dtype, shape), args=(st_slice,), func=lambda s: s[...] if len(s.get_shape()) == 0 else s[:])
        return cast(torch.Tensor, lazy)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        del types  # unused

        if kwargs is None:
            kwargs = {}

        if func is torch.Tensor.numpy:
            return args[0].numpy()

        return cls._wrap_fn(func)(*args, **kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a huggingface model to a GGML compatible file")
    parser.add_argument(
        "--vocab-only", action="store_true",
        help="extract only the vocab",
    )
    parser.add_argument(
        "--outfile", type=Path,
        help="path to write to; default: based on input. {ftype} will be replaced by the outtype.",
    )
    parser.add_argument(
        "--outtype", type=str, choices=["f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "q6_0", "auto"],
        help="output format - use f32 for float32, f16 for float16, bf16 for bfloat16, q8_0 for Q8_0, q4_0, q4_1, q5_0, q5_1, q6_0 for a smaller conversion to then create an iMatrix file for example, and auto for the highest-fidelity 16-bit float type depending on the first loaded tensor type",
    )
    parser.add_argument(
        "--fp8-dequant", action="store_true",
        help="dequantize FP8 checkpoint weights to --outtype instead of preserving FP8 codes and scales",
    )
    parser.add_argument(
        "--bigendian", action="store_true",
        help="model is executed on big endian machine",
    )
    parser.add_argument(
        "model", type=Path,
        help="directory containing model file",
    )
    parser.add_argument(
        "--use-temp-file", action="store_true",
        help="use the tempfile library while processing (helpful when running out of memory, process killed)",
    )
    parser.add_argument(
        "--no-lazy", action="store_true",
        help="use more RAM by computing all outputs before writing (use in case lazy evaluation is broken)",
    )
    parser.add_argument(
        "--model-name", type=str, default=None,
        help="name of the model",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="increase output verbosity",
    )
    parser.add_argument(
        "--split-max-tensors", type=int, default=0,
        help="max tensors in each split",
    )
    parser.add_argument(
        "--split-max-size", type=str, default="0",
        help="max size per split N(M|G)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="only print out a split plan and exit, without writing any new files",
    )
    parser.add_argument(
        "--no-tensor-first-split", action="store_true",
        help="do not add tensors to the first split (disabled by default)"
    )
    parser.add_argument(
        "--metadata", type=Path,
        help="Specify the path for an authorship metadata override file"
    )
    parser.add_argument(
        "--target-model-dir", type=Path,
        help="matching target model directory; required for DFlash conversion to reuse tokenizer and infer target feature width",
    )
    parser.add_argument(
        "--dflash-target-tap", type=str, choices=["output", "attn_input"], default=None,
        help="DFlash2 target feature: a layer's output, or the next layer's attention input; default from the target architecture",
    )
    parser.add_argument(
        "--mtp", action="store_true",
        help="export a standalone DeepSeek-V4 MTP predictor companion",
    )

    return parser.parse_args()


def split_str_to_n_bytes(split_str: str) -> int:
    if split_str.endswith("K"):
        n = int(split_str[:-1]) * 1000
    elif split_str.endswith("M"):
        n = int(split_str[:-1]) * 1000 * 1000
    elif split_str.endswith("G"):
        n = int(split_str[:-1]) * 1000 * 1000 * 1000
    elif split_str.isnumeric():
        n = int(split_str)
    else:
        raise ValueError(f"Invalid split size: {split_str}, must be a number, optionally followed by K, M, or G")

    if n < 0:
        raise ValueError(f"Invalid split size: {split_str}, must be positive")

    return n


@Model.register("Xing4_0ForCausalLM")
@Model.register("XingChen4ForCausalLM")
class Xing4Model(DeepseekV2Model):
    model_arch = gguf.MODEL_ARCH.XING4_0

    def set_vocab(self):
        from sentencepiece import SentencePieceProcessor
        tokenizer_path = self.dir_model / "tokenizer.model"
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Missing tokenizer.model in {self.dir_model}")
        tokenizer = SentencePieceProcessor()
        tokenizer.LoadFromFile(str(tokenizer_path))
        tokens: list[bytes] = []
        scores: list[float] = []
        toktypes: list[int] = []
        for i in range(tokenizer.vocab_size()):
            if tokenizer.is_unknown(i):
                text = " \u2047 ".encode()
            elif tokenizer.is_control(i):
                text = b""
            elif tokenizer.is_byte(i):
                piece = tokenizer.id_to_piece(i)
                if len(piece) != 6 or piece[0] != "<" or piece[-1] != ">":
                    raise ValueError(f"Invalid byte piece {piece}")
                text = bytes([int(piece[1:-1], 16)])
            else:
                text = tokenizer.id_to_piece(i).replace("\u2581", " ").encode()
            tokens.append(text)
            scores.append(tokenizer.get_score(i))
            toktypes.append(tokenizer.get_type(i))
        self.gguf_writer.add_tokenizer_model("llama")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)
        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)
        self.gguf_writer.add_add_bos_token(True)
        self.gguf_writer.add_add_eos_token(True)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_hyper_connection_count(self.hparams["hc_mult"])
        self.gguf_writer.add_hyper_connection_sinkhorn_iterations(self.hparams.get("hc_sinkhorn_iters", 20))
        self.gguf_writer.add_hyper_connection_epsilon(self.hparams.get("hc_eps", 1e-6))
        self.gguf_writer.add_hyper_connection_magnitude(self.hparams.get("hc_magnitude", 2.0))

    def modify_tensors(self, data_torch, name, bid):
        m = re.match(r"model\.layers\.(\d+)\.(attn_hc|ffn_hc)\.(hc_fn|hc_base|hc_scale)$", name)
        if m:
            il = int(m.group(1))
            if il >= int(self.hparams["num_hidden_layers"]):
                return
            site = "ATTN" if m.group(2) == "attn_hc" else "FFN"
            leaf = {"hc_fn": "FN", "hc_base": "BASE", "hc_scale": "SCALE"}[m.group(3)]
            yield self.format_tensor_name(getattr(gguf.MODEL_TENSOR, f"HC_{site}_{leaf}"), il), data_torch
            return
        yield from super().modify_tensors(data_torch, name, bid)

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        import re
        if ".hc_" in new_name and not new_name.endswith("_fn.weight"):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

@Model.register("DoryForCausalLM")
class DoryModel(Model):
    """Dory 1.0 (NVIDIA Nemotron Labs): a looped nGPT stack.

    72 physical modules alternate attention (even blk index) and MLP (odd). The recurrent group
    (input_layer_count .. input_layer_count+recurrent_layer_count) shares weights across
    n_recurrent_loops passes but owns an independent KV cache slot per visit. The checkpoint is
    flat (backbone.layers.{i}.mixer.*), one module per layer, so the HF layer index is the GGUF
    blk index. mixer.g_proj is the attention output gate; mixer.gate_proj is the SwiGLU gate.
    The loop is expanded at load time by expand_looped_layers()/hparams.phys_layer().
    """

    model_arch = gguf.MODEL_ARCH.DORY

    # nGPT parameters are 1-D and carry no .weight suffix in the checkpoint
    _param_suffixes = (".sqk", ".s_gate", ".suv_gate", ".suv_up", ".attn_alpha", ".mlp_alpha", ".logit_scale")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hparams = self.hparams

        n_groups = hparams["n_input_layers"] + hparams["n_recurrent_layers"] + hparams["n_output_layers"]
        if n_groups != self.block_count:
            raise ValueError(
                f"Dory: input({hparams['n_input_layers']}) + recurrent({hparams['n_recurrent_layers']})"
                f" + output({hparams['n_output_layers']}) modules != num_hidden_layers({self.block_count})"
            )

        layer_types = hparams["layer_types"]
        if len(layer_types) != self.block_count:
            raise ValueError(f"Dory: layer_types has {len(layer_types)} entries, expected {self.block_count}")
        if unknown := set(layer_types) - {"sliding_attention", "full_attention", "mlp"}:
            raise ValueError(f"Dory: unsupported layer_types {sorted(unknown)}")
        # attention and MLP alternate: even modules attend, odd modules are MLP
        for i, layer_type in enumerate(layer_types):
            if (layer_type == "mlp") != (i % 2 == 1):
                raise ValueError(f"Dory: layer_types[{i}] is {layer_type!r}, expected the attention/MLP alternation")
        if not any(layer_type == "sliding_attention" for layer_type in layer_types):
            raise ValueError("Dory: layer_types has no sliding_attention module")
        self.layer_types = layer_types

        if (act := hparams.get("hidden_act", "silu")) != "silu":
            raise ValueError(f"Dory: unsupported hidden_act {act!r}")
        if hparams.get("n_recurrent_loops", 0) < 1:
            raise ValueError("Dory: n_recurrent_loops must be >= 1")

    def set_gguf_parameters(self):
        hparams = self.hparams
        w = self.gguf_writer
        rope = hparams["rope_parameters"]

        hidden_size = hparams["hidden_size"]
        head_dim = hparams.get("head_dim") or hidden_size // hparams["num_attention_heads"]

        w.add_block_count(self.block_count)
        w.add_context_length(hparams["max_position_embeddings"])
        w.add_embedding_length(hidden_size)
        w.add_feed_forward_length(hparams["intermediate_size"])
        w.add_head_count(hparams["num_attention_heads"])
        w.add_head_count_kv(hparams["num_key_value_heads"])
        w.add_key_length(head_dim)
        w.add_value_length(head_dim)
        w.add_rope_dimension_count(head_dim)
        w.add_rope_freq_base(rope["full_attention"]["rope_theta"])
        w.add_sliding_window(hparams["sliding_window"])

        arch = w.arch
        # dual RoPE: full attention uses freq_base, sliding attention freq_base_2
        w.add_float32(f"{arch}.rope.freq_base_2", rope["sliding_attention"]["rope_theta"])
        w.add_uint32(f"{arch}.input_layer_count",     hparams["n_input_layers"])
        w.add_uint32(f"{arch}.recurrent_layer_count", hparams["n_recurrent_layers"])
        w.add_uint32(f"{arch}.output_layer_count",    hparams["n_output_layers"])
        w.add_uint32(f"{arch}.num_loops",             hparams["n_recurrent_loops"])
        # one character per physical module: 'S' sliding, '*' full, '-' MLP
        pattern = "".join(
            "S" if t == "sliding_attention" else "*" if t == "full_attention" else "-" for t in self.layer_types
        )
        w.add_string(f"{arch}.layer_pattern", pattern)
        w.add_string(f"{arch}.recurrent_kv_cache_mode", hparams["recurrent_kv_cache_mode"])
        # the *_scale tensors hold raw learned parameters; the reference fold constants live here
        w.add_float32(f"{arch}.init_std",   hparams["initializer_range"])
        w.add_float32(f"{arch}.alpha_init", hparams["ngpt_alpha_init"])

        w.add_file_type(self.ftype)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.endswith(self._param_suffixes):
            name += ".weight"
        target = self.map_tensor_name(name)
        if not target.endswith(".weight"):
            target += ".weight"
        yield target, data_torch

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        # raw learned per-channel nGPT scales and residual rates must stay unquantized
        if new_name.endswith(("output_scale.weight", "attn_qk_scale.weight", "attn_gate_scale.weight",
                              "ffn_gate_scale.weight", "ffn_up_scale.weight", "residual_alpha.weight")):
            return gguf.GGMLQuantizationType.F32
        return False

@Model.register("Inkling2LoopForConditionalGeneration")
class Inkling2LoopModel(Model):
    model_arch = gguf.MODEL_ARCH.INKLING2_LOOP
    message_queries = "model.llm.middle_cycle_cross_pass_queries"
    kv_queries = "model.llm.middle_cycle_cross_pass_kv_queries"

    @staticmethod
    def load_hparams(dir_model):
        hp = Model.load_text_hparams(dir_model)
        hp["sliding_window_pattern"] = [i in hp["local_layer_ids"] for i in range(hp["num_hidden_layers"])]
        for key in ("num_attention_heads", "num_key_value_heads"):
            hp[key] = [hp["swa_" + key] if local else hp[key] for local in hp["sliding_window_pattern"]]
        return hp

    @cached_property
    def text_slices(self):
        from safetensors import safe_open

        tensors = {}
        for part in self.part_names:
            if part == "mtp.safetensors":
                continue
            with safe_open(self.dir_model / part, framework="pt", device="cpu") as shard:
                for name in shard.keys():
                    if name.startswith("model.llm."):
                        tensors[name] = shard.get_slice(name)
        return tensors

    def get_tensors(self):
        for name, data in self.text_slices.items():
            if ".mlp.experts." not in name and name not in (self.message_queries, self.kv_queries):
                yield name, LazyTorchTensor.from_safetensors_slice(data) if self.lazy else data[:]

    def generate_extra_tensors(self):
        loop = self.hparams["loop_config"]
        cross = self.text_slices[self.message_queries][:]
        kv = self.text_slices[self.kv_queries][:]
        layers = range(loop["core_start"], loop["core_end"])
        if cross.shape != (2 * len(layers), self.hparams["hidden_size"]) or kv.shape != cross.shape:
            raise ValueError(f"Unexpected Inkling message query shapes: {cross.shape}, {kv.shape}")
        for j, bid in enumerate(layers):
            i = 2 * j
            yield self.format_tensor_name(gguf.MODEL_TENSOR.LOOP_MSG_QUERY, bid), torch.stack(
                (cross[i], kv[i], kv[i + 1], cross[i + 1]))

    def modify_tensors(self, data_torch, name, bid):
        if ".attn_res.attn_queries." in name:
            yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_RES_QUERY, bid + 1), data_torch
            return
        if ".attn_res.mlp_queries." in name:
            yield self.format_tensor_name(gguf.MODEL_TENSOR.FFN_RES_QUERY, bid), data_torch
            return
        if name.endswith(".static_w"):
            data_torch = data_torch.flip(0).T.contiguous()
            name = name.removesuffix(".static_w") + ".weight"
        elif name.endswith("sconv.weight"):
            data_torch = data_torch.squeeze(1)
        elif name.endswith(".rel_logits_proj.proj"):
            data_torch = data_torch.T.contiguous()
        target = self.map_tensor_name(name)
        if not target.endswith(".weight"):
            target += ".bias" if name.endswith(".bias") else ".weight"
        yield target, data_torch

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if new_name.endswith(("_conv.weight", "_clip.weight", "_res_query.weight", "attn_rel_bias.weight",
                              "loop_msg_query.weight", "_ctrl_down.weight", "_ctrl_gain.weight", "_ctrl_forget.weight")):
            return gguf.GGMLQuantizationType.F32
        return name.endswith(".weight_proj")

    @staticmethod
    def _expert_chunk(weight, scale, factor, gate_up, big_endian, dequant, expert):
        if dequant:
            w, s = LazyTorchTensor.to_eager(weight[expert]), LazyTorchTensor.to_eager(scale[expert])
            rows = Model._dequantize_fp8(w, torch.ldexp(torch.ones(s.shape), s.to(torch.int32) - 127), 32).numpy()
        elif factor is None:
            rows = Inkling2LoopModel._mxfp8_b128(weight[expert], scale[expert], big_endian)
        else:
            codes, scales = weight[expert], scale[expert]
            signs = scales.view(torch.uint8) >> 7
            if torch.any(signs):
                codes = (codes.reshape(*signs.shape, 8) ^ (signs * 0x88).unsqueeze(-1)).reshape_as(codes)
            rows = ModelOptModel._nvfp4_pack(codes, scales, factor[expert], big_endian)
        if gate_up:
            rows = np.concatenate((rows[::2], rows[1::2]))
        return rows

    @staticmethod
    def _mxfp8_b128(weight, scale, big_endian):
        # One power-of-two scale per 128 columns (the largest of the four E8M0 scales);
        # each 32-column block is shifted down to it and rounded to E4M3.
        weight, scale = LazyTorchTensor.to_eager(weight), LazyTorchTensor.to_eager(scale)
        rows, cols = weight.shape
        exps = scale.to(torch.int32).reshape(rows, cols // 128, 4)
        top = exps.amax(-1, keepdim=True)
        values = torch.ldexp(weight.float().reshape(rows, cols // 128, 4, 32), (exps - top).unsqueeze(-1))
        codes = values.to(torch.float8_e4m3fn).view(torch.uint8).reshape(rows, cols // 128, 128)
        d = torch.ldexp(torch.ones(rows, cols // 128, 1), top - 127).numpy()
        d = (d.byteswap() if big_endian else d).view(np.uint8)
        return np.concatenate((d, codes.numpy()), axis=-1).reshape(rows, -1)

    def _write_experts(self, bid, gate_up):
        hp = self.hparams
        base = f"model.llm.layers.{bid}.mlp.experts." + ("w13_weight" if gate_up else "w2_weight")
        weight = self.text_slices[base]
        scale = self.text_slices[base + "_scale"]
        nvfp4 = weight.get_dtype() == "U8"
        experts = hp["n_routed_experts"]
        hidden, inter = hp["hidden_size"], hp["intermediate_size"]
        rows, cols = (2 * inter, hidden) if gate_up else (hidden, inter)
        shape = (experts, rows, cols)
        if (weight.get_dtype(), scale.get_dtype()) != (("U8", "F8_E4M3") if nvfp4 else ("F8_E4M3", "U8")):
            raise ValueError(f"{base}: unexpected packed dtypes {weight.get_dtype()}, {scale.get_dtype()}")
        if tuple(weight.get_shape()) != (experts, rows, cols // (2 if nvfp4 else 1)) or tuple(
                scale.get_shape()) != (experts, rows, cols // (16 if nvfp4 else 32)):
            raise ValueError(f"{base}: unexpected packed shapes {weight.get_shape()}, {scale.get_shape()}")
        factor = None
        if nvfp4:
            amax = self.text_slices[base + "_amax"][:]
            denominator = self.text_slices[base + "_outer_scale_denominator"][:]
            if (amax.dtype != torch.float32 or denominator.dtype != torch.float32 or
                    amax.shape != (experts,) or denominator.shape != (1,)):
                raise ValueError(f"{base}: expected F32 amax[{experts}] and outer_scale_denominator[1]")
            factor = amax / denominator
        dequant = self.fp8_dequant and not nvfp4
        chunks = [partial(self._expert_chunk, weight, scale, factor, gate_up, self.is_big_endian, dequant, e)
                  for e in range(experts)]
        if dequant:
            qtype = gguf.GGMLQuantizationType[self.ftype.name.partition("_")[2]]
            tensor = gguf.LazyChunkedTensor(chunks, shape, np.float32).quantize(qtype)
        else:
            qtype = gguf.GGMLQuantizationType.NVFP4_KS if nvfp4 else gguf.GGMLQuantizationType.F8_E4M3_B128
            tensor = gguf.LazyChunkedTensor(chunks, gguf.quant_shape_to_byte_shape(shape, qtype), np.uint8)
        self.gguf_writer.add_tensor(self.map_tensor_name(base) + ".weight", tensor, raw_dtype=qtype)

    def prepare_tensors(self):
        for bid in range(self.block_count):
            self._write_experts(bid, gate_up=True)
            self._write_experts(bid, gate_up=False)
        super().prepare_tensors()

    def prepare_metadata(self, vocab_only):
        if not vocab_only:
            self.ftype = gguf.LlamaFileType.MOSTLY_NVFP4_KS
        super().prepare_metadata(vocab_only)

    def set_vocab(self):
        self._set_vocab_inkling(self.dir_model, self.hparams)

    def set_gguf_parameters(self):
        hp = self.hparams
        w = self.gguf_writer
        super().set_gguf_parameters()
        w.add_context_length(hp["model_max_length"])
        w.add_vocab_size(hp["vocab_size"])
        w.add_expert_count(hp["n_routed_experts"])
        w.add_expert_feed_forward_length(hp["intermediate_size"])
        w.add_rope_dimension_count(0)
        w.add_sliding_window(hp["sliding_window_size"])
        w.add_sliding_window_pattern(hp["sliding_window_pattern"])
        w.add_shortconv_l_cache(hp["sconv_kernel_size"])
        w.add_expert_weights_scale(hp["route_scale"])
        w.add_final_logit_softcapping(hp["final_logit_softcapping"])
        keys = gguf.Keys.Attention
        w.add_uint32(keys.KEY_LENGTH_SWA.format(arch=w.arch), hp["swa_head_dim"])
        w.add_uint32(keys.VALUE_LENGTH_SWA.format(arch=w.arch), hp["swa_head_dim"])
        w.add_uint32(f"{w.arch}.vocab_size_unpadded", hp["unpadded_vocab_size"])
        w.add_uint32(f"{w.arch}.attn_res.block_size", hp["n_layers_per_attn_res_block"])
        w.add_uint32(f"{w.arch}.attention.relative_length", hp["d_rel"])
        w.add_uint32(f"{w.arch}.attention.relative_extent", hp["rel_extent"])
        w.add_uint32(f"{w.arch}.attention.log_scale_floor", hp["log_scaling_n_floor"])
        w.add_float32(f"{w.arch}.activation.situ_beta", hp["mlp_gate_softcap"])
        w.add_float32(f"{w.arch}.activation.situ_linear_beta", hp["mlp_up_softcap"])
        w.add_float32(f"{w.arch}.attention.qk_clip", hp["qk_l2_clip_threshold"])
        w.add_float32(f"{w.arch}.attention.relative_clip", hp["rel_l2_clip_threshold"])
        w.add_float32(f"{w.arch}.attention.log_scale_alpha", hp["log_scaling_alpha"])
        loop = hp["loop_config"]
        w.add_loop_start(loop["core_start"])
        w.add_loop_end(loop["core_end"])
        w.add_loop_count(loop["num_passes"])
        w.add_uint32(f"{w.arch}.loop.gate_rank", loop["gate_rank"])
        w.add_bool(f"{w.arch}.loop.varying", loop["is_varloop"])
        generation = self.dir_model / "generation_config.json"
        sampling = json.loads(generation.read_text(encoding="utf-8")) if generation.is_file() else {}
        w.add_int32("general.sampling.top_k", sampling.get("top_k", 50))
        w.add_float32("general.sampling.top_p", sampling.get("top_p", 1.0))
        w.add_float32("general.sampling.min_p", sampling.get("min_p", 0.0))
        w.add_float32("general.sampling.temp", sampling.get("temperature", 1.0))


@Model.register("Raon1MiniForCausalLM")
class Raon1Model(Model):
    model_arch = gguf.MODEL_ARCH.RAON1

    _MHC_SITES = (("self_attn_raon_mhc", "HC_ATTN"), ("mlp_raon_mhc", "HC_FFN"))
    _MHC_PARTS = ("phi_pre", "phi_post", "res.phi_z", "b_pre", "b_post", "res.b_z",
                  "alpha_pre", "alpha_post", "res.alpha_z", "res.eta")
    # kept unquantized by llama-quantize (src/llama-quant.cpp); a quantized --outtype keeps them at F16 the same way
    _KEEP_UNQUANTIZED = ("hc_attn_fn", "hc_ffn_fn", "ssm_f_a", "ssm_f_b", "ssm_beta", "ssm_rda")
    _KEEP_UNQUANTIZED_Q8_0 = ("attn_kv_a_mqa", "attn_k_b", "attn_v_b")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._experts: dict[tuple[int, str], dict[int, torch.Tensor]] = {}
        self._mhc: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
        self._rda_layers = set(self.hparams["rda_config"]["rda_layers"])

    @staticmethod
    def _with_default(hp: dict[str, Any], key: str, default: Any) -> Any:
        value = hp.get(key)
        return default if value is None else value

    @staticmethod
    def _dequant_mxfp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        # Lazy tensors cannot be reshaped in the MXFP8 block layout without
        # materializing the full expert weight first.
        weight = LazyTorchTensor.to_eager(weight)
        scale = LazyTorchTensor.to_eager(scale)
        factor = torch.exp2(scale.float() - 127) if scale.dtype == torch.uint8 else scale.float()
        rows, cols = weight.shape
        if cols % 32 != 0:
            raise ValueError(f"MXFP8 tensor has {cols} columns, expected a multiple of 32")
        return (weight.float().reshape(rows, cols // 32, 32) * factor.unsqueeze(-1)).reshape(rows, cols)

    def get_tensors(self):
        n_layer = self.hparams["num_hidden_layers"]
        quant_config = self.hparams.get("quantization_config") or {}
        mxfp8 = quant_config.get("quant_method") == "mxfp8"
        if mxfp8 and list(quant_config.get("weight_block_size") or [1, 32]) != [1, 32]:
            raise ValueError(f"Raon-1 MXFP8 needs weight_block_size [1, 32], got {quant_config['weight_block_size']}")

        pending: dict[str, torch.Tensor] = {}
        scales: dict[str, torch.Tensor] = {}
        for name, data in super().get_tensors():
            # MTP is not supported: drop the nextn layers before any data is written.
            parts = name.split(".")
            if len(parts) > 3 and parts[0] == "model" and parts[1] == "layers" and parts[2].isdigit():
                if int(parts[2]) >= n_layer:
                    continue

            if mxfp8 and name.endswith(".weight_scale_inv"):
                weight_name = name.removesuffix("_scale_inv")
                if ".moe.experts." not in weight_name:
                    raise ValueError(f"Unexpected MXFP8 tensor {weight_name}: only the routed experts are quantized")
                if weight_name in pending:
                    yield weight_name, self._dequant_mxfp8(pending.pop(weight_name), data)
                else:
                    scales[weight_name] = data
                continue
            if mxfp8 and ".moe.experts." in name and name.endswith(".weight"):
                if name in scales:
                    yield name, self._dequant_mxfp8(data, scales.pop(name))
                else:
                    pending[name] = data
                continue
            yield name, data

        if pending:
            raise ValueError(f"Missing MXFP8 scale tensors for {len(pending)} expert weights")

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._experts or self._mhc:
            raise ValueError(f"Incomplete Raon-1 tensor groups: experts={list(self._experts)}, mHC={list(self._mhc)}")

    def set_vocab(self):
        tokens, toktypes, _ = self.get_vocab_base(vocab_size=self.hparams["vocab_size"])
        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre("raon")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_types(toktypes)
        # Raon-1's HF tokenizer normalizes with NFC before pre-tokenization.
        self.gguf_writer.add_bool("tokenizer.ggml.normalizer.nfc", True)
        special_vocab = gguf.SpecialVocab(self.dir_model, load_merges=True)
        special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        hp = self.hparams
        rda_config = hp["rda_config"]
        n_layer = hp["num_hidden_layers"]
        # 1-based layer ids, as in the HF config (is_rda_layer: layer_idx + 1 in rda_layers)
        rda = self._rda_layers
        mla = set(rda_config["mla_layers"])
        if rda & mla or rda | mla != set(range(1, n_layer + 1)):
            raise ValueError("Raon-1 attention layer lists must partition all layers")
        if not rda or not mla:
            raise ValueError("Raon-1 needs at least one RDA (rda_layers) and one MLA (mla_layers) layer")
        if hp.get("tie_word_embeddings"):
            raise ValueError("Raon-1 with tie_word_embeddings is not supported (the released model has a separate lm_head)")
        if (not hp["mla_use_nope"] or not hp["mla_use_output_gate"]
                or not rda_config["full_rank_gate"] or hp["hidden_act"] != "situ"
                or hp["moe_router_activation_func"] != "sigmoid"
                or hp.get("use_grouped_topk") or hp.get("routed_expert_hidden_size")
                or hp.get("attn_res_block_size") or hp["moe_layer_freq"] != 1):
            raise ValueError("Unsupported Raon-1 architecture variant")
        if rda_config["num_heads"] != hp["num_attention_heads"]:
            raise ValueError("Raon-1 RDA and MLA head counts must match")

        self.gguf_writer.add_block_count(self.block_count)
        self.gguf_writer.add_context_length(self.find_hparam(["max_position_embeddings", "n_ctx"]))
        self.gguf_writer.add_embedding_length(self.find_hparam(["hidden_size", "n_embd"]))
        self.gguf_writer.add_feed_forward_length(self.find_hparam(["intermediate_size", "n_inner"]))
        self.gguf_writer.add_vocab_size(hp["vocab_size"])
        self.gguf_writer.add_head_count(hp["num_attention_heads"])
        self.gguf_writer.add_head_count_kv([0 if i + 1 in rda else 1 for i in range(n_layer)])
        self.gguf_writer.add_layer_norm_rms_eps(self.find_hparam(["rms_norm_eps", "layer_norm_eps"]))
        self.gguf_writer.add_ssm_conv_kernel(rda_config["conv_kernel_size"])
        self.gguf_writer.add_ssm_time_step_rank(hp.get("rda_decay_rank", 128))
        self.gguf_writer.add_kda_head_dim(rda_config["head_dim"])
        # HF uses -5.0 when the key is absent; an explicit null selects the unbounded gate
        if (bound := rda_config.get("gate_lower_bound", -5.0)) is not None:
            self.gguf_writer.add_kda_gate_lower_bound(bound)
        self.gguf_writer.add_q_lora_rank(hp["q_lora_rank"])
        self.gguf_writer.add_kv_lora_rank(hp["kv_lora_rank"])
        self.gguf_writer.add_rope_dimension_count(hp["qk_rope_head_dim"])
        self.gguf_writer.add_key_length(hp["kv_lora_rank"] + hp["qk_rope_head_dim"])
        self.gguf_writer.add_value_length(hp["kv_lora_rank"])
        self.gguf_writer.add_key_length_mla(hp["qk_nope_head_dim"] + hp["qk_rope_head_dim"])
        self.gguf_writer.add_value_length_mla(hp["v_head_dim"])
        self.gguf_writer.add_latent_norm_rms_eps(hp.get("mla_latent_norm_eps", 1e-6))
        self.gguf_writer.add_expert_count(hp["num_experts"])
        self.gguf_writer.add_expert_used_count(hp["num_experts_per_token"])
        self.gguf_writer.add_expert_feed_forward_length(hp["moe_intermediate_size"])
        self.gguf_writer.add_expert_shared_count(hp["num_shared_experts"])
        self.gguf_writer.add_leading_dense_block_count(hp["first_k_dense_replace"])
        self.gguf_writer.add_expert_weights_scale(hp["routed_scaling_factor"])
        self.gguf_writer.add_expert_weights_norm(hp["moe_renormalize"])
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        self.gguf_writer.add_activation_situ_beta(hp["activation_situ_beta"])
        self.gguf_writer.add_activation_situ_linear_beta(hp["activation_situ_linear_beta"])
        self.gguf_writer.add_hyper_connection_count(self._with_default(hp, "raon_mhc_streams", 4))
        self.gguf_writer.add_hyper_connection_epsilon(self._with_default(hp, "raon_mhc_selector_eps", 1e-5))
        self.gguf_writer.add_hyper_connection_magnitude(self._with_default(hp, "raon_mhc_post_factor", 2.0))
        # Optional reasoning-effort steering (absent from the preview).
        # "none" means unsteered (alpha 0).
        steering = hp.get("reasoning_effort_steering") or {}
        alpha = steering.get("alpha") or {}
        levels = [(name, float(value)) for name, value in alpha.items() if name != "none"]
        if levels:
            self.gguf_writer.add_reasoning_effort(
                steering.get("layers", []),
                [name for name, _ in levels],
                [value for _, value in levels],
                steering.get("default", "high"),
            )
        self.gguf_writer.add_file_type(self.ftype)

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int):
        if new_name.endswith(".ffn_effort_steer.weight"):
            return gguf.GGMLQuantizationType.F32
        if ".hc_" in new_name and not new_name.endswith("_fn.weight"):
            return gguf.GGMLQuantizationType.F32
        quantized = tuple(t for t in (
            gguf.LlamaFileType.MOSTLY_Q8_0,
            getattr(gguf.LlamaFileType, "MOSTLY_PTQ1_0", None),
            getattr(gguf.LlamaFileType, "MOSTLY_TQ1_0", None),
            getattr(gguf.LlamaFileType, "MOSTLY_TQ2_0", None),
        ) if t is not None)
        if self.ftype in quantized and new_name.startswith("blk."):
            keep = self._KEEP_UNQUANTIZED
            if self.ftype == gguf.LlamaFileType.MOSTLY_Q8_0:
                keep += self._KEEP_UNQUANTIZED_Q8_0
            if new_name.split(".")[2] in keep:
                return gguf.GGMLQuantizationType.F16
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def modify_tensors(self, data_torch: torch.Tensor, name: str, bid: int | None) -> Iterable[tuple[str, torch.Tensor]]:
        for site, prefix in self._MHC_SITES:
            marker = f".{site}."
            if marker not in name:
                continue
            assert bid is not None
            parts = self._mhc.setdefault((bid, site), {})
            suffix = name.split(marker, 1)[1]
            if suffix in parts:
                raise ValueError(f"Duplicate tensor {name}")
            parts[suffix] = data_torch
            if len(parts) < len(self._MHC_PARTS):
                return
            fn = torch.cat([parts[k] for k in ("phi_pre", "phi_post", "res.phi_z")])
            base = torch.cat([parts[k].float() for k in ("b_pre", "b_post", "res.b_z")])
            scale = torch.stack([parts[k].float().reshape(()) for k in ("alpha_pre", "alpha_post", "res.alpha_z", "res.eta")])
            for kind, tensor in (("FN", fn), ("BASE", base), ("SCALE", scale)):
                yield self.format_tensor_name(getattr(gguf.MODEL_TENSOR, f"{prefix}_{kind}"), bid), tensor
            del self._mhc[bid, site]
            return

        if name.endswith(".moe.reasoning_effort_steering"):
            assert bid is not None
            yield self.format_tensor_name(gguf.MODEL_TENSOR.FFN_EFFORT_STEER, bid), data_torch.float()
            return

        if ".moe.experts." in name:
            assert bid is not None
            tail = name.split(".experts.", 1)[1].split(".")
            eid, wid = int(tail[0]), tail[1]
            group = self._experts.setdefault((bid, wid), {})
            if eid in group or not 0 <= eid < self.hparams["num_experts"]:
                raise ValueError(f"Invalid expert tensor {name}")
            group[eid] = data_torch
            if len(group) == self.hparams["num_experts"]:
                tid = {"gate_proj": gguf.MODEL_TENSOR.FFN_GATE_EXP, "down_proj": gguf.MODEL_TENSOR.FFN_DOWN_EXP,
                       "up_proj": gguf.MODEL_TENSOR.FFN_UP_EXP}[wid]
                yield self.format_tensor_name(tid, bid), torch.stack([group[i] for i in range(len(group))])
                del self._experts[bid, wid]
            return

        # moe.gate / moe.shared_experts -> the block_sparse_moe names the tensor map already has
        if ".moe." in name:
            name = name.replace(".moe.", ".block_sparse_moe.")
        if name.endswith("kv_b_proj.weight"):
            heads = self.hparams["num_attention_heads"]
            nk, nv = self.hparams["qk_nope_head_dim"], self.hparams["v_head_dim"]
            kv = data_torch.reshape(heads, nk + nv, self.hparams["kv_lora_rank"])
            k, v = torch.split(kv, [nk, nv], dim=1)
            yield self.map_tensor_name(name.replace("kv_b_proj", "k_b_proj")), k.transpose(1, 2).contiguous()
            yield self.map_tensor_name(name.replace("kv_b_proj", "v_b_proj")), v.contiguous()
            return
        if name.endswith(".self_attn.g_proj.weight"):
            assert bid is not None
            rda = bid + 1 in self._rda_layers
            tid = gguf.MODEL_TENSOR.SSM_G if rda else gguf.MODEL_TENSOR.ATTN_GATE
            yield self.format_tensor_name(tid, bid), data_torch
            return
        if name.endswith((".q_conv1d.weight", ".k_conv1d.weight", ".v_conv1d.weight")):
            data_torch = data_torch.reshape(1, -1, 1, data_torch.shape[-1])
        if name.endswith(".A_log"):
            data_torch = -torch.exp(data_torch.float())
        # dt_bias -> the name SSM_DT's mapping expects, as for qwen3next
        if name.endswith(".dt_bias"):
            name = name.removesuffix(".dt_bias") + ".dt_proj.bias"
        yield from super().modify_tensors(data_torch, name, bid)


@Model.register("Raon1NanoForCausalLM")
class Raon1NanoModel(Raon1Model):
    model_arch = gguf.MODEL_ARCH.RAON1_NANO

    _HC_POST_MAGNITUDE = 2.0
    # RDA tensors folded into the fused qkv/conv/gate layout
    _RDA_PARTS = ("q_proj.weight", "k_proj.weight", "v_proj.weight", "g_proj.weight",
                  "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight",
                  "f_a_proj.weight", "b_proj.weight", "rda_w_proj.weight", "f_b_proj.weight",
                  "A_log", "dt_bias")
    _PLE_MODEL = {"model.per_layer_inputs.table": gguf.MODEL_TENSOR.PER_LAYER_TOKEN_EMBD,
                  "model.per_layer_inputs.embedding_projection": gguf.MODEL_TENSOR.PER_LAYER_MODEL_PROJ,
                  "model.per_layer_inputs.projection_norm.weight": gguf.MODEL_TENSOR.PER_LAYER_PROJ_NORM}
    _PLE_LAYER = {"gate": gguf.MODEL_TENSOR.PER_LAYER_INP_GATE,
                  "projection": gguf.MODEL_TENSOR.PER_LAYER_PROJ,
                  "output_norm.weight": gguf.MODEL_TENSOR.PER_LAYER_POST_NORM}

    def get_vocab_base_pre(self, tokenizer) -> str:
        return "raon"

    def _mtp_path(self) -> Path | None:
        path = self.dir_model / "mtp" / "model.safetensors"
        cfg_path = self.dir_model / "mtp" / "mtp_config.json"
        if not path.is_file() or not cfg_path.is_file():
            return None
        cfg = json.loads(cfg_path.read_text())
        if (cfg.get("num_nextn_predict_layers") != 1
                or cfg.get("weight_prefix") != f"model.layers.{self.hparams['num_hidden_layers']}."
                or cfg.get("attention_type") != "mla" or cfg.get("per_layer_embedding_dim")
                or not cfg.get("shared_embeddings_and_lm_head")):
            raise ValueError(f"Unsupported Raon-1 nano MTP variant: {cfg_path}")
        return path

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._has_mtp = self._mtp_path() is not None
        self.block_count = self.hparams["num_hidden_layers"] + (1 if self._has_mtp else 0)
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, self.block_count)

    def get_tensors(self):
        yield from super().get_tensors()
        mtp = self._mtp_path()
        if mtp is None:
            return
        from safetensors import safe_open
        with safe_open(mtp, framework="pt", device="cpu") as part:
            for name in part.keys():
                if self.lazy:
                    data = LazyTorchTensor.from_safetensors_slice(part.get_slice(name))
                else:
                    data = part.get_tensor(name)
                yield name, data

    def set_gguf_parameters(self):
        hp = self.hparams
        rda_config = hp["rda_config"]
        rda = self._rda_layers
        if hp.get("num_experts") is not None or hp["hidden_act"] != "silu" or not hp["mla_use_nope"] \
                or not hp["mla_use_output_gate"] or not rda_config["full_rank_gate"] \
                or hp["per_layer_embedding_layout_version"] != 2 or not hp.get("tie_word_embeddings") \
                or hp.get("attn_res_block_size") or hp.get("num_nextn_predict_layers"):
            raise ValueError("Unsupported Raon-1 nano architecture variant")

        self.gguf_writer.add_block_count(self.block_count)
        self.gguf_writer.add_context_length(self.find_hparam(["max_position_embeddings", "n_ctx"]))
        self.gguf_writer.add_embedding_length(self.find_hparam(["hidden_size", "n_embd"]))
        self.gguf_writer.add_feed_forward_length(self.find_hparam(["intermediate_size", "n_inner"]))
        self.gguf_writer.add_vocab_size(hp["vocab_size"])
        self.gguf_writer.add_head_count([rda_config["num_heads"] if i + 1 in rda else hp["num_attention_heads"]
                for i in range(self.block_count)])
        self.gguf_writer.add_head_count_kv([0 if i + 1 in rda else 1 for i in range(self.block_count)])
        self.gguf_writer.add_layer_norm_rms_eps(self.find_hparam(["rms_norm_eps", "layer_norm_eps"]))
        self.gguf_writer.add_ssm_conv_kernel(rda_config["conv_kernel_size"])
        self.gguf_writer.add_ssm_time_step_rank(hp.get("rda_decay_rank", 128))
        self.gguf_writer.add_kda_head_dim(rda_config["head_dim"])
        self.gguf_writer.add_kda_gate_lower_bound(rda_config.get("gate_lower_bound", -5.0))
        self.gguf_writer.add_q_lora_rank(hp["q_lora_rank"])
        self.gguf_writer.add_kv_lora_rank(hp["kv_lora_rank"])
        self.gguf_writer.add_rope_dimension_count(hp["qk_rope_head_dim"])
        self.gguf_writer.add_key_length(hp["kv_lora_rank"] + hp["qk_rope_head_dim"])
        self.gguf_writer.add_value_length(hp["kv_lora_rank"])
        self.gguf_writer.add_key_length_mla(hp["qk_nope_head_dim"] + hp["qk_rope_head_dim"])
        self.gguf_writer.add_value_length_mla(hp["v_head_dim"])
        self.gguf_writer.add_latent_norm_rms_eps(hp.get("mla_latent_norm_eps", 1e-6))
        self.gguf_writer.add_embedding_length_per_layer_input(hp["per_layer_embedding_dim"])
        if self._has_mtp:
            self.gguf_writer.add_nextn_predict_layers(1)
        self.gguf_writer.add_hyper_connection_count(self._with_default(hp, "raon_mhc_streams", 4))
        self.gguf_writer.add_hyper_connection_epsilon(self._with_default(hp, "raon_mhc_selector_eps", 1e-5))
        self.gguf_writer.add_hyper_connection_magnitude(1.0)
        self.gguf_writer.add_file_type(self.ftype)

    def _fold_mhc(self, parts: dict[str, Tensor], bid: int, prefix: str) -> Iterable[tuple[str, Tensor]]:
        n = self.hparams["raon_mhc_streams"]
        nm = n - 1
        f = {k: v.float() for k, v in parts.items()}
        fn = torch.cat([f["phi_pre"] * f["alpha_pre"], f["phi_post"] * f["alpha_post"],
                        f["res.phi_z"] * f["res.alpha_z"]])
        base = torch.cat([f["b_pre"], f["b_post"], f["res.b_z"]])
        gamma = torch.sigmoid(f["res.eta"].reshape(()).double())
        q = torch.tensor([[(1. if i <= j else -(j + 1.) if i == j + 1 else 0.) / ((j + 1) * (j + 2)) ** .5
                           for j in range(nm)] for i in range(n)], dtype=torch.float64)
        kron = torch.einsum("pa,ic->ipac", q, q).reshape(n * n, nm * nm)
        k = torch.cat([torch.zeros(n * n, 2 * n, dtype=torch.float64), gamma * kron], dim=1)
        anchor = .5 * (torch.eye(n, dtype=torch.float64) + 1. / n)
        chart = torch.cat([k.flatten(), (-1. / (gamma * anchor)).flatten(),
                           ((1 - gamma) * torch.eye(n, dtype=torch.float64) + gamma * anchor).flatten()]).float()
        for kind, tensor in (("FN", fn), ("BASE", base), ("CHART", chart)):
            yield self.format_tensor_name(getattr(gguf.MODEL_TENSOR, f"{prefix}_{kind}"), bid), tensor

    def _fold_rda(self, p: dict[str, Tensor], bid: int) -> Iterable[tuple[str, Tensor]]:
        heads = self.hparams["rda_config"]["num_heads"]
        exp_a = torch.exp(p["A_log"].float()).repeat_interleave(self.hparams["rda_config"]["head_dim"])
        b, d = p["b_proj.weight"].float(), p["rda_w_proj.weight"].float()
        assert b.shape[0] == heads
        yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_QKV, bid), torch.cat([p[f"{x}_proj.weight"] for x in "qkvg"])
        yield self.format_tensor_name(gguf.MODEL_TENSOR.SSM_CONV1D, bid), torch.cat([p[f"{x}_conv1d.weight"] for x in "qkv"])
        yield self.format_tensor_name(gguf.MODEL_TENSOR.SSM_F_A, bid), torch.cat([p["f_a_proj.weight"].float(), b, b + d])
        yield self.format_tensor_name(gguf.MODEL_TENSOR.SSM_F_B, bid), p["f_b_proj.weight"].float() * exp_a[:, None]
        yield self.format_tensor_name(gguf.MODEL_TENSOR.SSM_DT, bid, ".bias"), p["dt_bias"].float() * exp_a

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name == "lm_head.weight":
            return
        for site, prefix in self._MHC_SITES:
            if f".{site}." in name:
                assert bid is not None
                parts = self._mhc.setdefault((bid, site), {})
                parts[name.split(f".{site}.", 1)[1]] = data_torch
                if len(parts) == len(self._MHC_PARTS):
                    yield from self._fold_mhc(parts, bid, prefix)
                    del self._mhc[bid, site]
                return
        if bid is not None and bid + 1 in self._rda_layers and ".self_attn." in name:
            suffix = name.split(".self_attn.", 1)[1]
            if suffix in self._RDA_PARTS:
                parts = self._mhc.setdefault((bid, "rda"), {})
                parts[suffix] = data_torch
                if len(parts) == len(self._RDA_PARTS):
                    yield from self._fold_rda(parts, bid)
                    del self._mhc[bid, "rda"]
                return
        if name.endswith((".self_attn.o_proj.weight", ".mlp.down_proj.weight")):
            data_torch = data_torch.float() * self._HC_POST_MAGNITUDE
        if bid is not None and ".mlp." in name and name.endswith(("gate_proj.weight", "up_proj.weight")):
            parts = self._mhc.setdefault((bid, "ffn"), {})
            parts[name.rsplit(".", 2)[1]] = data_torch
            if len(parts) == 2:
                yield self.format_tensor_name(gguf.MODEL_TENSOR.FFN_UP, bid), \
                    torch.cat([parts["gate_proj"], parts["up_proj"]])
                del self._mhc[bid, "ffn"]
            return
        if name.endswith(".per_layer_input_gate.gate"):
            data_torch = data_torch.float() / self.hparams["raon_mhc_streams"]
        if name in self._PLE_MODEL:
            yield self.format_tensor_name(self._PLE_MODEL[name]), data_torch
            return
        if ".per_layer_input_gate." in name:
            assert bid is not None
            yield self.format_tensor_name(self._PLE_LAYER[name.split(".per_layer_input_gate.", 1)[1]], bid), data_torch
            return
        yield from super().modify_tensors(data_torch, name, bid)

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        quantized = self.ftype not in (gguf.LlamaFileType.ALL_F32, gguf.LlamaFileType.MOSTLY_F16,
                                       gguf.LlamaFileType.MOSTLY_BF16)
        tail = new_name.split(".", 2)[-1]
        if quantized and new_name.startswith("blk.") and (
                tail.startswith(("ssm_f_a.", "ssm_f_b.")) or
                ("hc_" in new_name and new_name.endswith("_fn.weight"))):
            # RDA gates and folded mHC selectors must stay at source precision
            return gguf.GGMLQuantizationType.F16
        return super().tensor_force_quant(name, new_name, bid, n_dims)


@Model.register("NemoChonkNativeForCausalLM")
class NemoChonkNativeModel(Model):
    model_arch = gguf.MODEL_ARCH.NEMOCHONK

    _ROOT = {
        "tok_embeddings.weight": "token_embd.weight",
        "output.weight": "output.weight",
        "norm.weight": "output_norm.weight",
        "wide_residual_readout.read_logit": "hc_head_read.weight",
        "mtp_linear.weight": "blk.{bid}.nextn.eh_proj.weight",
        "mtp_norm.weight": "blk.{bid}.nextn.shared_head_norm.weight",
        "mtp_norm_e.weight": "blk.{bid}.nextn.enorm.weight",
        "mtp_norm_h.weight": "blk.{bid}.nextn.hnorm.weight",
    }

    _ATTENTION = {
        "wq.weight": "attn_q.weight", "wk.weight": "attn_k.weight",
        "wv.weight": "attn_v.weight", "wo.weight": "attn_output.weight",
        "wo_gate.weight": "attn_gate.weight", "o_norm.weight": "ssm_norm.weight",
        "q_conv1d.weight": "ssm_conv1d.weight",
        "k_conv1d.weight": "ssm_conv1d.weight",
        "v_conv1d.weight": "ssm_conv1d.weight",
        "w_beta.weight": "ssm_beta.weight", "w_decay.weight": "ssm_alpha.weight",
        "decay.A_log": "ssm_a.weight", "decay.dt_bias": "ssm_dt.bias",
        "indexer.q_input_norm.weight": "indexer.q_norm.weight",
        "indexer.q_input_norm.bias": "indexer.q_norm.bias",
        "indexer.k_norm.weight": "indexer.k_norm.weight",
        "indexer.k_norm.bias": "indexer.k_norm.bias",
        "indexer.wq_b.weight": "indexer.attn_q_b.weight",
        "indexer.wk.weight": "indexer.attn_k.weight",
        "indexer.weights_proj.weight": "indexer.proj.weight",
    }

    _FFN = {
        "ffn.ffn.w1.weight": "ffn_up.weight",
        "ffn.ffn.w2.weight": "ffn_down.weight",
        "gate.weight": "ffn_gate_inp.weight",
        "router_biases": "exp_probs_b.bias",
        "shared_experts.w1.weight": "ffn_up_shexp.weight",
        "shared_experts.w2.weight": "ffn_down_shexp.weight",
        "routed_expert_up_proj.weight": "ffn_latent_up.weight",
        "routed_expert_down_proj.weight": "ffn_latent_down.weight",
        "routed_expert_norm.weight": "ffn_routed_norm.weight",
        "shortcut_moe_pre_norm.weight": "ffn_pre_exp_norm.weight",
        "shortcut_moe_reader.read_logit": "hc_moe_read.weight",
        "ffn_norm.weight": "ffn_norm.weight",
        "attention_norm.weight": "attn_norm.weight",
    }

    _CONNECTION = {
        "attention_connection.reader.read_logit": "hc_attn_read.weight",
        "attention_connection.writer.discount.retention_logit": "hc_attn_mix.weight",
        "attention_connection.writer.write_logit": "hc_attn_write.weight",
        "ffn_connection.reader.read_logit": "hc_ffn_read.weight",
        "ffn_connection.writer.discount.retention_logit": "hc_ffn_mix.weight",
        "ffn_connection.writer.write_logit": "hc_ffn_write.weight",
    }

    _EXPERT_TARGETS = {"w1": "ffn_up_exps", "w2": "ffn_down_exps"}
    _EXPERT = re.compile(r"experts\.(\d+)\.(w[12])\.weight(?:_scale)?$")
    _LAYER = re.compile(r"(layers|mtp_layers)\.(\d+)\.(.+)$")

    @staticmethod
    def parse_pattern(pattern):
        blocks = []
        source = {}
        for index, symbol in enumerate(pattern):
            if symbol in "M*":
                blocks.append({"mixer": "gdp" if symbol == "M" else "sparse", "ffn": "none"})
            elif symbol in "-E":
                if not blocks or blocks[-1]["ffn"] != "none":
                    raise ValueError(f"Invalid hybrid pattern at symbol {index}")
                blocks[-1]["ffn"] = "dense" if symbol == "-" else "moe"
            else:
                raise ValueError(f"Unknown hybrid pattern symbol {symbol!r}")
            source[index] = len(blocks) - 1
        return blocks, source

    def map_header(self, name: str) -> tuple[str | None, int | None]:
        if name.startswith(("vision_encoder.", "patch_merger.", "vision_language_adapter.", "pre_mm_projector_norm.")) or name.endswith(".qscale_weight"):
            return None, None
        trunk = self.block_count - self.hparams["mtp"]["n_layers"]
        if name in self._ROOT:
            return self._ROOT[name].format(bid=trunk), None
        match = self._LAYER.fullmatch(name)
        if match is None:
            raise ValueError(f"Unmapped native tensor {name}")
        family, index, tail = match.groups()
        if family == "mtp_layers":
            bid = trunk + int(index)
            if bid >= self.block_count:
                raise ValueError(f"MTP layer index {index} exceeds the configured layer count in {name}")
        else:
            bid = self.hparams["block_map"].get(int(index))
            if bid is None:
                raise ValueError(f"Unmapped native layer in {name}")
        expert = self._EXPERT.fullmatch(tail)
        if expert:
            target = self._EXPERT_TARGETS[expert[2]]
            return f"blk.{bid}.{target}.weight", int(expert[1])
        tail = tail.removeprefix("attention.")
        target = self._ATTENTION.get(tail) or self._FFN.get(tail) or self._CONNECTION.get(tail)
        if target is None:
            raise ValueError(f"Unmapped native tensor {name}")
        return f"blk.{bid}.{target}", None

    @staticmethod
    def native_params(dir_model: Path):
        path = dir_model / "params.json"
        if path.is_file():
            params = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(params, dict) and "hybrid_layer_pattern" in params:
                return params
        raise ValueError("Expected a model architecture in config.json or hybrid_layer_pattern in params.json")

    @classmethod
    def load_hparams(cls, dir_model: Path):
        params = cls.native_params(dir_model)
        if params["gdp"]["num_householder"] != 3 or params["squared_relu_tanh_clamp_scale"] != 16:
            raise ValueError("Unsupported NemoChonk update count or activation")
        moe = params["moe"]
        if moe["router_bias_space"] != "score" or moe["renorm_strategy"] not in ("SIGMOID", "NORMALIZED_SIGMOID"):
            raise ValueError("Unsupported NemoChonk routing configuration")
        params["blocks"], params["block_map"] = cls.parse_pattern(params["hybrid_layer_pattern"])
        params["blocks"].extend([{"mixer": "sparse", "ffn": "moe"}] * params["mtp"]["n_layers"])
        params["n_layers"] = len(params["blocks"])
        return params

    def __init__(self, *args, **kwargs):
        self._expert_files = contextlib.ExitStack()
        self._non_experts = None
        super().__init__(*args, **kwargs)

    def set_vocab(self):
        letters = (
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
        )
        rest = r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        tekken_num3 = letters + r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}" + rest
        tekken = letters + r"\p{N}" + rest
        pattern = json.loads((self.dir_model / "tekken.json").read_text(encoding="utf-8"))["config"]["pattern"]
        if pattern == tekken_num3:
            pre = "tekken-num3"
        elif pattern == tekken:
            pre = "tekken"
        else:
            raise ValueError(f"Unknown Tekken pattern: {pattern!r}")
        vocab = gguf.MistralVocab(self.dir_model)
        tokens, scores, types = [], [], []
        for token, score, kind in vocab.all_tokens():
            tokens.append(token)
            scores.append(int(score))
            types.append(kind)
        self.gguf_writer.add_tokenizer_model(vocab.gguf_tokenizer_model)
        self.gguf_writer.add_tokenizer_pre(pre)
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(types)
        self.gguf_writer.add_token_merges(vocab.extract_vocab_merges_from_model())
        self.gguf_writer.add_bos_token_id(vocab.bos_id)
        self.gguf_writer.add_eos_token_id(vocab.eos_id)
        self.gguf_writer.add_unk_token_id(vocab.unk_id)
        self.gguf_writer.add_pad_token_id(vocab.pad_id)
        self.gguf_writer.add_add_bos_token(True)
        self.gguf_writer.add_add_eos_token(False)
        from mistral_common.integrations.chat_templates.chat_templates import convert_tokenizer_to_chat_template
        self.gguf_writer.add_chat_template(convert_tokenizer_to_chat_template(self.dir_model / "tekken.json"))

    def set_gguf_parameters(self):
        hp = self.hparams
        gdp = hp["gdp"]
        moe = hp["moe"]
        nextn = hp["mtp"]["n_layers"]
        blocks = hp["blocks"]
        self.gguf_writer.add_block_count(self.block_count)
        self.gguf_writer.add_nextn_predict_layers(nextn)
        self.gguf_writer.add_context_length(hp["max_position_embeddings"])
        self.gguf_writer.add_embedding_length(hp["dim"])
        self.gguf_writer.add_feed_forward_length([hp["hidden_dim"] if b["ffn"] == "dense" else 0 for b in blocks])
        self.gguf_writer.add_vocab_size(hp["vocab_size"])
        self.gguf_writer.add_head_count(hp["n_heads"])
        self.gguf_writer.add_rope_freq_base(hp["rope_theta"])
        self.gguf_writer.add_head_count_kv([hp["n_kv_heads"] if b["mixer"] == "sparse" else 0 for b in blocks])
        self.gguf_writer.add_key_length(hp["head_dim"])
        self.gguf_writer.add_value_length(hp["head_dim"])
        self.gguf_writer.add_layer_norm_rms_eps(hp["norm_eps"])
        self.gguf_writer.add_expert_count(moe["num_experts"])
        self.gguf_writer.add_expert_used_count(moe["num_experts_per_tok"])
        self.gguf_writer.add_expert_feed_forward_length([moe["expert_hidden_dim"] if b["ffn"] == "moe" else 0 for b in blocks])
        self.gguf_writer.add_uint32("nemochonk.moe_latent_size", moe["expert_latent_dim"])
        self.gguf_writer.add_string("nemochonk.router_bias_space", moe["router_bias_space"])
        self.gguf_writer.add_expert_weights_norm(moe["renorm_strategy"] == "NORMALIZED_SIGMOID")
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        self.gguf_writer.add_expert_shared_count(moe["num_shared_experts"])
        self.gguf_writer.add_expert_weights_scale(moe["routed_scale"])
        self.gguf_writer.add_attention_indexer_head_count(hp["dsa"]["n_heads"])
        self.gguf_writer.add_attention_indexer_key_length(hp["dsa"]["head_dim"])
        self.gguf_writer.add_attention_indexer_top_k(hp["dsa"]["topk"])
        self.gguf_writer.add_layer_norm_eps(hp["dsa"]["norm_eps"])
        residual = hp["residual"]["wide_residual"]
        self.gguf_writer.add_hyper_connection_count(residual["num_residuals"])
        self.gguf_writer.add_ssm_group_count(gdp["n_qk_heads"])
        self.gguf_writer.add_ssm_time_step_rank(gdp["n_v_heads"])
        self.gguf_writer.add_ssm_state_size(gdp["qk_head_dim"])
        self.gguf_writer.add_ssm_inner_size(gdp["n_v_heads"] * gdp["v_head_dim"])
        self.gguf_writer.add_ssm_conv_kernel(gdp["conv_kernel_size"])
        self.gguf_writer.add_file_type(gguf.LlamaFileType.MOSTLY_MXFP4)

    def _reorder_updates(self, weight):
        gdp = self.hparams["gdp"]
        rows = weight.reshape(gdp["n_qk_heads"], gdp["num_householder"], -1, weight.shape[1])
        return rows.transpose(0, 1).reshape_as(weight)

    @cached_property
    def _tensor_parts(self):
        index = self.dir_model / "consolidated.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            return sorted(set(weight_map.values())), weight_map
        return sorted(p.name for p in self.dir_model.glob("consolidated-*.safetensors")), None

    def _shard_sources(self, stack):
        from safetensors import safe_open
        parts, weight_map = self._tensor_parts
        for part in parts:
            shard = stack.enter_context(safe_open(self.dir_model / part, framework="pt", device="cpu"))
            for name in shard.keys():
                if weight_map is None or weight_map.get(name) == part:
                    yield name, shard

    def _tensor_sources(self):
        if self._non_experts is not None:
            yield from self._non_experts
            return
        with contextlib.ExitStack() as stack:
            for name, shard in self._shard_sources(stack):
                if ".experts." not in name:
                    yield name, shard

    def get_tensors(self):
        kernels = {}
        for name, shard in self._tensor_sources():
            target, _ = self.map_header(name)
            if target is None:
                continue
            weight = shard.get_tensor(name)
            if target.endswith(".ssm_conv1d.weight"):
                proj = name.split(".")[-2][0]
                kernels.setdefault(target, {})[proj] = weight.reshape(weight.shape[0], -1)
            else:
                yield target, weight
        for target, kernel in kernels.items():
            yield target, torch.cat((kernel["q"], self._reorder_updates(kernel["k"]), self._reorder_updates(kernel["v"])))

    def modify_tensors(self, data_torch, name, bid):
        if name.endswith("_read.weight"):
            data_torch = torch.sigmoid(data_torch.float())
        elif name.endswith("_write.weight"):
            data_torch = 2 * torch.sigmoid(data_torch.float())
        elif name.endswith("_mix.weight"):
            max_forget = self.hparams["residual"]["wide_residual"]["retention"]["max_forget"]
            data_torch = torch.diag(1 - max_forget * torch.sigmoid(-data_torch.float()))
        elif name.endswith(".ssm_a.weight"):
            data_torch = -torch.exp(data_torch.float())
        elif (name.endswith((".attn_k.weight", ".attn_v.weight", ".ssm_beta.weight"))
              and self.hparams["blocks"][bid]["mixer"] == "gdp"):
            data_torch = self._reorder_updates(data_torch)
        return [(name, data_torch)]

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if new_name.endswith(("_mix.weight", ".ssm_conv1d.weight", ".indexer.proj.weight")):
            return gguf.GGMLQuantizationType.F32
        return False

    def prepare_tensors(self):
        import weakref
        n_experts = self.hparams["moe"]["num_experts"]
        with contextlib.ExitStack() as stack:
            names = {}
            non_experts = []
            for name, shard in self._shard_sources(stack):
                names[name] = shard
                if ".experts." not in name:
                    non_experts.append((name, shard))
            if not names:
                raise ValueError("No NemoChonk tensors found")

            groups = {f"blk.{bid}.{target}.weight": []
                      for bid, block in enumerate(self.hparams["blocks"]) if block["ffn"] == "moe"
                      for target in self._EXPERT_TARGETS.values()}
            for name in names:
                if ".experts." not in name:
                    continue
                target, eid = self.map_header(name)
                if eid is not None and name.endswith(".weight"):
                    groups.setdefault(target, []).append((eid, name))
            for target, entries in groups.items():
                entries.sort()
                if [entry[0] for entry in entries] != list(range(n_experts)):
                    raise ValueError(f"Incomplete expert group {target}")
                for _, name in entries:
                    if name + "_scale" not in names:
                        raise ValueError(f"Missing MXFP4 scale {name}_scale")

            directory = self.fname_out if self.fname_out.is_dir() else self.fname_out.parent
            for target, entries in sorted(groups.items()):
                if self.gguf_writer.dry_run:
                    _, name = entries[0]
                    row = repack_mxfp4_blocks(names[name].get_tensor(name), names[name + "_scale"].get_tensor(name + "_scale")).numpy()
                    self.gguf_writer.add_tensor_info(target, (n_experts, *row.shape), row.dtype, n_experts * row.nbytes,
                                                     raw_dtype=gguf.GGMLQuantizationType.MXFP4)
                    continue
                out = None
                for eid, name in entries:
                    scale_name = name + "_scale"
                    row = repack_mxfp4_blocks(names[name].get_tensor(name), names[scale_name].get_tensor(scale_name)).numpy()
                    if out is None:
                        stage = self._expert_files.enter_context(contextlib.ExitStack())
                        temp = stage.enter_context(tempfile.NamedTemporaryFile(
                            dir=directory, prefix="nemochonk-experts-", suffix=".raw"))
                        out = np.memmap(temp, dtype=np.uint8, mode="w+", shape=(n_experts, *row.shape))
                        stage.callback(out._mmap.close)
                        weakref.finalize(out, stage.close)
                    out[eid] = row
                self.gguf_writer.add_tensor(target, out, raw_dtype=gguf.GGMLQuantizationType.MXFP4)
                del out
            self._non_experts = non_experts
            try:
                super().prepare_tensors()
            finally:
                self._non_experts = None

    def write(self):
        with self._expert_files:
            super().write()


def main() -> None:
    args = parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    dir_model = args.model

    if not dir_model.is_dir():
        logger.error(f'Error: {args.model} is not a directory')
        sys.exit(1)

    ftype_map: dict[str, gguf.LlamaFileType] = {
        "f32": gguf.LlamaFileType.ALL_F32,
        "f16": gguf.LlamaFileType.MOSTLY_F16,
        "bf16": gguf.LlamaFileType.MOSTLY_BF16,
        "q4_0": gguf.LlamaFileType.MOSTLY_Q4_0,
        "q4_1": gguf.LlamaFileType.MOSTLY_Q4_1,
        "q5_0": gguf.LlamaFileType.MOSTLY_Q5_0,
        "q5_1": gguf.LlamaFileType.MOSTLY_Q5_1,
        "q6_0": gguf.LlamaFileType.MOSTLY_Q6_0,
        "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
        "auto": gguf.LlamaFileType.GUESSED,
    }

    is_split = args.split_max_tensors > 0 or args.split_max_size != "0"
    if args.use_temp_file and is_split:
        logger.error("Error: Cannot use temp file when splitting")
        sys.exit(1)

    if args.outfile is not None:
        fname_out = args.outfile
    else:
        fname_out = dir_model

    logger.info(f"Loading model: {dir_model.name}")

    hparams = Model.load_hparams(dir_model) if (dir_model / "config.json").is_file() else {}
    if not hparams.get("architectures"):
        NemoChonkNativeModel.native_params(dir_model)
        hparams["architectures"] = ["NemoChonkNativeForCausalLM"]

    with torch.inference_mode():
        model_architecture = hparams["architectures"][0]

        try:
            model_class = Model.from_model_architecture(model_architecture)
        except NotImplementedError:
            logger.error(f"Model {model_architecture} is not supported")
            sys.exit(1)

        if args.mtp:
            if not getattr(model_class, "supports_mtp_export", False):
                raise ValueError(f"Architecture {model_architecture!r} does not support standalone MTP export")
            model_class.mtp_only = True

        output_type = ftype_map[args.outtype or ("bf16" if model_class is NemoChonkNativeModel else "f16")]
        model_instance = model_class(dir_model=dir_model, ftype=output_type, fname_out=fname_out,
                                     is_big_endian=args.bigendian, use_temp_file=args.use_temp_file,
                                     eager=args.no_lazy,
                                     metadata_override=args.metadata, model_name=args.model_name,
                                     split_max_tensors=args.split_max_tensors,
                                     split_max_size=split_str_to_n_bytes(args.split_max_size), dry_run=args.dry_run,
                                     small_first_shard=args.no_tensor_first_split,
                                     target_model_dir=args.target_model_dir, fp8_dequant=args.fp8_dequant,
                                     dflash_target_tap=args.dflash_target_tap)

        if args.vocab_only:
            logger.info("Exporting model vocab...")
            model_instance.write_vocab()
            logger.info(f"Model vocab successfully exported to {model_instance.fname_out}")
        else:
            logger.info("Exporting model...")
            model_instance.write()
            out_path = f"{model_instance.fname_out.parent}{os.sep}" if is_split else model_instance.fname_out
            logger.info(f"Model successfully exported to {out_path}")


@Model.register("KimiK3ForCausalLM")
@Model.register("KimiK3ForConditionalGeneration")
class KimiK3Model(DeepseekV2Model):
    model_arch = gguf.MODEL_ARCH.KIMI_K3

    @staticmethod
    def load_hparams(dir_model):
        # merge text_config for the conditional-generation checkpoint
        return Model.load_text_hparams(dir_model)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._res_parts = {}
        self._mxfp4_mmaps = []

    def __del__(self):
        for mm, name in getattr(self, "_mxfp4_mmaps", []):
            try: mm.flush()
            except Exception: pass
            try:
                if getattr(mm, "_mmap", None) is not None:
                    mm._mmap.close()
            except Exception: pass
            try: del mm
            except Exception: pass
            try: os.unlink(name)
            except OSError: pass

    def set_vocab(self):
        has_template = False
        cfg = self.dir_model / "tokenizer_config.json"
        if cfg.is_file():
            try:
                has_template = bool(json.loads(cfg.read_text()).get("chat_template"))
            except Exception:
                pass
        DeepseekV2Model.set_vocab(self)
        if not has_template:
            template = Path(__file__).resolve().parent / "models/templates/Kimi-K3.jinja"
            if template.is_file():
                self.gguf_writer.add_chat_template(template.read_text())
        eos = self.hparams.get("eos_token_id")
        if isinstance(eos, (list, tuple)):
            eos = next((x for x in eos if isinstance(x, int)), None)
        if eos is not None:
            self.gguf_writer.add_eos_token_id(eos)

    def set_gguf_parameters(self):
        hp = self.hparams
        # read by DeepseekV2Model.modify_tensors() when merging experts
        hp["n_routed_experts"] = hp.get("num_experts", hp.get("n_routed_experts", 0))

        n_used = hp.get("num_experts_per_tok") or hp.get("num_experts_per_token") or hp.get("moe_top_k")
        n_shared = hp.get("num_shared_experts", hp.get("n_shared_experts", 0))
        first_k_dense = hp.get("first_k_dense_replace", 0)
        scoring = str(hp.get("moe_router_activation_func", "sigmoid")).lower()
        if not hp["n_routed_experts"]:
            raise ValueError("Kimi-K3 config is missing the routed expert count")
        if not n_used:
            raise ValueError("Kimi-K3 config is missing the experts-per-token count")

        self.gguf_writer.add_expert_count(hp["n_routed_experts"])
        self.gguf_writer.add_expert_used_count(n_used)
        self.gguf_writer.add_file_type(self.ftype)

        rope_theta = hp.get("rope_theta")
        rope_scaling = hp.get("rope_scaling")
        if rope_theta is None:
            rope_params = hp.get("rope_parameters") or {}
            rope_theta = rope_params.get("rope_theta")
            rope_scaling = rope_scaling or rope_params
        if rope_theta is not None:
            self.gguf_writer.add_rope_freq_base(float(rope_theta))
        if isinstance(rope_scaling, dict) and "factor" in rope_scaling:
            if rope_scaling.get("type", rope_scaling.get("rope_type")) == "yarn" and "mscale_all_dim" in rope_scaling:
                self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.YARN)
                self.gguf_writer.add_rope_scaling_factor(rope_scaling["factor"])
                self.gguf_writer.add_rope_scaling_orig_ctx_len(rope_scaling["original_max_position_embeddings"])
                self.gguf_writer.add_rope_scaling_yarn_log_mul(0.1 * rope_scaling["mscale_all_dim"])

        self.gguf_writer.add_block_count(self.block_count)
        self.gguf_writer.add_context_length(hp["max_position_embeddings"])
        self.gguf_writer.add_embedding_length(hp["hidden_size"])
        self.gguf_writer.add_feed_forward_length(hp["intermediate_size"])
        self.gguf_writer.add_head_count(hp["num_attention_heads"])
        self.gguf_writer.add_layer_norm_rms_eps(hp["rms_norm_eps"])
        self.gguf_writer.add_vocab_size(hp["vocab_size"])

        cfg = hp["linear_attn_config"]
        full = cfg["full_attn_layers"]
        n_kv = [hp.get("num_key_value_heads", 1) if i + 1 in full else 0 for i in range(hp["num_hidden_layers"])]
        self.gguf_writer.add_head_count_kv(n_kv)
        self.gguf_writer.add_ssm_conv_kernel(cfg["short_conv_kernel_size"])
        self.gguf_writer.add_kda_head_dim(cfg["head_dim"])
        if (lb := cfg.get("gate_lower_bound")) is not None:
            self.gguf_writer.add_kda_gate_lower_bound(lb)

        if hp.get("q_lora_rank") is not None:
            self.gguf_writer.add_q_lora_rank(hp["q_lora_rank"])
        self.gguf_writer.add_kv_lora_rank(hp["kv_lora_rank"])
        qk_nope = hp["qk_nope_head_dim"]
        qk_rope = hp["qk_rope_head_dim"]
        v_head = hp["v_head_dim"]
        self.gguf_writer.add_rope_dimension_count(qk_rope)
        self.gguf_writer.add_key_length(hp["kv_lora_rank"] + qk_rope)
        self.gguf_writer.add_value_length(hp["kv_lora_rank"])
        self.gguf_writer.add_key_length_mla(qk_nope + qk_rope)
        self.gguf_writer.add_value_length_mla(v_head)

        self.gguf_writer.add_expert_feed_forward_length(hp["moe_intermediate_size"])
        self.gguf_writer.add_expert_shared_count(n_shared)
        self.gguf_writer.add_leading_dense_block_count(first_k_dense)
        self.gguf_writer.add_expert_weights_scale(hp["routed_scaling_factor"])
        self.gguf_writer.add_expert_weights_norm(hp["moe_renormalize"])
        if scoring == "sigmoid":
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        elif scoring == "softmax":
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
        elif scoring == "sqrtsoftplus":
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SQRTSOFTPLUS)
        else:
            raise ValueError(f"Unsupported scoring_func value: {scoring}")
        if hp.get("routed_expert_hidden_size") is not None:
            self.gguf_writer.add_expert_latent_length(hp["routed_expert_hidden_size"])
        self.gguf_writer.add_activation_situ_beta(hp["activation_situ_beta"])
        self.gguf_writer.add_activation_situ_linear_beta(hp["activation_situ_linear_beta"])
        self.gguf_writer.add_attn_res_block_size(hp["attn_res_block_size"])

    def modify_tensors(self, data_torch, name, bid):
        if name.endswith("kv_b_proj.weight"):
            return [(self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_KV_B, bid), data_torch)]
        if name.endswith(".self_attn.g_proj.weight"):
            assert bid is not None
            full = self.hparams["linear_attn_config"]["full_attn_layers"]
            tid = gguf.MODEL_TENSOR.ATTN_GATE if bid + 1 in full else gguf.MODEL_TENSOR.SSM_G
            return [(self.format_tensor_name(tid, bid), data_torch)]
        if name.endswith(".dt_bias"):
            name = name.removesuffix(".dt_bias") + ".dt_proj.bias"
        m = re.match(r"(?:model\.)?layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3)\.weight$", name)
        if m:
            proj = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}[m.group(3)]
            merged = name.replace(".block_sparse_moe.experts.", ".mlp.experts.") \
                         .replace(f".{m.group(3)}.weight", f".{proj}.weight")
            return super().modify_tensors(data_torch, merged, bid)
        m = re.match(r"(?:model\.)?(?:layers\.(\d+)\.)?(self_attention|mlp|output_attn)_res_(norm|proj)\.weight$", name)
        if m:
            layer, kind, part = m.group(1), m.group(2), m.group(3)
            key = f"{layer or ''}/{kind}"
            if key in self._res_parts and self._res_parts[key][0] != part:
                other = self._res_parts.pop(key)[1]
                fused = (other.float().flatten() * data_torch.float().flatten())
                if kind == "output_attn":
                    tn = gguf.MODEL_TENSOR.OUTPUT_RES_SCORE
                    bid_out = None
                else:
                    tn = gguf.MODEL_TENSOR.ATTN_RES_SCORE if kind == "self_attention" else gguf.MODEL_TENSOR.FFN_RES_SCORE
                    bid_out = int(layer)
                return [(self.format_tensor_name(tn, bid_out), fused)]
            self._res_parts[key] = (part, data_torch)
            return []
        return super().modify_tensors(data_torch, name, bid)

    def _safetensor_names(self):
        names = {}
        if not self.is_safetensors:
            return names
        from safetensors import safe_open
        for part in self.part_names:
            with safe_open(self.dir_model / part, framework="pt", device="cpu") as f:
                for name in f.keys():
                    names[name] = part
        return names

    def _write_mxfp4_experts(self, names):
        groups = {}
        pat = re.compile(r"(?:language_model\.)?(?:model\.)?layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3)\.(weight_packed|weight|weight_scale)$")
        for name in names:
            m = pat.match(name)
            if m:
                il, eid, proj, kind = m.groups()
                groups.setdefault((int(il), proj), {}).setdefault(int(eid), {})[kind] = name
        if not groups:
            return set()

        from contextlib import ExitStack
        from safetensors import safe_open
        skipped = set()
        tmap = {"w1": gguf.MODEL_TENSOR.FFN_GATE_EXP,
                "w2": gguf.MODEL_TENSOR.FFN_DOWN_EXP,
                "w3": gguf.MODEL_TENSOR.FFN_UP_EXP}
        with ExitStack() as stack:
            handles = {}

            def load(name):
                part = names[name]
                if part not in handles:
                    handles[part] = stack.enter_context(
                        safe_open(self.dir_model / part, framework="pt", device="cpu"))
                return handles[part].get_tensor(name)

            for (il, proj), experts in sorted(groups.items()):
                if not any("weight_scale" in d for d in experts.values()):
                    continue
                eids = sorted(experts)
                out = None
                for i, eid in enumerate(eids):
                    w = experts[eid].get("weight_packed") or experts[eid].get("weight")
                    s = experts[eid].get("weight_scale")
                    if w is None or s is None:
                        raise ValueError(f"Kimi-K3 MXFP4 expert {il}/{eid}/{proj} is incomplete")
                    row = repack_mxfp4_blocks(load(w), load(s)).numpy()
                    if out is None:
                        tmp = tempfile.NamedTemporaryFile(prefix="kimi-k3-mxfp4-", suffix=".raw",
                                                          dir=self.fname_out.parent, delete=False)
                        out = np.memmap(tmp.name, dtype=row.dtype, mode="w+", shape=(len(eids), *row.shape))
                        self._mxfp4_mmaps.append((out, tmp.name))
                    out[i] = row
                    skipped.update((w, s))
                out.flush()
                self.gguf_writer.add_tensor(self.format_tensor_name(tmap[proj], il), out,
                                            raw_dtype=gguf.GGMLQuantizationType.MXFP4)
        return skipped

    def get_tensors(self):
        skip = getattr(self, "_mxfp4_skip", set())
        for name, data in super().get_tensors():
            if name.startswith(("vision_tower.", "mm_projector.")):
                continue
            if name in skip:
                continue
            yield name.removeprefix("language_model."), data

    def prepare_tensors(self):
        names = self._safetensor_names()
        self._mxfp4_skip = self._write_mxfp4_experts(names)
        super().prepare_tensors()
        if self._res_parts:
            raise ValueError(f"Unpaired attention-residual tensors: {sorted(self._res_parts)}")


if __name__ == '__main__':
    main()
