# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# SPDX-FileCopyrightText: Copyright 2026 The Tangra Authors
#
# This file contains code copied from vLLM v0.26.0, vllm/model_executor/models/mixtral.py (MixtralModel), and follows the
# structure of afd-plugin 205bd770113a, afd_plugin/model_executor/models/qwen3_moe.py. Both are licensed under the Apache
# License, Version 2.0 (docs/licenses/). The header of the vLLM file reads:
#
#   SPDX-License-Identifier: Apache-2.0
#   SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
#   Adapted from
#   https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
#   Copyright 2023 The vLLM team.
#   Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
#   This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
#   and OPT implementations in this library. It has been modified from its
#   original forms to accommodate minor architectural differences compared
#   to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# The header of the afd-plugin file reads:
#
#   SPDX-License-Identifier: Apache-2.0
#   SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#
# Modified by the Tangra authors (2026): the copied MixtralModel builds AFD decoder layers whose MoE block is the
# plugin's RemoteFFNProxy on the attention role and the native MixtralMoE on the FFN role, and weight loading is
# filtered by AFD role (see the docstring below).

"""AFD port of Mixtral (MixtralForCausalLM) for the afd-plugin, without editing the plugin or vLLM.

Modelled on the plugin's Qwen3 MoE wrapper (afd_plugin/model_executor/models/qwen3_moe.py), which has the same
boundary: no shared experts, router gate on the FFN side (compute_gate_on_attention=false).
- Attention role: native self-attention, residual and RMSNorms; `block_sparse_moe` is the plugin's RemoteFFNProxy
  (send hidden states, DBO yield, receive the FFN output). The native MixtralDecoderLayer.forward is kept unchanged
  (vllm/model_executor/models/mixtral.py:268-289): it calls self.block_sparse_moe(hidden_states).
- FFN role: only the native MixtralMoE (router gate + FusedMoE experts); compute_ffn_output runs it.
- Weight loading filters the checkpoint stream by role (block_sparse_moe -> FFN; self_attn and norms -> attention;
  embeddings, final norm, lm_head -> both, as in the Qwen3 wrapper), then uses the native loader.
- Registration: sitecustomize.py adds "MixtralForCausalLM" -> "afd_mixtral:AFDMixtralForCausalLM" to the plugin's
  model table (afd_plugin._MODEL_REGISTRATIONS, read by register_afd() and model_utils), so the plugin rewrites the
  architecture to AFDMixtralForCausalLM and vLLM's registry imports this module lazily.
"""

from collections.abc import Iterable, Iterator
from itertools import islice

import torch
import torch.nn as nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.models import mixtral as native
from vllm.model_executor.models.utils import (AutoWeightsLoader, PPMissingLayer, extract_layer_index, make_empty_intermediate_tensors_factory,
                                              make_layers, maybe_prefix)
from vllm.sequence import IntermediateTensors

from afd_plugin.config import parse_afd_config
from afd_plugin.model_executor.models.deepseek_v2 import RemoteFFNProxy

_ATTENTION_ROLE = frozenset(("attention",))
_FFN_ROLE = frozenset(("ffn",))
_BOTH_ROLES = frozenset(("attention", "ffn"))


def _weight_roles(name: str) -> frozenset[str]:
    parts = name.split(".")
    for i, part in enumerate(parts[:-2]):
        if part == "layers":
            try:
                int(parts[i + 1])
            except ValueError:
                continue
            stage = parts[i + 2]
            if stage == "block_sparse_moe":
                return _FFN_ROLE
            if stage in ("self_attn", "input_layernorm", "post_attention_layernorm"):
                return _ATTENTION_ROLE
            return _BOTH_ROLES
    return _BOTH_ROLES


def _iter_role_weights(weights: Iterable[tuple[str, torch.Tensor]], role: str) -> Iterator[tuple[str, torch.Tensor]]:
    for name, w in weights:
        if role in _weight_roles(name):
            yield name, w


def _validate(vllm_config: VllmConfig, afd_config) -> None:
    pc = vllm_config.parallel_config
    if afd_config.compute_gate_on_attention:
        raise RuntimeError("AFD Mixtral requires compute_gate_on_attention=false")
    if pc.use_sequence_parallel_moe:
        raise RuntimeError("AFD Mixtral does not support sequence-parallel MoE")
    if pc.enable_eplb:
        raise RuntimeError("AFD Mixtral does not support EPLB")
    if pc.pipeline_parallel_size != 1:
        raise RuntimeError("AFD Mixtral does not support pipeline parallelism")


class AFDMixtralDecoderLayer(native.MixtralDecoderLayer):
    """MixtralDecoderLayer constructing only the active role's modules; forward is the native one."""

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        afd_config = parse_afd_config(vllm_config, validate=False)
        self.afd_role = afd_config.role
        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        self.layer_idx = extract_layer_index(prefix)
        if self.afd_role == "attention":
            self.self_attn = native.MixtralAttention(
                config=config,
                hidden_size=self.hidden_size,
                num_heads=config.num_attention_heads,
                max_position=config.max_position_embeddings,
                num_kv_heads=config.num_key_value_heads,
                cache_config=vllm_config.cache_config,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.self_attn",
            )
            self.block_sparse_moe = RemoteFFNProxy(layer_idx=self.layer_idx)
            self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.self_attn = PPMissingLayer()
            self.block_sparse_moe = native.MixtralMoE(
                num_experts=config.num_local_experts,
                top_k=config.num_experts_per_tok,
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.block_sparse_moe",
                enable_eplb=False,
            )
            self.input_layernorm = PPMissingLayer()
            self.post_attention_layernorm = PPMissingLayer()

    def compute_ffn_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.afd_role != "ffn":
            raise RuntimeError("Mixtral FFN compute requires the AFD FFN role")
        return self.block_sparse_moe(hidden_states)


@support_torch_compile
class AFDMixtralModel(nn.Module):
    """Copy of native MixtralModel (mixtral.py:292-373) with role-aware decoder layers (it has no layer-type hook)."""

    hf_to_vllm_mapper = native.MixtralModel.hf_to_vllm_mapper

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.vocab_size = config.vocab_size
        self.org_vocab_size = config.vocab_size
        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, config.hidden_size)
        self.enable_eplb = False
        self.num_redundant_experts = 0
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: AFDMixtralDecoderLayer(vllm_config, prefix=prefix),
            prefix=f"{prefix}.layers",
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    # Annotations are required: support_torch_compile infers dynamic dims from them.
    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            residual = None
        else:
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, residual = layer(positions, hidden_states, residual)
        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states, "residual": residual})
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def compute_ffn_output(self, hidden_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self.layers[layer_idx].compute_ffn_output(hidden_states)

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(range(self.start_layer, self.end_layer))     # every Mixtral layer is MoE


class AFDMixtralForCausalLM(native.MixtralForCausalLM):
    """MixtralForCausalLM (mixtral.py:376-489) building AFDMixtralModel; MoE metadata as the plugin's Qwen3 wrapper."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.afd_config = parse_afd_config(vllm_config, validate=False)
        self.afd_role = self.afd_config.role
        _validate(vllm_config, self.afd_config)
        config = vllm_config.model_config.hf_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.model = AFDMixtralModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, quant_config=self.quant_config,
                                             prefix=maybe_prefix(prefix, "lm_head"))
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

        self.moe_layers = [layer.block_sparse_moe.experts for layer in self.model.layers
                           if isinstance(getattr(layer, "block_sparse_moe", None), native.MixtralMoE)]
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.num_shared_experts = 0
        if self.moe_layers:
            ex = next(layer.block_sparse_moe for layer in self.model.layers
                      if isinstance(getattr(layer, "block_sparse_moe", None), native.MixtralMoE))
            self.num_logical_experts = ex.n_logical_experts
            self.num_physical_experts = ex.n_physical_experts
            self.num_local_physical_experts = ex.n_local_physical_experts
            self.num_routed_experts = ex.n_routed_experts
            self.num_redundant_experts = ex.n_redundant_experts
        elif self.afd_role == "attention":        # attention owns no experts but keeps native metadata
            self.num_logical_experts = config.num_local_experts
            self.num_physical_experts = config.num_local_experts
            self.num_local_physical_experts = 0
            self.num_routed_experts = config.num_local_experts
            self.num_redundant_experts = 0
        else:
            raise RuntimeError("AFD Mixtral FFN role built no MixtralMoE layer")

    def compute_ffn_output(self, hidden_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return self.model.compute_ffn_output(hidden_states, layer_idx)

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return self.model.get_experts_layer_indices()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(_iter_role_weights(weights, self.afd_role))

