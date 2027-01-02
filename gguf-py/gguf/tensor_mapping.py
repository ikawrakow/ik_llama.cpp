from __future__ import annotations

from typing import Sequence

from .constants import MODEL_ARCH, MODEL_TENSOR, MODEL_TENSORS, TENSOR_NAMES


class TensorNameMap:
    mappings_cfg: dict[MODEL_TENSOR, tuple[str, ...]] = {
        # Token embeddings
        MODEL_TENSOR.TOKEN_EMBD: (
            "backbone.embeddings",                       # dory
            "gpt_neox.embed_in",                         # gptneox
            "transformer.wte",                           # gpt2 gpt-j mpt refact qwen dbrx jais
            "transformer.word_embeddings",               # falcon
            "word_embeddings",                           # bloom
            "model.embed_tokens",                        # llama-hf
            "tok_embeddings",                            # llama-pth
            "embeddings.word_embeddings",                # bert nomic-bert
            "language_model.embedding.word_embeddings",  # persimmon
            "wte",                                       # gpt2
            "transformer.embd.wte",                      # phi2
            "model.tok_embeddings",                      # internlm2
            "model.embedding",                           # mamba-qbert
            "backbone.embedding",                        # mamba
            "backbone.embeddings",                       # mamba-hf
            "transformer.in_out_embed",                  # Grok
            "model.layers.{bid}.pre_attn_norm",          # grok-2
            "embedding.word_embeddings",                 # chatglm
            "transformer.token_embeddings",              # openelm
            "model.word_embeddings",                     # bailingmoe
            "shared",                                    # t5
        ),

        # Token type embeddings
        MODEL_TENSOR.TOKEN_TYPES: (
            "embeddings.token_type_embeddings",  # bert nomic-bert
        ),

        # Normalization of token embeddings
        MODEL_TENSOR.TOKEN_EMBD_NORM: (
            "word_embeddings_layernorm",  # bloom
            "embeddings.LayerNorm",       # bert
            "emb_ln",                     # nomic-bert
            "transformer.norm",           # openelm
            "model.embedding_norm",       # lfm2
        ),

        # Position embeddings
        MODEL_TENSOR.POS_EMBD: (
            "transformer.wpe",                 # gpt2
            "embeddings.position_embeddings",  # bert
            "wpe",                             # gpt2
        ),

        # Output
        MODEL_TENSOR.OUTPUT: (
            "lm_head",                                   # dory
            "embed_out",                 # gptneox
            "lm_head",                   # gpt2 mpt falcon llama-hf baichuan qwen mamba dbrx jais
            "output",                    # llama-pth bloom internlm2
            "word_embeddings_for_head",  # persimmon
            "lm_head.linear",            # phi2
            "output_layer",              # chatglm
        ),

        # Output norm
        MODEL_TENSOR.OUTPUT_NORM: (
            "model.embedding_norm",                       # lfm3
            "gpt_neox.final_layer_norm",               # gptneox
            "transformer.ln_f",                        # gpt2 gpt-j falcon jais
            "model.norm",                              # llama-hf baichuan internlm2
            "norm",                                    # llama-pth
            "transformer.norm_f",                      # mpt dbrx
            "ln_f",                                    # refact bloom qwen gpt2
            "language_model.encoder.final_layernorm",  # persimmon
            "model.final_layernorm",                   # persimmon
            "lm_head.ln",                              # phi2
            "model.norm_f",                            # mamba-qbert
            "backbone.norm_f",                         # mamba
            "transformer.rms_norm",                    # Grok
            "encoder.final_layernorm",                 # chatglm
            "transformer.norm",                        # openelm
        ),

        # Rope frequencies
        MODEL_TENSOR.ROPE_FREQS: (
            "rope.freqs",  # llama-pth
            "rotary_pos_emb.inv_freq",  # chatglm
        ),

        MODEL_TENSOR.ROPE_FACTORS_LONG: (),
        MODEL_TENSOR.ROPE_FACTORS_SHORT: (),

        # openPangu-2.0 global mHC stream-merge module (non-block)
        MODEL_TENSOR.MHC_MERGE_PHI: (
            "model.merge_mhc_module.phi",
        ),
        MODEL_TENSOR.MHC_MERGE_ALPHA: (
            "model.merge_mhc_module.branch_alpha_pre",
        ),
        MODEL_TENSOR.MHC_MERGE_BETA: (
            "model.merge_mhc_module.branch_beta_pre",
        ),
        MODEL_TENSOR.MHC_MERGE_GAMMA: (
            "model.merge_mhc_module.norm_gamma",
        ),
        MODEL_TENSOR.DFLASH_SELECTOR_PREV: (
            "model.candidate_selector.predecessor_codebook",
        ),
        MODEL_TENSOR.DFLASH_SELECTOR_NEXT: (
            "model.candidate_selector.successor_codebook",
        ),
        MODEL_TENSOR.DFLASH_SELECTOR_HIDDEN: (
            "model.candidate_selector.hidden_projection",
        ),
    }

    block_mappings_cfg: dict[MODEL_TENSOR, tuple[str, ...]] = {
        MODEL_TENSOR.SSM_ALPHA: ('model.layers.{bid}.linear_attn.in_proj_a', 'layers.{bid}.linear_attn.in_proj_a'),

        # Attention norm
        MODEL_TENSOR.ATTN_NORM: (
            "gpt_neox.layers.{bid}.input_layernorm",                # gptneox
            "transformer.h.{bid}.ln_1",                             # gpt2 gpt-j refact qwen jais
            "transformer.blocks.{bid}.norm_1",                      # mpt
            "transformer.h.{bid}.input_layernorm",                  # falcon7b
            "h.{bid}.input_layernorm",                              # bloom
            "transformer.h.{bid}.ln_mlp",                           # falcon40b
            "model.layers.{bid}.input_layernorm",                   # llama-hf
            "layers.{bid}.attention_norm",                          # llama-pth
            "language_model.encoder.layers.{bid}.input_layernorm",  # persimmon
            "model.layers.{bid}.ln1",                               # yi
            "h.{bid}.ln_1",                                         # gpt2
            "transformer.h.{bid}.ln",                               # phi2
            "model.layers.layers.{bid}.norm",                       # plamo
            "model.layers.{bid}.attention_norm",                    # internlm2
            "model.layers.{bid}.norm",                              # mamba-qbert
            "backbone.layers.{bid}.norm",                           # mamba
            "transformer.decoder_layer.{bid}.rms_norm",             # Grok
            "transformer.blocks.{bid}.norm_attn_norm.norm_1",       # dbrx
            "encoder.layers.{bid}.input_layernorm",                 # chatglm
            "transformer.layers.{bid}.attn_norm",                   # openelm
            "model.layers.{bid}.operator_norm",                    # lfm2
        ),

        # Attention norm 2
        MODEL_TENSOR.ATTN_NORM_2: (
            "transformer.h.{bid}.ln_attn",  # falcon40b
            "encoder.layer.{bid}.layer_norm_1",             # jina-v2-code
        ),

        # Attention query-key-value
        MODEL_TENSOR.ATTN_QKV: (
            "gpt_neox.layers.{bid}.attention.query_key_value",                     # gptneox
            "transformer.h.{bid}.attn.c_attn",                                     # gpt2 qwen jais
            "transformer.blocks.{bid}.attn.Wqkv",                                  # mpt
            "transformer.blocks.{bid}.norm_attn_norm.attn.Wqkv",                   # dbrx
            "transformer.h.{bid}.self_attention.query_key_value",                  # falcon
            "h.{bid}.self_attention.query_key_value",                              # bloom
            "language_model.encoder.layers.{bid}.self_attention.query_key_value",  # persimmon
            "model.layers.{bid}.self_attn.query_key_value",                        # persimmon
            "model.layers.{bid}.attention.query_key_value",                        # bailingmoe2
            "h.{bid}.attn.c_attn",                                                 # gpt2
            "transformer.h.{bid}.mixer.Wqkv",                                      # phi2
            "encoder.layers.{bid}.attn.Wqkv",                                      # nomic-bert
            "model.layers.{bid}.self_attn.qkv_proj",                               # phi3
            "encoder.layers.{bid}.self_attention.query_key_value",                 # chatglm
            "transformer.layers.{bid}.attn.qkv_proj",                              # openelm
            "layers.{bid}.attention.wqkv",
            "model.layers.{bid}.self_attn.q_k_v_proj",                             # spark2_5
            'model.layers.{bid}.linear_attn.in_proj_qkv',
            'layers.{bid}.linear_attn.in_proj_qkv',
        ),

        # Attention query
        MODEL_TENSOR.ATTN_Q: (
            "backbone.layers.{bid}.mixer.q_proj",        # dory
            "model.layers.{bid}.self_attn.q_proj",                       # llama-hf
            "layers.{bid}.attention.wq",                                 # llama-pth
            "encoder.layer.{bid}.attention.self.query",                  # bert
            "transformer.h.{bid}.attn.q_proj",                           # gpt-j
            "model.layers.layers.{bid}.self_attn.q_proj",                # plamo
            "model.layers.{bid}.attention.wq",                           # internlm2
            "transformer.decoder_layer.{bid}.multi_head_attention.query",# Grok
        ),

        # Attention key
        MODEL_TENSOR.ATTN_K: (
            "backbone.layers.{bid}.mixer.k_proj",        # dory
            "model.layers.{bid}.self_attn.k_proj",                     # llama-hf
            "layers.{bid}.attention.wk",                               # llama-pth
            "encoder.layer.{bid}.attention.self.key",                  # bert
            "transformer.h.{bid}.attn.k_proj",                         # gpt-j
            "transformer.h.{bid}.attn.k",                              # refact
            "model.layers.layers.{bid}.self_attn.k_proj",              # plamo
            "model.layers.{bid}.attention.wk",                         # internlm2
            "transformer.decoder_layer.{bid}.multi_head_attention.key",# Grok
        ),

        # Attention value
        MODEL_TENSOR.ATTN_V: (
            "backbone.layers.{bid}.mixer.v_proj",        # dory
            "model.layers.{bid}.self_attn.v_proj",                       # llama-hf
            "layers.{bid}.attention.wv",                                 # llama-pth
            "encoder.layer.{bid}.attention.self.value",                  # bert
            "transformer.h.{bid}.attn.v_proj",                           # gpt-j
            "transformer.h.{bid}.attn.v",                                # refact
            "model.layers.layers.{bid}.self_attn.v_proj",                # plamo
            "model.layers.{bid}.attention.wv",                           # internlm2
            "transformer.decoder_layer.{bid}.multi_head_attention.value" # Grok
        ),

        # Attention output
        MODEL_TENSOR.ATTN_OUT: (
            "backbone.layers.{bid}.mixer.o_proj",        # dory
            "gpt_neox.layers.{bid}.attention.dense",                        # gptneox
            "transformer.h.{bid}.attn.c_proj",                              # gpt2 refact qwen jais
            "transformer.blocks.{bid}.attn.out_proj",                       # mpt
            "transformer.h.{bid}.self_attention.dense",                     # falcon
            "h.{bid}.self_attention.dense",                                 # bloom
            "model.layers.{bid}.self_attn.o_proj",                          # llama-hf nemotron olmoe olmo2
            "model.layers.{bid}.self_attn.out_proj",                         # lfm2
            "model.layers.{bid}.self_attn.linear_attn",                     # deci
            "layers.{bid}.attention.wo",                                    # llama-pth
            "encoder.layer.{bid}.attention.output.dense",                   # bert
            "transformer.h.{bid}.attn.out_proj",                            # gpt-j
            "language_model.encoder.layers.{bid}.self_attention.dense",     # persimmon
            "model.layers.{bid}.self_attn.dense",                           # persimmon
            "model.layers.{bid}.attention.dense",                           # bailingmoe2
            "h.{bid}.attn.c_proj",                                          # gpt2
            "transformer.h.{bid}.mixer.out_proj",                           # phi2
            "model.layers.layers.{bid}.self_attn.o_proj",                   # plamo
            "model.layers.{bid}.attention.wo",                              # internlm2
            "encoder.layers.{bid}.attn.out_proj",                           # nomic-bert
            "transformer.decoder_layer.{bid}.multi_head_attention.linear",  # Grok
            "transformer.blocks.{bid}.norm_attn_norm.attn.out_proj",        # dbrx
            "encoder.layers.{bid}.self_attention.dense",                    # chatglm
            "transformer.layers.{bid}.attn.out_proj",                       # openelm
        ),

        # Attention output norm
        MODEL_TENSOR.ATTN_OUT_NORM: (
            "encoder.layer.{bid}.attention.output.LayerNorm",  # bert
            "encoder.layers.{bid}.norm1",                      # nomic-bert
            "transformer.decoder_layer.{bid}.rms_norm_1",      # Grok
            "model.layers.{bid}.post_attn_norm",               # grok-2
            "transformer.blocks.{bid}.norm_attn_norm.norm_2",  # dbrx
        ),

        MODEL_TENSOR.ATTN_POST_NORM: (
            "model.layers.{bid}.post_operator_norm",      # lfm3
            "model.layers.{bid}.post_attention_layernorm",     # gemma2
        ),

        MODEL_TENSOR.ATTN_GATE: (
            "backbone.layers.{bid}.mixer.g_proj",        # dory
            "model.layers.{bid}.self_attn.gate_proj",     # lfm3
            "model.layers.{bid}.self_attn.g_proj",              # laguna
            'model.layers.{bid}.linear_attn.in_proj_z',
            'layers.{bid}.linear_attn.in_proj_z',
        ),

        MODEL_TENSOR.HC_ATTN_FN: ("model.layers.{bid}.mhc_attn",),
        MODEL_TENSOR.HC_FFN_FN:  ("model.layers.{bid}.mhc_ffn",),

        MODEL_TENSOR.LOOP_COND_UP:      ("model.loop_conditioner.mlp.0",),
        MODEL_TENSOR.LOOP_COND_DOWN:    ("model.loop_conditioner.mlp.2",),
        MODEL_TENSOR.LOOP_ENTRY_NORM:   ("model.loop_seam.entry_norm",),
        MODEL_TENSOR.LOOP_ENTRY_GAMMA:  ("model.loop_seam.entry_gamma",),
        MODEL_TENSOR.LOOP_ENTRY_BETA:   ("model.loop_seam.entry_beta",),
        MODEL_TENSOR.LOOP_INPUT_MIX:    ("model.loop_seam.input_mix",),
        MODEL_TENSOR.LOOP_EXIT_GATE:    ("model.loop_seam.exit_gate",),
        MODEL_TENSOR.STATE_UPDATE:      ("model.state_update.proj",),
        MODEL_TENSOR.STATE_ALPHA:       ("model.state_update.base_alpha_raw",),
        MODEL_TENSOR.LOOP_GAMMA:        ("model.layers.{bid}.loop_conditioning.gamma_head",),
        MODEL_TENSOR.LOOP_BETA:         ("model.layers.{bid}.loop_conditioning.beta_head",),
        MODEL_TENSOR.LOOP_GATE:         ("model.layers.{bid}.loop_conditioning.gate_head",),
        MODEL_TENSOR.LOOP_ADAPTER_GATE: ("model.layers.{bid}.loop_conditioning.adapter_gate",),
        MODEL_TENSOR.LOOP_ADAPTER_DOWN: ("model.layers.{bid}.loop_conditioning.down_proj",),
        MODEL_TENSOR.LOOP_ADAPTER_UP:   ("model.layers.{bid}.loop_conditioning.up_proj",),

        # Dory (looped nGPT): raw learned per-channel scales and residual rates
        MODEL_TENSOR.OUTPUT_SCALE:    ("lm_head.logit_scale",),
        MODEL_TENSOR.ATTN_QK_SCALE:   ("backbone.layers.{bid}.mixer.sqk",),
        MODEL_TENSOR.ATTN_GATE_SCALE: ("backbone.layers.{bid}.mixer.s_gate",),
        MODEL_TENSOR.FFN_GATE_SCALE:  ("backbone.layers.{bid}.mixer.suv_gate",),
        MODEL_TENSOR.FFN_UP_SCALE:    ("backbone.layers.{bid}.mixer.suv_up",),
        MODEL_TENSOR.RESIDUAL_ALPHA: (
            "backbone.layers.{bid}.attn_alpha",
            "backbone.layers.{bid}.mlp_alpha",
        ),

        # Rotary embeddings
        MODEL_TENSOR.ATTN_ROT_EMBD: (
            "model.layers.{bid}.self_attn.rotary_emb.inv_freq",        # llama-hf
            "layers.{bid}.attention.inner_attention.rope.freqs",       # llama-pth
            "model.layers.layers.{bid}.self_attn.rotary_emb.inv_freq", # plamo
            "transformer.h.{bid}.attn.rotary_emb.inv_freq",            # codeshell
        ),

        # Feed-forward norm
        MODEL_TENSOR.FFN_NORM: (
            "gpt_neox.layers.{bid}.post_attention_layernorm",                # gptneox
            "transformer.h.{bid}.ln_2",                                      # gpt2 refact qwen jais
            "h.{bid}.post_attention_layernorm",                              # bloom
            "transformer.blocks.{bid}.norm_2",                               # mpt
            "model.layers.{bid}.post_attention_layernorm",                   # llama-hf
            "layers.{bid}.ffn_norm",                                         # llama-pth
            "language_model.encoder.layers.{bid}.post_attention_layernorm",  # persimmon
            "model.layers.{bid}.ln2",                                        # yi
            "h.{bid}.ln_2",                                                  # gpt2
            "model.layers.{bid}.ffn_norm",                                   # internlm2
            "transformer.decoder_layer.{bid}.rms_norm_2",                    # Grok
            "model.layers.{bid}.pre_moe_norm",                               # grok-2
            "encoder.layers.{bid}.post_attention_layernorm",                 # chatglm
            "transformer.layers.{bid}.ffn_norm",                             # openelm
        ),

        # Post feed-forward norm
        MODEL_TENSOR.FFN_PRE_NORM: (
            "model.layers.{bid}.pre_feedforward_layernorm", # gemma2
        ),

        MODEL_TENSOR.FFN_PRE_NORM_2: (
            "model.layers.{bid}.pre_feedforward_layernorm_2", # gemma4
        ),

        # Post feed-forward norm
        MODEL_TENSOR.FFN_POST_NORM: (
            "model.layers.{bid}.post_ffn_norm",           # lfm3
            "model.layers.{bid}.post_feedforward_layernorm", # gemma2
            "model.layers.{bid}.post_moe_norm",              # grok-2
        ),

        MODEL_TENSOR.FFN_POST_NORM_1: (
            "model.layers.{bid}.post_feedforward_layernorm_1", # gemma4
        ),

        MODEL_TENSOR.FFN_POST_NORM_2: (
            "model.layers.{bid}.post_feedforward_layernorm_2", # gemma4
        ),

        MODEL_TENSOR.FFN_GATE_INP: (
            "layers.{bid}.feed_forward.gate",             # mixtral
            "model.layers.{bid}.block_sparse_moe.gate",   # mixtral
            "model.layers.{bid}.mlp.gate",                # qwen2moe
            "transformer.decoder_layer.{bid}.router",     # Grok
            "transformer.blocks.{bid}.ffn.router.layer",  # dbrx
            "model.layers.{bid}.feed_forward.gate",       # lfm2moe
        ),

        MODEL_TENSOR.FFN_GATE_INP_SHEXP: (
            "model.layers.{bid}.mlp.shared_expert_gate", # qwen2moe
        ),

        MODEL_TENSOR.FFN_EXP_PROBS_B: (
            "model.layers.{bid}.mlp.gate.e_score_correction",           # deepseek-v3 dots1
            "model.layers.{bid}.mlp.gate.e_score_correction_bias",      # minicpm5-moe
            "model.layers.{bid}.mlp.moe_statics.e_score_correction",    # ernie4.5-moe
            "model.layers.{bid}.mlp.gate.expert_bias",                  # bailingmoe2
            "model.layers.{bid}.mlp.expert_bias",                       # hy_v3
            "model.layers.{bid}.block_sparse_moe.e_score_correction",   # minimax-m2
            "model.layers.{bid}.block_sparse_moe.gate.e_score_correction", # kimi-k3
            "model.layers.{bid}.mlp.experts.e_score_correction_bias",   # laguna
            "model.layers.{bid}.mlp.experts.e_score_correction",        # laguna
            "model.layers.{bid}.feed_forward.expert_bias",              # lfm2moe
        ),

        # Feed-forward up
        MODEL_TENSOR.FFN_UP: (
            "backbone.layers.{bid}.mixer.up_proj",       # dory
            "gpt_neox.layers.{bid}.mlp.dense_h_to_4h",                # gptneox
            "transformer.h.{bid}.mlp.c_fc",                           # gpt2 jais
            "transformer.blocks.{bid}.ffn.up_proj",                   # mpt
            "transformer.h.{bid}.mlp.dense_h_to_4h",                  # falcon
            "h.{bid}.mlp.dense_h_to_4h",                              # bloom
            "model.layers.{bid}.mlp.up_proj",                         # llama-hf refact
            "layers.{bid}.feed_forward.w3",                           # llama-pth
            "encoder.layer.{bid}.intermediate.dense",                 # bert
            "transformer.h.{bid}.mlp.fc_in",                          # gpt-j
            "transformer.h.{bid}.mlp.linear_3",                       # refact
            "language_model.encoder.layers.{bid}.mlp.dense_h_to_4h",  # persimmon
            "model.layers.{bid}.mlp.dense_h_to_4h",                   # persimmon
            "transformer.h.{bid}.mlp.w1",                             # qwen
            "h.{bid}.mlp.c_fc",                                       # gpt2
            "transformer.h.{bid}.mlp.fc1",                            # phi2
            "model.layers.{bid}.mlp.fc1",                             # phi2
            "model.layers.{bid}.mlp.gate_up_proj",                    # phi3
            "model.layers.layers.{bid}.mlp.up_proj",                  # plamo
            "model.layers.{bid}.feed_forward.w3",                     # internlm2
            "encoder.layers.{bid}.mlp.fc11",                          # nomic-bert
            "model.layers.{bid}.mlp.c_fc",                            # starcoder2
            "encoder.layer.{bid}.mlp.gated_layers_v",                 # jina-bert-v2
            "model.layers.{bid}.residual_mlp.w3",                     # arctic
            "encoder.layers.{bid}.mlp.dense_h_to_4h",                 # chatglm
        ),

        MODEL_TENSOR.FFN_UP_EXP: (
            "layers.{bid}.feed_forward.experts.w3",          # mixtral (merged)
            "transformer.decoder_layer.{bid}.moe.linear_v",  # Grok (merged)
            "transformer.blocks.{bid}.ffn.experts.mlp.v1",   # dbrx
            "model.layers.{bid}.mlp.experts.up_proj",        # qwen2moe (merged)
            "model.layers.{bid}.block_sparse_moe.experts.w3", # minimax-m2/m3 (merged)
        ),

        MODEL_TENSOR.FFN_GATE_UP_EXP: (
            "model.layers.{bid}.mlp.experts.gate_up_proj", # gemma4
            "model.layers.{bid}.experts.gate_up_proj",     # gemma4
            "model.layers.{bid}.feed_forward.experts.gate_up_proj",  # lfm2moe (fused experts)
        ),

        MODEL_TENSOR.FFN_UP_SHEXP: (
            "model.layers.{bid}.block_sparse_moe.shared_experts.up_proj",
            "model.layers.{bid}.mlp.shared_expert.up_proj",  # qwen2moe
            "model.layers.{bid}.mlp.shared_experts.up_proj", # deepseek2
            "model.layers.{bid}.mlp.shared_mlp.up_proj",     # hy_v3
        ),

        MODEL_TENSOR.FFN_EFFORT_STEER: (
            "model.layers.{bid}.moe.reasoning_effort_steering",  # raon1
        ),

        MODEL_TENSOR.FFN_ROUTED_DOWN: (
            "model.layers.{bid}.block_sparse_moe.routed_expert_down_proj",  # kimi-k3
            "model.layers.{bid}.mlp.routed_expert_down_proj",
        ),

        MODEL_TENSOR.FFN_ROUTED_UP: (
            "model.layers.{bid}.block_sparse_moe.routed_expert_up_proj",  # kimi-k3
            "model.layers.{bid}.mlp.routed_expert_up_proj",
        ),

        MODEL_TENSOR.FFN_ROUTED_NORM: (
            "model.layers.{bid}.block_sparse_moe.routed_expert_norm",  # kimi-k3
            "model.layers.{bid}.mlp.routed_expert_norm",
        ),

        # AWQ-activation gate
        MODEL_TENSOR.FFN_ACT: (
            "transformer.blocks.{bid}.ffn.act",  # mpt
        ),

        # Feed-forward gate
        MODEL_TENSOR.FFN_GATE: (
            "backbone.layers.{bid}.mixer.gate_proj",     # dory
            "model.layers.{bid}.mlp.gate_proj",           # llama-hf refact
            "layers.{bid}.feed_forward.w1",               # llama-pth
            "transformer.h.{bid}.mlp.w2",                 # qwen
            "transformer.h.{bid}.mlp.c_fc2",              # jais
            "model.layers.layers.{bid}.mlp.gate_proj",    # plamo
            "model.layers.{bid}.feed_forward.w1",         # internlm2
            "encoder.layers.{bid}.mlp.fc12",              # nomic-bert
            "encoder.layer.{bid}.mlp.gated_layers_w",     # jina-bert-v2
            "transformer.h.{bid}.mlp.linear_1",           # refact
            "model.layers.{bid}.residual_mlp.w1",         # arctic
        ),

        MODEL_TENSOR.FFN_GATE_EXP: (
            "layers.{bid}.feed_forward.experts.w1",         # mixtral (merged)
            "transformer.decoder_layer.{bid}.moe.linear",   # Grok (merged)
            "transformer.blocks.{bid}.ffn.experts.mlp.w1",  # dbrx
            "model.layers.{bid}.mlp.experts.gate_proj",     # qwen2moe (merged)
            "model.layers.{bid}.block_sparse_moe.experts.w1", # minimax-m2/m3 (merged)
        ),

        MODEL_TENSOR.FFN_GATE_SHEXP: (
            "model.layers.{bid}.block_sparse_moe.shared_experts.gate_proj",
            "model.layers.{bid}.mlp.shared_expert.gate_proj",  # qwen2moe
            "model.layers.{bid}.mlp.shared_experts.gate_proj", # deepseek2
            "model.layers.{bid}.mlp.shared_mlp.gate_proj",     # hy_v3
        ),

        # Feed-forward down
        MODEL_TENSOR.FFN_DOWN: (
            "backbone.layers.{bid}.mixer.down_proj",     # dory
            "gpt_neox.layers.{bid}.mlp.dense_4h_to_h",                # gptneox
            "transformer.h.{bid}.mlp.c_proj",                         # gpt2 refact qwen jais
            "transformer.blocks.{bid}.ffn.down_proj",                 # mpt
            "transformer.h.{bid}.mlp.dense_4h_to_h",                  # falcon
            "h.{bid}.mlp.dense_4h_to_h",                              # bloom
            "model.layers.{bid}.mlp.down_proj",                       # llama-hf
            "layers.{bid}.feed_forward.w2",                           # llama-pth
            "encoder.layer.{bid}.output.dense",                       # bert
            "transformer.h.{bid}.mlp.fc_out",                         # gpt-j
            "language_model.encoder.layers.{bid}.mlp.dense_4h_to_h",  # persimmon
            "model.layers.{bid}.mlp.dense_4h_to_h",                   # persimmon
            "h.{bid}.mlp.c_proj",                                     # gpt2
            "transformer.h.{bid}.mlp.fc2",                            # phi2
            "model.layers.{bid}.mlp.fc2",                             # phi2
            "model.layers.layers.{bid}.mlp.down_proj",                # plamo
            "model.layers.{bid}.feed_forward.w2",                     # internlm2
            "encoder.layers.{bid}.mlp.fc2",                           # nomic-bert
            "model.layers.{bid}.mlp.c_proj",                          # starcoder2
            "encoder.layer.{bid}.mlp.wo",                             # jina-bert-v2
            "transformer.layers.{bid}.ffn.proj_2",                    # openelm
            "model.layers.{bid}.residual_mlp.w2",                     # arctic
            "encoder.layer.{bid}.mlp.down_layer",                     # jina-bert-v2
            "encoder.layers.{bid}.mlp.dense_4h_to_h",                 # chatglm
        ),

        MODEL_TENSOR.FFN_DOWN_EXP: (
            "layers.{bid}.feed_forward.experts.w2",          # mixtral (merged)
            "transformer.decoder_layer.{bid}.moe.linear_1",  # Grok (merged)
            "transformer.blocks.{bid}.ffn.experts.mlp.w2",   # dbrx
            "model.layers.{bid}.mlp.experts.down_proj",      # qwen2moe (merged)
            "model.layers.{bid}.feed_forward.experts.down_proj",  # lfm2moe (fused experts)
            "model.layers.{bid}.block_sparse_moe.experts.w2", # minimax-m2/m3 (merged)
        ),

        MODEL_TENSOR.FFN_DOWN_SHEXP: (
            "model.layers.{bid}.block_sparse_moe.shared_experts.down_proj",
            "model.layers.{bid}.mlp.shared_expert.down_proj",  # qwen2moe
            "model.layers.{bid}.mlp.shared_experts.down_proj", # deepseek2
            "model.layers.{bid}.mlp.shared_mlp.down_proj",     # hy_v3
        ),

        MODEL_TENSOR.ATTN_Q_NORM: (
            "language_model.encoder.layers.{bid}.self_attention.q_layernorm",
            "model.layers.{bid}.self_attn.q_layernorm",                       # persimmon
            "model.layers.{bid}.self_attn.q_norm",                            # cohere
            "transformer.blocks.{bid}.attn.q_ln",                             # sea-lion
            "encoder.layer.{bid}.attention.self.layer_norm_q",                # jina-bert-v2
            "transformer.layers.{bid}.attn.q_norm",                           # openelm
            "model.layers.{bid}.attention.query_layernorm",                   # bailingmoe2
            "model.layers.{bid}.self_attn.q_norm",                   # lfm2
        ),

        MODEL_TENSOR.ATTN_K_NORM: (
            "language_model.encoder.layers.{bid}.self_attention.k_layernorm",
            "model.layers.{bid}.self_attn.k_layernorm",                       # persimmon
            "model.layers.{bid}.self_attn.k_norm",                            # cohere
            "transformer.blocks.{bid}.attn.k_ln",                             # sea-lion
            "encoder.layer.{bid}.attention.self.layer_norm_k",                # jina-bert-v2
            "transformer.layers.{bid}.attn.k_norm",                           # openelm
            "model.layers.{bid}.attention.key_layernorm",                     # bailingmoe2
            "model.layers.{bid}.self_attn.k_norm",                   # lfm2
        ),

        MODEL_TENSOR.ATTN_SINKS: (
            "model.layers.{bid}.self_attn.attention_sink_bias",                # MiMo DFlash
            "model.layers.{bid}.self_attn.softmax_offset",                     # flint
        ),

        MODEL_TENSOR.DFLASH_ATTN_CONV_BASE: (
            "model.layers.{bid}.attention_conv.base_kernel",
        ),
        MODEL_TENSOR.DFLASH_ATTN_CONV_PROJ: (
            "model.layers.{bid}.attention_conv.kernel_projection",
        ),
        MODEL_TENSOR.DFLASH_FFN_CONV_BASE: (
            "model.layers.{bid}.mlp_conv.base_kernel",
        ),
        MODEL_TENSOR.DFLASH_FFN_CONV_PROJ: (
            "model.layers.{bid}.mlp_conv.kernel_projection",
        ),

        MODEL_TENSOR.ROPE_FREQS: (
            "language_model.encoder.layers.{bid}.self_attention.rotary_emb.inv_freq",  # persimmon
        ),

        MODEL_TENSOR.LAYER_OUT_NORM: (
            "encoder.layer.{bid}.output.LayerNorm",         # bert
            "encoder.layers.{bid}.norm2",                   # nomic-bert
            "transformer.decoder_layer.{bid}.rms_norm_3",   # Grok
            "encoder.layer.{bid}.mlp.layernorm",            # jina-bert-v2
            "encoder.layer.{bid}.layer_norm_2"              # jina-v2-code
            "model.layers.{bid}.final_layernorm",           # bailingmoe2
        ),

        MODEL_TENSOR.LAYER_OUT_SCALE: (
            "model.layers.{bid}.layer_scalar", # gemma4
        ),

        MODEL_TENSOR.PER_LAYER_TOKEN_EMBD: (
            "model.embed_tokens_per_layer", # gemma4
        ),

        MODEL_TENSOR.PER_LAYER_MODEL_PROJ: (
            "model.per_layer_model_projection", # gemma4
        ),

        MODEL_TENSOR.PER_LAYER_PROJ_NORM: (
            "model.per_layer_projection_norm", # gemma4
        ),

        MODEL_TENSOR.PER_LAYER_INP_GATE: (
            "model.layers.{bid}.per_layer_input_gate", # gemma4
        ),

        MODEL_TENSOR.PER_LAYER_PROJ: (
            "model.layers.{bid}.per_layer_projection", # gemma4
        ),

        MODEL_TENSOR.PER_LAYER_POST_NORM: (
            "model.layers.{bid}.post_per_layer_input_norm", # gemma4
        ),

        MODEL_TENSOR.SHORTCONV_CONV: (
            "model.layers.{bid}.conv.conv",                  # lfm2
        ),

        MODEL_TENSOR.SHORTCONV_INPROJ: (
            "model.layers.{bid}.conv.in_proj",               # lfm2
        ),

        MODEL_TENSOR.SHORTCONV_OUTPROJ: (
            "model.layers.{bid}.conv.out_proj",              # lfm2
        ),

        MODEL_TENSOR.SSM_IN: (
            "model.layers.{bid}.in_proj",
            "backbone.layers.{bid}.mixer.in_proj",
        ),

        MODEL_TENSOR.SSM_CONV1D: (
            "model.layers.{bid}.conv1d",
            "backbone.layers.{bid}.mixer.conv1d",
            'model.layers.{bid}.linear_attn.conv1d',
            'layers.{bid}.linear_attn.conv1d',
        ),

        # Raon-1 / Kimi Linear short convolutions and RDA projections
        MODEL_TENSOR.SSM_CONV1D_Q: (
            "model.layers.{bid}.self_attn.q_conv1d",
            "model.layers.{bid}.attention.q_conv1d",
        ),
        MODEL_TENSOR.SSM_CONV1D_K: (
            "model.layers.{bid}.self_attn.k_conv1d",
            "model.layers.{bid}.attention.k_conv1d",
        ),
        MODEL_TENSOR.SSM_CONV1D_V: (
            "model.layers.{bid}.self_attn.v_conv1d",
            "model.layers.{bid}.attention.v_conv1d",
        ),
        MODEL_TENSOR.SSM_F_A: (
            "model.layers.{bid}.self_attn.f_a_proj",
            "model.layers.{bid}.attention.f_a_proj",
        ),
        MODEL_TENSOR.SSM_F_B: (
            "model.layers.{bid}.self_attn.f_b_proj",
            "model.layers.{bid}.attention.f_b_proj",
        ),
        MODEL_TENSOR.SSM_BETA: (
            "model.layers.{bid}.self_attn.b_proj",
            "model.layers.{bid}.attention.b_proj",
            'model.layers.{bid}.linear_attn.in_proj_b',
            'layers.{bid}.linear_attn.in_proj_b',
        ),
        MODEL_TENSOR.SSM_RDA: (
            "model.layers.{bid}.self_attn.rda_w_proj",
            "model.layers.{bid}.attention.rda_w_proj",
        ),
        MODEL_TENSOR.SSM_NORM: (
            "model.layers.{bid}.self_attn.o_norm",
            "model.layers.{bid}.attention.o_norm",
            'model.layers.{bid}.linear_attn.norm',
            'layers.{bid}.linear_attn.norm',
        ),

        MODEL_TENSOR.SSM_X: (
            "model.layers.{bid}.x_proj",
            "backbone.layers.{bid}.mixer.x_proj",
        ),

        MODEL_TENSOR.SSM_DT: (
            "model.layers.{bid}.dt_proj",
            "backbone.layers.{bid}.mixer.dt_proj",
            "model.layers.{bid}.self_attn.dt_proj",
            "model.layers.{bid}.attention.dt_proj",
            'model.layers.{bid}.linear_attn.dt_proj',
            'layers.{bid}.linear_attn.dt_proj',
        ),

        MODEL_TENSOR.SSM_A: (
            "model.layers.{bid}.A_log",
            "backbone.layers.{bid}.mixer.A_log",
            "model.layers.{bid}.self_attn.A_log",
            "model.layers.{bid}.attention.A_log",
            'model.layers.{bid}.linear_attn.A_log',
            'layers.{bid}.linear_attn.A_log',
        ),

        MODEL_TENSOR.SSM_D: (
            "model.layers.{bid}.D",
            "backbone.layers.{bid}.mixer.D",
        ),

        MODEL_TENSOR.SSM_OUT: (
            "model.layers.{bid}.out_proj",
            "backbone.layers.{bid}.mixer.out_proj",
            'model.layers.{bid}.linear_attn.out_proj',
            'layers.{bid}.linear_attn.out_proj',
        ),

        MODEL_TENSOR.ATTN_Q_A: (
            "model.layers.{bid}.self_attn.q_a_proj", # deepseek2
        ),

        MODEL_TENSOR.ATTN_Q_B: (
            "model.layers.{bid}.self_attn.q_b_proj", # deepseek2
        ),

        MODEL_TENSOR.ATTN_KV_A_MQA: (
            "model.layers.{bid}.self_attn.kv_a_proj_with_mqa", # deepseek2
        ),

        MODEL_TENSOR.ATTN_KV_B: (
            "model.layers.{bid}.self_attn.kv_b_proj", # deepseek2
        ),

        MODEL_TENSOR.ATTN_K_B: (
            "model.layers.{bid}.self_attn.k_b_proj",  # deepseek2
        ),

        MODEL_TENSOR.ATTN_V_B: (
            "model.layers.{bid}.self_attn.v_b_proj",  # deepseek2
        ),

        MODEL_TENSOR.ATTN_Q_A_NORM: (
            "model.layers.{bid}.self_attn.q_a_layernorm", # deepseek2
        ),

        MODEL_TENSOR.ATTN_KV_A_NORM: (
            "model.layers.{bid}.self_attn.kv_a_layernorm", # deepseek2
        ),

        MODEL_TENSOR.ATTN_SUB_NORM: (
            "model.layers.{bid}.self_attn.inner_attn_ln",  # bitnet
            "layers.{bid}.attention.attn_sub_norm",  # bitnet
            "model.layers.{bid}.self_attn.attn_sub_norm",
        ),

        MODEL_TENSOR.FFN_SUB_NORM: (
            "model.layers.{bid}.mlp.ffn_layernorm",  # bitnet
            "layers.{bid}.feed_forward.ffn_sub_norm", # bitnet
            "model.layers.{bid}.mlp.ffn_sub_norm",
        ),

        MODEL_TENSOR.DEC_ATTN_NORM: (
            "decoder.block.{bid}.layer.0.layer_norm", # t5
        ),

        MODEL_TENSOR.DEC_ATTN_Q: (
            "decoder.block.{bid}.layer.0.SelfAttention.q", # t5
        ),

        MODEL_TENSOR.DEC_ATTN_K: (
            "decoder.block.{bid}.layer.0.SelfAttention.k", # t5
        ),

        MODEL_TENSOR.DEC_ATTN_V: (
            "decoder.block.{bid}.layer.0.SelfAttention.v", # t5
        ),

        MODEL_TENSOR.DEC_ATTN_OUT: (
            "decoder.block.{bid}.layer.0.SelfAttention.o", # t5
        ),

        MODEL_TENSOR.DEC_ATTN_REL_B: (
            "decoder.block.{bid}.layer.0.SelfAttention.relative_attention_bias", # t5
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_NORM: (
            "decoder.block.{bid}.layer.1.layer_norm", # t5
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_Q: (
            "decoder.block.{bid}.layer.1.EncDecAttention.q", # t5
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_K: (
            "decoder.block.{bid}.layer.1.EncDecAttention.k", # t5
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_V: (
            "decoder.block.{bid}.layer.1.EncDecAttention.v", # t5
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_OUT: (
            "decoder.block.{bid}.layer.1.EncDecAttention.o", # t5
        ),

        MODEL_TENSOR.DEC_CROSS_ATTN_REL_B: (
            "decoder.block.{bid}.layer.1.EncDecAttention.relative_attention_bias", # t5
        ),

        MODEL_TENSOR.DEC_FFN_NORM: (
            "decoder.block.{bid}.layer.2.layer_norm", # t5
        ),

        MODEL_TENSOR.DEC_FFN_GATE: (
            "decoder.block.{bid}.layer.2.DenseReluDense.wi_0", # flan-t5
        ),

        MODEL_TENSOR.DEC_FFN_UP: (
            "decoder.block.{bid}.layer.2.DenseReluDense.wi",   # t5
            "decoder.block.{bid}.layer.2.DenseReluDense.wi_1", # flan-t5
        ),

        MODEL_TENSOR.DEC_FFN_DOWN: (
            "decoder.block.{bid}.layer.2.DenseReluDense.wo", # t5
        ),

        MODEL_TENSOR.DEC_OUTPUT_NORM: (
            "decoder.final_layer_norm", # t5
        ),

        MODEL_TENSOR.ENC_ATTN_NORM: (
            "encoder.block.{bid}.layer.0.layer_norm", # t5
        ),

        MODEL_TENSOR.ENC_ATTN_Q: (
            "encoder.block.{bid}.layer.0.SelfAttention.q", # t5
        ),

        MODEL_TENSOR.ENC_ATTN_K: (
            "encoder.block.{bid}.layer.0.SelfAttention.k", # t5
        ),

        MODEL_TENSOR.ENC_ATTN_V: (
            "encoder.block.{bid}.layer.0.SelfAttention.v", # t5
        ),

        MODEL_TENSOR.ENC_ATTN_OUT: (
            "encoder.block.{bid}.layer.0.SelfAttention.o", # t5
        ),

        MODEL_TENSOR.ENC_ATTN_REL_B: (
            "encoder.block.{bid}.layer.0.SelfAttention.relative_attention_bias", # t5
        ),

        MODEL_TENSOR.ENC_FFN_NORM: (
            "encoder.block.{bid}.layer.1.layer_norm", # t5
        ),

        MODEL_TENSOR.ENC_FFN_GATE: (
            "encoder.block.{bid}.layer.1.DenseReluDense.wi_0", # flan-t5
        ),

        MODEL_TENSOR.ENC_FFN_UP: (
            "encoder.block.{bid}.layer.1.DenseReluDense.wi",   # t5
            "encoder.block.{bid}.layer.1.DenseReluDense.wi_1", # flan-t5
        ),

        MODEL_TENSOR.ENC_FFN_DOWN: (
            "encoder.block.{bid}.layer.1.DenseReluDense.wo", # t5
        ),

        MODEL_TENSOR.ENC_OUTPUT_NORM: (
            "encoder.final_layer_norm", # t5
        ),

        # NextN/MTP tensors for GLM4_MOE
        MODEL_TENSOR.NEXTN_EH_PROJ: (
            "model.layers.{bid}.eh_proj",
        ),

        MODEL_TENSOR.NEXTN_EMBED_TOKENS: (
            "model.layers.{bid}.embed_tokens",
        ),

        MODEL_TENSOR.NEXTN_ENORM: (
            "model.layers.{bid}.enorm",
        ),

        MODEL_TENSOR.NEXTN_HNORM: (
            "model.layers.{bid}.hnorm",
        ),

        MODEL_TENSOR.NEXTN_SHARED_HEAD_HEAD: (
            "model.layers.{bid}.shared_head.head",
        ),

        MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM: (
            "model.layers.{bid}.shared_head.norm",
        ),

        MODEL_TENSOR.INDEXER_K_NORM: (
            "model.layers.{bid}.indexer.k_norm",
        ),

        MODEL_TENSOR.INDEXER_PROJ: (
            "model.layers.{bid}.indexer.proj",
        ),

        MODEL_TENSOR.INDEXER_ATTN_K: (
            "model.layers.{bid}.indexer.attn_k",
        ),

        MODEL_TENSOR.INDEXER_ATTN_Q_B: (
            "model.layers.{bid}.indexer.attn_q_b",
        ),

        MODEL_TENSOR.INDEXER_Q_PROJ: (
            "model.layers.{bid}.self_attn.index_q_proj", # minimax-m3
        ),

        MODEL_TENSOR.INDEXER_Q_NORM: (
            "model.layers.{bid}.self_attn.index_q_norm", # minimax-m3
        ),

        MODEL_TENSOR.INDEXER_K_PROJ: (
            "model.layers.{bid}.self_attn.index_k_proj", # minimax-m3
        ),

        MODEL_TENSOR.INDEX_K_NORM: (
            "model.layers.{bid}.self_attn.index_k_norm", # minimax-m3
        ),
    }

    # architecture-specific block mappings
    arch_block_mappings_cfg: dict[MODEL_ARCH, dict[MODEL_TENSOR, tuple[str, ...]]] = {
        MODEL_ARCH.QWEN4EXP: {
            MODEL_TENSOR.HC_ATTN_NORM: ('model.layers.{bid}.attn_hyper_connection.hc_norm',),
            MODEL_TENSOR.HC_ATTN_DOWN: ('model.layers.{bid}.attn_hyper_connection.input_mix_weight_down',),
            MODEL_TENSOR.HC_ATTN_UP: ('model.layers.{bid}.attn_hyper_connection.input_mix_weight_up',),
            MODEL_TENSOR.HC_ATTN_INJECT: ('model.layers.{bid}.attn_hyper_connection.block_inject_weight',),
            MODEL_TENSOR.HC_FFN_NORM: ('model.layers.{bid}.mlp_hyper_connection.hc_norm',),
            MODEL_TENSOR.HC_FFN_DOWN: ('model.layers.{bid}.mlp_hyper_connection.input_mix_weight_down',),
            MODEL_TENSOR.HC_FFN_UP: ('model.layers.{bid}.mlp_hyper_connection.input_mix_weight_up',),
            MODEL_TENSOR.HC_FFN_INJECT: ('model.layers.{bid}.mlp_hyper_connection.block_inject_weight',),
            MODEL_TENSOR.HC_HEAD_NORM: ('model.hyper_connection_mixer.hc_norm',),
            MODEL_TENSOR.HC_HEAD_DOWN: ('model.hyper_connection_mixer.input_mix_weight_down',),
            MODEL_TENSOR.HC_HEAD_UP: ('model.hyper_connection_mixer.input_mix_weight_up',),
            MODEL_TENSOR.NEXTN_HC_HEAD_NORM: ('model.layers.{bid}.nextn_hc_head.hc_norm',),
            MODEL_TENSOR.NEXTN_HC_HEAD_DOWN: ('model.layers.{bid}.nextn_hc_head.input_mix_weight_down',),
            MODEL_TENSOR.NEXTN_HC_HEAD_UP: ('model.layers.{bid}.nextn_hc_head.input_mix_weight_up',),
            MODEL_TENSOR.INDEXER_Q_NORM: ('model.layers.{bid}.self_attn.indexer.q_layernorm',),
            MODEL_TENSOR.INDEX_K_NORM: ('model.layers.{bid}.self_attn.indexer.k_layernorm',),
            MODEL_TENSOR.PLE_KEY: ('model.layers.{bid}.ple.key_proj',),
            MODEL_TENSOR.PLE_VALUE: ('model.layers.{bid}.ple.value_proj',),
            MODEL_TENSOR.PLE_NORM_KEY: ('model.layers.{bid}.ple.norm_key',),
            MODEL_TENSOR.PLE_NORM_QUERY: ('model.layers.{bid}.ple.norm_query',),
            MODEL_TENSOR.PLE_NORM_CONV: ('model.layers.{bid}.ple.norm_conv',),
            MODEL_TENSOR.PLE_CONV1D: ('model.layers.{bid}.ple.conv1d',),
        },

        MODEL_ARCH.ARCTIC: {
            MODEL_TENSOR.FFN_NORM: (
                "model.layers.{bid}.residual_layernorm",
            ),
            MODEL_TENSOR.FFN_NORM_EXP: (
                "model.layers.{bid}.post_attention_layernorm",
            ),
        },
        # openPangu-2.0: disambiguate the sandwich norms (post_attention/pre_mlp/post_mlp)
        # from the generic collisions, and pin all Pangu-only block tensors.
        MODEL_ARCH.OPENPANGU: {
            MODEL_TENSOR.ATTN_POST_NORM: (
                "model.layers.{bid}.post_attention_layernorm",
            ),
            MODEL_TENSOR.FFN_NORM: (
                "model.layers.{bid}.pre_mlp_layernorm",
            ),
            MODEL_TENSOR.FFN_POST_NORM: (
                "model.layers.{bid}.post_mlp_layernorm",
            ),
            MODEL_TENSOR.BLOCK_POST_NORM: (
                "model.layers.{bid}.block_post_layernorm",
            ),
            MODEL_TENSOR.FFN_EXP_PROBS_B: (
                "model.layers.{bid}.mlp.e_score_correction",
            ),
            # DSA lightning indexer
            MODEL_TENSOR.INDEXER_K_NORM: (
                "model.layers.{bid}.self_attn.indexer.k_norm",
            ),
            MODEL_TENSOR.INDEXER_PROJ: (
                "model.layers.{bid}.self_attn.indexer.weights_proj",
            ),
            MODEL_TENSOR.INDEXER_ATTN_K: (
                "model.layers.{bid}.self_attn.indexer.wk",
            ),
            MODEL_TENSOR.INDEXER_ATTN_Q_B: (
                "model.layers.{bid}.self_attn.indexer.wq_b",
            ),
            # MoME causal convs
            MODEL_TENSOR.ATTN_QA_CONV: (
                "model.layers.{bid}.self_attn.qa_conv",
            ),
            MODEL_TENSOR.ATTN_KV_CONV: (
                "model.layers.{bid}.self_attn.compresskv_conv",
            ),
            MODEL_TENSOR.ATTN_O_CONV: (
                "model.layers.{bid}.self_attn.o_conv",
            ),
            # learned static param sink
            MODEL_TENSOR.ATTN_PARAM_SINK_KV: (
                "model.layers.{bid}.self_attn.param_sink_compressed_kv",
            ),
            MODEL_TENSOR.ATTN_PARAM_SINK_K_PE: (
                "model.layers.{bid}.self_attn.param_sink_k_pe",
            ),
            # mHC / Hyper-Connections (per attn + per mlp)
            MODEL_TENSOR.MHC_ATTN_PHI: (
                "model.layers.{bid}.attn_mhc_module.phi",
            ),
            MODEL_TENSOR.MHC_ATTN_ALPHA: (
                "model.layers.{bid}.attn_mhc_module.branch_alpha",
            ),
            MODEL_TENSOR.MHC_ATTN_BETA: (
                "model.layers.{bid}.attn_mhc_module.branch_beta",
            ),
            MODEL_TENSOR.MHC_ATTN_GAMMA: (
                "model.layers.{bid}.attn_mhc_module.norm_gamma",
            ),
            MODEL_TENSOR.MHC_MLP_PHI: (
                "model.layers.{bid}.mlp_mhc_module.phi",
            ),
            MODEL_TENSOR.MHC_MLP_ALPHA: (
                "model.layers.{bid}.mlp_mhc_module.branch_alpha",
            ),
            MODEL_TENSOR.MHC_MLP_BETA: (
                "model.layers.{bid}.mlp_mhc_module.branch_beta",
            ),
            MODEL_TENSOR.MHC_MLP_GAMMA: (
                "model.layers.{bid}.mlp_mhc_module.norm_gamma",
            ),
        },
    }

    inkling2_loop_mappings = {
        MODEL_TENSOR.TOKEN_EMBD: "embed",
        MODEL_TENSOR.TOKEN_EMBD_NORM: "embed_norm",
        MODEL_TENSOR.OUTPUT: "unembed",
        MODEL_TENSOR.OUTPUT_NORM: "norm",
        MODEL_TENSOR.OUTPUT_RES_QUERY: "attn_res.output_query",
        MODEL_TENSOR.ATTN_Q: "attn.wq_du",
        MODEL_TENSOR.ATTN_K: "attn.wk_dv",
        MODEL_TENSOR.ATTN_V: "attn.wv_dv",
        MODEL_TENSOR.ATTN_REL: "attn.wr_du",
        MODEL_TENSOR.ATTN_OUT: "attn.wo_ud",
        MODEL_TENSOR.ATTN_GATE: "attn.gate_attn",
        MODEL_TENSOR.ATTN_SINK_PROJ: "attn.attn_sink_proj",
        MODEL_TENSOR.ATTN_REL_BIAS: "attn.rel_logits_proj.proj",
        MODEL_TENSOR.ATTN_Q_CLIP: "attn.q_l2_clip.scale",
        MODEL_TENSOR.ATTN_REL_CLIP: "attn.rel_l2_clip.scale",
        MODEL_TENSOR.ATTN_NORM: "attn_norm",
        MODEL_TENSOR.FFN_NORM: "mlp_norm",
        MODEL_TENSOR.ATTN_K_CONV: "attn.k_sconv",
        MODEL_TENSOR.ATTN_V_CONV: "attn.v_sconv",
        MODEL_TENSOR.ATTN_K_CONV_PROJ: "attn.k_sconv.weight_proj",
        MODEL_TENSOR.ATTN_V_CONV_PROJ: "attn.v_sconv.weight_proj",
        MODEL_TENSOR.ATTN_POST_CONV: "attn_sconv",
        MODEL_TENSOR.FFN_POST_CONV: "mlp_sconv",
        MODEL_TENSOR.FFN_GATE_INP: "mlp.gate",
        MODEL_TENSOR.FFN_EXP_PROBS_B: "mlp.gate.bias",
        MODEL_TENSOR.FFN_GATE_UP_EXP: "mlp.experts.w13_weight",
        MODEL_TENSOR.FFN_DOWN_EXP: "mlp.experts.w2_weight",
        MODEL_TENSOR.ATTN_Q_INP_NORM: "q_input_norm",
        MODEL_TENSOR.ATTN_K_INP_NORM: "k_input_norm",
        MODEL_TENSOR.ATTN_V_INP_NORM: "v_input_norm",
        MODEL_TENSOR.LOOP_Q_CTRL_DOWN: "controllers.attn.down_weight",
        MODEL_TENSOR.LOOP_Q_CTRL_FORGET: "controllers.attn.forget_weight",
        MODEL_TENSOR.LOOP_Q_CTRL_GAIN: "controllers.attn.gain_weight",
        MODEL_TENSOR.LOOP_K_CTRL_DOWN: "controllers.k.down_weight",
        MODEL_TENSOR.LOOP_K_CTRL_FORGET: "controllers.k.forget_weight",
        MODEL_TENSOR.LOOP_K_CTRL_GAIN: "controllers.k.gain_weight",
        MODEL_TENSOR.LOOP_V_CTRL_DOWN: "controllers.v.down_weight",
        MODEL_TENSOR.LOOP_V_CTRL_FORGET: "controllers.v.forget_weight",
        MODEL_TENSOR.LOOP_V_CTRL_GAIN: "controllers.v.gain_weight",
        MODEL_TENSOR.LOOP_FFN_CTRL_DOWN: "controllers.mlp.down_weight",
        MODEL_TENSOR.LOOP_FFN_CTRL_FORGET: "controllers.mlp.forget_weight",
        MODEL_TENSOR.LOOP_FFN_CTRL_GAIN: "controllers.mlp.gain_weight",
    }

    mapping: dict[str, tuple[MODEL_TENSOR, str]]

    def __init__(self, arch: MODEL_ARCH, n_blocks: int):
        self.mapping = {}
        for tensor, keys in self.mappings_cfg.items():
            if tensor not in MODEL_TENSORS[arch]:
                continue
            tensor_name = TENSOR_NAMES[tensor]
            self.mapping[tensor_name] = (tensor, tensor_name)
            for key in keys:
                self.mapping[key] = (tensor, tensor_name)
        if arch in self.arch_block_mappings_cfg:
            self.block_mappings_cfg.update(self.arch_block_mappings_cfg[arch])
        for bid in range(n_blocks):
            for tensor, keys in self.block_mappings_cfg.items():
                if tensor not in MODEL_TENSORS[arch]:
                    continue

                tensor_name = TENSOR_NAMES[tensor].format(bid = bid)
                self.mapping[tensor_name] = (tensor, tensor_name)
                for key in keys:
                    key = key.format(bid = bid)
                    self.mapping[key] = (tensor, tensor_name)

        if arch == MODEL_ARCH.INKLING2_LOOP:
            for tensor in MODEL_TENSORS[arch]:
                target = TENSOR_NAMES[tensor]
                source = self.inkling2_loop_mappings.get(tensor)
                if "{bid}" in target:
                    for bid in range(n_blocks):
                        name = target.format(bid=bid)
                        self.mapping[name] = (tensor, name)
                        if source is not None:
                            self.mapping[f"model.llm.layers.{bid}.{source}"] = (tensor, name)
                elif source is not None:
                    self.mapping[f"model.llm.{source}"] = (tensor, target)
                    self.mapping[target] = (tensor, target)

    def get_type_and_name(self, key: str, try_suffixes: Sequence[str] = ()) -> tuple[MODEL_TENSOR, str] | None:
        result = self.mapping.get(key)
        if result is not None:
            return result
        for suffix in try_suffixes:
            if key.endswith(suffix):
                result = self.mapping.get(key[:-len(suffix)])
                if result is not None:
                    return result[0], result[1] + suffix
        return None

    def get_name(self, key: str, try_suffixes: Sequence[str] = ()) -> str | None:
        result = self.get_type_and_name(key, try_suffixes = try_suffixes)
        if result is None:
            return None
        return result[1]

    def get_type(self, key: str, try_suffixes: Sequence[str] = ()) -> MODEL_TENSOR | None:
        result = self.get_type_and_name(key, try_suffixes = try_suffixes)
        if result is None:
            return None
        return result[0]

    def __getitem__(self, key: str) -> str:
        try:
            return self.mapping[key][1]
        except KeyError:
            raise KeyError(key)

    def __contains__(self, key: str) -> bool:
        return key in self.mapping

    def __repr__(self) -> str:
        return repr(self.mapping)


def get_tensor_name_map(arch: MODEL_ARCH, n_blocks: int) -> TensorNameMap:
    return TensorNameMap(arch, n_blocks)
