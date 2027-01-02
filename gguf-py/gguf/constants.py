from __future__ import annotations

from enum import Enum, IntEnum, auto
from typing import Any

#
# constants
#

GGUF_MAGIC             = 0x46554747  # "GGUF"
GGUF_VERSION           = 3
GGUF_DEFAULT_ALIGNMENT = 32
GGML_QUANT_VERSION     = 2  # GGML_QNT_VERSION from ggml.h

#
# metadata keys
#


class Keys:
    class General:
        TYPE                       = "general.type"
        ARCHITECTURE               = "general.architecture"
        QUANTIZATION_VERSION       = "general.quantization_version"
        ALIGNMENT                  = "general.alignment"
        FILE_TYPE                  = "general.file_type"
        FP8_ACTIVATIONS            = "general.fp8.activations"

        # Authorship Metadata
        NAME                       = "general.name"
        AUTHOR                     = "general.author"
        VERSION                    = "general.version"
        ORGANIZATION               = "general.organization"

        FINETUNE                   = "general.finetune"
        BASENAME                   = "general.basename"

        DESCRIPTION                = "general.description"
        QUANTIZED_BY               = "general.quantized_by"

        SIZE_LABEL                 = "general.size_label"

        # Licensing details
        LICENSE                    = "general.license"
        LICENSE_NAME               = "general.license.name"
        LICENSE_LINK               = "general.license.link"

        # Typically represents the converted GGUF repo (Unless native)
        URL                        = "general.url" # Model Website/Paper
        DOI                        = "general.doi"
        UUID                       = "general.uuid"
        REPO_URL                   = "general.repo_url" # Model Source Repository (git/svn/etc...)

        # Model Source during conversion
        SOURCE_URL                 = "general.source.url" # Model Website/Paper
        SOURCE_DOI                 = "general.source.doi"
        SOURCE_UUID                = "general.source.uuid"
        SOURCE_REPO_URL            = "general.source.repo_url" # Model Source Repository (git/svn/etc...)

        # Base Model Source. There can be more than one source if it's a merged
        # model like with 'Mistral-7B-Merge-14-v0.1'. This will assist in
        # tracing linage of models as it is finetuned or merged over time.
        BASE_MODEL_COUNT           = "general.base_model.count"
        BASE_MODEL_NAME            = "general.base_model.{id}.name"
        BASE_MODEL_AUTHOR          = "general.base_model.{id}.author"
        BASE_MODEL_VERSION         = "general.base_model.{id}.version"
        BASE_MODEL_ORGANIZATION    = "general.base_model.{id}.organization"
        BASE_MODEL_URL             = "general.base_model.{id}.url" # Model Website/Paper
        BASE_MODEL_DOI             = "general.base_model.{id}.doi"
        BASE_MODEL_UUID            = "general.base_model.{id}.uuid"
        BASE_MODEL_REPO_URL        = "general.base_model.{id}.repo_url" # Model Source Repository (git/svn/etc...)

        # Array based KV stores
        TAGS                       = "general.tags"
        LANGUAGES                  = "general.languages"
        DATASETS                   = "general.datasets"

    class LLM:
        EMBD_LENGTH_PER_LAYER_INP = "{arch}.embedding_length_per_layer_input"
        VOCAB_SIZE                        = "{arch}.vocab_size"
        CONTEXT_LENGTH                    = "{arch}.context_length"
        EMBEDDING_LENGTH                  = "{arch}.embedding_length"
        EMBEDDING_LENGTH_OUT              = "{arch}.embedding_length_out"
        EMBD_LENGTH_PER_LAYER_INP         = "{arch}.embedding_length_per_layer_input"
        BLOCK_COUNT                       = "{arch}.block_count"
        LEADING_DENSE_BLOCK_COUNT         = "{arch}.leading_dense_block_count"
        FEED_FORWARD_LENGTH               = "{arch}.feed_forward_length"
        EXPERT_FEED_FORWARD_LENGTH        = "{arch}.expert_feed_forward_length"
        EXPERT_SHARED_FEED_FORWARD_LENGTH = "{arch}.expert_shared_feed_forward_length"
        USE_PARALLEL_RESIDUAL             = "{arch}.use_parallel_residual"
        TENSOR_DATA_LAYOUT                = "{arch}.tensor_data_layout"
        EXPERT_COUNT                      = "{arch}.expert_count"
        EXPERT_USED_COUNT                 = "{arch}.expert_used_count"
        EXPERT_SHARED_COUNT               = "{arch}.expert_shared_count"
        EXPERT_GROUP_COUNT                = "{arch}.expert_group_count"
        EXPERT_GROUP_USED_COUNT           = "{arch}.expert_group_used_count"
        EXPERT_WEIGHTS_SCALE              = "{arch}.expert_weights_scale"
        EXPERT_WEIGHTS_NORM               = "{arch}.expert_weights_norm"
        SWIGLU_CLAMP_EXP                  = "{arch}.swiglu_clamp_exp"
        EXPERT_GATING_FUNC                = "{arch}.expert_gating_func"
        EXPERT_LATENT_LENGTH              = "{arch}.expert_latent_length"
        NEXTN_PREDICT_LAYERS              = "{arch}.nextn_predict_layers"
        POOLING_TYPE                      = "{arch}.pooling_type"
        LOGIT_SCALE                       = "{arch}.logit_scale"
        DECODER_START_TOKEN_ID            = "{arch}.decoder_start_token_id"
        ATTN_LOGIT_SOFTCAPPING            = "{arch}.attn_logit_softcapping"
        FINAL_LOGIT_SOFTCAPPING           = "{arch}.final_logit_softcapping"
        ROUTER_LOGIT_SOFTCAPPING          = "{arch}.router_logit_softcapping"
        CONV_KERNEL_SIZE                  = "{arch}.conv_kernel_size"
        CONV_GROUP_SIZE                   = "{arch}.conv_group_size"
        SELECTOR_RANK                     = "{arch}.selector_rank"
        SELECTOR_TOP_K                    = "{arch}.selector_top_k"

    class Attention:
        HEAD_COUNT        = "{arch}.attention.head_count"
        HEAD_COUNT_KV     = "{arch}.attention.head_count_kv"
        MAX_ALIBI_BIAS    = "{arch}.attention.max_alibi_bias"
        CLAMP_KQV         = "{arch}.attention.clamp_kqv"
        KEY_LENGTH        = "{arch}.attention.key_length"
        VALUE_LENGTH      = "{arch}.attention.value_length"
        KEY_LENGTH_MLA    = "{arch}.attention.key_length_mla"
        VALUE_LENGTH_MLA  = "{arch}.attention.value_length_mla"
        LAYERNORM_EPS     = "{arch}.attention.layer_norm_epsilon"
        LAYERNORM_RMS_EPS = "{arch}.attention.layer_norm_rms_epsilon"
        CAUSAL            = "{arch}.attention.causal"
        Q_LORA_RANK       = "{arch}.attention.q_lora_rank"
        KV_LORA_RANK      = "{arch}.attention.kv_lora_rank"
        INDEXER_HEAD_COUNT = "{arch}.attention.indexer.head_count"
        INDEXER_KEY_LENGTH = "{arch}.attention.indexer.key_length"
        INDEXER_TOP_K      = "{arch}.attention.indexer.top_k"
        REL_BUCKETS_COUNT = "{arch}.attention.relative_buckets_count"
        SLIDING_WINDOW    = "{arch}.attention.sliding_window"
        SLIDING_WINDOW_PATTERN = "{arch}.attention.sliding_window_pattern"
        ROPE_PATTERN           = "{arch}.attention.rope_pattern"
        SHARED_KV_LAYERS       = "{arch}.attention.shared_kv_layers"
        KEY_LENGTH_SWA         = "{arch}.attention.key_length_swa"
        VALUE_LENGTH_SWA       = "{arch}.attention.value_length_swa"
        INDEXER_HEAD_COUNT     = "{arch}.attention.indexer.head_count"
        INDEXER_KEY_LENGTH     = "{arch}.attention.indexer.key_length"
        INDEXER_TOP_K          = "{arch}.attention.indexer.top_k"
        INDEXER_BLOCK_SIZE     = "{arch}.attention.indexer.block_size"
        INDEXER_LOCAL_BLOCKS   = "{arch}.attention.indexer.local_blocks"
        VALUE_SCALE                  = "{arch}.attention.value_scale"
        OUTPUT_SCALE                 = "{arch}.attention.output_scale"
        TEMPERATURE_LENGTH           = "{arch}.attention.temperature_length"

    class Rope:
        DIMENSION_COUNT          = "{arch}.rope.dimension_count"
        DIMENSION_COUNT_SWA      = "{arch}.rope.dimension_count_swa"
        DIMENSION_COUNT_PER_LAYER = "{arch}.rope.dimension_count_per_layer"
        DIMENSION_SECTIONS       = "{arch}.rope.dimension_sections"
        FREQ_BASE                = "{arch}.rope.freq_base"
        FREQ_BASE_SWA            = "{arch}.rope.freq_base_swa"
        SCALING_TYPE             = "{arch}.rope.scaling.type"
        SCALING_FACTOR           = "{arch}.rope.scaling.factor"
        SCALING_ATTN_FACTOR      = "{arch}.rope.scaling.attn_factor"
        SCALING_ORIG_CTX_LEN     = "{arch}.rope.scaling.original_context_length"
        SCALING_FINETUNED        = "{arch}.rope.scaling.finetuned"
        SCALING_YARN_LOG_MUL     = "{arch}.rope.scaling.yarn_log_multiplier"
        SCALING_YARN_EXT_FACTOR  = "{arch}.rope.scaling.yarn_ext_factor"
        SCALING_YARN_ATTN_FACTOR = "{arch}.rope.scaling.yarn_attn_factor"
        SCALING_YARN_BETA_FAST   = "{arch}.rope.scaling.yarn_beta_fast"
        SCALING_YARN_BETA_SLOW   = "{arch}.rope.scaling.yarn_beta_slow"

    class Split:
        LLM_KV_SPLIT_NO            = "split.no"
        LLM_KV_SPLIT_COUNT         = "split.count"
        LLM_KV_SPLIT_TENSORS_COUNT = "split.tensors.count"

    class SSM:
        GROUP_COUNT = "{arch}.ssm.group_count"
        OUTPUT_GATE_SILU = "{arch}.ssm.output_gate_silu"
        CONV_KERNEL    = "{arch}.ssm.conv_kernel"
        INNER_SIZE     = "{arch}.ssm.inner_size"
        STATE_SIZE     = "{arch}.ssm.state_size"
        TIME_STEP_RANK = "{arch}.ssm.time_step_rank"

    class Loop:
        START = "{arch}.loop.start"
        END   = "{arch}.loop.end"
        COUNT = "{arch}.loop.count"

    class ShortConv:
        L_CACHE = "{arch}.shortconv.l_cache"

    class Tokenizer:
        MODEL                = "tokenizer.ggml.model"
        PRE                  = "tokenizer.ggml.pre"
        LIST                 = "tokenizer.ggml.tokens"
        TOKEN_TYPE           = "tokenizer.ggml.token_type"
        TOKEN_TYPE_COUNT     = "tokenizer.ggml.token_type_count"  # for BERT-style token types
        SCORES               = "tokenizer.ggml.scores"
        MERGES               = "tokenizer.ggml.merges"
        BOS_ID               = "tokenizer.ggml.bos_token_id"
        EOS_ID               = "tokenizer.ggml.eos_token_id"
        UNK_ID               = "tokenizer.ggml.unknown_token_id"
        SEP_ID               = "tokenizer.ggml.seperator_token_id"
        PAD_ID               = "tokenizer.ggml.padding_token_id"
        CLS_ID               = "tokenizer.ggml.cls_token_id"
        MASK_ID              = "tokenizer.ggml.mask_token_id"
        ADD_BOS              = "tokenizer.ggml.add_bos_token"
        ADD_EOS              = "tokenizer.ggml.add_eos_token"
        ADD_SEP              = "tokenizer.ggml.add_sep_token"
        ADD_PREFIX           = "tokenizer.ggml.add_space_prefix"
        REMOVE_EXTRA_WS      = "tokenizer.ggml.remove_extra_whitespaces"
        PRECOMPILED_CHARSMAP = "tokenizer.ggml.precompiled_charsmap"
        HF_JSON              = "tokenizer.huggingface.json"
        RWKV                 = "tokenizer.rwkv.world"
        CHAT_TEMPLATE        = "tokenizer.chat_template"
        CHAT_TEMPLATE_N      = "tokenizer.chat_template.{name}"
        CHAT_TEMPLATES       = "tokenizer.chat_templates"
        # FIM/Infill special tokens constants
        FIM_PRE_ID           = "tokenizer.ggml.fim_pre_token_id"
        FIM_SUF_ID           = "tokenizer.ggml.fim_suf_token_id"
        FIM_MID_ID           = "tokenizer.ggml.fim_mid_token_id"
        FIM_PAD_ID           = "tokenizer.ggml.fim_pad_token_id"
        FIM_REP_ID           = "tokenizer.ggml.fim_rep_token_id"
        FIM_SEP_ID           = "tokenizer.ggml.fim_sep_token_id"
        # FIM/Infill special tokens constants
        PREFIX_ID            = "tokenizer.ggml.prefix_token_id"
        SUFFIX_ID            = "tokenizer.ggml.suffix_token_id"
        MIDDLE_ID            = "tokenizer.ggml.middle_token_id"
        EOT_ID               = "tokenizer.ggml.eot_token_id"
        EOM_ID               = "tokenizer.ggml.eom_token_id"

    class Adapter:
        TYPE       = "adapter.type"
        LORA_ALPHA = "adapter.lora.alpha"

    class IMatrix:
        CHUNK_COUNT = "imatrix.chunk_count"
        CHUNK_SIZE  = "imatrix.chunk_size"
        DATASETS    = "imatrix.datasets"

    class Nanbeige:
        NUM_LOOPS            = "{arch}.num_loops"
        SKIP_LOOP_FINAL_NORM = "{arch}.skip_loop_final_norm"

    class MHC:
        START          = "{arch}.mhc.start"
        END            = "{arch}.mhc.end"
        STREAMS        = "{arch}.mhc.streams"
        ITERATIONS     = "{arch}.mhc.iterations"
        FIXED_IDENTITY = "{arch}.mhc.fixed_identity"
        PRE_SCALE      = "{arch}.mhc.pre_scale"

#
# recommended mapping of model tensor names for storage in gguf
#


class GGUFType:
    MODEL   = "model"
    ADAPTER = "adapter"
    IMATRIX = "imatrix"


class MODEL_ARCH(IntEnum):
    QWEN35 = auto()
    SENSENOVA_LOOP = auto()
    QWEN4EXP = auto()

    LLAMA        = auto()
    NANBEIGE     = auto()
    DECI         = auto()
    FALCON       = auto()
    BAICHUAN     = auto()
    GROK         = auto()
    GPT2         = auto()
    GPTJ         = auto()
    GPTNEOX      = auto()
    MPT          = auto()
    STARCODER    = auto()
    REFACT       = auto()
    BERT         = auto()
    NOMIC_BERT   = auto()
    JINA_BERT_V2 = auto()
    BLOOM        = auto()
    STABLELM     = auto()
    QWEN         = auto()
    QWEN2        = auto()
    QWEN2MOE     = auto()
    QWEN3        = auto()
    QWEN3MOE     = auto()
    FLINT        = auto()
    MELLUM       = auto()
    RAON1        = auto()
    RAON1_NANO   = auto()
    XING4_0      = auto()
    KIMI_K3      = auto()
    PHI2         = auto()
    PHI3         = auto()
    PLAMO        = auto()
    CODESHELL    = auto()
    ORION        = auto()
    INTERNLM2    = auto()
    MINICPM      = auto()
    MINICPM5_MOE = auto()
    GEMMA        = auto()
    GEMMA2       = auto()
    GEMMA3       = auto()
    GEMMA4       = auto()
    GEMMA4_MTP   = auto()
    DFLASH       = auto()
    DFLASH2      = auto()
    DFLASH_DRAFT = auto()
    STARCODER2   = auto()
    MAMBA        = auto()
    XVERSE       = auto()
    COMMAND_R    = auto()
    COHERE2_MOE  = auto()
    DBRX         = auto()
    OLMO         = auto()
    OPENELM      = auto()
    ARCTIC       = auto()
    DEEPSEEK2    = auto()
    DEEPSEEK4    = auto()
    DEEPSEEK41   = auto()
    GLM4_MOE     = auto()
    OPENPANGU    = auto()
    CHATGLM      = auto()
    BITNET       = auto()
    BITNET_25    = auto()
    T5           = auto()
    T5ENCODER    = auto()
    JAIS         = auto()
    DOTS1        = auto()
    ERNIE4_5     = auto()
    ERNIE4_5_MOE = auto()
    BAILINGMOE2  = auto()
    MINIMAXM2    = auto()
    MINIMAXM3    = auto()
    SMOLLM3      = auto()
    SEED_OSS     = auto()
    LAGUNA       = auto()
    LFM2         = auto()
    LFM2MOE      = auto()
    LFM3         = auto()
    MAPLE        = auto()
    SPARK2_5     = auto()
    HY_V3        = auto()
    STEP5        = auto()
    INKLING2_LOOP = auto()
    DORY         = auto()
    DORY2        = auto()
    NEMOCHONK    = auto()


class MODEL_TENSOR(IntEnum):
    ATTN_QKV_GATE = auto()
    HC_ATTN_DOWN = auto()
    HC_ATTN_DOWN_INJECT = auto()
    HC_ATTN_INJECT = auto()
    HC_ATTN_NORM = auto()
    HC_ATTN_UP = auto()
    HC_FFN_DOWN = auto()
    HC_FFN_DOWN_INJECT = auto()
    HC_FFN_INJECT = auto()
    HC_FFN_NORM = auto()
    HC_FFN_UP = auto()
    HC_HEAD_DOWN = auto()
    HC_HEAD_NORM = auto()
    HC_HEAD_UP = auto()
    NEXTN_HC_HEAD_DOWN = auto()
    NEXTN_HC_HEAD_NORM = auto()
    NEXTN_HC_HEAD_UP = auto()
    PLE_CONV1D = auto()
    PLE_KEY = auto()
    PLE_NORM_CONV = auto()
    PLE_NORM_KEY = auto()
    PLE_NORM_QUERY = auto()
    PLE_VALUE = auto()
    SSM_ALPHA = auto()
    SSM_BETA_ALPHA_CAT = auto()

    TOKEN_EMBD           = auto()
    TOKEN_EMBD_NORM      = auto()
    TOKEN_TYPES          = auto()
    POS_EMBD             = auto()
    OUTPUT               = auto()
    OUTPUT_NORM          = auto()
    HC_HEAD_FN           = auto()
    HC_HEAD_BASE         = auto()
    HC_HEAD_SCALE        = auto()
    ROPE_FREQS           = auto()
    ROPE_FACTORS_LONG    = auto()
    ROPE_FACTORS_SHORT   = auto()
    ATTN_Q               = auto()
    ATTN_K               = auto()
    ATTN_V               = auto()
    ATTN_QKV             = auto()
    ATTN_OUT             = auto()
    ATTN_NORM            = auto()
    ATTN_NORM_2          = auto()
    ATTN_OUT_NORM        = auto()
    ATTN_POST_NORM       = auto()
    ATTN_GATE            = auto()
    ATTN_ROT_EMBD        = auto()
    FFN_GATE_INP         = auto()
    FFN_GATE_INP_SHEXP   = auto()
    FFN_NORM             = auto()
    FFN_PRE_NORM         = auto()
    FFN_PRE_NORM_2       = auto()
    FFN_POST_NORM        = auto()
    FFN_POST_NORM_1      = auto()
    FFN_POST_NORM_2      = auto()
    FFN_GATE             = auto()
    FFN_DOWN             = auto()
    FFN_UP               = auto()
    FFN_ACT              = auto()
    FFN_NORM_EXP         = auto()
    FFN_GATE_EXP         = auto()
    FFN_DOWN_EXP         = auto()
    FFN_UP_EXP           = auto()
    FFN_GATE_UP_EXP      = auto()
    FFN_GATE_SHEXP       = auto()
    FFN_DOWN_SHEXP       = auto()
    FFN_UP_SHEXP         = auto()
    FFN_EFFORT_STEER     = auto()
    FFN_EXP_PROBS_B      = auto()
    ATTN_Q_NORM          = auto()
    ATTN_K_NORM          = auto()
    ATTN_SINKS           = auto()
    LAYER_OUT_NORM       = auto()
    LAYER_OUT_SCALE      = auto()
    PER_LAYER_TOKEN_EMBD = auto()
    PER_LAYER_MODEL_PROJ = auto()
    PER_LAYER_INP_GATE   = auto()
    PER_LAYER_PROJ       = auto()
    PER_LAYER_PROJ_NORM  = auto()
    PER_LAYER_POST_NORM  = auto()
    SSM_IN               = auto()
    SSM_CONV1D           = auto()
    SSM_X                = auto()
    SSM_DT               = auto()
    SSM_A                = auto()
    SSM_D                = auto()
    SSM_OUT              = auto()
    SSM_CONV1D_Q         = auto()
    SSM_CONV1D_K         = auto()
    SSM_CONV1D_V         = auto()
    SSM_F_A              = auto()
    SSM_F_B              = auto()
    SSM_BETA             = auto()
    SSM_RDA              = auto()
    SSM_G                = auto()
    SSM_NORM             = auto()
    SHORTCONV_CONV       = auto()
    SHORTCONV_INPROJ     = auto()
    SHORTCONV_OUTPROJ    = auto()
    ATTN_Q_A             = auto()
    ATTN_Q_B             = auto()
    ATTN_KV_A_MQA        = auto()
    ATTN_KV_B            = auto()
    ATTN_K_B             = auto()
    ATTN_V_B             = auto()
    ATTN_Q_A_NORM        = auto()
    ATTN_KV_A_NORM       = auto()
    FFN_SUB_NORM         = auto()
    ATTN_SUB_NORM        = auto()
    DEC_ATTN_NORM        = auto()
    DEC_ATTN_Q           = auto()
    DEC_ATTN_K           = auto()
    DEC_ATTN_V           = auto()
    DEC_ATTN_OUT         = auto()
    DEC_ATTN_REL_B       = auto()
    DEC_CROSS_ATTN_NORM  = auto()
    DEC_CROSS_ATTN_Q     = auto()
    DEC_CROSS_ATTN_K     = auto()
    DEC_CROSS_ATTN_V     = auto()
    DEC_CROSS_ATTN_OUT   = auto()
    DEC_CROSS_ATTN_REL_B = auto()
    DEC_FFN_NORM         = auto()
    DEC_FFN_GATE         = auto()
    DEC_FFN_DOWN         = auto()
    DEC_FFN_UP           = auto()
    DEC_OUTPUT_NORM      = auto()
    ENC_ATTN_NORM        = auto()
    ENC_ATTN_Q           = auto()
    ENC_ATTN_K           = auto()
    ENC_ATTN_V           = auto()
    ENC_ATTN_OUT         = auto()
    ENC_ATTN_REL_B       = auto()
    ENC_FFN_NORM         = auto()
    ENC_FFN_GATE         = auto()
    ENC_FFN_DOWN         = auto()
    ENC_FFN_UP           = auto()
    ENC_OUTPUT_NORM      = auto()
    NEXTN_EH_PROJ        = auto()   # nextn tensors (glm4moe)
    NEXTN_EMBED_TOKENS   = auto()   # nextn tensors (glm4moe)
    NEXTN_ENORM          = auto()   # nextn tensors (glm4moe)
    NEXTN_HNORM          = auto()   # nextn tensors (glm4moe)
    NEXTN_SHARED_HEAD_HEAD = auto() # nextn tensors (glm4moe)
    NEXTN_SHARED_HEAD_NORM = auto() # nextn tensors (glm4moe)
    INDEXER_K_NORM       = auto()
    INDEXER_PROJ         = auto()
    INDEXER_ATTN_K       = auto()
    INDEXER_ATTN_Q_B     = auto()
    INDEXER_Q_PROJ       = auto()
    INDEXER_Q_NORM       = auto()
    INDEXER_K_PROJ       = auto()
    INDEX_K_NORM         = auto()
    ENGRAM_EMBD          = auto()  # DeepSeek-V4.1 engram embedding table
    ENGRAM_K             = auto()  # DeepSeek-V4.1 engram key projection
    ENGRAM_Q             = auto()  # DeepSeek-V4.1 engram query projection
    ENGRAM_WKV           = auto()  # DeepSeek-V4.1 engram wkv projection
    ATTN_COMPRESSOR_APE  = auto()  # DeepSeek-V4 main-attention KV compressor
    ATTN_COMPRESSOR_WKV  = auto()
    ATTN_COMPRESSOR_WGATE = auto()
    ATTN_COMPRESSOR_NORM = auto()
    INDEXER_COMPRESSOR_APE = auto()  # DeepSeek-V4 indexer KV compressor
    INDEXER_COMPRESSOR_WKV = auto()
    INDEXER_COMPRESSOR_WGATE = auto()
    INDEXER_COMPRESSOR_NORM = auto()
    FFN_EXP_PROBS_B_VL   = auto()  # DeepSeek-V4 modality-specific router bias
    FFN_GATE_TID2EID     = auto()  # DeepSeek-V4 hash-routing table
    MTP_PRE_PROJ         = auto()
    MTP_POST_PROJ        = auto()
    MTP_TOKEN_ORDERING   = auto()
    MTP_CENTROIDS        = auto()
    DFLASH_FC            = auto()
    DFLASH_HIDDEN_NORM   = auto()
    DFLASH_AUX_HIDDEN_NORM = auto()
    DSPARK_MARKOV_W1     = auto() # DSpark Markov lookup matrix
    DSPARK_MARKOV_W2     = auto() # DSpark Markov projection matrix
    DSPARK_CONF_PROJ     = auto() # DSpark confidence projection
    DFLASH_ATTN_CONV_BASE = auto()
    DFLASH_ATTN_CONV_PROJ = auto()
    DFLASH_FFN_CONV_BASE  = auto()
    DFLASH_FFN_CONV_PROJ  = auto()
    DFLASH_SELECTOR_PREV  = auto()
    DFLASH_SELECTOR_NEXT  = auto()
    DFLASH_SELECTOR_HIDDEN = auto()
    ATTN_KV              = auto()
    ATTN_RES_SCORE       = auto()
    FFN_RES_SCORE        = auto()
    OUTPUT_RES_SCORE     = auto()
    FFN_ROUTED_DOWN      = auto()
    FFN_ROUTED_UP        = auto()
    FFN_ROUTED_NORM      = auto()
    ATTN_KV_NORM         = auto()
    ATTN_OUT_A           = auto()
    ATTN_OUT_B           = auto()
    HC_ATTN_FN           = auto()
    HC_ATTN_BASE         = auto()
    HC_ATTN_SCALE        = auto()
    HC_ATTN_CHART        = auto()
    HC_FFN_FN            = auto()
    HC_FFN_BASE          = auto()
    HC_FFN_SCALE         = auto()
    HC_FFN_CHART         = auto()
    # openPangu-2.0 (MoME causal-conv on MLA latents)
    ATTN_QA_CONV         = auto()
    ATTN_KV_CONV         = auto()   # compresskv_conv
    ATTN_O_CONV          = auto()
    # openPangu-2.0 (learned static param sink)
    ATTN_PARAM_SINK_KV   = auto()   # param_sink_compressed_kv
    ATTN_PARAM_SINK_K_PE = auto()   # param_sink_k_pe
    # openPangu-2.0 (mHC / Hyper-Connections: per-attn, per-mlp, global merge)
    MHC_ATTN_PHI         = auto()
    MHC_ATTN_ALPHA       = auto()
    MHC_ATTN_BETA        = auto()
    MHC_ATTN_GAMMA       = auto()
    MHC_MLP_PHI          = auto()
    MHC_MLP_ALPHA        = auto()
    MHC_MLP_BETA         = auto()
    MHC_MLP_GAMMA        = auto()
    MHC_MERGE_PHI        = auto()
    MHC_MERGE_ALPHA      = auto()   # branch_alpha_pre
    MHC_MERGE_BETA       = auto()   # branch_beta_pre
    MHC_MERGE_GAMMA      = auto()
    # openPangu-2.0 (sandwich norm: extra whole-block post-norm on a layer subset)
    BLOCK_POST_NORM      = auto()
    OUTPUT_RES_QUERY     = auto()
    ATTN_REL             = auto()
    ATTN_SINK_PROJ       = auto()
    ATTN_REL_BIAS        = auto()
    ATTN_Q_CLIP          = auto()
    ATTN_REL_CLIP        = auto()
    ATTN_K_CONV          = auto()
    ATTN_V_CONV          = auto()
    ATTN_K_CONV_PROJ     = auto()
    ATTN_V_CONV_PROJ     = auto()
    ATTN_POST_CONV       = auto()
    FFN_POST_CONV        = auto()
    ATTN_Q_INP_NORM      = auto()
    ATTN_K_INP_NORM      = auto()
    ATTN_V_INP_NORM      = auto()
    LOOP_Q_CTRL_DOWN     = auto()
    LOOP_Q_CTRL_FORGET   = auto()
    LOOP_Q_CTRL_GAIN     = auto()
    LOOP_K_CTRL_DOWN     = auto()
    LOOP_K_CTRL_FORGET   = auto()
    LOOP_K_CTRL_GAIN     = auto()
    LOOP_V_CTRL_DOWN     = auto()
    LOOP_V_CTRL_FORGET   = auto()
    LOOP_V_CTRL_GAIN     = auto()
    LOOP_FFN_CTRL_DOWN   = auto()
    LOOP_FFN_CTRL_FORGET = auto()
    LOOP_FFN_CTRL_GAIN   = auto()
    ATTN_RES_QUERY       = auto()
    FFN_RES_QUERY        = auto()
    LOOP_MSG_QUERY       = auto()

    # Dory (looped nGPT): raw learned per-channel scale parameters and residual rates
    OUTPUT_SCALE         = auto()
    ATTN_QK_SCALE        = auto()
    ATTN_GATE_SCALE      = auto()
    FFN_GATE_SCALE       = auto()
    FFN_UP_SCALE         = auto()
    RESIDUAL_ALPHA       = auto()

    LOOP_COND_UP         = auto()
    LOOP_COND_DOWN       = auto()
    LOOP_ENTRY_NORM      = auto()
    LOOP_ENTRY_GAMMA     = auto()
    LOOP_ENTRY_BETA      = auto()
    LOOP_INPUT_MIX       = auto()
    LOOP_EXIT_GATE       = auto()
    STATE_UPDATE         = auto()
    STATE_ALPHA          = auto()
    LOOP_GAMMA           = auto()
    LOOP_BETA            = auto()
    LOOP_GATE            = auto()
    LOOP_ADAPTER_GATE    = auto()
    LOOP_ADAPTER_DOWN    = auto()
    LOOP_ADAPTER_UP      = auto()

    HC_ATTN_READ         = auto()
    HC_ATTN_MIX          = auto()
    HC_ATTN_WRITE        = auto()
    HC_FFN_READ          = auto()
    HC_FFN_MIX           = auto()
    HC_FFN_WRITE         = auto()
    HC_MOE_READ          = auto()
    FFN_PRE_EXP_NORM     = auto()
    HC_HEAD_READ         = auto()
    FFN_LATENT_UP        = auto()
    FFN_LATENT_DOWN      = auto()
    INDEX_ATTN_Q_B       = auto()
    INDEX_ATTN_K         = auto()
    INDEX_PROJ           = auto()


MODEL_ARCH_NAMES: dict[MODEL_ARCH, str] = {
    MODEL_ARCH.INKLING2_LOOP:  "inkling2_loop",
    MODEL_ARCH.DORY:           "dory",
    MODEL_ARCH.DORY2:          "dory2",
    MODEL_ARCH.NEMOCHONK:      "nemochonk",
    MODEL_ARCH.STEP5:          "step5",
    MODEL_ARCH.QWEN35: 'qwen35',
    MODEL_ARCH.SENSENOVA_LOOP: 'sensenova_loop',
    MODEL_ARCH.QWEN4EXP: 'qwen4exp',

    MODEL_ARCH.LLAMA:          "llama",
    MODEL_ARCH.NANBEIGE:       "nanbeige",
    MODEL_ARCH.DECI:           "deci",
    MODEL_ARCH.FALCON:         "falcon",
    MODEL_ARCH.BAICHUAN:       "baichuan",
    MODEL_ARCH.GROK:           "grok",
    MODEL_ARCH.GPT2:           "gpt2",
    MODEL_ARCH.GPTJ:           "gptj",
    MODEL_ARCH.GPTNEOX:        "gptneox",
    MODEL_ARCH.MPT:            "mpt",
    MODEL_ARCH.STARCODER:      "starcoder",
    MODEL_ARCH.REFACT:         "refact",
    MODEL_ARCH.BERT:           "bert",
    MODEL_ARCH.NOMIC_BERT:     "nomic-bert",
    MODEL_ARCH.JINA_BERT_V2:   "jina-bert-v2",
    MODEL_ARCH.BLOOM:          "bloom",
    MODEL_ARCH.STABLELM:       "stablelm",
    MODEL_ARCH.QWEN:           "qwen",
    MODEL_ARCH.QWEN2:          "qwen2",
    MODEL_ARCH.QWEN2MOE:       "qwen2moe",
    MODEL_ARCH.QWEN3:          "qwen3",
    MODEL_ARCH.QWEN3MOE:       "qwen3moe",
    MODEL_ARCH.FLINT:          "flint",
    MODEL_ARCH.MELLUM:         "mellum",
    MODEL_ARCH.RAON1:          "raon1",
    MODEL_ARCH.RAON1_NANO:     "raon1nano",
    MODEL_ARCH.XING4_0:        "xing4_0",
    MODEL_ARCH.KIMI_K3:        "kimi-k3",
    MODEL_ARCH.PHI2:           "phi2",
    MODEL_ARCH.PHI3:           "phi3",
    MODEL_ARCH.PLAMO:          "plamo",
    MODEL_ARCH.CODESHELL:      "codeshell",
    MODEL_ARCH.ORION:          "orion",
    MODEL_ARCH.INTERNLM2:      "internlm2",
    MODEL_ARCH.MINICPM:        "minicpm",
    MODEL_ARCH.MINICPM5_MOE:   "minicpm5_moe",
    MODEL_ARCH.GEMMA:          "gemma",
    MODEL_ARCH.GEMMA2:         "gemma2",
    MODEL_ARCH.GEMMA3:         "gemma3",
    MODEL_ARCH.GEMMA4:         "gemma4",
    MODEL_ARCH.GEMMA4_MTP:     "gemma4_mtp",
    MODEL_ARCH.DFLASH:         "dflash",
    MODEL_ARCH.DFLASH2:        "dflash",
    MODEL_ARCH.DFLASH_DRAFT:   "dflash-draft",
    MODEL_ARCH.STARCODER2:     "starcoder2",
    MODEL_ARCH.MAMBA:          "mamba",
    MODEL_ARCH.XVERSE:         "xverse",
    MODEL_ARCH.COMMAND_R:      "command-r",
    MODEL_ARCH.COHERE2_MOE:    "cohere2_moe",
    MODEL_ARCH.DBRX:           "dbrx",
    MODEL_ARCH.OLMO:           "olmo",
    MODEL_ARCH.OPENELM:        "openelm",
    MODEL_ARCH.ARCTIC:         "arctic",
    MODEL_ARCH.DEEPSEEK2:      "deepseek2",
    MODEL_ARCH.DEEPSEEK4:      "deepseek4",
    MODEL_ARCH.DEEPSEEK41:     "deepseek41",
    MODEL_ARCH.CHATGLM:        "chatglm",
    MODEL_ARCH.GLM4_MOE:       "glm4moe",
    MODEL_ARCH.OPENPANGU:      "openpangu",
    MODEL_ARCH.BITNET:         "bitnet",
    MODEL_ARCH.BITNET_25:      "bitnet-25",
    MODEL_ARCH.T5:             "t5",
    MODEL_ARCH.T5ENCODER:      "t5encoder",
    MODEL_ARCH.JAIS:           "jais",
    MODEL_ARCH.DOTS1:          "dots1",
    MODEL_ARCH.ERNIE4_5:       "ernie4_5",
    MODEL_ARCH.ERNIE4_5_MOE:   "ernie4_5-moe",
    MODEL_ARCH.BAILINGMOE2:    "bailingmoe2",
    MODEL_ARCH.MINIMAXM2:      "minimax-m2",
    MODEL_ARCH.MINIMAXM3:      "minimax-m3",
    MODEL_ARCH.SMOLLM3:        "smollm3",
    MODEL_ARCH.SEED_OSS:       "seed_oss",
    MODEL_ARCH.LAGUNA:         "laguna",
    MODEL_ARCH.HY_V3:          "hy_v3",
    MODEL_ARCH.LFM2:           "lfm2",
    MODEL_ARCH.LFM2MOE:        "lfm2moe",
    MODEL_ARCH.LFM3:           "lfm3",
    MODEL_ARCH.MAPLE:          "maple",
    MODEL_ARCH.SPARK2_5:       "spark2_5",
}

TENSOR_NAMES: dict[MODEL_TENSOR, str] = {
    MODEL_TENSOR.ATTN_QKV_GATE: 'blk.{bid}.attn_qkv_gate',
    MODEL_TENSOR.HC_ATTN_DOWN: 'blk.{bid}.hc_attn_down',
    MODEL_TENSOR.HC_ATTN_DOWN_INJECT: 'blk.{bid}.hc_attn_down_inject',
    MODEL_TENSOR.HC_ATTN_INJECT: 'blk.{bid}.hc_attn_inject',
    MODEL_TENSOR.HC_ATTN_NORM: 'blk.{bid}.hc_attn_norm',
    MODEL_TENSOR.HC_ATTN_UP: 'blk.{bid}.hc_attn_up',
    MODEL_TENSOR.HC_FFN_DOWN: 'blk.{bid}.hc_ffn_down',
    MODEL_TENSOR.HC_FFN_DOWN_INJECT: 'blk.{bid}.hc_ffn_down_inject',
    MODEL_TENSOR.HC_FFN_INJECT: 'blk.{bid}.hc_ffn_inject',
    MODEL_TENSOR.HC_FFN_NORM: 'blk.{bid}.hc_ffn_norm',
    MODEL_TENSOR.HC_FFN_UP: 'blk.{bid}.hc_ffn_up',
    MODEL_TENSOR.HC_HEAD_DOWN: 'output_hc_down',
    MODEL_TENSOR.HC_HEAD_NORM: 'output_hc_norm',
    MODEL_TENSOR.HC_HEAD_UP: 'output_hc_up',
    MODEL_TENSOR.NEXTN_HC_HEAD_DOWN: 'blk.{bid}.nextn.hc_head_down',
    MODEL_TENSOR.NEXTN_HC_HEAD_NORM: 'blk.{bid}.nextn.hc_head_norm',
    MODEL_TENSOR.NEXTN_HC_HEAD_UP: 'blk.{bid}.nextn.hc_head_up',
    MODEL_TENSOR.PLE_CONV1D: 'blk.{bid}.ple_conv1d',
    MODEL_TENSOR.PLE_KEY: 'blk.{bid}.ple_key',
    MODEL_TENSOR.PLE_NORM_CONV: 'blk.{bid}.ple_norm_conv',
    MODEL_TENSOR.PLE_NORM_KEY: 'blk.{bid}.ple_norm_key',
    MODEL_TENSOR.PLE_NORM_QUERY: 'blk.{bid}.ple_norm_query',
    MODEL_TENSOR.PLE_VALUE: 'blk.{bid}.ple_value',
    MODEL_TENSOR.SSM_ALPHA: 'blk.{bid}.ssm_alpha',
    MODEL_TENSOR.SSM_BETA_ALPHA_CAT: 'blk.{bid}.ssm_beta_alpha',

    MODEL_TENSOR.OUTPUT_RES_QUERY:        "output_res_query",
    MODEL_TENSOR.ATTN_REL:                "blk.{bid}.attn_rel",
    MODEL_TENSOR.ATTN_SINK_PROJ:          "blk.{bid}.attn_sink_proj",
    MODEL_TENSOR.ATTN_REL_BIAS:           "blk.{bid}.attn_rel_bias",
    MODEL_TENSOR.ATTN_Q_CLIP:             "blk.{bid}.attn_q_clip",
    MODEL_TENSOR.ATTN_REL_CLIP:           "blk.{bid}.attn_rel_clip",
    MODEL_TENSOR.ATTN_K_CONV:             "blk.{bid}.attn_k_conv",
    MODEL_TENSOR.ATTN_V_CONV:             "blk.{bid}.attn_v_conv",
    MODEL_TENSOR.ATTN_K_CONV_PROJ:        "blk.{bid}.attn_k_conv_proj",
    MODEL_TENSOR.ATTN_V_CONV_PROJ:        "blk.{bid}.attn_v_conv_proj",
    MODEL_TENSOR.ATTN_POST_CONV:          "blk.{bid}.attn_post_conv",
    MODEL_TENSOR.FFN_POST_CONV:           "blk.{bid}.ffn_post_conv",
    MODEL_TENSOR.ATTN_Q_INP_NORM:         "blk.{bid}.attn_q_inp_norm",
    MODEL_TENSOR.ATTN_K_INP_NORM:         "blk.{bid}.attn_k_inp_norm",
    MODEL_TENSOR.ATTN_V_INP_NORM:         "blk.{bid}.attn_v_inp_norm",
    MODEL_TENSOR.LOOP_Q_CTRL_DOWN:        "blk.{bid}.loop_q_ctrl_down",
    MODEL_TENSOR.LOOP_Q_CTRL_FORGET:      "blk.{bid}.loop_q_ctrl_forget",
    MODEL_TENSOR.LOOP_Q_CTRL_GAIN:        "blk.{bid}.loop_q_ctrl_gain",
    MODEL_TENSOR.LOOP_K_CTRL_DOWN:        "blk.{bid}.loop_k_ctrl_down",
    MODEL_TENSOR.LOOP_K_CTRL_FORGET:      "blk.{bid}.loop_k_ctrl_forget",
    MODEL_TENSOR.LOOP_K_CTRL_GAIN:        "blk.{bid}.loop_k_ctrl_gain",
    MODEL_TENSOR.LOOP_V_CTRL_DOWN:        "blk.{bid}.loop_v_ctrl_down",
    MODEL_TENSOR.LOOP_V_CTRL_FORGET:      "blk.{bid}.loop_v_ctrl_forget",
    MODEL_TENSOR.LOOP_V_CTRL_GAIN:        "blk.{bid}.loop_v_ctrl_gain",
    MODEL_TENSOR.LOOP_FFN_CTRL_DOWN:      "blk.{bid}.loop_ffn_ctrl_down",
    MODEL_TENSOR.LOOP_FFN_CTRL_FORGET:    "blk.{bid}.loop_ffn_ctrl_forget",
    MODEL_TENSOR.LOOP_FFN_CTRL_GAIN:      "blk.{bid}.loop_ffn_ctrl_gain",
    MODEL_TENSOR.ATTN_RES_QUERY:          "blk.{bid}.attn_res_query",
    MODEL_TENSOR.FFN_RES_QUERY:           "blk.{bid}.ffn_res_query",
    MODEL_TENSOR.LOOP_MSG_QUERY:          "blk.{bid}.loop_msg_query",
    MODEL_TENSOR.OUTPUT_SCALE:            "output_scale",
    MODEL_TENSOR.ATTN_QK_SCALE:           "blk.{bid}.attn_qk_scale",
    MODEL_TENSOR.ATTN_GATE_SCALE:         "blk.{bid}.attn_gate_scale",
    MODEL_TENSOR.FFN_GATE_SCALE:          "blk.{bid}.ffn_gate_scale",
    MODEL_TENSOR.FFN_UP_SCALE:            "blk.{bid}.ffn_up_scale",
    MODEL_TENSOR.RESIDUAL_ALPHA:          "blk.{bid}.residual_alpha",
    MODEL_TENSOR.LOOP_COND_UP:            "loop_cond_up",
    MODEL_TENSOR.LOOP_COND_DOWN:          "loop_cond_down",
    MODEL_TENSOR.LOOP_ENTRY_NORM:         "loop_entry_norm",
    MODEL_TENSOR.LOOP_ENTRY_GAMMA:        "loop_entry_gamma",
    MODEL_TENSOR.LOOP_ENTRY_BETA:         "loop_entry_beta",
    MODEL_TENSOR.LOOP_INPUT_MIX:          "loop_input_mix",
    MODEL_TENSOR.LOOP_EXIT_GATE:          "loop_exit_gate",
    MODEL_TENSOR.STATE_UPDATE:            "state_update",
    MODEL_TENSOR.STATE_ALPHA:             "state_alpha",
    MODEL_TENSOR.LOOP_GAMMA:              "blk.{bid}.loop_gamma",
    MODEL_TENSOR.LOOP_BETA:               "blk.{bid}.loop_beta",
    MODEL_TENSOR.LOOP_GATE:               "blk.{bid}.loop_gate",
    MODEL_TENSOR.LOOP_ADAPTER_GATE:       "blk.{bid}.loop_adapter_gate",
    MODEL_TENSOR.LOOP_ADAPTER_DOWN:       "blk.{bid}.loop_adapter_down",
    MODEL_TENSOR.LOOP_ADAPTER_UP:         "blk.{bid}.loop_adapter_up",
    MODEL_TENSOR.TOKEN_EMBD:           "token_embd",
    MODEL_TENSOR.TOKEN_EMBD_NORM:      "token_embd_norm",
    MODEL_TENSOR.TOKEN_TYPES:          "token_types",
    MODEL_TENSOR.POS_EMBD:             "position_embd",
    MODEL_TENSOR.OUTPUT_NORM:          "output_norm",
    MODEL_TENSOR.OUTPUT:               "output",
    MODEL_TENSOR.HC_HEAD_FN:           "output_hc_fn",
    MODEL_TENSOR.HC_HEAD_BASE:         "output_hc_base",
    MODEL_TENSOR.HC_HEAD_SCALE:        "output_hc_scale",
    MODEL_TENSOR.ROPE_FREQS:           "rope_freqs",
    MODEL_TENSOR.ROPE_FACTORS_LONG:    "rope_factors_long",
    MODEL_TENSOR.ROPE_FACTORS_SHORT:   "rope_factors_short",
    MODEL_TENSOR.ATTN_NORM:            "blk.{bid}.attn_norm",
    MODEL_TENSOR.ATTN_RES_SCORE:       "blk.{bid}.attn_res_score",
    MODEL_TENSOR.FFN_RES_SCORE:        "blk.{bid}.ffn_res_score",
    MODEL_TENSOR.OUTPUT_RES_SCORE:     "output_res_score",
    MODEL_TENSOR.FFN_ROUTED_DOWN:      "blk.{bid}.ffn_routed_down",
    MODEL_TENSOR.FFN_ROUTED_UP:        "blk.{bid}.ffn_routed_up",
    MODEL_TENSOR.FFN_ROUTED_NORM:      "blk.{bid}.ffn_routed_norm",
    MODEL_TENSOR.ATTN_NORM_2:          "blk.{bid}.attn_norm_2",
    MODEL_TENSOR.ATTN_QKV:             "blk.{bid}.attn_qkv",
    MODEL_TENSOR.ATTN_Q:               "blk.{bid}.attn_q",
    MODEL_TENSOR.ATTN_K:               "blk.{bid}.attn_k",
    MODEL_TENSOR.ATTN_V:               "blk.{bid}.attn_v",
    MODEL_TENSOR.ATTN_OUT:             "blk.{bid}.attn_output",
    MODEL_TENSOR.ATTN_ROT_EMBD:        "blk.{bid}.attn_rot_embd",
    MODEL_TENSOR.ATTN_Q_NORM:          "blk.{bid}.attn_q_norm",
    MODEL_TENSOR.ATTN_K_NORM:          "blk.{bid}.attn_k_norm",
    MODEL_TENSOR.ATTN_SINKS:           "blk.{bid}.attn_sinks",
    MODEL_TENSOR.ATTN_OUT_NORM:        "blk.{bid}.attn_output_norm",
    MODEL_TENSOR.ATTN_POST_NORM:       "blk.{bid}.post_attention_norm",
    MODEL_TENSOR.ATTN_GATE:            "blk.{bid}.attn_gate",
    MODEL_TENSOR.FFN_GATE_INP:         "blk.{bid}.ffn_gate_inp",
    MODEL_TENSOR.FFN_GATE_INP_SHEXP:   "blk.{bid}.ffn_gate_inp_shexp",
    MODEL_TENSOR.FFN_NORM:             "blk.{bid}.ffn_norm",
    MODEL_TENSOR.FFN_PRE_NORM:         "blk.{bid}.ffn_norm",
    MODEL_TENSOR.FFN_PRE_NORM_2:       "blk.{bid}.pre_ffw_norm_2",
    MODEL_TENSOR.FFN_POST_NORM:        "blk.{bid}.post_ffw_norm",
    MODEL_TENSOR.FFN_POST_NORM_1:      "blk.{bid}.post_ffw_norm_1",
    MODEL_TENSOR.FFN_POST_NORM_2:      "blk.{bid}.post_ffw_norm_2",
    MODEL_TENSOR.FFN_GATE:             "blk.{bid}.ffn_gate",
    MODEL_TENSOR.FFN_DOWN:             "blk.{bid}.ffn_down",
    MODEL_TENSOR.FFN_UP:               "blk.{bid}.ffn_up",
    MODEL_TENSOR.FFN_GATE_SHEXP:       "blk.{bid}.ffn_gate_shexp",
    MODEL_TENSOR.FFN_DOWN_SHEXP:       "blk.{bid}.ffn_down_shexp",
    MODEL_TENSOR.FFN_UP_SHEXP:         "blk.{bid}.ffn_up_shexp",
    MODEL_TENSOR.FFN_EFFORT_STEER:     "blk.{bid}.ffn_effort_steer",
    MODEL_TENSOR.FFN_ACT:              "blk.{bid}.ffn",
    MODEL_TENSOR.FFN_NORM_EXP:         "blk.{bid}.ffn_norm_exps",
    MODEL_TENSOR.FFN_GATE_EXP:         "blk.{bid}.ffn_gate_exps",
    MODEL_TENSOR.FFN_DOWN_EXP:         "blk.{bid}.ffn_down_exps",
    MODEL_TENSOR.FFN_UP_EXP:           "blk.{bid}.ffn_up_exps",
    MODEL_TENSOR.FFN_GATE_UP_EXP:      "blk.{bid}.ffn_gate_up_exps",
    MODEL_TENSOR.FFN_EXP_PROBS_B:      "blk.{bid}.exp_probs_b",
    MODEL_TENSOR.LAYER_OUT_NORM:       "blk.{bid}.layer_output_norm",
    MODEL_TENSOR.LAYER_OUT_SCALE:      "blk.{bid}.layer_output_scale",
    MODEL_TENSOR.PER_LAYER_TOKEN_EMBD: "per_layer_token_embd",
    MODEL_TENSOR.PER_LAYER_MODEL_PROJ: "per_layer_model_proj",
    MODEL_TENSOR.PER_LAYER_INP_GATE:   "blk.{bid}.inp_gate",
    MODEL_TENSOR.PER_LAYER_PROJ:       "blk.{bid}.proj",
    MODEL_TENSOR.PER_LAYER_PROJ_NORM:  "per_layer_proj_norm",
    MODEL_TENSOR.PER_LAYER_POST_NORM:  "blk.{bid}.post_norm",
    MODEL_TENSOR.SSM_IN:               "blk.{bid}.ssm_in",
    MODEL_TENSOR.SSM_CONV1D:           "blk.{bid}.ssm_conv1d",
    MODEL_TENSOR.SSM_X:                "blk.{bid}.ssm_x",
    MODEL_TENSOR.SSM_DT:               "blk.{bid}.ssm_dt",
    MODEL_TENSOR.SSM_A:                "blk.{bid}.ssm_a",
    MODEL_TENSOR.SSM_D:                "blk.{bid}.ssm_d",
    MODEL_TENSOR.SSM_OUT:              "blk.{bid}.ssm_out",
    MODEL_TENSOR.SSM_CONV1D_Q:         "blk.{bid}.ssm_conv1d_q",
    MODEL_TENSOR.SSM_CONV1D_K:         "blk.{bid}.ssm_conv1d_k",
    MODEL_TENSOR.SSM_CONV1D_V:         "blk.{bid}.ssm_conv1d_v",
    MODEL_TENSOR.SSM_F_A:              "blk.{bid}.ssm_f_a",
    MODEL_TENSOR.SSM_F_B:              "blk.{bid}.ssm_f_b",
    MODEL_TENSOR.SSM_BETA:             "blk.{bid}.ssm_beta",
    MODEL_TENSOR.SSM_RDA:              "blk.{bid}.ssm_rda",
    MODEL_TENSOR.SSM_G:                "blk.{bid}.ssm_g",
    MODEL_TENSOR.SSM_NORM:             "blk.{bid}.ssm_norm",
    MODEL_TENSOR.SHORTCONV_CONV:       "blk.{bid}.shortconv.conv",
    MODEL_TENSOR.SHORTCONV_INPROJ:     "blk.{bid}.shortconv.in_proj",
    MODEL_TENSOR.SHORTCONV_OUTPROJ:    "blk.{bid}.shortconv.out_proj",
    MODEL_TENSOR.ATTN_Q_A:             "blk.{bid}.attn_q_a",
    MODEL_TENSOR.ATTN_Q_B:             "blk.{bid}.attn_q_b",
    MODEL_TENSOR.ATTN_KV_A_MQA:        "blk.{bid}.attn_kv_a_mqa",
    MODEL_TENSOR.ATTN_KV_B:            "blk.{bid}.attn_kv_b",
    MODEL_TENSOR.ATTN_K_B:             "blk.{bid}.attn_k_b",
    MODEL_TENSOR.ATTN_V_B:             "blk.{bid}.attn_v_b",
    MODEL_TENSOR.ATTN_Q_A_NORM:        "blk.{bid}.attn_q_a_norm",
    MODEL_TENSOR.ATTN_KV_A_NORM:       "blk.{bid}.attn_kv_a_norm",
    MODEL_TENSOR.ATTN_KV:              "blk.{bid}.attn_kv",
    MODEL_TENSOR.ATTN_KV_NORM:         "blk.{bid}.attn_kv_a_norm",
    MODEL_TENSOR.ATTN_OUT_A:           "blk.{bid}.attn_output_a",
    MODEL_TENSOR.ATTN_OUT_B:           "blk.{bid}.attn_output_b",
    MODEL_TENSOR.HC_ATTN_FN:           "blk.{bid}.hc_attn_fn",
    MODEL_TENSOR.HC_ATTN_BASE:         "blk.{bid}.hc_attn_base",
    MODEL_TENSOR.HC_ATTN_SCALE:        "blk.{bid}.hc_attn_scale",
    MODEL_TENSOR.HC_ATTN_CHART:        "blk.{bid}.hc_attn_chart",
    MODEL_TENSOR.HC_FFN_FN:            "blk.{bid}.hc_ffn_fn",
    MODEL_TENSOR.HC_FFN_BASE:          "blk.{bid}.hc_ffn_base",
    MODEL_TENSOR.HC_FFN_SCALE:         "blk.{bid}.hc_ffn_scale",
    MODEL_TENSOR.HC_FFN_CHART:         "blk.{bid}.hc_ffn_chart",
    MODEL_TENSOR.ATTN_SUB_NORM:        "blk.{bid}.attn_sub_norm",
    MODEL_TENSOR.FFN_SUB_NORM:         "blk.{bid}.ffn_sub_norm",
    MODEL_TENSOR.DEC_ATTN_NORM:        "dec.blk.{bid}.attn_norm",
    MODEL_TENSOR.DEC_ATTN_Q:           "dec.blk.{bid}.attn_q",
    MODEL_TENSOR.DEC_ATTN_K:           "dec.blk.{bid}.attn_k",
    MODEL_TENSOR.DEC_ATTN_V:           "dec.blk.{bid}.attn_v",
    MODEL_TENSOR.DEC_ATTN_OUT:         "dec.blk.{bid}.attn_o",
    MODEL_TENSOR.DEC_ATTN_REL_B:       "dec.blk.{bid}.attn_rel_b",
    MODEL_TENSOR.DEC_CROSS_ATTN_NORM:  "dec.blk.{bid}.cross_attn_norm",
    MODEL_TENSOR.DEC_CROSS_ATTN_Q:     "dec.blk.{bid}.cross_attn_q",
    MODEL_TENSOR.DEC_CROSS_ATTN_K:     "dec.blk.{bid}.cross_attn_k",
    MODEL_TENSOR.DEC_CROSS_ATTN_V:     "dec.blk.{bid}.cross_attn_v",
    MODEL_TENSOR.DEC_CROSS_ATTN_OUT:   "dec.blk.{bid}.cross_attn_o",
    MODEL_TENSOR.DEC_CROSS_ATTN_REL_B: "dec.blk.{bid}.cross_attn_rel_b",
    MODEL_TENSOR.DEC_FFN_NORM:         "dec.blk.{bid}.ffn_norm",
    MODEL_TENSOR.DEC_FFN_GATE:         "dec.blk.{bid}.ffn_gate",
    MODEL_TENSOR.DEC_FFN_DOWN:         "dec.blk.{bid}.ffn_down",
    MODEL_TENSOR.DEC_FFN_UP:           "dec.blk.{bid}.ffn_up",
    MODEL_TENSOR.DEC_OUTPUT_NORM:      "dec.output_norm",
    MODEL_TENSOR.ENC_ATTN_NORM:        "enc.blk.{bid}.attn_norm",
    MODEL_TENSOR.ENC_ATTN_Q:           "enc.blk.{bid}.attn_q",
    MODEL_TENSOR.ENC_ATTN_K:           "enc.blk.{bid}.attn_k",
    MODEL_TENSOR.ENC_ATTN_V:           "enc.blk.{bid}.attn_v",
    MODEL_TENSOR.ENC_ATTN_OUT:         "enc.blk.{bid}.attn_o",
    MODEL_TENSOR.ENC_ATTN_REL_B:       "enc.blk.{bid}.attn_rel_b",
    MODEL_TENSOR.ENC_FFN_NORM:         "enc.blk.{bid}.ffn_norm",
    MODEL_TENSOR.ENC_FFN_GATE:         "enc.blk.{bid}.ffn_gate",
    MODEL_TENSOR.ENC_FFN_DOWN:         "enc.blk.{bid}.ffn_down",
    MODEL_TENSOR.ENC_FFN_UP:           "enc.blk.{bid}.ffn_up",
    MODEL_TENSOR.ENC_OUTPUT_NORM:      "enc.output_norm",
    # NextN/MTP
    MODEL_TENSOR.NEXTN_EH_PROJ:             "blk.{bid}.nextn.eh_proj",
    MODEL_TENSOR.NEXTN_EMBED_TOKENS:        "blk.{bid}.nextn.embed_tokens",
    MODEL_TENSOR.NEXTN_ENORM:               "blk.{bid}.nextn.enorm",
    MODEL_TENSOR.NEXTN_HNORM:               "blk.{bid}.nextn.hnorm",
    MODEL_TENSOR.NEXTN_SHARED_HEAD_HEAD:    "blk.{bid}.nextn.shared_head_head",
    MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM:    "blk.{bid}.nextn.shared_head_norm",
    MODEL_TENSOR.INDEXER_K_NORM:            "blk.{bid}.indexer.k_norm",
    MODEL_TENSOR.INDEXER_PROJ:              "blk.{bid}.indexer.proj",
    MODEL_TENSOR.INDEXER_ATTN_K:            "blk.{bid}.indexer.attn_k",
    MODEL_TENSOR.INDEXER_ATTN_Q_B:          "blk.{bid}.indexer.attn_q_b",
    MODEL_TENSOR.INDEXER_Q_PROJ:            "blk.{bid}.indexer.q_proj",
    MODEL_TENSOR.INDEXER_Q_NORM:            "blk.{bid}.indexer.q_norm",
    MODEL_TENSOR.INDEXER_K_PROJ:            "blk.{bid}.indexer.k_proj",
    MODEL_TENSOR.INDEX_K_NORM:              "blk.{bid}.indexer.k_norm",
    MODEL_TENSOR.ENGRAM_EMBD:               "blk.{bid}.engram_embd",
    MODEL_TENSOR.ENGRAM_K:                  "blk.{bid}.engram_k",
    MODEL_TENSOR.ENGRAM_Q:                  "blk.{bid}.engram_q",
    MODEL_TENSOR.ENGRAM_WKV:                "blk.{bid}.engram_wkv",
    MODEL_TENSOR.ATTN_COMPRESSOR_APE:       "blk.{bid}.attn_compressor_ape",
    MODEL_TENSOR.ATTN_COMPRESSOR_WKV:       "blk.{bid}.attn_compressor_kv",
    MODEL_TENSOR.ATTN_COMPRESSOR_WGATE:     "blk.{bid}.attn_compressor_gate",
    MODEL_TENSOR.ATTN_COMPRESSOR_NORM:      "blk.{bid}.attn_compressor_norm",
    MODEL_TENSOR.INDEXER_COMPRESSOR_APE:    "blk.{bid}.indexer_compressor_ape",
    MODEL_TENSOR.INDEXER_COMPRESSOR_WKV:    "blk.{bid}.indexer_compressor_kv",
    MODEL_TENSOR.INDEXER_COMPRESSOR_WGATE:  "blk.{bid}.indexer_compressor_gate",
    MODEL_TENSOR.INDEXER_COMPRESSOR_NORM:   "blk.{bid}.indexer_compressor_norm",
    MODEL_TENSOR.FFN_EXP_PROBS_B_VL:        "blk.{bid}.exp_probs_b_vl",
    MODEL_TENSOR.FFN_GATE_TID2EID:          "blk.{bid}.ffn_gate_tid2eid",
    MODEL_TENSOR.MTP_PRE_PROJ:              "mtp_pre_proj",
    MODEL_TENSOR.MTP_POST_PROJ:             "mtp_post_proj",
    MODEL_TENSOR.MTP_TOKEN_ORDERING:        "mtp_token_ordering",
    MODEL_TENSOR.MTP_CENTROIDS:             "mtp_centroids",
    MODEL_TENSOR.DFLASH_FC:                 "dflash_fc",
    MODEL_TENSOR.DFLASH_HIDDEN_NORM:        "dflash_hidden_norm",
    MODEL_TENSOR.DFLASH_AUX_HIDDEN_NORM:    "dflash_aux_hidden_norm.{bid}",
    MODEL_TENSOR.DSPARK_MARKOV_W1:          "markov_w1",
    MODEL_TENSOR.DSPARK_MARKOV_W2:          "markov_w2",
    MODEL_TENSOR.DSPARK_CONF_PROJ:          "conf_proj",
    MODEL_TENSOR.DFLASH_ATTN_CONV_BASE:     "blk.{bid}.attn_conv_base",
    MODEL_TENSOR.DFLASH_ATTN_CONV_PROJ:     "blk.{bid}.attn_conv_proj",
    MODEL_TENSOR.DFLASH_FFN_CONV_BASE:      "blk.{bid}.ffn_conv_base",
    MODEL_TENSOR.DFLASH_FFN_CONV_PROJ:      "blk.{bid}.ffn_conv_proj",
    MODEL_TENSOR.DFLASH_SELECTOR_PREV:      "selector_predecessor",
    MODEL_TENSOR.DFLASH_SELECTOR_NEXT:      "selector_successor",
    MODEL_TENSOR.DFLASH_SELECTOR_HIDDEN:    "selector_hidden",
    # openPangu-2.0
    MODEL_TENSOR.INDEXER_K_NORM:            "blk.{bid}.attn_indexer_k_norm",
    MODEL_TENSOR.INDEXER_PROJ:              "blk.{bid}.attn_indexer_weights_proj",
    MODEL_TENSOR.INDEXER_ATTN_K:            "blk.{bid}.attn_indexer_k",
    MODEL_TENSOR.INDEXER_ATTN_Q_B:          "blk.{bid}.attn_indexer_q_b",
    MODEL_TENSOR.ATTN_QA_CONV:              "blk.{bid}.attn_qa_conv",
    MODEL_TENSOR.ATTN_KV_CONV:              "blk.{bid}.attn_compresskv_conv",
    MODEL_TENSOR.ATTN_O_CONV:               "blk.{bid}.attn_o_conv",
    MODEL_TENSOR.ATTN_PARAM_SINK_KV:        "blk.{bid}.attn_param_sink_kv",
    MODEL_TENSOR.ATTN_PARAM_SINK_K_PE:      "blk.{bid}.attn_param_sink_k_pe",
    MODEL_TENSOR.MHC_ATTN_PHI:              "blk.{bid}.attn_mhc_phi",
    MODEL_TENSOR.MHC_ATTN_ALPHA:            "blk.{bid}.attn_mhc_alpha",
    MODEL_TENSOR.MHC_ATTN_BETA:             "blk.{bid}.attn_mhc_beta",
    MODEL_TENSOR.MHC_ATTN_GAMMA:            "blk.{bid}.attn_mhc_gamma",
    MODEL_TENSOR.MHC_MLP_PHI:               "blk.{bid}.mlp_mhc_phi",
    MODEL_TENSOR.MHC_MLP_ALPHA:             "blk.{bid}.mlp_mhc_alpha",
    MODEL_TENSOR.MHC_MLP_BETA:              "blk.{bid}.mlp_mhc_beta",
    MODEL_TENSOR.MHC_MLP_GAMMA:             "blk.{bid}.mlp_mhc_gamma",
    MODEL_TENSOR.MHC_MERGE_PHI:             "merge_mhc_phi",
    MODEL_TENSOR.MHC_MERGE_ALPHA:           "merge_mhc_alpha",
    MODEL_TENSOR.MHC_MERGE_BETA:            "merge_mhc_beta",
    MODEL_TENSOR.MHC_MERGE_GAMMA:           "merge_mhc_gamma",
    MODEL_TENSOR.BLOCK_POST_NORM:           "blk.{bid}.block_post_norm",
    MODEL_TENSOR.HC_ATTN_READ:              "blk.{bid}.hc_attn_read",
    MODEL_TENSOR.HC_ATTN_MIX:               "blk.{bid}.hc_attn_mix",
    MODEL_TENSOR.HC_ATTN_WRITE:             "blk.{bid}.hc_attn_write",
    MODEL_TENSOR.HC_FFN_READ:               "blk.{bid}.hc_ffn_read",
    MODEL_TENSOR.HC_FFN_MIX:                "blk.{bid}.hc_ffn_mix",
    MODEL_TENSOR.HC_FFN_WRITE:              "blk.{bid}.hc_ffn_write",
    MODEL_TENSOR.HC_MOE_READ:               "blk.{bid}.hc_moe_read",
    MODEL_TENSOR.FFN_PRE_EXP_NORM:          "blk.{bid}.ffn_pre_exp_norm",
    MODEL_TENSOR.HC_HEAD_READ:              "hc_head_read",
    MODEL_TENSOR.FFN_LATENT_UP:             "blk.{bid}.ffn_latent_up",
    MODEL_TENSOR.FFN_LATENT_DOWN:           "blk.{bid}.ffn_latent_down",
    MODEL_TENSOR.INDEX_ATTN_Q_B:            "blk.{bid}.indexer.attn_q_b",
    MODEL_TENSOR.INDEX_ATTN_K:              "blk.{bid}.indexer.attn_k",
    MODEL_TENSOR.INDEX_PROJ:                "blk.{bid}.indexer.proj",
}

MODEL_TENSORS: dict[MODEL_ARCH, list[MODEL_TENSOR]] = {
    MODEL_ARCH.STEP5: [
        MODEL_TENSOR.TOKEN_EMBD, MODEL_TENSOR.OUTPUT_NORM, MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS, MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q, MODEL_TENSOR.ATTN_Q_NORM, MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM, MODEL_TENSOR.ATTN_V, MODEL_TENSOR.ATTN_GATE,
        MODEL_TENSOR.ATTN_OUT, MODEL_TENSOR.FFN_NORM, MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN, MODEL_TENSOR.FFN_UP, MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP, MODEL_TENSOR.FFN_DOWN_EXP, MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_GATE_SHEXP, MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP, MODEL_TENSOR.FFN_EXP_PROBS_B,
    ],
    MODEL_ARCH.QWEN4EXP: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.HC_HEAD_NORM,
        MODEL_TENSOR.HC_HEAD_DOWN,
        MODEL_TENSOR.HC_HEAD_UP,
        MODEL_TENSOR.HC_ATTN_NORM,
        MODEL_TENSOR.HC_ATTN_DOWN,
        MODEL_TENSOR.HC_ATTN_UP,
        MODEL_TENSOR.HC_ATTN_INJECT,
        MODEL_TENSOR.HC_FFN_NORM,
        MODEL_TENSOR.HC_FFN_DOWN,
        MODEL_TENSOR.HC_FFN_UP,
        MODEL_TENSOR.HC_FFN_INJECT,
        MODEL_TENSOR.HC_ATTN_DOWN_INJECT,
        MODEL_TENSOR.HC_FFN_DOWN_INJECT,
        MODEL_TENSOR.ATTN_QKV_GATE,
        MODEL_TENSOR.SSM_BETA_ALPHA_CAT,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.INDEXER_Q_PROJ,
        MODEL_TENSOR.INDEXER_K_PROJ,
        MODEL_TENSOR.INDEXER_Q_NORM,
        MODEL_TENSOR.INDEX_K_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_GATE,
        MODEL_TENSOR.SSM_A,
        MODEL_TENSOR.SSM_CONV1D,
        MODEL_TENSOR.SSM_DT,
        MODEL_TENSOR.SSM_NORM,
        MODEL_TENSOR.SSM_BETA,
        MODEL_TENSOR.SSM_ALPHA,
        MODEL_TENSOR.SSM_OUT,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_INP_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_GATE_UP_EXP,
        MODEL_TENSOR.PER_LAYER_TOKEN_EMBD,
        MODEL_TENSOR.PLE_KEY,
        MODEL_TENSOR.PLE_VALUE,
        MODEL_TENSOR.PLE_NORM_KEY,
        MODEL_TENSOR.PLE_NORM_QUERY,
        MODEL_TENSOR.PLE_NORM_CONV,
        MODEL_TENSOR.PLE_CONV1D,
        MODEL_TENSOR.NEXTN_EH_PROJ,
        MODEL_TENSOR.NEXTN_ENORM,
        MODEL_TENSOR.NEXTN_HNORM,
        MODEL_TENSOR.NEXTN_HC_HEAD_NORM,
        MODEL_TENSOR.NEXTN_HC_HEAD_DOWN,
        MODEL_TENSOR.NEXTN_HC_HEAD_UP,
    ],
    MODEL_ARCH.QWEN35: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_POST_NORM,
        MODEL_TENSOR.ATTN_GATE,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.SSM_A,
        MODEL_TENSOR.SSM_CONV1D,
        MODEL_TENSOR.SSM_DT,
        MODEL_TENSOR.SSM_NORM,
        MODEL_TENSOR.SSM_BETA,
        MODEL_TENSOR.SSM_ALPHA,
        MODEL_TENSOR.SSM_OUT,
        MODEL_TENSOR.NEXTN_EH_PROJ,
        MODEL_TENSOR.NEXTN_EMBED_TOKENS,
        MODEL_TENSOR.NEXTN_ENORM,
        MODEL_TENSOR.NEXTN_HNORM,
        MODEL_TENSOR.NEXTN_SHARED_HEAD_HEAD,
        MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM,
    ],
    MODEL_ARCH.SENSENOVA_LOOP: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_POST_NORM,
        MODEL_TENSOR.ATTN_GATE,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.SSM_A,
        MODEL_TENSOR.SSM_CONV1D,
        MODEL_TENSOR.SSM_DT,
        MODEL_TENSOR.SSM_NORM,
        MODEL_TENSOR.SSM_BETA,
        MODEL_TENSOR.SSM_ALPHA,
        MODEL_TENSOR.SSM_OUT,
        MODEL_TENSOR.HC_ATTN_FN,
        MODEL_TENSOR.HC_FFN_FN,
        MODEL_TENSOR.NEXTN_EH_PROJ,
        MODEL_TENSOR.NEXTN_ENORM,
        MODEL_TENSOR.NEXTN_HNORM,
        MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM,
    ],
    MODEL_ARCH.LLAMA: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
    ],
    MODEL_ARCH.DECI: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
    ],
    MODEL_ARCH.GROK: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.ATTN_OUT_NORM,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_POST_NORM,
        MODEL_TENSOR.LAYER_OUT_NORM,
    ],
    MODEL_ARCH.GPTNEOX: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.FALCON: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_NORM_2,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.BAICHUAN: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.STARCODER: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.POS_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.BERT: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.TOKEN_EMBD_NORM,
        MODEL_TENSOR.TOKEN_TYPES,
        MODEL_TENSOR.POS_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.ATTN_OUT_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.LAYER_OUT_NORM,
    ],
    MODEL_ARCH.NOMIC_BERT: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.TOKEN_EMBD_NORM,
        MODEL_TENSOR.TOKEN_TYPES,
        MODEL_TENSOR.POS_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.ATTN_OUT_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.LAYER_OUT_NORM,
    ],
    MODEL_ARCH.JINA_BERT_V2: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.TOKEN_EMBD_NORM,
        MODEL_TENSOR.TOKEN_TYPES,
        MODEL_TENSOR.ATTN_NORM_2,
        MODEL_TENSOR.ATTN_OUT_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.LAYER_OUT_NORM,
    ],
    MODEL_ARCH.MPT: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_ACT,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.POS_EMBD,
    ],
    MODEL_ARCH.GPTJ: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.REFACT: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.BLOOM: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.TOKEN_EMBD_NORM,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.STABLELM: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K_NORM,
    ],
    MODEL_ARCH.QWEN: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.QWEN2: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.QWEN2MOE: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_GATE_INP_SHEXP,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
    ],
    MODEL_ARCH.QWEN3: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.QWEN3MOE: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
    ],
    MODEL_ARCH.FLINT: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_SINKS,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
        MODEL_TENSOR.FFN_GATE_INP_SHEXP,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_DOWN,
    ],
    MODEL_ARCH.MELLUM: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
    ],
    MODEL_ARCH.PLAMO: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.GPT2: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.POS_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.PHI2: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.PHI3: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FACTORS_LONG,
        MODEL_TENSOR.ROPE_FACTORS_SHORT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.CODESHELL: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.POS_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.ORION: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.INTERNLM2: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.MINICPM: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
    ],
    MODEL_ARCH.MINICPM5_MOE: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_GATE,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
    ],
    MODEL_ARCH.GEMMA: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_NORM,
    ],
    MODEL_ARCH.GEMMA2: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_POST_NORM,
        MODEL_TENSOR.FFN_PRE_NORM,
        MODEL_TENSOR.FFN_POST_NORM,
    ],
    MODEL_ARCH.GEMMA4: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_POST_NORM,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_PRE_NORM_2,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_POST_NORM,
        MODEL_TENSOR.FFN_POST_NORM_1,
        MODEL_TENSOR.FFN_POST_NORM_2,
        MODEL_TENSOR.FFN_GATE_UP_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.LAYER_OUT_SCALE,
        MODEL_TENSOR.PER_LAYER_TOKEN_EMBD,
        MODEL_TENSOR.PER_LAYER_MODEL_PROJ,
        MODEL_TENSOR.PER_LAYER_INP_GATE,
        MODEL_TENSOR.PER_LAYER_PROJ,
        MODEL_TENSOR.PER_LAYER_PROJ_NORM,
        MODEL_TENSOR.PER_LAYER_POST_NORM,
    ],
    MODEL_ARCH.GEMMA4_MTP: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_POST_NORM,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_POST_NORM,
        MODEL_TENSOR.LAYER_OUT_SCALE,
        MODEL_TENSOR.MTP_PRE_PROJ,
        MODEL_TENSOR.MTP_POST_PROJ,
        MODEL_TENSOR.MTP_TOKEN_ORDERING,
        MODEL_TENSOR.MTP_CENTROIDS,
    ],
    MODEL_ARCH.STARCODER2: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.LFM2: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.TOKEN_EMBD_NORM,
        MODEL_TENSOR.SHORTCONV_CONV,
        MODEL_TENSOR.SHORTCONV_INPROJ,
        MODEL_TENSOR.SHORTCONV_OUTPROJ,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
    ],
    MODEL_ARCH.LFM2MOE: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.TOKEN_EMBD_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.SHORTCONV_CONV,
        MODEL_TENSOR.SHORTCONV_INPROJ,
        MODEL_TENSOR.SHORTCONV_OUTPROJ,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.ATTN_NORM,        # operator_norm
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_GATE_UP_EXP,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
    ],
    MODEL_ARCH.LFM3: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_POST_NORM,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_GATE,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_POST_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.SHORTCONV_CONV,
        MODEL_TENSOR.SHORTCONV_INPROJ,
        MODEL_TENSOR.SHORTCONV_OUTPROJ,
    ],
    MODEL_ARCH.MAPLE: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
    ],
    MODEL_ARCH.SPARK2_5: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_GATE,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.MAMBA: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.SSM_IN,
        MODEL_TENSOR.SSM_CONV1D,
        MODEL_TENSOR.SSM_X,
        MODEL_TENSOR.SSM_DT,
        MODEL_TENSOR.SSM_A,
        MODEL_TENSOR.SSM_D,
        MODEL_TENSOR.SSM_OUT,
    ],
    MODEL_ARCH.XVERSE: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.COMMAND_R: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_Q_NORM,
    ],
    MODEL_ARCH.COHERE2_MOE: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
    ],
    MODEL_ARCH.DBRX: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_OUT_NORM,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
    ],
    MODEL_ARCH.OLMO: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.OPENELM: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.ARCTIC: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_NORM_EXP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
    ],
    MODEL_ARCH.DEEPSEEK2: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_A,
        MODEL_TENSOR.ATTN_Q_B,
        MODEL_TENSOR.ATTN_KV_A_MQA,
        MODEL_TENSOR.ATTN_KV_B,
        MODEL_TENSOR.ATTN_K_B,
        MODEL_TENSOR.ATTN_V_B,
        MODEL_TENSOR.ATTN_Q_A_NORM,
        MODEL_TENSOR.ATTN_KV_A_NORM,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
        MODEL_TENSOR.FFN_EXP_PROBS_B
    ],
    MODEL_ARCH.DEEPSEEK4: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.HC_HEAD_FN,
        MODEL_TENSOR.HC_HEAD_BASE,
        MODEL_TENSOR.HC_HEAD_SCALE,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_SINKS,
        MODEL_TENSOR.ATTN_Q_A,
        MODEL_TENSOR.ATTN_Q_B,
        MODEL_TENSOR.ATTN_Q_A_NORM,
        MODEL_TENSOR.ATTN_KV,
        MODEL_TENSOR.ATTN_KV_NORM,
        MODEL_TENSOR.ATTN_OUT_A,
        MODEL_TENSOR.ATTN_OUT_B,
        MODEL_TENSOR.HC_ATTN_FN,
        MODEL_TENSOR.HC_ATTN_BASE,
        MODEL_TENSOR.HC_ATTN_SCALE,
        MODEL_TENSOR.HC_FFN_FN,
        MODEL_TENSOR.HC_FFN_BASE,
        MODEL_TENSOR.HC_FFN_SCALE,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
        MODEL_TENSOR.NEXTN_EH_PROJ,
        MODEL_TENSOR.NEXTN_ENORM,
        MODEL_TENSOR.NEXTN_HNORM,
        MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_A,
        MODEL_TENSOR.ATTN_Q_B,
        MODEL_TENSOR.ATTN_KV_A_MQA,
        MODEL_TENSOR.ATTN_KV_B,
        MODEL_TENSOR.ATTN_K_B,
        MODEL_TENSOR.ATTN_V_B,
        MODEL_TENSOR.ATTN_Q_A_NORM,
        MODEL_TENSOR.ATTN_KV_A_NORM,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_GATE_INP_SHEXP,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
        MODEL_TENSOR.INDEXER_K_NORM,
        MODEL_TENSOR.INDEXER_PROJ,
        MODEL_TENSOR.INDEXER_ATTN_K,
        MODEL_TENSOR.INDEXER_ATTN_Q_B,
        MODEL_TENSOR.ATTN_COMPRESSOR_APE,
        MODEL_TENSOR.ATTN_COMPRESSOR_WKV,
        MODEL_TENSOR.ATTN_COMPRESSOR_WGATE,
        MODEL_TENSOR.ATTN_COMPRESSOR_NORM,
        MODEL_TENSOR.INDEXER_COMPRESSOR_APE,
        MODEL_TENSOR.INDEXER_COMPRESSOR_WKV,
        MODEL_TENSOR.INDEXER_COMPRESSOR_WGATE,
        MODEL_TENSOR.INDEXER_COMPRESSOR_NORM,
        MODEL_TENSOR.FFN_EXP_PROBS_B_VL,
        MODEL_TENSOR.FFN_GATE_TID2EID,
        MODEL_TENSOR.ENGRAM_EMBD,
        MODEL_TENSOR.ENGRAM_K,
        MODEL_TENSOR.ENGRAM_Q,
        MODEL_TENSOR.ENGRAM_WKV,
        MODEL_TENSOR.NEXTN_EH_PROJ,
        MODEL_TENSOR.NEXTN_EMBED_TOKENS,
        MODEL_TENSOR.NEXTN_ENORM,
        MODEL_TENSOR.NEXTN_HNORM,
        MODEL_TENSOR.NEXTN_SHARED_HEAD_HEAD,
        MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM,
    ],
    MODEL_ARCH.CHATGLM : [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.GLM4_MOE: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_POST_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
        # NextN/MTP tensors - preserved but unused
        MODEL_TENSOR.NEXTN_EH_PROJ,
        MODEL_TENSOR.NEXTN_EMBED_TOKENS,
        MODEL_TENSOR.NEXTN_ENORM,
        MODEL_TENSOR.NEXTN_HNORM,
        MODEL_TENSOR.NEXTN_SHARED_HEAD_HEAD,
        MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM,
    ],
    MODEL_ARCH.OPENPANGU: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        # MLA attention (deepseek-style)
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q_A,
        MODEL_TENSOR.ATTN_Q_B,
        MODEL_TENSOR.ATTN_KV_A_MQA,
        MODEL_TENSOR.ATTN_KV_B,
        MODEL_TENSOR.ATTN_K_B,
        MODEL_TENSOR.ATTN_V_B,
        MODEL_TENSOR.ATTN_Q_A_NORM,
        MODEL_TENSOR.ATTN_KV_A_NORM,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_POST_NORM,   # post_attention_layernorm (sandwich)
        # DSA lightning indexer
        MODEL_TENSOR.INDEXER_K_NORM,
        MODEL_TENSOR.INDEXER_PROJ,
        MODEL_TENSOR.INDEXER_ATTN_K,
        MODEL_TENSOR.INDEXER_ATTN_Q_B,
        # MoME causal convs + param sink
        MODEL_TENSOR.ATTN_QA_CONV,
        MODEL_TENSOR.ATTN_KV_CONV,
        MODEL_TENSOR.ATTN_O_CONV,
        MODEL_TENSOR.ATTN_PARAM_SINK_KV,
        MODEL_TENSOR.ATTN_PARAM_SINK_K_PE,
        # MoE (routed + shared + sigmoid bias) and dense-lead FFN
        MODEL_TENSOR.FFN_NORM,         # pre_mlp_layernorm
        MODEL_TENSOR.FFN_POST_NORM,    # post_mlp_layernorm (sandwich)
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
        # mHC / Hyper-Connections
        MODEL_TENSOR.MHC_ATTN_PHI,
        MODEL_TENSOR.MHC_ATTN_ALPHA,
        MODEL_TENSOR.MHC_ATTN_BETA,
        MODEL_TENSOR.MHC_ATTN_GAMMA,
        MODEL_TENSOR.MHC_MLP_PHI,
        MODEL_TENSOR.MHC_MLP_ALPHA,
        MODEL_TENSOR.MHC_MLP_BETA,
        MODEL_TENSOR.MHC_MLP_GAMMA,
        MODEL_TENSOR.MHC_MERGE_PHI,
        MODEL_TENSOR.MHC_MERGE_ALPHA,
        MODEL_TENSOR.MHC_MERGE_BETA,
        MODEL_TENSOR.MHC_MERGE_GAMMA,
        # sandwich extra block post-norm (layer subset)
        MODEL_TENSOR.BLOCK_POST_NORM,
        # NextN / MTP tail (3 layers)
        MODEL_TENSOR.NEXTN_EH_PROJ,
        MODEL_TENSOR.NEXTN_EMBED_TOKENS,
        MODEL_TENSOR.NEXTN_ENORM,
        MODEL_TENSOR.NEXTN_HNORM,
        MODEL_TENSOR.NEXTN_SHARED_HEAD_HEAD,
        MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM,
    ],
    MODEL_ARCH.DFLASH: [
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_SINKS,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_POST_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.DFLASH_FC,
        MODEL_TENSOR.DFLASH_HIDDEN_NORM,
    ],
    MODEL_ARCH.DFLASH_DRAFT: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_GATE,
        MODEL_TENSOR.ATTN_SINKS,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_POST_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.DFLASH_FC,
        MODEL_TENSOR.DFLASH_HIDDEN_NORM,
        MODEL_TENSOR.DFLASH_AUX_HIDDEN_NORM,
        # optional DSpark heads
        MODEL_TENSOR.DSPARK_MARKOV_W1,
        MODEL_TENSOR.DSPARK_MARKOV_W2,
        MODEL_TENSOR.DSPARK_CONF_PROJ,
    ],
    MODEL_ARCH.DFLASH2: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.DFLASH_FC,
        MODEL_TENSOR.DFLASH_HIDDEN_NORM,
        MODEL_TENSOR.DFLASH_ATTN_CONV_BASE,
        MODEL_TENSOR.DFLASH_ATTN_CONV_PROJ,
        MODEL_TENSOR.DFLASH_FFN_CONV_BASE,
        MODEL_TENSOR.DFLASH_FFN_CONV_PROJ,
        MODEL_TENSOR.DFLASH_SELECTOR_PREV,
        MODEL_TENSOR.DFLASH_SELECTOR_NEXT,
        MODEL_TENSOR.DFLASH_SELECTOR_HIDDEN,
    ],
    MODEL_ARCH.BITNET: [
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.ATTN_SUB_NORM,
        MODEL_TENSOR.FFN_SUB_NORM,
    ],
    MODEL_ARCH.BITNET_25: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.ATTN_SUB_NORM,
        MODEL_TENSOR.FFN_SUB_NORM,
    ],
    MODEL_ARCH.T5: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.DEC_ATTN_NORM,
        MODEL_TENSOR.DEC_ATTN_Q,
        MODEL_TENSOR.DEC_ATTN_K,
        MODEL_TENSOR.DEC_ATTN_V,
        MODEL_TENSOR.DEC_ATTN_OUT,
        MODEL_TENSOR.DEC_ATTN_REL_B,
        MODEL_TENSOR.DEC_CROSS_ATTN_NORM,
        MODEL_TENSOR.DEC_CROSS_ATTN_Q,
        MODEL_TENSOR.DEC_CROSS_ATTN_K,
        MODEL_TENSOR.DEC_CROSS_ATTN_V,
        MODEL_TENSOR.DEC_CROSS_ATTN_OUT,
        MODEL_TENSOR.DEC_CROSS_ATTN_REL_B,
        MODEL_TENSOR.DEC_FFN_NORM,
        MODEL_TENSOR.DEC_FFN_GATE,
        MODEL_TENSOR.DEC_FFN_DOWN,
        MODEL_TENSOR.DEC_FFN_UP,
        MODEL_TENSOR.DEC_OUTPUT_NORM,
        MODEL_TENSOR.ENC_ATTN_NORM,
        MODEL_TENSOR.ENC_ATTN_Q,
        MODEL_TENSOR.ENC_ATTN_K,
        MODEL_TENSOR.ENC_ATTN_V,
        MODEL_TENSOR.ENC_ATTN_OUT,
        MODEL_TENSOR.ENC_ATTN_REL_B,
        MODEL_TENSOR.ENC_FFN_NORM,
        MODEL_TENSOR.ENC_FFN_GATE,
        MODEL_TENSOR.ENC_FFN_DOWN,
        MODEL_TENSOR.ENC_FFN_UP,
        MODEL_TENSOR.ENC_OUTPUT_NORM,
    ],
    MODEL_ARCH.T5ENCODER: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ENC_ATTN_NORM,
        MODEL_TENSOR.ENC_ATTN_Q,
        MODEL_TENSOR.ENC_ATTN_K,
        MODEL_TENSOR.ENC_ATTN_V,
        MODEL_TENSOR.ENC_ATTN_OUT,
        MODEL_TENSOR.ENC_ATTN_REL_B,
        MODEL_TENSOR.ENC_FFN_NORM,
        MODEL_TENSOR.ENC_FFN_GATE,
        MODEL_TENSOR.ENC_FFN_DOWN,
        MODEL_TENSOR.ENC_FFN_UP,
        MODEL_TENSOR.ENC_OUTPUT_NORM,
    ],
    MODEL_ARCH.JAIS: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.DOTS1: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
    ],
    MODEL_ARCH.ERNIE4_5: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.ERNIE4_5_MOE: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
    ],
    MODEL_ARCH.BAILINGMOE2: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_QKV,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
        MODEL_TENSOR.NEXTN_EH_PROJ,
        MODEL_TENSOR.NEXTN_EMBED_TOKENS,
        MODEL_TENSOR.NEXTN_ENORM,
        MODEL_TENSOR.NEXTN_HNORM,
        MODEL_TENSOR.NEXTN_SHARED_HEAD_HEAD,
        MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM,
        MODEL_TENSOR.LAYER_OUT_NORM,
    ],
    MODEL_ARCH.MINIMAXM2: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
    ],
    MODEL_ARCH.MINIMAXM3: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.INDEXER_Q_PROJ,
        MODEL_TENSOR.INDEXER_Q_NORM,
        MODEL_TENSOR.INDEXER_K_PROJ,
        MODEL_TENSOR.INDEX_K_NORM,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
    ],
    MODEL_ARCH.SMOLLM3: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_ROT_EMBD,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
    ],
    MODEL_ARCH.SEED_OSS: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.ATTN_POST_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
    ],
    MODEL_ARCH.LAGUNA: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_GATE,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
    ],
    MODEL_ARCH.HY_V3: [
        MODEL_TENSOR.TOKEN_EMBD,
        MODEL_TENSOR.OUTPUT_NORM,
        MODEL_TENSOR.OUTPUT,
        MODEL_TENSOR.ATTN_NORM,
        MODEL_TENSOR.ATTN_Q,
        MODEL_TENSOR.ATTN_Q_NORM,
        MODEL_TENSOR.ATTN_K,
        MODEL_TENSOR.ATTN_K_NORM,
        MODEL_TENSOR.ATTN_V,
        MODEL_TENSOR.ATTN_OUT,
        MODEL_TENSOR.FFN_NORM,
        MODEL_TENSOR.FFN_GATE,
        MODEL_TENSOR.FFN_DOWN,
        MODEL_TENSOR.FFN_UP,
        MODEL_TENSOR.FFN_GATE_INP,
        MODEL_TENSOR.FFN_GATE_EXP,
        MODEL_TENSOR.FFN_DOWN_EXP,
        MODEL_TENSOR.FFN_UP_EXP,
        MODEL_TENSOR.FFN_GATE_SHEXP,
        MODEL_TENSOR.FFN_DOWN_SHEXP,
        MODEL_TENSOR.FFN_UP_SHEXP,
        MODEL_TENSOR.FFN_EXP_PROBS_B,
    ],
    # TODO
}

MODEL_TENSORS[MODEL_ARCH.DORY] = [
    MODEL_TENSOR.TOKEN_EMBD,
    MODEL_TENSOR.OUTPUT,
    MODEL_TENSOR.OUTPUT_SCALE,
    # even physical modules are attention, odd ones are MLP
    MODEL_TENSOR.ATTN_Q,
    MODEL_TENSOR.ATTN_K,
    MODEL_TENSOR.ATTN_V,
    MODEL_TENSOR.ATTN_OUT,
    MODEL_TENSOR.ATTN_GATE,
    MODEL_TENSOR.ATTN_QK_SCALE,
    MODEL_TENSOR.ATTN_GATE_SCALE,
    MODEL_TENSOR.FFN_GATE,
    MODEL_TENSOR.FFN_UP,
    MODEL_TENSOR.FFN_DOWN,
    MODEL_TENSOR.FFN_GATE_SCALE,
    MODEL_TENSOR.FFN_UP_SCALE,
    MODEL_TENSOR.RESIDUAL_ALPHA,
]

MODEL_TENSORS[MODEL_ARCH.DORY2] = [
    MODEL_TENSOR.TOKEN_EMBD,
    MODEL_TENSOR.OUTPUT_NORM,
    MODEL_TENSOR.OUTPUT,
    MODEL_TENSOR.ATTN_NORM,
    MODEL_TENSOR.ATTN_Q,
    MODEL_TENSOR.ATTN_K,
    MODEL_TENSOR.ATTN_V,
    MODEL_TENSOR.ATTN_OUT,
    MODEL_TENSOR.ATTN_GATE,
    MODEL_TENSOR.SSM_CONV1D,
    MODEL_TENSOR.SSM_A,
    MODEL_TENSOR.SSM_DT,
    MODEL_TENSOR.SSM_ALPHA,
    MODEL_TENSOR.SSM_BETA,
    MODEL_TENSOR.SSM_NORM,
    MODEL_TENSOR.SSM_OUT,
    MODEL_TENSOR.FFN_UP,
    MODEL_TENSOR.FFN_DOWN,
    MODEL_TENSOR.LOOP_COND_UP,
    MODEL_TENSOR.LOOP_COND_DOWN,
    MODEL_TENSOR.LOOP_ENTRY_NORM,
    MODEL_TENSOR.LOOP_ENTRY_GAMMA,
    MODEL_TENSOR.LOOP_ENTRY_BETA,
    MODEL_TENSOR.LOOP_INPUT_MIX,
    MODEL_TENSOR.LOOP_EXIT_GATE,
    MODEL_TENSOR.STATE_UPDATE,
    MODEL_TENSOR.STATE_ALPHA,
    MODEL_TENSOR.LOOP_GAMMA,
    MODEL_TENSOR.LOOP_BETA,
    MODEL_TENSOR.LOOP_GATE,
    MODEL_TENSOR.LOOP_ADAPTER_GATE,
    MODEL_TENSOR.LOOP_ADAPTER_DOWN,
    MODEL_TENSOR.LOOP_ADAPTER_UP,
]

MODEL_TENSORS[MODEL_ARCH.INKLING2_LOOP] = [
    MODEL_TENSOR.TOKEN_EMBD,
    MODEL_TENSOR.TOKEN_EMBD_NORM,
    MODEL_TENSOR.OUTPUT,
    MODEL_TENSOR.OUTPUT_NORM,
    MODEL_TENSOR.OUTPUT_RES_QUERY,
    MODEL_TENSOR.ATTN_Q,
    MODEL_TENSOR.ATTN_K,
    MODEL_TENSOR.ATTN_V,
    MODEL_TENSOR.ATTN_REL,
    MODEL_TENSOR.ATTN_OUT,
    MODEL_TENSOR.ATTN_GATE,
    MODEL_TENSOR.ATTN_SINK_PROJ,
    MODEL_TENSOR.ATTN_REL_BIAS,
    MODEL_TENSOR.ATTN_Q_CLIP,
    MODEL_TENSOR.ATTN_REL_CLIP,
    MODEL_TENSOR.ATTN_NORM,
    MODEL_TENSOR.FFN_NORM,
    MODEL_TENSOR.ATTN_K_CONV,
    MODEL_TENSOR.ATTN_V_CONV,
    MODEL_TENSOR.ATTN_K_CONV_PROJ,
    MODEL_TENSOR.ATTN_V_CONV_PROJ,
    MODEL_TENSOR.ATTN_POST_CONV,
    MODEL_TENSOR.FFN_POST_CONV,
    MODEL_TENSOR.FFN_GATE_INP,
    MODEL_TENSOR.FFN_EXP_PROBS_B,
    MODEL_TENSOR.FFN_GATE_UP_EXP,
    MODEL_TENSOR.FFN_DOWN_EXP,
    MODEL_TENSOR.ATTN_Q_INP_NORM,
    MODEL_TENSOR.ATTN_K_INP_NORM,
    MODEL_TENSOR.ATTN_V_INP_NORM,
    MODEL_TENSOR.LOOP_Q_CTRL_DOWN,
    MODEL_TENSOR.LOOP_Q_CTRL_FORGET,
    MODEL_TENSOR.LOOP_Q_CTRL_GAIN,
    MODEL_TENSOR.LOOP_K_CTRL_DOWN,
    MODEL_TENSOR.LOOP_K_CTRL_FORGET,
    MODEL_TENSOR.LOOP_K_CTRL_GAIN,
    MODEL_TENSOR.LOOP_V_CTRL_DOWN,
    MODEL_TENSOR.LOOP_V_CTRL_FORGET,
    MODEL_TENSOR.LOOP_V_CTRL_GAIN,
    MODEL_TENSOR.LOOP_FFN_CTRL_DOWN,
    MODEL_TENSOR.LOOP_FFN_CTRL_FORGET,
    MODEL_TENSOR.LOOP_FFN_CTRL_GAIN,
    MODEL_TENSOR.ATTN_RES_QUERY,
    MODEL_TENSOR.FFN_RES_QUERY,
    MODEL_TENSOR.LOOP_MSG_QUERY,
]

MODEL_TENSORS[MODEL_ARCH.RAON1] = [
    MODEL_TENSOR.TOKEN_EMBD,
    MODEL_TENSOR.OUTPUT_NORM,
    MODEL_TENSOR.OUTPUT,
    MODEL_TENSOR.ATTN_NORM,
    MODEL_TENSOR.ATTN_Q,
    MODEL_TENSOR.ATTN_K,
    MODEL_TENSOR.ATTN_V,
    MODEL_TENSOR.ATTN_OUT,
    MODEL_TENSOR.ATTN_GATE,
    MODEL_TENSOR.ATTN_Q_A,
    MODEL_TENSOR.ATTN_Q_B,
    MODEL_TENSOR.ATTN_KV_A_MQA,
    MODEL_TENSOR.ATTN_KV_B,
    MODEL_TENSOR.ATTN_K_B,
    MODEL_TENSOR.ATTN_V_B,
    MODEL_TENSOR.ATTN_Q_A_NORM,
    MODEL_TENSOR.ATTN_KV_A_NORM,
    MODEL_TENSOR.SSM_CONV1D_Q,
    MODEL_TENSOR.SSM_CONV1D_K,
    MODEL_TENSOR.SSM_CONV1D_V,
    MODEL_TENSOR.SSM_F_A,
    MODEL_TENSOR.SSM_F_B,
    MODEL_TENSOR.SSM_BETA,
    MODEL_TENSOR.SSM_RDA,
    MODEL_TENSOR.SSM_A,
    MODEL_TENSOR.SSM_G,
    MODEL_TENSOR.SSM_DT,
    MODEL_TENSOR.SSM_NORM,
    MODEL_TENSOR.HC_ATTN_FN,
    MODEL_TENSOR.HC_ATTN_BASE,
    MODEL_TENSOR.HC_ATTN_SCALE,
    MODEL_TENSOR.HC_FFN_FN,
    MODEL_TENSOR.HC_FFN_BASE,
    MODEL_TENSOR.HC_FFN_SCALE,
    MODEL_TENSOR.FFN_NORM,
    MODEL_TENSOR.FFN_GATE,
    MODEL_TENSOR.FFN_DOWN,
    MODEL_TENSOR.FFN_UP,
    MODEL_TENSOR.FFN_GATE_INP,
    MODEL_TENSOR.FFN_EXP_PROBS_B,
    MODEL_TENSOR.FFN_GATE_EXP,
    MODEL_TENSOR.FFN_DOWN_EXP,
    MODEL_TENSOR.FFN_UP_EXP,
    MODEL_TENSOR.FFN_GATE_SHEXP,
    MODEL_TENSOR.FFN_DOWN_SHEXP,
    MODEL_TENSOR.FFN_UP_SHEXP,
    MODEL_TENSOR.FFN_EFFORT_STEER,
]

MODEL_TENSORS[MODEL_ARCH.RAON1_NANO] = [
    MODEL_TENSOR.TOKEN_EMBD,
    MODEL_TENSOR.OUTPUT_NORM,
    MODEL_TENSOR.OUTPUT,
    MODEL_TENSOR.ATTN_NORM,
    MODEL_TENSOR.FFN_NORM,
    MODEL_TENSOR.ATTN_QKV,
    MODEL_TENSOR.ATTN_OUT,
    MODEL_TENSOR.ATTN_Q_A,
    MODEL_TENSOR.ATTN_Q_A_NORM,
    MODEL_TENSOR.ATTN_Q_B,
    MODEL_TENSOR.ATTN_KV_A_MQA,
    MODEL_TENSOR.ATTN_KV_A_NORM,
    MODEL_TENSOR.ATTN_K_B,
    MODEL_TENSOR.ATTN_V_B,
    MODEL_TENSOR.ATTN_GATE,
    MODEL_TENSOR.SSM_CONV1D,
    MODEL_TENSOR.SSM_F_A,
    MODEL_TENSOR.SSM_F_B,
    MODEL_TENSOR.SSM_DT,
    MODEL_TENSOR.SSM_NORM,
    MODEL_TENSOR.FFN_UP,
    MODEL_TENSOR.FFN_DOWN,
    MODEL_TENSOR.HC_ATTN_FN,
    MODEL_TENSOR.HC_ATTN_BASE,
    MODEL_TENSOR.HC_ATTN_CHART,
    MODEL_TENSOR.HC_FFN_FN,
    MODEL_TENSOR.HC_FFN_BASE,
    MODEL_TENSOR.HC_FFN_CHART,
    MODEL_TENSOR.PER_LAYER_TOKEN_EMBD,
    MODEL_TENSOR.PER_LAYER_MODEL_PROJ,
    MODEL_TENSOR.PER_LAYER_PROJ_NORM,
    MODEL_TENSOR.PER_LAYER_INP_GATE,
    MODEL_TENSOR.PER_LAYER_PROJ,
    MODEL_TENSOR.PER_LAYER_POST_NORM,
    MODEL_TENSOR.NEXTN_EH_PROJ,
    MODEL_TENSOR.NEXTN_ENORM,
    MODEL_TENSOR.NEXTN_HNORM,
    MODEL_TENSOR.NEXTN_SHARED_HEAD_HEAD,
    MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM,
]

MODEL_TENSORS[MODEL_ARCH.XING4_0] = [
    MODEL_TENSOR.TOKEN_EMBD,
    MODEL_TENSOR.OUTPUT_NORM,
    MODEL_TENSOR.OUTPUT,
    MODEL_TENSOR.ATTN_NORM,
    MODEL_TENSOR.ATTN_OUT,
    MODEL_TENSOR.ATTN_Q_A,
    MODEL_TENSOR.ATTN_Q_B,
    MODEL_TENSOR.ATTN_KV_A_MQA,
    MODEL_TENSOR.ATTN_K_B,
    MODEL_TENSOR.ATTN_V_B,
    MODEL_TENSOR.ATTN_Q_A_NORM,
    MODEL_TENSOR.ATTN_KV_A_NORM,
    MODEL_TENSOR.HC_ATTN_FN,
    MODEL_TENSOR.HC_ATTN_BASE,
    MODEL_TENSOR.HC_ATTN_SCALE,
    MODEL_TENSOR.HC_FFN_FN,
    MODEL_TENSOR.HC_FFN_BASE,
    MODEL_TENSOR.HC_FFN_SCALE,
    MODEL_TENSOR.FFN_NORM,
    MODEL_TENSOR.FFN_GATE,
    MODEL_TENSOR.FFN_DOWN,
    MODEL_TENSOR.FFN_UP,
    MODEL_TENSOR.FFN_GATE_INP,
    MODEL_TENSOR.FFN_EXP_PROBS_B,
    MODEL_TENSOR.FFN_GATE_EXP,
    MODEL_TENSOR.FFN_DOWN_EXP,
    MODEL_TENSOR.FFN_UP_EXP,
    MODEL_TENSOR.FFN_GATE_SHEXP,
    MODEL_TENSOR.FFN_DOWN_SHEXP,
    MODEL_TENSOR.FFN_UP_SHEXP,
]
MODEL_TENSORS[MODEL_ARCH.KIMI_K3] = [
    MODEL_TENSOR.TOKEN_EMBD,
    MODEL_TENSOR.OUTPUT_NORM,
    MODEL_TENSOR.OUTPUT,
    MODEL_TENSOR.ATTN_NORM,
    MODEL_TENSOR.ATTN_Q,
    MODEL_TENSOR.ATTN_K,
    MODEL_TENSOR.ATTN_V,
    MODEL_TENSOR.ATTN_Q_A,
    MODEL_TENSOR.ATTN_Q_B,
    MODEL_TENSOR.ATTN_KV_A_MQA,
    MODEL_TENSOR.ATTN_KV_B,
    MODEL_TENSOR.ATTN_K_B,
    MODEL_TENSOR.ATTN_V_B,
    MODEL_TENSOR.ATTN_Q_A_NORM,
    MODEL_TENSOR.ATTN_KV_A_NORM,
    MODEL_TENSOR.ATTN_GATE,
    MODEL_TENSOR.ATTN_OUT,
    MODEL_TENSOR.ATTN_RES_SCORE,
    MODEL_TENSOR.SSM_CONV1D_Q,
    MODEL_TENSOR.SSM_CONV1D_K,
    MODEL_TENSOR.SSM_CONV1D_V,
    MODEL_TENSOR.SSM_A,
    MODEL_TENSOR.SSM_F_A,
    MODEL_TENSOR.SSM_F_B,
    MODEL_TENSOR.SSM_BETA,
    MODEL_TENSOR.SSM_DT,
    MODEL_TENSOR.SSM_G,
    MODEL_TENSOR.SSM_NORM,
    MODEL_TENSOR.FFN_NORM,
    MODEL_TENSOR.FFN_GATE,
    MODEL_TENSOR.FFN_DOWN,
    MODEL_TENSOR.FFN_UP,
    MODEL_TENSOR.FFN_RES_SCORE,
    MODEL_TENSOR.FFN_GATE_INP,
    MODEL_TENSOR.FFN_EXP_PROBS_B,
    MODEL_TENSOR.FFN_GATE_EXP,
    MODEL_TENSOR.FFN_DOWN_EXP,
    MODEL_TENSOR.FFN_UP_EXP,
    MODEL_TENSOR.FFN_GATE_SHEXP,
    MODEL_TENSOR.FFN_DOWN_SHEXP,
    MODEL_TENSOR.FFN_UP_SHEXP,
    MODEL_TENSOR.FFN_ROUTED_DOWN,
    MODEL_TENSOR.FFN_ROUTED_UP,
    MODEL_TENSOR.FFN_ROUTED_NORM,
    MODEL_TENSOR.OUTPUT_RES_SCORE,
]
MODEL_TENSORS[MODEL_ARCH.DEEPSEEK41] = MODEL_TENSORS[MODEL_ARCH.DEEPSEEK4]

MODEL_TENSORS[MODEL_ARCH.NEMOCHONK] = [
    MODEL_TENSOR.TOKEN_EMBD,
    MODEL_TENSOR.OUTPUT,
    MODEL_TENSOR.OUTPUT_NORM,
    MODEL_TENSOR.HC_HEAD_READ,
    MODEL_TENSOR.ATTN_NORM,
    MODEL_TENSOR.ATTN_Q,
    MODEL_TENSOR.ATTN_K,
    MODEL_TENSOR.ATTN_V,
    MODEL_TENSOR.ATTN_OUT,
    MODEL_TENSOR.ATTN_GATE,
    MODEL_TENSOR.SSM_A,
    MODEL_TENSOR.SSM_DT,
    MODEL_TENSOR.SSM_BETA,
    MODEL_TENSOR.SSM_NORM,
    MODEL_TENSOR.SSM_CONV1D,
    MODEL_TENSOR.SSM_ALPHA,
    MODEL_TENSOR.INDEXER_Q_NORM,
    MODEL_TENSOR.INDEX_K_NORM,
    MODEL_TENSOR.INDEX_ATTN_K,
    MODEL_TENSOR.INDEX_ATTN_Q_B,
    MODEL_TENSOR.INDEX_PROJ,
    MODEL_TENSOR.FFN_NORM,
    MODEL_TENSOR.FFN_UP,
    MODEL_TENSOR.FFN_DOWN,
    MODEL_TENSOR.FFN_GATE_INP,
    MODEL_TENSOR.FFN_EXP_PROBS_B,
    MODEL_TENSOR.FFN_UP_EXP,
    MODEL_TENSOR.FFN_DOWN_EXP,
    MODEL_TENSOR.FFN_UP_SHEXP,
    MODEL_TENSOR.FFN_DOWN_SHEXP,
    MODEL_TENSOR.FFN_LATENT_UP,
    MODEL_TENSOR.FFN_LATENT_DOWN,
    MODEL_TENSOR.FFN_ROUTED_NORM,
    MODEL_TENSOR.HC_ATTN_READ,
    MODEL_TENSOR.HC_ATTN_MIX,
    MODEL_TENSOR.HC_ATTN_WRITE,
    MODEL_TENSOR.HC_FFN_READ,
    MODEL_TENSOR.HC_FFN_MIX,
    MODEL_TENSOR.HC_FFN_WRITE,
    MODEL_TENSOR.HC_MOE_READ,
    MODEL_TENSOR.FFN_PRE_EXP_NORM,
    MODEL_TENSOR.NEXTN_EH_PROJ,
    MODEL_TENSOR.NEXTN_ENORM,
    MODEL_TENSOR.NEXTN_HNORM,
    MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM,
]

# tensors that will not be serialized
MODEL_TENSOR_SKIP: dict[MODEL_ARCH, list[MODEL_TENSOR]] = {
    MODEL_ARCH.LLAMA: [
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_ROT_EMBD,
    ],
    MODEL_ARCH.DECI: [
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_ROT_EMBD,
    ],
    MODEL_ARCH.BAICHUAN: [
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_ROT_EMBD,
    ],
    MODEL_ARCH.QWEN: [
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_ROT_EMBD,
    ],
    MODEL_ARCH.CODESHELL: [
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_ROT_EMBD,
    ],
    MODEL_ARCH.ORION: [
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_ROT_EMBD,
    ],
    MODEL_ARCH.STARCODER2: [
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_ROT_EMBD,
    ],
    MODEL_ARCH.XVERSE: [
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_ROT_EMBD,
    ],
    MODEL_ARCH.DEEPSEEK2: [
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_ROT_EMBD,
    ],
    MODEL_ARCH.DEEPSEEK4: [
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_ROT_EMBD,
    ],
    MODEL_ARCH.DEEPSEEK41: [
        MODEL_TENSOR.ROPE_FREQS,
        MODEL_TENSOR.ATTN_ROT_EMBD,
    ],
    MODEL_ARCH.CHATGLM: [
        MODEL_TENSOR.ROPE_FREQS,
    ],
}

MODEL_TENSORS[MODEL_ARCH.NANBEIGE] = MODEL_TENSORS[MODEL_ARCH.LLAMA]  # same tensor names

#
# types
#


class TokenType(IntEnum):
    NORMAL       = 1
    UNKNOWN      = 2
    CONTROL      = 3
    USER_DEFINED = 4
    UNUSED       = 5
    BYTE         = 6


class RopeScalingType(Enum):
    NONE   = 'none'
    LINEAR = 'linear'
    YARN   = 'yarn'


class PoolingType(IntEnum):
    NONE = 0
    MEAN = 1
    CLS  = 2


class GGMLQuantizationType(IntEnum):
    F32       =   0
    F16       =   1
    Q4_0      =   2
    Q4_1      =   3
    Q5_0      =   6
    Q5_1      =   7
    Q8_0      =   8
    Q8_1      =   9
    Q2_K      =  10
    Q3_K      =  11
    Q4_K      =  12
    Q5_K      =  13
    Q6_K      =  14
    Q8_K      =  15
    IQ2_XXS   =  16
    IQ2_XS    =  17
    IQ3_XXS   =  18
    IQ1_S     =  19
    IQ4_NL    =  20
    IQ3_S     =  21
    IQ2_S     =  22
    IQ4_XS    =  23
    I8        =  24
    I16       =  25
    I32       =  26
    I64       =  27
    F64       =  28
    IQ1_M     =  29
    BF16      =  30
    Q4_0_4_4  =  31
    Q4_0_4_8  =  32
    Q4_0_8_8  =  33
    I2_S      =  36
    MXFP4     =  39
    NVFP4     =  40
    Q2_0      =  42
    F8_E4M3   =  43
    Q8_0_X4   =  97
    Q8_1_X4   =  98
    Q8_2_X4   =  99
    Q6_0      = 133
    IQ1_BN    = 134
    IQ2_BN    = 135
    Q8_K64    = 136
    IQ2_K     = 137
    IQ3_K     = 138
    IQ4_K     = 139
    IQ5_K     = 140
    IQ6_K     = 141
    PQ2_0     = 142
    PTQ1_0    = 143
    PQ2_0_R8  = 160
    PTQ1_0_R8 = 161
    TQK6      = 162
    TQK7      = 163
    TQ2_T     = 164
    TQP5      = 165
    TQP6      = 166
    TQP7      = 167
    NVFP4_KS  = 168
    F8_E4M3_KS = 169
    F8_E4M3_B128 = 170
    IQ4_NT    = 171
    IQ3_NT    = 172
    IQ4_KS    = 144
    IQ2_KS    = 145
    IQ4_KSS   = 146
    Q8_K16    = 147
    Q8_K32    = 148
    Q8_KR8    = 149
    Q8_K128   = 150
    Q8_KV     = 151
    IQ5_KS    = 152
    IQ2_KT    = 153
    IQ3_KT    = 154
    IQ4_KT    = 155
    IQ3_KS    = 156
    IQ2_KL    = 157
    IQ1_KT    = 158
    Q4_0_R8   = 202
    Q5_0_R4   = 206
    Q8_0_R8   = 208
    Q2_K_R4   = 210
    Q3_K_R4   = 211
    Q4_K_R4   = 212
    Q5_K_R4   = 213
    Q6_K_R4   = 214
    IQ2_XXS_R4= 216
    IQ2_XS_R4 = 217
    IQ3_XXS_R4= 218
    IQ1_S_R4  = 219
    IQ4_NL_R4 = 220
    IQ3_S_R4  = 221
    IQ2_S_R4  = 222
    IQ4_XS_R8 = 223
    IQ1_M_R4  = 229
    BF16_R16  = 230
    Q6_0_R4   = 233
    IQ2_BN_R4 = 335
    IQ2_K_R4  = 337
    IQ3_K_R4  = 338
    IQ4_K_R4  = 339
    IQ5_K_R4  = 340
    IQ4_KS_R4 = 344
    IQ4_KS_R16= 345
    IQ3_KS_R16= 346
    IQ5_KS_R16= 347
    IQ5_KS_R4 = 352
    MXFP4_R8  = 353
    Q2_0_R8   = 354
    Q8_KV_R8  = 398
    Q8_K_R8   = 399


class ExpertGatingFuncType(IntEnum):
    SOFTMAX       = 1
    SIGMOID       = 2
    SQRTSOFTPLUS  = 4


# TODO: add GGMLFileType from ggml_ftype in ggml.h


# from llama_ftype in llama.h
# ALL VALUES SHOULD BE THE SAME HERE AS THEY ARE OVER THERE.
class LlamaFileType(IntEnum):
    ALL_F32              = 0
    MOSTLY_F16           = 1   #except 1d tensors
    MOSTLY_Q4_0          = 2   #except 1d tensors
    MOSTLY_Q4_1          = 3   #except 1d tensors
    MOSTLY_Q8_0          = 7   #except 1d tensors
    MOSTLY_Q5_0          = 8   #except 1d tensors
    MOSTLY_Q5_1          = 9   #except 1d tensors
    MOSTLY_Q2_K          = 10  #except 1d tensors
    MOSTLY_Q3_K_S        = 11  #except 1d tensors
    MOSTLY_Q3_K_M        = 12  #except 1d tensors
    MOSTLY_Q3_K_L        = 13  #except 1d tensors
    MOSTLY_Q4_K_S        = 14  #except 1d tensors
    MOSTLY_Q4_K_M        = 15  #except 1d tensors
    MOSTLY_Q5_K_S        = 16  #except 1d tensors
    MOSTLY_Q5_K_M        = 17  #except 1d tensors
    MOSTLY_Q6_K          = 18  #except 1d tensors
    MOSTLY_IQ2_XXS       = 19  #except 1d tensors
    MOSTLY_IQ2_XS        = 20  #except 1d tensors
    MOSTLY_Q2_K_S        = 21  #except 1d tensors
    MOSTLY_IQ3_XS        = 22  #except 1d tensors
    MOSTLY_IQ3_XXS       = 23  #except 1d tensors
    MOSTLY_IQ1_S         = 24  #except 1d tensors
    MOSTLY_IQ4_NL        = 25  #except 1d tensors
    MOSTLY_IQ3_S         = 26  #except 1d tensors
    MOSTLY_IQ3_M         = 27  #except 1d tensors
    MOSTLY_IQ2_S         = 28  #except 1d tensors
    MOSTLY_IQ2_M         = 29  #except 1d tensors
    MOSTLY_IQ4_XS        = 30  #except 1d tensors
    MOSTLY_IQ1_M         = 31  #except 1d tensors
    MOSTLY_BF16          = 32  #except 1d tensors
    MOSTLY_Q4_0_4_4      = 33  #except 1d tensors
    MOSTLY_Q4_0_4_8      = 34  #except 1d tensors
    MOSTLY_Q4_0_8_8      = 35  #except 1d tensors
    MOSTLY_MXFP4         = 38  #except 1d tensors, 38 to be compatible with mainline
    MOSTLY_NVFP4         = 39
    MOSTLY_F8_E4M3       = 42

    MOSTLY_Q6_0          = 135 #except 1d tensors
    MOSTLY_IQ1_BN        = 136 #except 1d tensors
    MOSTLY_IQ2_BN        = 137 #except 1d tensors
    MOSTLY_IQ2_K         = 138 #except 1d tensors
    MOSTLY_IQ3_K         = 139 #except 1d tensors
    MOSTLY_IQ4_K         = 140 #except 1d tensors
    MOSTLY_IQ5_K         = 141 #except 1d tensors
    MOSTLY_IQ6_K         = 142 #except 1d tensors
    MOSTLY_IQ4_KS        = 145 #except 1d tensors
    MOSTLY_IQ3_KL        = 146 #except 1d tensors
    MOSTLY_IQ2_KS        = 147 #except 1d tensors
    MOSTLY_IQ4_KSS       = 148 #except 1d tensors
    MOSTLY_Q8_KV         = 149 #except 1d tensors
    MOSTLY_IQ5_KS        = 150 #except 1d tensors
    MOSTLY_IQ2_KT        = 151 #except 1d tensors
    MOSTLY_IQ3_KT        = 152 #except 1d tensors
    MOSTLY_IQ4_KT        = 153 #except 1d tensors
    MOSTLY_IQ3_KS        = 154 #except 1d tensors
    MOSTLY_IQ2_KL        = 155 #except 1d tensors
    MOSTLY_IQ1_KT        = 156 #except 1d tensors
    MOSTLY_PQ2_0         = 157 #except 1d tensors  (Prism ternary, group-128)
    MOSTLY_PTQ1_0        = 158 #except 1d tensors  (Prism ternary, base-3)
    MOSTLY_TQK6          = 163 #except 1d tensors  (trellis, group-128)
    MOSTLY_TQK7          = 164 #except 1d tensors  (trellis, group-128)
    MOSTLY_TQ2_T         = 165 #except 1d tensors  (trellis, group-128)
    MOSTLY_TQP5          = 166 #except 1d tensors  (trellis, group-128)
    MOSTLY_TQP6          = 167 #except 1d tensors  (trellis, group-128)
    MOSTLY_TQP7          = 168 #except 1d tensors  (trellis, group-128)
    MOSTLY_NVFP4_KS      = 169
    MOSTLY_F8_E4M3_KS    = 170
    MOSTLY_F8_E4M3_B128  = 171
    MOSTLY_IQ4_NT        = 172 #except 1d tensors
    MOSTLY_IQ3_NT        = 173 #except 1d tensors

    MOSTLY_Q4_0_R8       = 202 #except 1d tensors
    MOSTLY_Q8_0_R8       = 207 #except 1d tensors
    MOSTLY_Q5_0_R4       = 208 #except 1d tensors
    MOSTLY_Q2_K_R4       = 210 #except 1d tensors
    MOSTLY_Q3_K_R4       = 211 #except 1d tensors
    MOSTLY_Q4_K_R4       = 214 #except 1d tensors
    MOSTLY_Q5_K_R4       = 216 #except 1d tensors
    MOSTLY_Q6_K_R4       = 218 #except 1d tensors
    MOSTLY_IQ2_XXS_R4    = 219 #except 1d tensors
    MOSTLY_IQ2_XS_R4     = 220 #except 1d tensors
    MOSTLY_IQ3_XXS_R4    = 223 #except 1d tensors
    MOSTLY_IQ1_S_R4      = 224 #except 1d tensors
    MOSTLY_IQ4_NL_R4     = 225 #except 1d tensors
    MOSTLY_IQ3_S_R4      = 226 #except 1d tensors
    MOSTLY_IQ2_M_R4      = 229 #except 1d tensors
    MOSTLY_IQ4_XS_R8     = 230 #except 1d tensors
    MOSTLY_IQ1_M_R4      = 231 #except 1d tensors
    MOSTLY_Q6_0_R4       = 335 #except 1d tensors
    MOSTLY_BF16_R16      = 232 #except 1d tensors
    MOSTLY_IQ2_BN_R4     = 337 #except 1d tensors
    MOSTLY_IQ2_K_R4      = 338 #except 1d tensors
    MOSTLY_IQ3_K_R4      = 339 #except 1d tensors
    MOSTLY_IQ4_K_R4      = 340 #except 1d tensors
    MOSTLY_IQ5_K_R4      = 341 #except 1d tensors
    MOSTLY_IQ4_KS_R4     = 345 #except 1d tensors
    MOSTLY_IQ5_KS_R4     = 350 #except 1d tensors
    MOSTLY_IQ4_KS_R16    = 351 #except 1d tensors
    MOSTLY_IQ3_KS_R16    = 352 #except 1d tensors
    MOSTLY_IQ5_KS_R16    = 353 #except 1d tensors
    MOSTLY_Q8_KV_R8      = 398 #except 1d tensors
    MOSTLY_Q8_K_R8       = 399 #except 1d tensors

    GUESSED              = 1024  # not specified in the model file


class GGUFEndian(IntEnum):
    LITTLE = 0
    BIG = 1


class GGUFValueType(IntEnum):
    UINT8   = 0
    INT8    = 1
    UINT16  = 2
    INT16   = 3
    UINT32  = 4
    INT32   = 5
    FLOAT32 = 6
    BOOL    = 7
    STRING  = 8
    ARRAY   = 9
    UINT64  = 10
    INT64   = 11
    FLOAT64 = 12

    @staticmethod
    def get_type(val: Any) -> GGUFValueType:
        if isinstance(val, (str, bytes, bytearray)):
            return GGUFValueType.STRING
        elif isinstance(val, list):
            return GGUFValueType.ARRAY
        elif isinstance(val, float):
            return GGUFValueType.FLOAT32
        elif isinstance(val, bool):
            return GGUFValueType.BOOL
        elif isinstance(val, int):
            return GGUFValueType.INT32
        # TODO: need help with 64-bit types in Python
        else:
            raise ValueError(f"Unknown type: {type(val)}")


# Items here are (block size, type size)
QK_K = 256

# Values generated programmatically
GGML_QUANT_SIZES: dict[GGMLQuantizationType, tuple[int, int]] = {
    GGMLQuantizationType.F32         : (   1,    4),
    GGMLQuantizationType.F16         : (   1,    2),
    GGMLQuantizationType.Q4_0        : (  32,   18),
    GGMLQuantizationType.Q4_1        : (  32,   20),
    GGMLQuantizationType.Q5_0        : (  32,   22),
    GGMLQuantizationType.Q5_1        : (  32,   24),
    GGMLQuantizationType.Q8_0        : (  32,   34),
    GGMLQuantizationType.Q8_1        : (  32,   36),
    GGMLQuantizationType.Q2_K        : ( 256,   84),
    GGMLQuantizationType.Q3_K        : ( 256,  110),
    GGMLQuantizationType.Q4_K        : ( 256,  144),
    GGMLQuantizationType.Q5_K        : ( 256,  176),
    GGMLQuantizationType.Q6_K        : ( 256,  210),
    GGMLQuantizationType.Q8_K        : ( 256,  292),
    GGMLQuantizationType.IQ2_XXS     : ( 256,   66),
    GGMLQuantizationType.IQ2_XS      : ( 256,   74),
    GGMLQuantizationType.IQ3_XXS     : ( 256,   98),
    GGMLQuantizationType.IQ1_S       : ( 256,   50),
    GGMLQuantizationType.IQ4_NL      : (  32,   18),
    GGMLQuantizationType.IQ3_S       : ( 256,  110),
    GGMLQuantizationType.IQ2_S       : ( 256,   82),
    GGMLQuantizationType.IQ4_XS      : ( 256,  136),
    GGMLQuantizationType.I8          : (   1,    1),
    GGMLQuantizationType.I16         : (   1,    2),
    GGMLQuantizationType.I32         : (   1,    4),
    GGMLQuantizationType.I64         : (   1,    8),
    GGMLQuantizationType.F64         : (   1,    8),
    GGMLQuantizationType.IQ1_M       : ( 256,   56),
    GGMLQuantizationType.BF16        : (   1,    2),
    GGMLQuantizationType.F8_E4M3     : (   1,    1),
    GGMLQuantizationType.F8_E4M3_KS  : (   1,    1),
    GGMLQuantizationType.MXFP4       : (  32,   17),
    GGMLQuantizationType.MXFP4_R8    : (  32,   17),
    GGMLQuantizationType.NVFP4       : (  64,   36),
    GGMLQuantizationType.NVFP4_KS    : (  64,   36),
    GGMLQuantizationType.F8_E4M3_B128: ( 128,  132),
    GGMLQuantizationType.IQ4_NT      : ( 128,   65),
    GGMLQuantizationType.IQ3_NT      : ( 128,   49),
    GGMLQuantizationType.Q4_0_4_4    : (  32,   18),
    GGMLQuantizationType.Q4_0_4_8    : (  32,   18),
    GGMLQuantizationType.Q4_0_8_8    : (  32,   18),
    GGMLQuantizationType.I2_S        : (   1,    1),
    GGMLQuantizationType.Q8_0_X4     : (  32,   34),
    GGMLQuantizationType.Q8_1_X4     : (  32,   36),
    GGMLQuantizationType.Q8_2_X4     : (  32,   36),
    GGMLQuantizationType.Q6_0        : (  32,   26),
    GGMLQuantizationType.Q2_0        : (  64,   18),
    GGMLQuantizationType.Q2_0_R8     : (  64,   18),
    GGMLQuantizationType.IQ1_BN      : (  64,   13),
    GGMLQuantizationType.IQ2_BN      : (  64,   16),
    GGMLQuantizationType.Q8_K64      : (  64,   68),
    GGMLQuantizationType.IQ2_K       : ( 256,   76),
    GGMLQuantizationType.IQ3_K       : ( 256,  110),
    GGMLQuantizationType.IQ4_K       : ( 256,  144),
    GGMLQuantizationType.IQ5_K       : ( 256,  176),
    GGMLQuantizationType.IQ6_K       : ( 256,  212),
    GGMLQuantizationType.PQ2_0       : ( 128,   34),
    GGMLQuantizationType.PTQ1_0      : ( 128,   28),
    GGMLQuantizationType.PQ2_0_R8    : ( 128,   34),
    GGMLQuantizationType.PTQ1_0_R8   : ( 128,   28),
    GGMLQuantizationType.TQK6        : ( 128,   26),
    GGMLQuantizationType.TQK7        : ( 128,   30),
    GGMLQuantizationType.TQ2_T       : ( 128,   34),
    GGMLQuantizationType.TQP5        : ( 128,   42),
    GGMLQuantizationType.TQP6        : ( 128,   50),
    GGMLQuantizationType.TQP7        : ( 128,   58),
    GGMLQuantizationType.IQ4_KS      : ( 256,  136),
    GGMLQuantizationType.IQ2_KS      : ( 256,   70),
    GGMLQuantizationType.IQ4_KSS     : ( 256,  128),
    GGMLQuantizationType.Q8_K16      : (  64,   64),
    GGMLQuantizationType.Q8_K32      : ( 256,  292),
    GGMLQuantizationType.Q8_KR8      : ( 256,  292),
    GGMLQuantizationType.Q8_K128     : ( 128,  140),
    GGMLQuantizationType.Q8_KV       : (  32,   32),
    GGMLQuantizationType.IQ5_KS      : ( 256,  168),
    GGMLQuantizationType.IQ2_KT      : ( 256,   68),
    GGMLQuantizationType.IQ3_KT      : ( 256,  100),
    GGMLQuantizationType.IQ4_KT      : ( 256,  128),
    GGMLQuantizationType.IQ3_KS      : ( 256,  102),
    GGMLQuantizationType.IQ2_KL      : ( 256,   86),
    GGMLQuantizationType.IQ1_KT      : ( 256,   56),
    GGMLQuantizationType.Q4_0_R8     : (  32,   18),
    GGMLQuantizationType.Q5_0_R4     : (  32,   22),
    GGMLQuantizationType.Q8_0_R8     : (  32,   34),
    GGMLQuantizationType.Q2_K_R4     : ( 256,   84),
    GGMLQuantizationType.Q3_K_R4     : ( 256,  110),
    GGMLQuantizationType.Q4_K_R4     : ( 256,  144),
    GGMLQuantizationType.Q5_K_R4     : ( 256,  176),
    GGMLQuantizationType.Q6_K_R4     : ( 256,  210),
    GGMLQuantizationType.IQ2_XXS_R4  : ( 256,   66),
    GGMLQuantizationType.IQ2_XS_R4   : ( 256,   74),
    GGMLQuantizationType.IQ3_XXS_R4  : ( 256,   98),
    GGMLQuantizationType.IQ1_S_R4    : (  32,    6),
    GGMLQuantizationType.IQ4_NL_R4   : (  32,   18),
    GGMLQuantizationType.IQ3_S_R4    : ( 256,  110),
    GGMLQuantizationType.IQ2_S_R4    : ( 256,   82),
    GGMLQuantizationType.IQ4_XS_R8   : ( 256,  136),
    GGMLQuantizationType.IQ1_M_R4    : (  32,    7),
    GGMLQuantizationType.BF16_R16    : (   1,    2),
    GGMLQuantizationType.Q6_0_R4     : (  32,   26),
    GGMLQuantizationType.IQ2_BN_R4   : (  64,   16),
    GGMLQuantizationType.IQ2_K_R4    : ( 256,   76),
    GGMLQuantizationType.IQ3_K_R4    : ( 256,  110),
    GGMLQuantizationType.IQ4_K_R4    : ( 256,  144),
    GGMLQuantizationType.IQ5_K_R4    : ( 256,  176),
    GGMLQuantizationType.IQ4_KS_R4   : ( 256,  136),
    GGMLQuantizationType.IQ5_KS_R4   : ( 256,  168),
    GGMLQuantizationType.IQ3_KS_R16  : (  32,   13),
    GGMLQuantizationType.IQ4_KS_R16  : (  32,   17),
    GGMLQuantizationType.IQ5_KS_R16  : (  32,   21),
    GGMLQuantizationType.Q8_KV_R8    : (  32,   32),
    GGMLQuantizationType.Q8_K_R8     : ( 256,  258),
}

# row_meta_size from the ggml.c type traits; ggml_row_size() adds it once per row
GGML_ROW_META_SIZES: dict[GGMLQuantizationType, int] = {
    GGMLQuantizationType.IQ1_BN      :  2,
    GGMLQuantizationType.IQ2_BN      :  4,
    GGMLQuantizationType.IQ2_BN_R4   :  4,
    GGMLQuantizationType.IQ1_S_R4    :  2,
    GGMLQuantizationType.IQ1_M_R4    :  2,
    GGMLQuantizationType.IQ2_KS      :  2,
    GGMLQuantizationType.IQ2_KL      :  2,
    GGMLQuantizationType.IQ3_KS      :  2,
    GGMLQuantizationType.IQ4_KS      :  4,
    GGMLQuantizationType.NVFP4_KS    :  4,
    GGMLQuantizationType.F8_E4M3_KS  : 16,
    GGMLQuantizationType.IQ4_NT      :  4,
    GGMLQuantizationType.IQ3_NT      :  4,
    GGMLQuantizationType.IQ4_KS_R4   :  4,
    GGMLQuantizationType.IQ4_KSS     :  4,
    GGMLQuantizationType.IQ5_KS      :  4,
    GGMLQuantizationType.IQ5_KS_R4   :  4,
    GGMLQuantizationType.IQ1_KT      :  4,
    GGMLQuantizationType.IQ2_KT      :  4,
    GGMLQuantizationType.IQ3_KT      :  4,
    GGMLQuantizationType.IQ4_KT      :  4,
    GGMLQuantizationType.Q8_KV       :  8,
    GGMLQuantizationType.Q8_KV_R8    :  4,
    GGMLQuantizationType.Q8_K16      : 20,
    GGMLQuantizationType.IQ3_KS_R16  :  4,
    GGMLQuantizationType.IQ4_KS_R16  :  4,
    GGMLQuantizationType.IQ5_KS_R16  :  4,
}


# Aliases for backward compatibility.

# general
KEY_GENERAL_ARCHITECTURE         = Keys.General.ARCHITECTURE
KEY_GENERAL_QUANTIZATION_VERSION = Keys.General.QUANTIZATION_VERSION
KEY_GENERAL_ALIGNMENT            = Keys.General.ALIGNMENT
KEY_GENERAL_NAME                 = Keys.General.NAME
KEY_GENERAL_AUTHOR               = Keys.General.AUTHOR
KEY_GENERAL_URL                  = Keys.General.URL
KEY_GENERAL_DESCRIPTION          = Keys.General.DESCRIPTION
KEY_GENERAL_LICENSE              = Keys.General.LICENSE
KEY_GENERAL_SOURCE_URL           = Keys.General.SOURCE_URL
KEY_GENERAL_FILE_TYPE            = Keys.General.FILE_TYPE

# LLM
KEY_VOCAB_SIZE            = Keys.LLM.VOCAB_SIZE
KEY_CONTEXT_LENGTH        = Keys.LLM.CONTEXT_LENGTH
KEY_EMBEDDING_LENGTH      = Keys.LLM.EMBEDDING_LENGTH
KEY_BLOCK_COUNT           = Keys.LLM.BLOCK_COUNT
KEY_FEED_FORWARD_LENGTH   = Keys.LLM.FEED_FORWARD_LENGTH
KEY_USE_PARALLEL_RESIDUAL = Keys.LLM.USE_PARALLEL_RESIDUAL
KEY_TENSOR_DATA_LAYOUT    = Keys.LLM.TENSOR_DATA_LAYOUT

# attention
KEY_ATTENTION_HEAD_COUNT        = Keys.Attention.HEAD_COUNT
KEY_ATTENTION_HEAD_COUNT_KV     = Keys.Attention.HEAD_COUNT_KV
KEY_ATTENTION_MAX_ALIBI_BIAS    = Keys.Attention.MAX_ALIBI_BIAS
KEY_ATTENTION_CLAMP_KQV         = Keys.Attention.CLAMP_KQV
KEY_ATTENTION_LAYERNORM_EPS     = Keys.Attention.LAYERNORM_EPS
KEY_ATTENTION_LAYERNORM_RMS_EPS = Keys.Attention.LAYERNORM_RMS_EPS

# RoPE
KEY_ROPE_DIMENSION_COUNT      = Keys.Rope.DIMENSION_COUNT
KEY_ROPE_FREQ_BASE            = Keys.Rope.FREQ_BASE
KEY_ROPE_SCALING_TYPE         = Keys.Rope.SCALING_TYPE
KEY_ROPE_SCALING_FACTOR       = Keys.Rope.SCALING_FACTOR
KEY_ROPE_SCALING_ORIG_CTX_LEN = Keys.Rope.SCALING_ORIG_CTX_LEN
KEY_ROPE_SCALING_FINETUNED    = Keys.Rope.SCALING_FINETUNED

# SSM
KEY_SSM_CONV_KERNEL    = Keys.SSM.CONV_KERNEL
KEY_SSM_INNER_SIZE     = Keys.SSM.INNER_SIZE
KEY_SSM_STATE_SIZE     = Keys.SSM.STATE_SIZE
KEY_SSM_TIME_STEP_RANK = Keys.SSM.TIME_STEP_RANK

# tokenization
KEY_TOKENIZER_MODEL      = Keys.Tokenizer.MODEL
KEY_TOKENIZER_PRE        = Keys.Tokenizer.PRE
KEY_TOKENIZER_LIST       = Keys.Tokenizer.LIST
KEY_TOKENIZER_TOKEN_TYPE = Keys.Tokenizer.TOKEN_TYPE
KEY_TOKENIZER_SCORES     = Keys.Tokenizer.SCORES
KEY_TOKENIZER_MERGES     = Keys.Tokenizer.MERGES
KEY_TOKENIZER_BOS_ID     = Keys.Tokenizer.BOS_ID
KEY_TOKENIZER_EOS_ID     = Keys.Tokenizer.EOS_ID
KEY_TOKENIZER_UNK_ID     = Keys.Tokenizer.UNK_ID
KEY_TOKENIZER_SEP_ID     = Keys.Tokenizer.SEP_ID
KEY_TOKENIZER_PAD_ID     = Keys.Tokenizer.PAD_ID
KEY_TOKENIZER_CLS_ID     = Keys.Tokenizer.CLS_ID
KEY_TOKENIZER_MASK_ID    = Keys.Tokenizer.MASK_ID
KEY_TOKENIZER_HF_JSON    = Keys.Tokenizer.HF_JSON
KEY_TOKENIZER_RWKV       = Keys.Tokenizer.RWKV

KEY_TOKENIZER_FIM_PRE_ID = Keys.Tokenizer.FIM_PRE_ID
KEY_TOKENIZER_FIM_SUF_ID = Keys.Tokenizer.FIM_SUF_ID
KEY_TOKENIZER_FIM_MID_ID = Keys.Tokenizer.FIM_MID_ID
KEY_TOKENIZER_FIM_PAD_ID = Keys.Tokenizer.FIM_PAD_ID
KEY_TOKENIZER_FIM_REP_ID = Keys.Tokenizer.FIM_REP_ID
KEY_TOKENIZER_FIM_SEP_ID = Keys.Tokenizer.FIM_SEP_ID

KEY_TOKENIZER_PREFIX_ID  = Keys.Tokenizer.PREFIX_ID
KEY_TOKENIZER_SUFFIX_ID  = Keys.Tokenizer.SUFFIX_ID
KEY_TOKENIZER_MIDDLE_ID  = Keys.Tokenizer.MIDDLE_ID
KEY_TOKENIZER_EOT_ID     = Keys.Tokenizer.EOT_ID
KEY_TOKENIZER_EOM_ID     = Keys.Tokenizer.EOM_ID
