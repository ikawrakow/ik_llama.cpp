import argparse
from pathlib import Path
import sys

import numpy as np

parser = argparse.ArgumentParser(description='Generate deterministic random Qwen4 regression fixtures; no trained weights.')
parser.add_argument('output_dir', type=Path)
args = parser.parse_args()
s = Path(__file__).resolve().parents[1]
r = args.output_dir
r.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(s / 'gguf-py'))
import gguf
for moe in [False, True]:
    name = 'tiny-qwen4' + ('-moe' if moe else '-dense') + '-ple.gguf'
    writer = gguf.GGUFWriter(r / name, 'qwen4exp')
    rng = np.random.default_rng(20261204)
    ints = {
        'block_count': 4,
        'context_length': 8192,
        'embedding_length': 64,
        'feed_forward_length': 128,
        'attention.head_count': 4,
        'attention.head_count_kv': 2,
        'attention.key_length': 64,
        'attention.value_length': 64,
        'ssm.conv_kernel': 4,
        'ssm.state_size': 8,
        'ssm.group_count': 2,
        'ssm.time_step_rank': 4,
        'ssm.inner_size': 32,
        'full_attention_interval': 4,
        'rope.dimension_count': 16,
        'hyper_connection.count': 4,
        'hyper_connection.low_rank': 8,
        'attention.indexer.head_count': 4,
        'attention.indexer.key_length': 64,
        'attention.indexer.top_k': 8,
        'ple.ngram_size': 3,
        'ple.heads_per_ngram': 2,
        'ple.conv_kernel': 4,
        'ple.eos_token_id': 255,
        'embedding_length_per_layer_input': 8,
        'vocab_size': 256,
    }
    if moe:
        ints.update({'expert_count': 4, 'expert_used_count': 2, 'expert_feed_forward_length': 64, 'expert_shared_feed_forward_length': 64})
    for k, v in ints.items():
        writer.add_uint32('qwen4exp.' + k, v)
    writer.add_float32('qwen4exp.attention.layer_norm_rms_epsilon', 1e-06)
    writer.add_float32('qwen4exp.rope.freq_base', 10000000.0)
    arrays = {
        'rope.dimension_sections': [3, 3, 2, 0],
        'attention.recurrent_layers': [True, True, True, False],
        'attention.compress_ratios': [0, 0, 0, 4],
        'ple.layers': [1],
        'ple.layer_multipliers': [3, 5, 7],
        'ple.head_offsets': [0, 113, 240, 371],
        'ple.head_vocab_sizes': [113, 127, 131, 137],
    }
    for k, v in arrays.items():
        if k in ['ple.layer_multipliers', 'ple.head_offsets', 'ple.head_vocab_sizes']:
            writer.add_key_value('qwen4exp.' + k, v, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64)
        else:
            writer.add_array('qwen4exp.' + k, v)
    writer.add_string('tokenizer.ggml.model', 'none')
    writer.add_name('Synthetic Qwen4 parallel regression ' + name)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)

    def t(name, shape, ones=False):
        a = np.ones(tuple(reversed(shape)), dtype=np.float32) if ones else rng.normal(0, 0.04, tuple(reversed(shape))).astype(np.float32)
        if name.endswith('.ssm_a'):
            a = -np.exp(a)
        writer.add_tensor(name, np.ascontiguousarray(a))
    t('token_embd.weight', [64, 256])
    t('output.weight', [64, 256])
    t('output_hc_norm.weight', [256], True)
    t('output_hc_down.weight', [256, 8])
    t('output_hc_up.weight', [8, 256])
    t('per_layer_token_embd.weight', [8, 508])
    for i in range(4):
        p = 'blk.' + str(i) + '.'
        for tag in ['attn', 'ffn']:
            t(p + 'hc_' + tag + '_norm.weight', [256], True)
            t(p + 'hc_' + tag + '_down_inject.weight', [256, 12])
            t(p + 'hc_' + tag + '_up.weight', [8, 256])
        if i == 1:
            t(p + 'ple_key.weight', [32, 256])
            t(p + 'ple_value.weight', [32, 64])
            t(p + 'ple_conv1d.weight', [4, 256])
            for tag in ['key', 'query', 'conv']:
                t(p + 'ple_norm_' + tag + '.weight', [256], True)
        if i < 3:
            t(p + 'attn_qkv_gate.weight', [64, 96])
            t(p + 'ssm_conv1d.weight', [4, 64])
            t(p + 'ssm_dt.bias', [4])
            t(p + 'ssm_a', [4])
            t(p + 'ssm_beta_alpha.weight', [64, 8])
            t(p + 'ssm_norm.weight', [8], True)
            t(p + 'ssm_out.weight', [32, 64])
        else:
            t(p + 'attn_q.weight', [64, 512])
            t(p + 'attn_k.weight', [64, 128])
            t(p + 'attn_v.weight', [64, 128])
            t(p + 'attn_output.weight', [256, 64])
            for tag in ['q', 'k']:
                t(p + 'attn_' + tag + '_norm.weight', [64], True)
                t(p + 'indexer.' + tag + '_norm.weight', [64], True)
            t(p + 'indexer.q_proj.weight', [64, 256])
            t(p + 'indexer.k_proj.weight', [64, 64])
        if moe:
            t(p + 'ffn_gate_inp.weight', [64, 4])
            t(p + 'ffn_gate_exps.weight', [64, 64, 4])
            t(p + 'ffn_up_exps.weight', [64, 64, 4])
            t(p + 'ffn_down_exps.weight', [64, 64, 4])
            t(p + 'ffn_gate_inp_shexp.weight', [64])
            for tag in ['gate', 'up', 'down']:
                t(p + 'ffn_' + tag + '_shexp.weight', [64, 64])
        else:
            t(p + 'ffn_gate.weight', [64, 128])
            t(p + 'ffn_up.weight', [64, 128])
            t(p + 'ffn_down.weight', [128, 64])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print('FIXTURE', name, (r / name).stat().st_size)
