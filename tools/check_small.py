"""Compare GGUF small tensors (norms/scales) against the HF checkpoint to detect folded constants."""
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from check_weights import g, hf_tensor  # noqa: E402  (reuses the open GGUF + HTTP helpers)
from quant import dequant  # noqa: E402

pairs = [
    ("blk.0.ffn_gate_inp.scale", "model.language_model.layers.0.router.scale"),
    ("blk.0.ffn_down_exps.scale", "model.language_model.layers.0.router.per_expert_scale"),
    ("blk.0.layer_output_scale.weight", "model.language_model.layers.0.layer_scalar"),
    ("blk.0.attn_norm.weight", "model.language_model.layers.0.input_layernorm.weight"),
    ("blk.0.attn_q_norm.weight", "model.language_model.layers.0.self_attn.q_norm.weight"),
    ("blk.0.attn_k_norm.weight", "model.language_model.layers.0.self_attn.k_norm.weight"),
    ("blk.0.ffn_norm.weight", "model.language_model.layers.0.pre_feedforward_layernorm.weight"),
    ("blk.0.pre_ffw_norm_2.weight", "model.language_model.layers.0.pre_feedforward_layernorm_2.weight"),
    ("blk.0.post_ffw_norm_1.weight", "model.language_model.layers.0.post_feedforward_layernorm_1.weight"),
    ("blk.0.post_ffw_norm_2.weight", "model.language_model.layers.0.post_feedforward_layernorm_2.weight"),
    ("blk.0.post_ffw_norm.weight", "model.language_model.layers.0.post_feedforward_layernorm.weight"),
    ("blk.0.post_attention_norm.weight", "model.language_model.layers.0.post_attention_layernorm.weight"),
    ("output_norm.weight", "model.language_model.norm.weight"),
]
for ours_name, hf_name in pairs:
    ours = dequant(g, ours_name).reshape(-1)
    ref, _ = hf_tensor(hf_name)
    ref = ref.reshape(-1)
    ratio = ours / np.where(ref == 0, np.nan, ref)
    print(f"{ours_name:34s} gguf[:3]={ours[:3]}  hf[:3]={ref[:3]}  ratio med={np.nanmedian(ratio):.5f} "
          f"diff med={np.median(ours - ref):.5f}  max|gguf-hf|={np.abs(ours - ref).max():.3e}")
