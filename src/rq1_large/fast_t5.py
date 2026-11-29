#!/usr/bin/env python3
"""Drop-in speed & VRAM optimizations for MOMENT's HuggingFace T5 encoder (PyTorch >= 2.4).

Mathematically equivalent under torch.autocast('cuda', dtype=torch.bfloat16) without altering
model parameter names or state_dict keys (100% checkpoint-compatible with existing runs):
  1. T5Attention: replace eager Q@K^T + fp32 softmax + dropout + @V with
     F.scaled_dot_product_attention(..., attn_mask=position_bias_masked, scale=1.0).
     Eliminates [B, H, S, S] intermediate tensors (~54 GiB at B=2048, 24 layers).
  2. NewGELUActivation: replace manual Python tanh formula with fused F.gelu(..., approximate='tanh').
     Eliminates redundant [B, S, d_ff] intermediates (~50+ GiB at B=2048, 24 layers).
  3. T5DenseGatedActDense: remove the 8-bit-quantization fp32 upcast before self.wo
     (under bf16 autocast self.wo.weight is fp32, which caused a useless 33 GiB fp32 copy).
  4. T5LayerNorm: use fused F.rms_norm (accumulates variance in fp32 internally, outputs in
     autocast bf16 when active, eliminating 48x fp32 activation copies).
"""
from types import MethodType

import torch
import torch.nn.functional as F
from transformers.activations import NewGELUActivation
from transformers.models.t5.modeling_t5 import (
    EncoderDecoderCache,
    T5Attention,
    T5DenseGatedActDense,
    T5LayerNorm,
)


def _fast_t5_layer_norm_forward(self, hidden_states):
    if torch.is_autocast_enabled():
        target_dtype = torch.get_autocast_dtype(hidden_states.device.type)
        x = hidden_states.to(target_dtype)
        w = self.weight.to(target_dtype)
        return F.rms_norm(x, (x.shape[-1],), w, self.variance_epsilon)
    return F.rms_norm(
        hidden_states.to(torch.float32),
        (hidden_states.shape[-1],),
        self.weight.to(torch.float32),
        self.variance_epsilon,
    ).to(self.weight.dtype)


def _fast_new_gelu_forward(self, input: torch.Tensor) -> torch.Tensor:
    return F.gelu(input, approximate='tanh')


def _fast_t5_gated_ffn_forward(self, hidden_states):
    hidden_gelu = self.act(self.wi_0(hidden_states))
    hidden_linear = self.wi_1(hidden_states)
    hidden_states = hidden_gelu * hidden_linear
    hidden_states = self.dropout(hidden_states)
    hidden_states = self.wo(hidden_states)
    return hidden_states


def _fast_t5_attention_forward(
    self,
    hidden_states,
    mask=None,
    key_value_states=None,
    position_bias=None,
    past_key_values=None,
    layer_head_mask=None,
    query_length=None,
    use_cache=False,
    output_attentions=False,
    cache_position=None,
):
    # Fall back to original eager path only for rare inference/introspection features
    if output_attentions or layer_head_mask is not None or self.pruned_heads:
        return self._orig_forward(
            hidden_states,
            mask=mask,
            key_value_states=key_value_states,
            position_bias=position_bias,
            past_key_values=past_key_values,
            layer_head_mask=layer_head_mask,
            query_length=query_length,
            use_cache=use_cache,
            output_attentions=output_attentions,
            cache_position=cache_position,
        )

    batch_size, seq_length = hidden_states.shape[:2]
    is_cross_attention = key_value_states is not None

    query_states = self.q(hidden_states)
    query_states = query_states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)

    is_updated = False
    if isinstance(past_key_values, EncoderDecoderCache):
        is_updated = past_key_values.is_updated.get(self.layer_idx)
        curr_past_key_value = (
            past_key_values.cross_attention_cache if is_cross_attention else past_key_values.self_attention_cache
        )
    else:
        curr_past_key_value = past_key_values

    current_states = key_value_states if is_cross_attention else hidden_states
    if is_cross_attention and past_key_values is not None and is_updated:
        key_states = curr_past_key_value.layers[self.layer_idx].keys
        value_states = curr_past_key_value.layers[self.layer_idx].values
    else:
        key_states = self.k(current_states)
        value_states = self.v(current_states)
        key_states = key_states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)

        if past_key_values is not None:
            cache_position_upd = cache_position if not is_cross_attention else None
            key_states, value_states = curr_past_key_value.update(
                key_states, value_states, self.layer_idx, {'cache_position': cache_position_upd}
            )
            if is_cross_attention and isinstance(past_key_values, EncoderDecoderCache):
                past_key_values.is_updated[self.layer_idx] = True

    if position_bias is None:
        key_length = key_states.shape[-2]
        real_seq_length = query_length if query_length is not None else cache_position[-1] + 1
        if not self.has_relative_attention_bias:
            position_bias = torch.zeros(
                (1, self.n_heads, seq_length, key_length),
                device=query_states.device,
                dtype=query_states.dtype,
            )
            if self.gradient_checkpointing and self.training:
                position_bias.requires_grad = True
        else:
            position_bias = self.compute_bias(
                real_seq_length, key_length, device=query_states.device, cache_position=cache_position
            )
            position_bias = position_bias[:, :, -seq_length:, :]

        if mask is not None:
            causal_mask = mask[:, :, :, :key_length]
            position_bias = position_bias + causal_mask

    attn_bias = position_bias.to(query_states.dtype)
    dropout_p = self.dropout if self.training else 0.0
    # T5 does NOT scale QK^T by 1/sqrt(d_k), so scale=1.0 is mandatory.
    attn_output = F.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        attn_mask=attn_bias,
        dropout_p=dropout_p,
        is_causal=False,
        scale=1.0,
    )

    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.view(batch_size, -1, self.inner_dim)
    attn_output = self.o(attn_output)
    return (attn_output, position_bias)


def patch_t5_fast(encoder, *, sdpa: bool = True, gelu: bool = True, ffn_bf16: bool = True, rmsnorm: bool = True):
    """In-place patch T5Stack modules for low-VRAM, high-MFU bf16 training."""
    counts = {'sdpa': 0, 'gelu': 0, 'ffn_bf16': 0, 'rmsnorm': 0}
    for m in encoder.modules():
        if sdpa and isinstance(m, T5Attention):
            if not hasattr(m, '_orig_forward'):
                m._orig_forward = m.forward
            m.forward = MethodType(_fast_t5_attention_forward, m)
            counts['sdpa'] += 1
        elif gelu and isinstance(m, NewGELUActivation):
            m.forward = MethodType(_fast_new_gelu_forward, m)
            counts['gelu'] += 1
        elif ffn_bf16 and isinstance(m, T5DenseGatedActDense):
            m.forward = MethodType(_fast_t5_gated_ffn_forward, m)
            counts['ffn_bf16'] += 1
        elif rmsnorm and isinstance(m, T5LayerNorm):
            m.forward = MethodType(_fast_t5_layer_norm_forward, m)
            counts['rmsnorm'] += 1
    return counts
