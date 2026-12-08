"""Memory-bounded execution of the pinned T5 encoder attention on MPS."""
from types import MethodType

import torch
from torch.nn import functional as F


def block_encoder_attention(model, *, threshold=1024, block_size=256):
    """Use all keys per query, retaining Transformers' bias and FP32 softmax.

    The encoder normally holds an expanded position-bias tensor for every
    (head, query, key) and shares it across layers. Here the shared value is a
    compact one-dimensional relative-offset table. Each layer expands only the
    current query block. The decoder, short inputs and unsupported modes retain
    the original Hugging Face implementation.
    """
    attention_layers = [layer.layer[0].SelfAttention for layer in model.encoder.block]
    first = attention_layers[0]

    def forward(
        self, hidden_states, mask=None, key_value_states=None, position_bias=None,
        past_key_values=None, layer_head_mask=None, query_length=None, use_cache=False,
        output_attentions=False, cache_position=None,
    ):
        length = hidden_states.shape[1]
        batch = hidden_states.shape[0]
        positions = torch.arange(length, device=hidden_states.device)
        if position_bias is None:
            offsets = torch.arange(1 - length, length, device=hidden_states.device)
            position_bias = first._relative_position_bucket(
                offsets, bidirectional=True, num_buckets=first.relative_attention_num_buckets,
                max_distance=first.relative_attention_max_distance,
            )
        query_positions = cache_position if cache_position is not None else positions

        query = self.q(hidden_states).view(batch, length, self.n_heads, self.key_value_proj_dim).transpose(1, 2)
        key = self.k(hidden_states).view(batch, length, self.n_heads, self.key_value_proj_dim).transpose(1, 2)
        value = self.v(hidden_states).view(batch, length, self.n_heads, self.key_value_proj_dim).transpose(1, 2)
        key_transposed = key.transpose(2, 3)
        outputs = []
        for start in range(0, length, block_size):
            end = min(start + block_size, length)
            relative_offsets = positions[None, :] - query_positions[start:end, None] + length - 1
            bias = first.relative_attention_bias(position_bias[relative_offsets]).permute(2, 0, 1).unsqueeze(0)
            if mask is not None:
                bias = bias + (mask if mask.shape[-2] == 1 else mask[:, :, start:end, :])
            logits = torch.matmul(query[:, :, start:end, :], key_transposed)
            logits += bias
            weights = F.softmax(logits.float(), dim=-1).to(logits.dtype)
            outputs.append(torch.matmul(weights, value))
        combined = torch.cat(outputs, dim=2).transpose(1, 2).contiguous().view(batch, length, self.inner_dim)
        return self.o(combined), position_bias

    # T5 encoder attentions do not expose a usable layer index in every Transformers release.
    for layer in attention_layers:
        original = layer.forward

        def bind(saved):
            def dispatch(self, hidden_states, **kwargs):
                return forward(self, hidden_states, **kwargs) if (
                    hidden_states.device.type == "mps" and hidden_states.shape[1] > threshold
                    and not self.training and kwargs.get("past_key_values") is None
                    and kwargs.get("key_value_states") is None and kwargs.get("layer_head_mask") is None
                    and not kwargs.get("use_cache") and not kwargs.get("output_attentions") and not self.pruned_heads
                ) else saved(hidden_states, **kwargs)
            return dispatch

        layer.forward = MethodType(bind(original), layer)
