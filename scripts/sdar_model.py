"""SDAR-1.7B (block diffusion, Qwen3 architecture) as a small, self-contained PyTorch module
for ONNX export. Used by setup_llm.py; it reads the weights straight from the safetensors
file, so no code from the model repo is run.

One call processes the *current block* (up to 32 tokens) on top of a cache of all earlier
blocks:

    tokens, probs, present_k, present_v = model(input_ids, past_k, past_v)

    input_ids   int64  [1, n]               the current block (some slots are <|MASK|>)
    past_k/v    fp     [layers, kv_heads, P, head_dim]   keys/values of the P earlier tokens
    tokens      int64  [n]                  the most likely token at each position
    probs       fp32   [n]                  its probability (the model's confidence)
    present_k/v fp     [layers, kv_heads, P + n, head_dim]   past + this block

SDAR attends block-causally: a block sees every earlier block and all of itself, in both
directions. With the earlier blocks in the cache, that is plain non-causal attention over
[past | current], so no attention mask is needed. Positions continue from P.

Only the top token and its probability leave the graph, not 32 x 151,936 logits.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dt)


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        h, d = c["hidden_size"], c["head_dim"]
        self.nh, self.nkv, self.d = c["num_attention_heads"], c["num_key_value_heads"], d
        self.input_layernorm = RMSNorm(h, c["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(h, c["rms_norm_eps"])
        self.q_proj = nn.Linear(h, self.nh * d, bias=False)
        self.k_proj = nn.Linear(h, self.nkv * d, bias=False)
        self.v_proj = nn.Linear(h, self.nkv * d, bias=False)
        self.o_proj = nn.Linear(self.nh * d, h, bias=False)
        self.q_norm = RMSNorm(d, c["rms_norm_eps"])
        self.k_norm = RMSNorm(d, c["rms_norm_eps"])
        i = c["intermediate_size"]
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)

    def forward(self, x, cos, sin, past_k, past_v):
        n = x.shape[1]
        y = self.input_layernorm(x)
        q = self.q_norm(self.q_proj(y).view(1, n, self.nh, self.d)).transpose(1, 2)
        k = self.k_norm(self.k_proj(y).view(1, n, self.nkv, self.d)).transpose(1, 2)
        v = self.v_proj(y).view(1, n, self.nkv, self.d).transpose(1, 2)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        k = torch.cat([past_k[None], k], dim=2)          # [1, kv, P + n, d]
        v = torch.cat([past_v[None], v], dim=2)
        rep = self.nh // self.nkv
        kk = k.repeat_interleave(rep, dim=1)
        vv = v.repeat_interleave(rep, dim=1)
        att = torch.softmax((q @ kk.transpose(-1, -2)).float() * self.d ** -0.5, dim=-1).to(q.dtype)
        o = (att @ vv).transpose(1, 2).reshape(1, n, self.nh * self.d)
        x = x + self.o_proj(o)
        y = self.post_attention_layernorm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))
        return x, k[0], v[0]


class SdarBlockModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList(Layer(c) for _ in range(c["num_hidden_layers"]))
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False)
        d = c["head_dim"]
        inv_freq = 1.0 / (c["rope_theta"] ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, input_ids, past_k, past_v):
        n = input_ids.shape[1]
        P = past_k.shape[2]
        pos = (torch.arange(n, device=input_ids.device) + P).float()
        freqs = pos[:, None] * self.inv_freq[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        x = self.embed_tokens(input_ids)
        cos, sin = emb.cos().to(x.dtype)[None, None], emb.sin().to(x.dtype)[None, None]
        ks, vs = [], []
        for i, layer in enumerate(self.layers):
            x, k, v = layer(x, cos, sin, past_k[i], past_v[i])
            ks.append(k)
            vs.append(v)
        logits = self.lm_head(self.norm(x))[0].float()          # [n, vocab]
        probs, tokens = torch.softmax(logits, dim=-1).max(dim=-1)
        return tokens, probs, torch.stack(ks), torch.stack(vs)


def load(model_dir, dtype=torch.float32):
    """Build the module from a downloaded SDAR checkpoint (config.json + model.safetensors)."""
    from safetensors.torch import load_file
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    model = SdarBlockModel(config)
    sd = load_file(str(model_dir / "model.safetensors"))
    renamed = {}
    for k, v in sd.items():
        k = k.removeprefix("model.").replace("self_attn.", "").replace("mlp.", "")
        renamed[k] = v.to(dtype)
    missing, unexpected = model.load_state_dict(renamed, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={missing} unexpected={unexpected}")
    return model.to(dtype).eval(), config
