from __future__ import annotations
from typing import List
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
	def __init__(self, embed_dim: int, num_heads: int) -> None:
		super().__init__()
		assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
		self.num_heads = num_heads
		self.head_dim = embed_dim // num_heads
		self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
		self.proj = nn.Linear(embed_dim, embed_dim)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		B, T, C = x.size()
		qkv = self.qkv(x).view(B, T, 3, self.num_heads, self.head_dim)
		q, k, v = qkv.unbind(dim=2)  # each: (B, T, H, D)
		q = q.transpose(1, 2)  # (B, H, T, D)
		k = k.transpose(1, 2)  # (B, H, T, D)
		v = v.transpose(1, 2)  # (B, H, T, D)
		scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, T, T)
		mask = torch.triu(torch.ones((T, T), device=x.device), diagonal=1).bool()
		scores = scores.masked_fill(mask, float("-inf"))
		attn = F.softmax(scores, dim=-1)
		out = attn @ v  # (B, H, T, D)
		out = out.transpose(1, 2).contiguous().view(B, T, -1)  # (B, T, C)
		out = self.proj(out)
		return out


class MiniTransformer(nn.Module):
	def __init__(self, vocab_size: int, embed_dim: int = 256, num_heads: int = 4, num_layers: int = 2) -> None:
		super().__init__()
		self.embed_dim = embed_dim
		self.token_emb = nn.Embedding(vocab_size, embed_dim)
		self.layers = nn.ModuleList([CausalSelfAttention(embed_dim, num_heads) for _ in range(num_layers)])
		self.ln_f = nn.LayerNorm(embed_dim)
		self.head = nn.Linear(embed_dim, vocab_size)

	def ensure_vocab_size(self, new_vocab_size: int) -> None:
		current = self.head.out_features
		if new_vocab_size <= current:
			return
		device = next(self.parameters()).device
		# grow embedding
		old_emb = self.token_emb.weight.data
		new_emb = nn.Embedding(new_vocab_size, self.embed_dim).to(device)
		new_emb.weight.data[:old_emb.size(0)] = old_emb
		new_emb.weight.data[old_emb.size(0):].normal_(mean=0.0, std=0.02)
		self.token_emb = new_emb
		# grow output head
		old_w = self.head.weight.data
		old_b = self.head.bias.data
		new_head = nn.Linear(self.embed_dim, new_vocab_size).to(device)
		new_head.weight.data[:old_w.size(0)] = old_w
		new_head.bias.data[:old_b.size(0)] = old_b
		new_head.weight.data[old_w.size(0):].normal_(mean=0.0, std=0.02)
		new_head.bias.data[old_b.size(0):].zero_()
		self.head = new_head

	def forward(self, idx: torch.Tensor) -> torch.Tensor:
		x = self.token_emb(idx)
		for l in self.layers:
			x = l(x)
		x = self.ln_f(x)
		logits = self.head(x)
		return logits

	@torch.no_grad()
	def generate(self, ids: List[int], max_new_tokens: int = 64, top_k: int = 5) -> List[List[int]]:
		device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
		self.to(device)
		idx = torch.tensor([ids], dtype=torch.long, device=device)
		for _ in range(max_new_tokens):
			logits = self(idx)
			logits = logits[:, -1, :]
			probs = F.softmax(logits, dim=-1)
			vals, inds = torch.topk(probs, k=top_k, dim=-1)
			choice = inds[:, 0]  # greedy pick
			idx = torch.cat([idx, choice.unsqueeze(1)], dim=1)
		return [idx[0].tolist()]
