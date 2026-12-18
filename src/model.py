"""
Mini-GPT: Decoder-only Transformer language model.

Architecture:
- Learned token and positional embeddings
- Pre-LayerNorm Transformer blocks
- Multi-head causal self-attention
- GELU feed-forward networks
- Weight-tied language modeling head
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


# ============================================================
# 1. MODEL CONFIGURATION
# ============================================================

@dataclass
class GPTConfig:
    vocab_size: int = 8000
    context_length: int = 256
    embedding_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    feedforward_dim: int = 1024
    dropout: float = 0.1
    eos_token_id: int = 0
    unk_token_id: int = 1
    bias: bool = True
    tie_weights: bool = True
    seed: int = 42

    def __post_init__(self):

        assert self.vocab_size > 0
        assert self.context_length > 0
        assert self.embedding_dim > 0
        assert self.num_layers > 0
        assert self.num_heads > 0

        assert self.embedding_dim % self.num_heads == 0

        assert self.feedforward_dim > 0
        assert 0 <= self.dropout < 1

        assert 0 <= self.eos_token_id < self.vocab_size
        assert 0 <= self.unk_token_id < self.vocab_size

    @property
    def head_dim(self):
        return self.embedding_dim // self.num_heads


# ============================================================
# 2. TOKEN AND POSITIONAL EMBEDDINGS
# ============================================================

class TokenPositionalEmbedding(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_dim
        )

        self.position_embedding = nn.Embedding(
            config.context_length,
            config.embedding_dim
        )

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids):

        batch_size, sequence_length = input_ids.shape

        if sequence_length > self.position_embedding.num_embeddings:
            raise ValueError("Sequence exceeds context length.")

        positions = torch.arange(
            sequence_length,
            device=input_ids.device
        ).unsqueeze(0)

        token_embeddings = self.token_embedding(input_ids)
        position_embeddings = self.position_embedding(positions)

        x = token_embeddings + position_embeddings

        return self.dropout(x)


# ============================================================
# 3. MULTI-HEAD CAUSAL SELF-ATTENTION
# ============================================================

class MultiHeadCausalSelfAttention(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.embedding_dim = config.embedding_dim
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim

        self.qkv_projection = nn.Linear(
            self.embedding_dim,
            3 * self.embedding_dim,
            bias=config.bias
        )

        self.output_projection = nn.Linear(
            self.embedding_dim,
            self.embedding_dim,
            bias=config.bias
        )

        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)

        causal_mask = torch.tril(
            torch.ones(
                config.context_length,
                config.context_length,
                dtype=torch.bool
            )
        )

        self.register_buffer(
            "causal_mask",
            causal_mask.view(1, 1, config.context_length, config.context_length),
            persistent=False
        )

    def forward(self, x):

        batch_size, sequence_length, embedding_dim = x.shape

        # Combined Q, K and V projection
        qkv = self.qkv_projection(x)

        q, k, v = qkv.chunk(3, dim=-1)

        # Split into multiple attention heads
        q = q.view(
            batch_size, sequence_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            batch_size, sequence_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        v = v.view(
            batch_size, sequence_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Scaled dot-product attention
        scores = q @ k.transpose(-2, -1)

        scores = scores / math.sqrt(self.head_dim)

        # Apply causal mask
        mask = self.causal_mask[
            :, :, :sequence_length, :sequence_length
        ]

        scores = scores.masked_fill(~mask, float("-inf"))

        attention_weights = torch.softmax(scores, dim=-1)

        attention_weights = self.attention_dropout(
            attention_weights
        )

        # Weighted sum of values
        output = attention_weights @ v

        # Concatenate attention heads
        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size,
            sequence_length,
            embedding_dim
        )

        output = self.output_projection(output)

        return self.residual_dropout(output)


# ============================================================
# 4. FEED-FORWARD NETWORK
# ============================================================

class FeedForwardNetwork(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                config.embedding_dim,
                config.feedforward_dim,
                bias=config.bias
            ),
            nn.GELU(),
            nn.Linear(
                config.feedforward_dim,
                config.embedding_dim,
                bias=config.bias
            ),
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 5. TRANSFORMER DECODER BLOCK
# ============================================================

class TransformerDecoderBlock(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.ln1 = nn.LayerNorm(config.embedding_dim)

        self.attention = MultiHeadCausalSelfAttention(config)

        self.ln2 = nn.LayerNorm(config.embedding_dim)

        self.feed_forward = FeedForwardNetwork(config)

    def forward(self, x):

        # Pre-LayerNorm attention with residual connection
        x = x + self.attention(self.ln1(x))

        # Pre-LayerNorm feed-forward with residual connection
        x = x + self.feed_forward(self.ln2(x))

        return x


# ============================================================
# 6. COMPLETE MINIGPT MODEL
# ============================================================

class MiniGPT(nn.Module):

    def __init__(self, config: GPTConfig = None):
        super().__init__()

        self.config = config or GPTConfig()

        self.embeddings = TokenPositionalEmbedding(self.config)

        self.blocks = nn.ModuleList([
            TransformerDecoderBlock(self.config)
            for _ in range(self.config.num_layers)
        ])

        self.final_norm = nn.LayerNorm(
            self.config.embedding_dim
        )

        self.lm_head = nn.Linear(
            self.config.embedding_dim,
            self.config.vocab_size,
            bias=False
        )

        # Initialize weights before tying them.
        self.apply(self._initialize_weights)

        # Tie token embedding and output projection weights.
        if self.config.tie_weights:
            self.lm_head.weight = (
                self.embeddings.token_embedding.weight
            )

    @staticmethod
    def _initialize_weights(module):

        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids):

        if input_ids.ndim != 2:
            raise ValueError("Input must have shape (batch, sequence).")

        x = self.embeddings(input_ids)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        return logits
