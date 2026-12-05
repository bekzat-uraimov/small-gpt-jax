"""The GPT model. Class names must stay the same, because the saved weights use them."""
import dataclasses

import flax.linen as nn
import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256  # context length
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2


class Head(nn.Module):
    config: GPTConfig
    head_size: int

    @nn.compact
    def __call__(self, x, deterministic):
        T = x.shape[1]
        k = nn.Dense(self.head_size, use_bias=False)(x)
        q = nn.Dense(self.head_size, use_bias=False)(x)
        v = nn.Dense(self.head_size, use_bias=False)(x)
        wei = q @ k.transpose(0, 2, 1) / jnp.sqrt(self.head_size)
        # causal mask: a position can only look at itself and earlier positions
        wei = jnp.where(jnp.tril(jnp.ones((T, T))) == 0, -jnp.inf, wei)
        wei = jax.nn.softmax(wei, axis=-1)
        wei = nn.Dropout(rate=self.config.dropout, deterministic=deterministic)(wei)
        return wei @ v


class MultiHeadAttention(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, x, deterministic):
        head_size = self.config.n_embd // self.config.n_head
        outs = [Head(self.config, head_size)(x, deterministic) for _ in range(self.config.n_head)]
        out = nn.Dense(self.config.n_embd)(jnp.concatenate(outs, axis=-1))
        return nn.Dropout(rate=self.config.dropout, deterministic=deterministic)(out)


class MLP(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, x, deterministic):
        x = nn.gelu(nn.Dense(4 * self.config.n_embd)(x))
        x = nn.Dense(self.config.n_embd)(x)
        return nn.Dropout(rate=self.config.dropout, deterministic=deterministic)(x)


class Block(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, x, deterministic):
        x = x + MultiHeadAttention(self.config)(nn.LayerNorm()(x), deterministic)
        x = x + MLP(self.config)(nn.LayerNorm()(x), deterministic)
        return x


class GPT(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, idx, deterministic=True):
        T = idx.shape[1]
        tok = nn.Embed(self.config.vocab_size, self.config.n_embd)(idx)
        pos = nn.Embed(self.config.block_size, self.config.n_embd)(jnp.arange(T))
        x = nn.Dropout(rate=self.config.dropout, deterministic=deterministic)(tok + pos)
        for _ in range(self.config.n_layer):
            x = Block(self.config)(x, deterministic)
        x = nn.LayerNorm()(x)
        return nn.Dense(self.config.vocab_size)(x)
