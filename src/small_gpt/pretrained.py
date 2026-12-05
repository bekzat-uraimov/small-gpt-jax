"""Loading the trained weights and generating text."""
import dataclasses
import json
import os
import urllib.request
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from .model import GPT, GPTConfig

RELEASE_URL = "https://github.com/bekzat-uraimov/small-gpt-jax/releases/download/v0.1.0/"
CACHE_DIR = Path.home() / ".cache" / "small-gpt-jax" / "v0.1.0"


def _download(name):
    path = CACHE_DIR / name
    if not path.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name} ...")
        # download to a temp name first, so a broken download is not reused
        tmp = path.with_name(name + ".part")
        urllib.request.urlretrieve(RELEASE_URL + name, tmp)
        os.replace(tmp, path)
    return path


class SmallGPT:
    def __init__(self, config, chars, params):
        self.config = config
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.chars = chars
        self.params = params
        model = GPT(config)
        # fixed window size, so jit compiles only once
        self._next_logits = jax.jit(lambda p, window, last: model.apply({"params": p}, window)[0, last])

    def encode(self, text):
        unknown = sorted(set(text) - set(self.stoi))
        if unknown:
            raise ValueError(f"characters the model does not know: {unknown}")
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)

    def generate(self, prompt="ROMEO:", max_new_tokens=500, temperature=0.8, top_k=40, seed=0):
        if not prompt:
            raise ValueError("prompt must not be empty")
        if temperature <= 0:
            raise ValueError("temperature must be above 0")
        key = jax.random.PRNGKey(seed)
        ids = self.encode(prompt)
        for _ in range(max_new_tokens):
            context = ids[-self.config.block_size:]
            window = np.zeros((1, self.config.block_size), np.int32)
            window[0, : len(context)] = context  # right padding is safe with a causal mask
            logits = self._next_logits(self.params, window, len(context) - 1) / temperature
            if top_k:
                kth = jax.lax.top_k(logits, min(top_k, logits.shape[-1]))[0][-1]
                logits = jnp.where(logits < kth, -jnp.inf, logits)
            key, subkey = jax.random.split(key)
            ids.append(int(jax.random.categorical(subkey, logits)))
        return self.decode(ids)


def load(path=None):
    """Load the model from a local folder, or download the released weights."""
    if path is None:
        config_file, params_file = _download("config.json"), _download("params.msgpack")
    else:
        config_file, params_file = Path(path) / "config.json", Path(path) / "params.msgpack"
    saved = json.loads(Path(config_file).read_text())
    fields = {f.name for f in dataclasses.fields(GPTConfig)}
    config = GPTConfig(**{k: v for k, v in saved["config"].items() if k in fields})
    params = serialization.msgpack_restore(Path(params_file).read_bytes())
    return SmallGPT(config, saved["chars"], params)
