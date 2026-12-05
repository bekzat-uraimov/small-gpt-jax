# small-gpt-jax

A small GPT that writes Shakespeare-style text one character at a time. I built and trained it in JAX and Flax to understand how a Transformer works inside.

## Install

```bash
pip install git+https://github.com/bekzat-uraimov/small-gpt-jax
```

## Use

```bash
small-gpt "ROMEO:" --tokens 300
```

```python
from small_gpt import load

model = load()
print(model.generate("ROMEO:", max_new_tokens=300))
```

The first run downloads the weights (about 43 MB) from the GitHub release.

Example output:

```text
ROMEO:
Where hath lost
The courts of heaven in the head of York?
The crown draws but the ground of war;
And then true did but the frown of his body:
I am the cause of his rage and heir;
To cross me a most compliment.
```

## Model

| | |
|---|---|
| Parameters | 10.8M |
| Layers, heads, embedding | 6, 6, 384 |
| Context | 256 characters |
| Data | Tiny Shakespeare (about 1.1M characters) |
| Training | 5000 steps on a Colab T4 GPU, about 37 minutes |

## Results

Validation loss was best at step 2500 (1.47) and went up to 1.53 by step 5000, so the model started to overfit. The released weights are from step 5000, because I did not save the weights at the best step. Next time I would keep the best checkpoint during training.

The text looks like a play, but the meaning is often unclear.

The training code and experiments are in [the notebook](notebooks/small_gpt_from_scratch.ipynb).

## Credit

Started from a guided exercise in CS 310 at Bellevue College. I used AI tools while working on it.
