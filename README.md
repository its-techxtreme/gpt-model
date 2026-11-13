# GPT model

A small character-level transformer. It reads a text file, learns to guess the next character, and can continue a prompt.

This is the decoder half of the original transformer, the GPT shape: token embeddings, position embeddings, pre-norm blocks, and a causal mask so a character cannot see the future. Training is plain Adam on the mean cross entropy. No dropout and the token embedding is not tied to the output layer.

Trained on `corpus.txt` with seed 2:

```bash
python main.py corpus.txt --seed 2 --prompt "The rain " --next "the "
```

```text
trained on 2084 chars vocab 33
loss 3.508 -> 1.120
next:
  'n'    0.294
  'm'    0.131
  'w'    0.107
  'b'    0.097
  'r'    0.070
The rain larnd mange modes han the non
If the notes not babc and secamas ay a ain agat n a whab waby fe in agabc inc and and the an not gahe was sand atin an wngrer han wag sopes and the notes art mayel as n a
```

The loss fell from about 3.5 (close to uniform over 33 characters) to about 1.1. The sample is still messy. The file is only a couple thousand characters, so the model picks up local habits and then falls apart.

The useful check is `the `. In the notes that is usually the start of notes, model, way, bus, or rain, and those are the five letters it ranks highest.

`corpus.txt` is only there so the command has something to read. Pass any utf-8 text file instead.

## Quick start

From this folder, with numpy installed:

```bash
python main.py corpus.txt --seed 2
```

That defaults to 400 steps, which takes about ten seconds here.

## Options

| Flag | Default | What it does |
| --- | --- | --- |
| `file` | | Text to train on |
| `--steps` | `400` | Adam updates |
| `--block` | `32` | How many characters of context |
| `--embd` | `32` | Width of the residual stream |
| `--heads` | `4` | Attention heads. `embd` has to divide by this |
| `--layers` | `2` | Decoder blocks |
| `--lr` | `0.003` | Adam learning rate |
| `--batch` | `16` | Sequences per step |
| `--chars` | `160` | How many new characters to write |
| `--temp` | `0.8` | Lower sticks to likely letters. Higher wanders |
| `--seed` | random | Same seed, same run |
| `--prompt` | start of the file | Text to continue. Every character has to be in the file |
| `--next TEXT` | | Five most likely next characters |

## From Python

```python
import numpy as np
from gpt import GPT, Vocab, train

text = open("corpus.txt", encoding="utf-8").read()
v = Vocab()
v.fit(text)
ids = np.array(v.encode(text))

m = GPT(len(v), n_embd=32, n_head=4, n_layer=2, block=32, seed=2)
losses = train(m, ids, steps=400, lr=3e-3, batch=16, seed=2)
out = m.generate(np.array(v.encode("The rain ")), n=80, temp=0.8, seed=2)
print(v.decode(out))
```

`loss(idx, targets)` runs a forward and a backward and leaves the gradients piled up. `train` clears them, steps Adam, and returns the loss of each update.

`generate` takes one prompt row. If the prompt is longer than `block`, only the tail is used as context. The characters already in the prompt stay in the output.

## How the pieces fit

**Tokens.** One Python character is one id, including spaces and newlines. The ids are the sorted set of characters in the training text, so a new file gets a new vocab. A character that was never in the file raises instead of being skipped.

**Embeddings.** The input at position t is the token vector plus a learned position vector. The same letter at two positions is not the same input.

**Block.** Pre-norm, same order as GPT-2. Layer norm, causal self-attention, add the residual, layer norm, a two-layer MLP, add the residual. The MLP hidden size is 4 times the embedding. The activation is the tanh GELU, because this numpy build has no `erf`.

**Mask.** Scores for future positions are replaced with a large negative number before the softmax, and those cells get no gradient. A test checks that editing a later character does not change the logits behind it.

**Loss.** Mean cross entropy over every next-character target in the batch. A window of length `block` predicts the next `block` characters, shifted by one.

**Training.** Minibatches are random slices of the flat id list. The first training loop zeroed the gradients and never called Adam, so the loss sat still. The step is after the backward now.

**Sampling.** The last position's logits are divided by the temperature and turned into a distribution. `0.8` is a bit sharper than sampling raw. Very low values almost always take the top letter.

## Tests

```bash
python -m unittest
```

Needs numpy. This was run on Python 3.11. The gradient test nudges real weights and compares them to backprop, and one test trains on `abcabcabc` until the model prefers the next letter of the loop.

## Files

| File | Role |
| --- | --- |
| `gpt.py` | Model, loss, Adam, sampling |
| `main.py` | Command line |
| `test_gpt.py` | Checks |
| `corpus.txt` | Short sample text |
