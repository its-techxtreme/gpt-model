# GPT model

A small character-level language model. You give it a text file. It learns which character tends to come next, and then it can keep writing from a prompt.

This is the decoder half of a transformer, the GPT shape. It is not a chatbot, and it does not know words as units. `the` is three decisions in a row: `t`, then `h`, then `e`.

**Atharva Chavan** and **Abhrajit Gogoi** ([@Abhrajit-Gogoi](https://github.com/Abhrajit-Gogoi))

## What a run looks like

From this folder, with numpy installed:

```bash
python main.py corpus.txt --seed 2 --prompt "The rain " --next "the "
```

About ten seconds on this machine. The seed makes the run repeatable.

```text
trained on 1771 chars vocab 33
held out 313 chars
loss 3.509 -> 1.152
perplexity 3.34
held-out 10.19
next:
  'n'    0.271
  'b'    0.151
  'w'    0.113
  'r'    0.097
  'm'    0.080
The rain ste the coure sere befus the cfure models seled s soomet seer secoe ked the win bus a and whe rit fing as a the notes wre the the wit the nin
Aure t wreree ning. I mootes the bus t
```

`corpus.txt` is only there so the command has something to read. Pass any utf-8 text file instead.

### How to read each line

| Line | What it means |
| --- | --- |
| `trained on 1771 chars` | Characters actually used to update the weights |
| `vocab 33` | Distinct characters in the file, including space and newline |
| `held out 313 chars` | The last 15% of the file. The model never trains on this |
| `loss 3.509 -> 1.152` | Average cross entropy on the training batches, first step to last step. Lower is better |
| `perplexity 3.34` | How many characters the model is still choosing between, on text it trained on |
| `held-out 10.19` | The same score on the text it did not train on. This is the number to trust |
| `next` | The five most likely characters after the text you passed to `--next` |
| the paragraph | The prompt, then new characters |

A vocab of 33 and a starting loss of about 3.50 match. `ln(33)` is about 3.50, which is what you get if every character is equally likely. The loss fell, so the model stopped guessing blindly.

Perplexity is `e` raised to that average loss. A perplexity of 33 would mean "still clueless." **3.34** means that on the training text it has usually narrowed the choice to a few characters. **10.19** on the held-out tail is worse, which is what should happen. Some of the 3.34 is memorized.

After `the `, the notes usually continue with notes, bus, way, rain, or model. The five letters it ranks are `n`, `b`, `w`, `r`, and `m`. That list is the cleanest sign that training did something.

The sample still invents spellings (`coure`, `mootes`). The file is about two thousand characters. The model copies local habits, then it falls apart. Top-k keeps the really rare letters out, which is why words like `the` and `bus` show up at all.

## Options

| Flag | Default | What it does |
| --- | --- | --- |
| `file` | | Text to train on |
| `--steps` | `400` | How many Adam updates to run |
| `--block` | `32` | How many characters the model can see at once |
| `--embd` | `32` | Width of each character's vector |
| `--heads` | `4` | Attention heads. `embd` has to divide by this with no remainder |
| `--layers` | `2` | How many decoder blocks are stacked |
| `--lr` | `0.003` | Adam step size |
| `--batch` | `16` | How many windows are used in one update |
| `--chars` | `160` | How many new characters to write after the prompt |
| `--temp` | `0.8` | Lower sticks to the likely character. Higher wanders |
| `--topk` | `8` | Sample only from this many likely characters. `0` uses the full vocab |
| `--seed` | random | Same seed, same training and the same sample |
| `--prompt` | first characters of the file | Text to continue. Every character has to appear in the file |
| `--next TEXT` | | Print the five most likely next characters |

A file shorter than the block is rejected. A character in `--prompt` or `--next` that was never in the file is rejected before training starts.

## From Python

```python
import numpy as np
from gpt import GPT, Vocab, hold_out, perplexity, train

text = open("corpus.txt", encoding="utf-8").read()
v = Vocab()
v.fit(text)
ids = np.array(v.encode(text))

train_ids, held = hold_out(ids, block=32)
m = GPT(len(v), n_embd=32, n_head=4, n_layer=2, block=32, seed=2)
losses = train(m, train_ids, steps=400, lr=3e-3, batch=16, seed=2, clip=1.0)

print(perplexity(m, train_ids))
print(perplexity(m, held))

out = m.generate(np.array(v.encode("The rain ")), n=80, temp=0.8, topk=8, seed=2)
print(v.decode(out))
```

`nll` only runs the forward pass. `loss` runs that and then backprop, and it leaves the gradients in place until something clears them. `train` clears them, clips them if you pass `clip`, steps Adam, and returns one loss per update.

`generate` takes a single prompt. If the prompt is longer than `block`, only the tail is used as context. The characters you already passed stay in the returned ids.

## How one prediction works

Take the characters `the r`. The model does not look at them as a word. It looks at five positions:

```text
t    h    e    space    r
|    |    |      |      |
token vector + position vector
|    |    |      |      |
block:  norm, look left only, add the residual
        norm, small feed-forward, add the residual
|    |    |      |      |
another block, same shape
|
a score for every character in the vocab
softmax turns the scores into probabilities
one character is drawn and stuck on the end
```

The same letter in two places is not the same input. The position vector is learned, so a `t` at the start and a `t` later are different.

### Why it cannot see the future

While the model is sitting on the `h` in `the`, it may use `t` and `h`. It may not use `e`, the space, or `r`. Those have not happened yet.

The attention scores for later positions are replaced with a large negative number before the softmax, so those probabilities are about zero. The backward pass cuts the gradient there too. A test edits a later character and checks that the logits behind it do not move.

### What is inside a block

The order is the pre-norm GPT-2 order.

1. Layer norm, then causal self-attention, then add the block's input back.
2. Layer norm, then a two-layer network, then add that back.

The inner layer of that network is 4 times as wide as `--embd`. The activation is the tanh form of GELU, because this numpy install has no `erf`.

Self-attention is split into `--heads` pieces. With the defaults, 32 dimensions become 4 heads of 8. Each head asks a different question about the earlier characters, and the results are joined back together.

### Loss, in one line

A window of 32 characters is paired with the next 32, shifted by one position. The loss is the average of `-log(probability of the right character)`. If the model was sure and right, that term is near 0. If it put almost no probability on the right character, the term is large.

### Sampling

Temperature divides the scores before the softmax. `0.8` is a bit sharper than using the scores raw. A very small temperature almost always takes the top character.

`--topk 8` keeps the eight largest probabilities, zeroes the rest, and rescales so they sum to 1. A character that was technically possible but almost never right cannot sneak into the sample. `--topk 0` turns that off.

During command-line training the gradients are clipped to length 1, so one awkward batch cannot throw the weights off.

## What this will not do

- It will not stay coherent for a long paragraph. The training file is short, and the held-out perplexity says so.
- It does not have a word vocabulary, dropout, or tied input and output weights.
- An unseen character is an error. There is no `<unk>` bucket.

## Tests

```bash
python -m unittest
```

Needs numpy. This was run on Python 3.11. The checks include:

- a later character cannot change earlier logits
- backprop matches a tiny nudge of the real weights
- training on `abcabcabc` makes `c` the favorite after `ab`
- top-k of 1 always draws the best character, even at a high temperature
- a huge gradient is scaled back down to length 1

## Files

| File | Role |
| --- | --- |
| `gpt.py` | Vocab, model, loss, Adam, perplexity, sampling |
| `main.py` | Command line |
| `test_gpt.py` | Checks |
| `corpus.txt` | Short sample text, notes about a lab and a bus |

## Collaborators

- **Atharva Chavan**
- **Abhrajit Gogoi** — [github.com/Abhrajit-Gogoi](https://github.com/Abhrajit-Gogoi)
