import math

import numpy as np


def softmax(x):
    z = np.asarray(x, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def gelu(x):
    # tanh version. this numpy build has no erf
    x = np.asarray(x, dtype=np.float64)
    u = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + np.tanh(u))


def gelu_prime(x):
    x = np.asarray(x, dtype=np.float64)
    c = math.sqrt(2.0 / math.pi)
    inner = x + 0.044715 * x * x * x
    u = c * inner
    t = np.tanh(u)
    du = c * (1.0 + 3.0 * 0.044715 * x * x)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du


def layernorm(x, g, b, eps=1e-5):
    x = np.asarray(x, dtype=np.float64)
    mu = np.mean(x, axis=-1, keepdims=True)
    xc = x - mu
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xn = xc * inv
    y = xn * g + b
    return y, (xn, inv)


def layernorm_back(dy, cache, g):
    xn, inv = cache
    n = dy.shape[-1]
    dg = np.sum((dy * xn).reshape(-1, n), axis=0)
    db = np.sum(dy.reshape(-1, n), axis=0)
    dxn = dy * g
    dx = (1.0 / n) * inv * (
        n * dxn
        - np.sum(dxn, axis=-1, keepdims=True)
        - xn * np.sum(dxn * xn, axis=-1, keepdims=True)
    )
    return dx, dg, db


class Vocab:
    def __init__(self):
        self.itos = []
        self.stoi = {}

    def fit(self, text):
        if not isinstance(text, str):
            raise TypeError("text has to be a string")
        chars = sorted(set(text))
        self.itos = chars
        self.stoi = {c: i for i, c in enumerate(chars)}
        return len(self.itos)

    def encode(self, text):
        if not isinstance(text, str):
            raise TypeError("text has to be a string")
        if text and not self.itos:
            raise ValueError("vocab is empty")
        out = []
        for c in text:
            try:
                out.append(self.stoi[c])
            except KeyError:
                raise ValueError("char not in vocab: %r" % c) from None
        return out

    def decode(self, ids):
        out = []
        n = len(self.itos)
        for i in ids:
            # bool is an int and we dont want True sneaking in as id 1
            if isinstance(i, bool) or not isinstance(i, int):
                raise TypeError("ids have to be ints")
            if i < 0 or i >= n:
                raise ValueError("id out of range")
            out.append(self.itos[i])
        return "".join(out)

    def __len__(self):
        return len(self.itos)
