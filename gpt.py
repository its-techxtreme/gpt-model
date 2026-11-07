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


def _sz(name, n):
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("%s has to be an int >= 1" % name)


class P:
    def __init__(self, a):
        self.v = np.asarray(a, dtype=np.float64)
        self.g = np.zeros_like(self.v)


class Lin:
    def __init__(self, din, dout, rng):
        self.w = P(rng.normal(0, 0.02, size=(din, dout)))
        self.b = P(np.zeros(dout))

    def params(self):
        return [self.w, self.b]

    def forward(self, x):
        self.x = x
        return x @ self.w.v + self.b.v


class Emb:
    def __init__(self, n, d, rng):
        self.w = P(rng.normal(0, 0.02, size=(n, d)))

    def params(self):
        return [self.w]

    def forward(self, idx):
        self.idx = idx
        return self.w.v[idx]


class LN:
    def __init__(self, n):
        self.g = P(np.ones(n))
        self.b = P(np.zeros(n))

    def params(self):
        return [self.g, self.b]

    def forward(self, x):
        y, self.cache = layernorm(x, self.g.v, self.b.v)
        return y


class Attn:
    def __init__(self, n_embd, n_head, rng):
        if n_embd % n_head != 0:
            raise ValueError("n_embd has to divide by n_head")
        self.nh = n_head
        self.q = Lin(n_embd, n_embd, rng)
        self.k = Lin(n_embd, n_embd, rng)
        self.v = Lin(n_embd, n_embd, rng)
        self.o = Lin(n_embd, n_embd, rng)

    def params(self):
        return self.q.params() + self.k.params() + self.v.params() + self.o.params()

    def forward(self, x):
        B, T, C = x.shape
        H = self.nh
        d = C // H
        q = self.q.forward(x).reshape(B, T, H, d).transpose(0, 2, 1, 3)
        k = self.k.forward(x).reshape(B, T, H, d).transpose(0, 2, 1, 3)
        v = self.v.forward(x).reshape(B, T, H, d).transpose(0, 2, 1, 3)
        scale = 1.0 / math.sqrt(d)
        scores = (q @ k.transpose(0, 1, 3, 2)) * scale
        # True above the diagonal. those positions are not allowed to look ahead
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
        probs = softmax(scores)
        self.saved = (q, k, v, probs, scale, mask)
        out = (probs @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
        return self.o.forward(out)


class MLP:
    def __init__(self, n, rng):
        self.fc = Lin(n, 4 * n, rng)
        self.proj = Lin(4 * n, n, rng)

    def params(self):
        return self.fc.params() + self.proj.params()

    def forward(self, x):
        h = self.fc.forward(x)
        self.h = h
        return self.proj.forward(gelu(h))


class Block:
    def __init__(self, n_embd, n_head, rng):
        self.ln1 = LN(n_embd)
        self.attn = Attn(n_embd, n_head, rng)
        self.ln2 = LN(n_embd)
        self.mlp = MLP(n_embd, rng)

    def params(self):
        return self.ln1.params() + self.attn.params() + self.ln2.params() + self.mlp.params()

    def forward(self, x):
        x = x + self.attn.forward(self.ln1.forward(x))
        x = x + self.mlp.forward(self.ln2.forward(x))
        return x


class GPT:
    def __init__(self, V, n_embd=32, n_head=4, n_layer=2, block=32, seed=0):
        _sz("vocab", V)
        _sz("n_embd", n_embd)
        _sz("n_head", n_head)
        _sz("n_layer", n_layer)
        _sz("block", block)
        if n_embd % n_head != 0:
            raise ValueError("n_embd has to divide by n_head")
        self.V = V
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.block = block
        rng = np.random.default_rng(seed)
        self.tok = Emb(V, n_embd, rng)
        self.pos = P(rng.normal(0, 0.02, size=(block, n_embd)))
        self.blocks = [Block(n_embd, n_head, rng) for _ in range(n_layer)]
        self.ln = LN(n_embd)
        self.head = Lin(n_embd, V, rng)

    def params(self):
        ps = self.tok.params() + [self.pos] + self.ln.params() + self.head.params()
        for b in self.blocks:
            ps.extend(b.params())
        return ps

    def forward(self, idx):
        idx = np.asarray(idx)
        if idx.ndim != 2:
            raise ValueError("idx should be (batch, time)")
        if idx.shape[1] < 1:
            raise ValueError("need at least one token")
        if idx.shape[1] > self.block:
            raise ValueError("sequence longer than block")
        if idx.dtype.kind not in "iu":
            raise TypeError("idx has to be ints")
        if int(idx.min()) < 0 or int(idx.max()) >= self.V:
            raise ValueError("id out of range")
        B, T = idx.shape
        x = self.tok.forward(idx) + self.pos.v[None, :T, :]
        self.T = T
        for b in self.blocks:
            x = b.forward(x)
        x = self.ln.forward(x)
        return self.head.forward(x)
