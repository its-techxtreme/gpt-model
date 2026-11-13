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


def cross_entropy(logits, targets):
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets)
    if logits.ndim != 2:
        raise ValueError("logits should be (n, vocab)")
    if targets.shape != (logits.shape[0],):
        raise ValueError("targets should be one id per row")
    if targets.size == 0:
        raise ValueError("empty batch")
    if targets.dtype.kind not in "iu":
        raise TypeError("targets have to be ints")
    if int(targets.min()) < 0 or int(targets.max()) >= logits.shape[1]:
        raise ValueError("id out of range")
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    s = np.sum(e, axis=-1, keepdims=True)
    logp = z - np.log(s)
    n = targets.shape[0]
    loss = -np.mean(logp[np.arange(n), targets])
    d = e / s
    d[np.arange(n), targets] -= 1.0
    d /= n
    return float(loss), d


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
            if isinstance(i, (bool, np.bool_)):
                raise TypeError("ids have to be ints")
            if not isinstance(i, (int, np.integer)):
                raise TypeError("ids have to be ints")
            i = int(i)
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

    def backward(self, dy):
        din = self.w.v.shape[0]
        flat_x = self.x.reshape(-1, din)
        flat_dy = dy.reshape(-1, dy.shape[-1])
        self.w.g += flat_x.T @ flat_dy
        self.b.g += np.sum(flat_dy, axis=0)
        return dy @ self.w.v.T


class Emb:
    def __init__(self, n, d, rng):
        self.w = P(rng.normal(0, 0.02, size=(n, d)))

    def params(self):
        return [self.w]

    def forward(self, idx):
        self.idx = idx
        return self.w.v[idx]

    def backward(self, dy):
        np.add.at(self.w.g, self.idx, dy)


class LN:
    def __init__(self, n):
        self.g = P(np.ones(n))
        self.b = P(np.zeros(n))

    def params(self):
        return [self.g, self.b]

    def forward(self, x):
        y, self.cache = layernorm(x, self.g.v, self.b.v)
        return y

    def backward(self, dy):
        dx, dg, db = layernorm_back(dy, self.cache, self.g.v)
        self.g.g += dg
        self.b.g += db
        return dx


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

    def backward(self, dy):
        B, T, C = dy.shape
        H = self.nh
        d = C // H
        q, k, v, probs, scale, mask = self.saved
        dmerged = self.o.backward(dy)
        dout = dmerged.reshape(B, T, H, d).transpose(0, 2, 1, 3)
        dprobs = dout @ v.transpose(0, 1, 3, 2)
        dv = probs.transpose(0, 1, 3, 2) @ dout
        dot = np.sum(dprobs * probs, axis=-1, keepdims=True)
        dscores = probs * (dprobs - dot)
        # the -1e9 cells are constants, so no grad back into q/k from them
        dscores = np.where(mask, 0.0, dscores)
        dqk = dscores * scale
        dq = dqk @ k
        dk = dqk.transpose(0, 1, 3, 2) @ q

        def merge(t):
            return t.transpose(0, 2, 1, 3).reshape(B, T, C)

        dx = self.q.backward(merge(dq))
        dx = dx + self.k.backward(merge(dk))
        dx = dx + self.v.backward(merge(dv))
        return dx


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

    def backward(self, dy):
        da = self.proj.backward(dy)
        return self.fc.backward(da * gelu_prime(self.h))


class Block:
    def __init__(self, n_embd, n_head, rng):
        self.ln1 = LN(n_embd)
        self.attn = Attn(n_embd, n_head, rng)
        self.ln2 = LN(n_embd)
        self.mlp = MLP(n_embd, rng)

    def params(self):
        return self.ln1.params() + self.attn.params() + self.ln2.params() + self.mlp.params()

    def forward(self, x):
        x2 = x + self.attn.forward(self.ln1.forward(x))
        self.x2 = x2
        return x2 + self.mlp.forward(self.ln2.forward(x2))

    def backward(self, dy):
        dx2 = dy + self.ln2.backward(self.mlp.backward(dy))
        return dx2 + self.ln1.backward(self.attn.backward(dx2))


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

    def zero_grad(self):
        for p in self.params():
            p.g.fill(0)

    def backward(self, dlogits):
        dx = self.head.backward(dlogits)
        dx = self.ln.backward(dx)
        for b in reversed(self.blocks):
            dx = b.backward(dx)
        self.tok.backward(dx)
        self.pos.g[: self.T] += np.sum(dx, axis=0)

    def nll(self, idx, targets):
        # forward only. loss() is what writes the gradients
        logits = self.forward(idx)
        B, T, V = logits.shape
        targets = np.asarray(targets)
        if targets.shape != (B, T):
            raise ValueError("targets should match idx")
        loss, d = cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))
        return loss, d.reshape(B, T, V)

    def loss(self, idx, targets):
        loss, d = self.nll(idx, targets)
        self.backward(d)
        return loss

    def generate(self, idx, n, temp=1.0, seed=None, topk=None):
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("n has to be an int >= 0")
        if isinstance(temp, bool) or not isinstance(temp, (int, float)) or temp <= 0:
            raise ValueError("temp has to be > 0")
        if topk is not None and (isinstance(topk, bool) or not isinstance(topk, int) or topk < 1):
            raise ValueError("topk has to be an int >= 1")
        idx = np.asarray(idx, dtype=np.int64)
        if idx.ndim == 1:
            idx = idx[None, :]
        if idx.ndim != 2 or idx.shape[0] != 1:
            raise ValueError("generate one row at a time")
        if idx.shape[1] < 1:
            raise ValueError("need a prompt")
        if int(idx.min()) < 0 or int(idx.max()) >= self.V:
            raise ValueError("id out of range")
        rng = np.random.default_rng(seed)
        for _ in range(n):
            ctx = idx[:, -self.block:]
            logits = self.forward(ctx)[0, -1] / float(temp)
            p = softmax(logits)
            if topk is not None and topk < p.shape[0]:
                keep = np.argpartition(p, -topk)[-topk:]
                cut = np.full_like(p, 0.0)
                cut[keep] = p[keep]
                p = cut
            p = np.maximum(p, 0.0)
            s = np.sum(p)
            if s <= 0:
                p = np.ones_like(p) / p.shape[0]
            else:
                p = p / s
            nxt = int(rng.choice(self.V, p=p))
            idx = np.concatenate([idx, np.array([[nxt]], dtype=np.int64)], axis=1)
        return idx[0]


class Adam:
    def __init__(self, params, lr=1e-3):
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or lr <= 0:
            raise ValueError("lr has to be > 0")
        self.ps = list(params)
        self.lr = float(lr)
        self.t = 0
        self.m = [np.zeros_like(p.v) for p in self.ps]
        self.vv = [np.zeros_like(p.v) for p in self.ps]

    def zero(self):
        for p in self.ps:
            p.g.fill(0)

    def step(self):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i, p in enumerate(self.ps):
            g = p.g
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g
            self.vv[i] = b2 * self.vv[i] + (1.0 - b2) * (g * g)
            mhat = self.m[i] / (1.0 - b1 ** self.t)
            vhat = self.vv[i] / (1.0 - b2 ** self.t)
            p.v -= self.lr * mhat / (np.sqrt(vhat) + eps)


def take_batch(data, block, batch, rng):
    data = np.asarray(data, dtype=np.int64)
    if data.ndim != 1:
        raise ValueError("data should be a flat list of ids")
    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
        raise ValueError("batch has to be an int >= 1")
    if isinstance(block, bool) or not isinstance(block, int) or block < 1:
        raise ValueError("block has to be an int >= 1")
    if len(data) < block + 1:
        raise ValueError("text is shorter than the block")
    ix = rng.integers(0, len(data) - block, size=batch)
    x = np.stack([data[i:i + block] for i in ix])
    y = np.stack([data[i + 1:i + 1 + block] for i in ix])
    return x, y


def clip_grads(model, max_norm):
    if isinstance(max_norm, bool) or not isinstance(max_norm, (int, float)) or max_norm <= 0:
        raise ValueError("max_norm has to be > 0")
    total = 0.0
    ps = model.params()
    for p in ps:
        total += float(np.sum(p.g * p.g))
    norm = math.sqrt(total)
    if norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for p in ps:
            p.g *= scale
    return norm


def hold_out(ids, block, frac=0.15):
    # short files stay in one piece. a split that cannot fill a window is useless
    ids = np.asarray(ids, dtype=np.int64)
    if not isinstance(frac, (int, float)) or isinstance(frac, bool) or frac <= 0 or frac >= 1:
        raise ValueError("frac has to be between 0 and 1")
    if len(ids) < block * 4:
        return ids, None
    cut = int(len(ids) * (1.0 - frac))
    cut = max(cut, block + 1)
    if len(ids) - cut < block + 1:
        return ids, None
    return ids[:cut], ids[cut:]


def perplexity(model, data):
    data = np.asarray(data, dtype=np.int64)
    if data.ndim != 1 or len(data) < 2:
        raise ValueError("need at least two tokens")
    block = model.block
    nll_sum = 0.0
    ntok = 0
    i = 0
    while i + 1 < len(data):
        j = min(i + block, len(data) - 1)
        x = data[i:j][None, :]
        y = data[i + 1:j + 1][None, :]
        loss, _ = model.nll(x, y)
        n = int(y.size)
        nll_sum += loss * n
        ntok += n
        i += block
    return math.exp(nll_sum / ntok)


def train(model, data, steps, lr=1e-2, batch=8, seed=0, clip=None):
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps has to be an int >= 1")
    rng = np.random.default_rng(seed)
    opt = Adam(model.params(), lr=lr)
    losses = []
    for _ in range(steps):
        opt.zero()
        x, y = take_batch(data, model.block, batch, rng)
        losses.append(model.loss(x, y))
        if clip is not None:
            clip_grads(model, clip)
        opt.step()
    return losses
