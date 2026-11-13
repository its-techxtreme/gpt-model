import math
import unittest

import numpy as np

from gpt import (
    GPT,
    Vocab,
    clip_grads,
    cross_entropy,
    gelu,
    gelu_prime,
    hold_out,
    layernorm,
    layernorm_back,
    perplexity,
    softmax,
    take_batch,
    train,
)


class TestVocab(unittest.TestCase):
    def test_roundtrip(self):
        v = Vocab()
        self.assertEqual(v.fit("abca"), 3)
        self.assertEqual(v.encode("cab"), [v.stoi["c"], v.stoi["a"], v.stoi["b"]])
        self.assertEqual(v.decode(v.encode("abca")), "abca")

    def test_sorted_ids(self):
        v = Vocab()
        v.fit("bac")
        self.assertEqual(v.itos, ["a", "b", "c"])
        self.assertEqual(v.encode("abc"), [0, 1, 2])

    def test_empty(self):
        v = Vocab()
        self.assertEqual(v.fit(""), 0)
        self.assertEqual(v.encode(""), [])
        self.assertEqual(v.decode([]), "")

    def test_space_and_newline_stay(self):
        v = Vocab()
        v.fit("a b\n")
        self.assertEqual(v.decode(v.encode("a b\n")), "a b\n")
        self.assertIn(" ", v.itos)
        self.assertIn("\n", v.itos)

    def test_unknown_char(self):
        v = Vocab()
        v.fit("ab")
        with self.assertRaises(ValueError):
            v.encode("abc")
        with self.assertRaises(ValueError):
            v.encode("z")

    def test_empty_vocab_rejects_text(self):
        v = Vocab()
        with self.assertRaises(ValueError):
            v.encode("a")

    def test_bad_types(self):
        v = Vocab()
        with self.assertRaises(TypeError):
            v.fit(None)
        with self.assertRaises(TypeError):
            v.fit(["ab"])
        v.fit("ab")
        with self.assertRaises(TypeError):
            v.encode(None)
        with self.assertRaises(TypeError):
            v.decode([True])
        with self.assertRaises(TypeError):
            v.decode([1.5])

    def test_id_range(self):
        v = Vocab()
        v.fit("ab")
        with self.assertRaises(ValueError):
            v.decode([2])
        with self.assertRaises(ValueError):
            v.decode([-1])

    def test_numpy_ids(self):
        v = Vocab()
        v.fit("ab")
        self.assertEqual(v.decode(np.array([1, 0, 1])), "bab")

    def test_refit_drops_old_chars(self):
        v = Vocab()
        v.fit("abc")
        v.fit("xy")
        self.assertEqual(len(v), 2)
        self.assertEqual(v.decode(v.encode("yx")), "yx")
        with self.assertRaises(ValueError):
            v.encode("a")


class TestMath(unittest.TestCase):
    def test_softmax_rows(self):
        p = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
        self.assertEqual(p.shape, (2, 3))
        self.assertTrue(np.allclose(p.sum(-1), 1.0))
        self.assertTrue(np.all(p > 0))
        self.assertTrue(np.allclose(p[1], 1.0 / 3))

    def test_softmax_big_numbers_dont_blow_up(self):
        p = softmax(np.array([1000.0, 1001.0, 999.0]))
        self.assertTrue(np.isfinite(p).all())
        self.assertAlmostEqual(float(p.sum()), 1.0)
        self.assertGreater(p[1], p[0])
        self.assertGreater(p[0], p[2])

    def test_softmax_one_class(self):
        p = softmax(np.array([[4.0], [-3.0]]))
        self.assertTrue(np.allclose(p, 1.0))

    def test_gelu_zero_and_sign(self):
        self.assertAlmostEqual(float(gelu(0.0)), 0.0)
        self.assertGreater(float(gelu(1.0)), 0.0)
        # gelu is not relu. negatives still leak a bit
        self.assertLess(float(gelu(-1.0)), 0.0)
        self.assertGreater(float(gelu(-1.0)), -0.2)

    def test_gelu_prime_matches_finite_diff(self):
        xs = np.linspace(-3, 3, 13)
        got = gelu_prime(xs)
        eps = 1e-6
        want = (gelu(xs + eps) - gelu(xs - eps)) / (2 * eps)
        self.assertTrue(np.allclose(got, want, atol=1e-6))

    def test_layernorm_centers(self):
        x = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 10.0, 10.0, 12.0]])
        g = np.ones(4)
        b = np.zeros(4)
        y, _ = layernorm(x, g, b)
        self.assertTrue(np.allclose(y.mean(-1), 0.0, atol=1e-6))
        self.assertTrue(np.allclose(y.var(-1), 1.0, atol=1e-4))

    def test_layernorm_shift_does_nothing(self):
        x = np.array([[1.0, 3.0, 5.0]])
        y1, _ = layernorm(x, np.ones(3), np.zeros(3))
        y2, _ = layernorm(x + 20, np.ones(3), np.zeros(3))
        self.assertTrue(np.allclose(y1, y2))

    def test_layernorm_affine(self):
        x = np.array([[1.0, 2.0, 3.0]])
        g = np.array([2.0, 0.0, -1.0])
        b = np.array([0.5, 4.0, -2.0])
        y, _ = layernorm(x, g, b)
        raw, _ = layernorm(x, np.ones(3), np.zeros(3))
        self.assertTrue(np.allclose(y, raw * g + b))

    def test_layernorm_one_wide_is_finite(self):
        x = np.array([[3.0], [8.0]])
        y, cache = layernorm(x, np.array([1.5]), np.array([-1.0]))
        self.assertTrue(np.isfinite(y).all())
        dx, dg, db = layernorm_back(np.ones_like(y), cache, np.array([1.5]))
        self.assertTrue(np.isfinite(dx).all())
        self.assertEqual(dg.shape, (1,))
        self.assertEqual(db.shape, (1,))

    def test_layernorm_backward(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2, 3, 5))
        g = rng.normal(size=(5,))
        b = rng.normal(size=(5,))
        y, cache = layernorm(x, g, b)
        dy = rng.normal(size=y.shape)
        dx, dg, db = layernorm_back(dy, cache, g)

        def f(xx, gg, bb):
            yy, _ = layernorm(xx, gg, bb)
            return np.sum(yy * dy)

        eps = 1e-6
        want = np.zeros_like(x)
        for idx in np.ndindex(x.shape):
            old = x[idx]
            x[idx] = old + eps
            plus = f(x, g, b)
            x[idx] = old - eps
            minus = f(x, g, b)
            x[idx] = old
            want[idx] = (plus - minus) / (2 * eps)
        self.assertTrue(np.allclose(dx, want, atol=1e-5))

        wg = np.zeros_like(g)
        for i in range(g.size):
            old = g[i]
            g[i] = old + eps
            plus = f(x, g, b)
            g[i] = old - eps
            minus = f(x, g, b)
            g[i] = old
            wg[i] = (plus - minus) / (2 * eps)
        self.assertTrue(np.allclose(dg, wg, atol=1e-5))

        wb = np.zeros_like(b)
        for i in range(b.size):
            old = b[i]
            b[i] = old + eps
            plus = f(x, g, b)
            b[i] = old - eps
            minus = f(x, g, b)
            b[i] = old
            wb[i] = (plus - minus) / (2 * eps)
        self.assertTrue(np.allclose(db, wb, atol=1e-5))


class TestForward(unittest.TestCase):
    def _m(self, **kw):
        base = dict(V=7, n_embd=8, n_head=2, n_layer=2, block=6, seed=1)
        base.update(kw)
        return GPT(**base)

    def test_shape(self):
        m = self._m()
        idx = np.array([[1, 2, 3, 0], [4, 4, 1, 2]])
        y = m.forward(idx)
        self.assertEqual(y.shape, (2, 4, 7))
        self.assertTrue(np.isfinite(y).all())

    def test_same_seed_same_logits(self):
        idx = np.array([[1, 2, 3]])
        a = self._m(seed=3).forward(idx)
        b = self._m(seed=3).forward(idx)
        self.assertTrue(np.allclose(a, b))
        c = self._m(seed=4)
        self.assertFalse(np.allclose(self._m(seed=3).tok.w.v, c.tok.w.v))

    def test_future_token_doesnt_leak(self):
        m = self._m()
        idx = np.array([[1, 2, 3, 4, 0]])
        a = m.forward(idx)
        bumped = idx.copy()
        bumped[0, -1] = 6
        b = m.forward(bumped)
        self.assertTrue(np.allclose(a[0, :-1], b[0, :-1]))
        self.assertGreater(np.max(np.abs(a[0, -1] - b[0, -1])), 1e-8)

    def test_past_token_does_reach(self):
        m = self._m()
        idx = np.array([[1, 2, 3, 4]])
        a = m.forward(idx)
        bumped = idx.copy()
        bumped[0, 0] = 6
        b = m.forward(bumped)
        self.assertGreater(np.max(np.abs(a[0, -1] - b[0, -1])), 1e-8)
        self.assertGreater(np.max(np.abs(a[0, 0] - b[0, 0])), 1e-8)

    def test_position_matters(self):
        m = self._m()
        y = m.forward(np.array([[3, 3, 3]]))
        self.assertGreater(np.max(np.abs(y[0, 0] - y[0, 1])), 1e-8)

    def test_one_token(self):
        m = self._m()
        y = m.forward(np.array([[2]]))
        self.assertEqual(y.shape, (1, 1, 7))

    def test_bad_shapes_and_ids(self):
        m = self._m()
        with self.assertRaises(ValueError):
            m.forward(np.array([1, 2, 3]))
        with self.assertRaises(ValueError):
            m.forward(np.zeros((2, 0), dtype=np.int64))
        with self.assertRaises(ValueError):
            m.forward(np.ones((1, 7), dtype=np.int64))
        with self.assertRaises(TypeError):
            m.forward(np.array([[1.5, 2.0]]))
        with self.assertRaises(ValueError):
            m.forward(np.array([[7]]))
        with self.assertRaises(ValueError):
            m.forward(np.array([[-1]]))

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            GPT(V=0)
        with self.assertRaises(ValueError):
            GPT(V=4, n_embd=True)
        with self.assertRaises(ValueError):
            GPT(V=4, n_embd=6, n_head=4)
        with self.assertRaises(ValueError):
            GPT(V=4, n_layer=0)
        with self.assertRaises(ValueError):
            GPT(V=4, block=-2)

    def test_param_list_covers_a_weight(self):
        m = self._m()
        ps = m.params()
        self.assertIn(m.tok.w, ps)
        self.assertIn(m.pos, ps)
        self.assertIn(m.head.w, ps)
        self.assertIn(m.blocks[0].attn.q.w, ps)
        # no duplicates or adam would step the same tensor twice
        self.assertEqual(len(ps), len({id(p) for p in ps}))


class TestGrad(unittest.TestCase):
    def test_cross_entropy_uniform(self):
        logits = np.zeros((2, 4))
        loss, d = cross_entropy(logits, np.array([1, 2]))
        self.assertAlmostEqual(loss, math.log(4))
        self.assertTrue(np.allclose(d.sum(-1), 0.0))
        self.assertLess(d[0, 1], 0.0)
        self.assertLess(d[1, 2], 0.0)

    def test_cross_entropy_rejects_junk(self):
        logits = np.zeros((2, 3))
        with self.assertRaises(ValueError):
            cross_entropy(logits, np.array([0]))
        with self.assertRaises(ValueError):
            cross_entropy(logits, np.array([0, 3]))
        with self.assertRaises(TypeError):
            cross_entropy(logits, np.array([0.0, 1.0]))
        with self.assertRaises(ValueError):
            cross_entropy(np.zeros((0, 3)), np.array([], dtype=np.int64))

    def test_attention_is_zero_on_the_future(self):
        m = GPT(V=6, n_embd=8, n_head=2, n_layer=1, block=5, seed=1)
        m.forward(np.array([[1, 2, 3, 4]]))
        probs = m.blocks[0].attn.saved[3]
        T = probs.shape[-1]
        future = np.triu(np.ones((T, T), dtype=bool), k=1)
        self.assertTrue(np.all(probs[0, :, future] < 1e-8))
        self.assertTrue(np.allclose(probs.sum(-1), 1.0))

    def test_grads_match_a_nudge(self):
        m = GPT(V=5, n_embd=4, n_head=2, n_layer=2, block=6, seed=2)
        idx = np.array([[0, 1, 2, 1, 3]])
        tgt = np.array([[1, 2, 1, 3, 0]])
        m.zero_grad()
        got = m.loss(idx, tgt)
        self.assertTrue(math.isfinite(got))
        self.assertTrue(np.allclose(m.pos.g[idx.shape[1]:], 0.0))
        picks = [
            m.tok.w,
            m.pos,
            m.head.w,
            m.head.b,
            m.blocks[0].attn.q.w,
            m.blocks[0].attn.o.b,
            m.blocks[1].mlp.fc.w,
            m.blocks[1].mlp.proj.b,
            m.blocks[0].ln1.g,
            m.ln.b,
        ]
        saved = [(p, p.g.copy()) for p in picks]

        def value():
            logits = m.forward(idx)
            loss, _ = cross_entropy(logits.reshape(-1, m.V), tgt.reshape(-1))
            return loss

        eps = 1e-5
        rng = np.random.default_rng(0)
        for p, g in saved:
            flat_v = p.v.ravel()
            flat_g = g.ravel()
            choices = np.arange(flat_v.size)
            if p is m.pos:
                choices = np.arange(idx.shape[1] * m.n_embd)
            for i in rng.choice(choices, size=3, replace=False):
                old = flat_v[i]
                flat_v[i] = old + eps
                plus = value()
                flat_v[i] = old - eps
                minus = value()
                flat_v[i] = old
                want = (plus - minus) / (2 * eps)
                self.assertAlmostEqual(float(flat_g[i]), float(want), delta=3e-4)

    def test_grads_pile_up_until_cleared(self):
        m = GPT(V=4, n_embd=4, n_head=2, n_layer=1, block=3, seed=0)
        idx = np.array([[0, 1, 2]])
        tgt = np.array([[1, 2, 0]])
        m.zero_grad()
        m.loss(idx, tgt)
        g = m.head.b.g.copy()
        m.loss(idx, tgt)
        self.assertTrue(np.allclose(m.head.b.g, 2 * g))
        m.zero_grad()
        self.assertTrue(np.allclose(m.head.b.g, 0.0))
        self.assertTrue(np.allclose(m.tok.w.g, 0.0))

class TestTrain(unittest.TestCase):
    def test_batch_is_shifted(self):
        data = np.arange(30)
        rng = np.random.default_rng(0)
        x, y = take_batch(data, 5, 4, rng)
        self.assertEqual(x.shape, (4, 5))
        self.assertTrue(np.array_equal(y[:, :-1], x[:, 1:]))
        self.assertTrue(np.all(y[:, 0] == x[:, 0] + 1))

    def test_batch_rejects_short_text(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            take_batch(np.arange(4), 4, 2, rng)
        with self.assertRaises(ValueError):
            take_batch(np.arange(10), 4, 0, rng)
        with self.assertRaises(ValueError):
            take_batch(np.arange(10), 4, True, rng)
        with self.assertRaises(ValueError):
            take_batch(np.ones((2, 5), dtype=np.int64), 2, 1, rng)

    def test_same_seed_same_losses(self):
        ids = np.array([0, 1, 2, 0, 1, 2, 0, 1] * 4)

        def run():
            m = GPT(V=3, n_embd=8, n_head=2, n_layer=1, block=4, seed=0)
            return train(m, ids, steps=3, lr=0.05, batch=4, seed=5)

        a = run()
        b = run()
        self.assertEqual(len(a), 3)
        for x, y in zip(a, b):
            self.assertEqual(x, y)

    def test_loss_drops_on_a_loop(self):
        text = "abc" * 40
        v = Vocab()
        v.fit(text)
        ids = np.array(v.encode(text), dtype=np.int64)
        m = GPT(V=len(v), n_embd=16, n_head=4, n_layer=1, block=8, seed=0)
        losses = train(m, ids, steps=50, lr=0.08, batch=8, seed=1)
        self.assertTrue(all(math.isfinite(x) for x in losses))
        self.assertLess(losses[-1], losses[0] * 0.55)
        # it should actually prefer the next letter of the loop
        ctx = np.array(v.encode("abcab"), dtype=np.int64)[None, :]
        logits = m.forward(ctx)[0, -1]
        probs = softmax(logits)
        self.assertGreater(probs[v.stoi["c"]], probs[v.stoi["a"]])
        self.assertGreater(probs[v.stoi["c"]], probs[v.stoi["b"]])

    def test_bad_train_args(self):
        m = GPT(V=3, n_embd=4, n_head=2, n_layer=1, block=4, seed=0)
        ids = np.arange(12)
        with self.assertRaises(ValueError):
            train(m, ids, steps=0)
        with self.assertRaises(ValueError):
            train(m, ids, steps=True)
        with self.assertRaises(ValueError):
            train(m, ids, steps=2, lr=0)
        with self.assertRaises(ValueError):
            train(m, ids, steps=2, lr=-0.1)
        with self.assertRaises(ValueError):
            train(m, np.arange(3), steps=1)

    def test_sample_stays_on_the_loop(self):
        text = "abc" * 50
        v = Vocab()
        v.fit(text)
        ids = np.array(v.encode(text), dtype=np.int64)
        m = GPT(V=len(v), n_embd=16, n_head=4, n_layer=1, block=8, seed=0)
        train(m, ids, steps=80, lr=0.08, batch=8, seed=1)
        out = m.generate(np.array(v.encode("ab")), n=15, temp=0.4, seed=2)
        s = v.decode(out)
        self.assertTrue(s.startswith("ab"))
        good = sum(c == "abc"[i % 3] for i, c in enumerate(s))
        self.assertGreaterEqual(good, 12)

    def test_seed_and_temp(self):
        m = GPT(V=6, n_embd=8, n_head=2, n_layer=1, block=4, seed=0)
        prompt = np.array([1, 2])
        a = m.generate(prompt, 8, seed=3)
        b = m.generate(prompt, 8, seed=3)
        self.assertTrue(np.array_equal(a, b))
        c = m.generate(prompt, 8, seed=4)
        self.assertFalse(np.array_equal(a, c))
        self.assertEqual(int(a[0]), 1)
        self.assertTrue(np.all((a >= 0) & (a < 6)))

        # tiny init is almost flat, so park a bias on one id
        m.head.b.v[:] = 0
        m.head.b.v[2] = 3.0
        logits = m.forward(prompt[None, :])[0, -1]
        best = int(np.argmax(logits))
        self.assertEqual(best, 2)
        cold = hot = 0
        for s in range(24):
            if int(m.generate(prompt, 1, temp=0.05, seed=s)[-1]) == best:
                cold += 1
            if int(m.generate(prompt, 1, temp=8.0, seed=s)[-1]) == best:
                hot += 1
        self.assertGreater(cold, 18)
        self.assertGreater(cold, hot)

    def test_long_prompt_is_cropped(self):
        m = GPT(V=5, n_embd=4, n_head=2, n_layer=1, block=4, seed=1)
        prompt = np.arange(9) % 5
        out = m.generate(prompt, n=2, seed=1)
        self.assertEqual(len(out), 11)
        self.assertTrue(np.array_equal(out[:9], prompt))

    def test_bad_generate(self):
        m = GPT(V=4, n_embd=4, n_head=2, n_layer=1, block=4, seed=0)
        with self.assertRaises(ValueError):
            m.generate(np.array([0]), n=-1)
        with self.assertRaises(ValueError):
            m.generate(np.array([0]), n=True)
        with self.assertRaises(ValueError):
            m.generate(np.array([0]), n=1, temp=0)
        with self.assertRaises(ValueError):
            m.generate(np.array([], dtype=np.int64), n=1)
        with self.assertRaises(ValueError):
            m.generate(np.array([9]), n=1)
        self.assertTrue(np.array_equal(m.generate(np.array([1, 2]), 0, seed=1), [1, 2]))
        with self.assertRaises(ValueError):
            m.generate(np.array([0]), n=1, topk=0)
        with self.assertRaises(ValueError):
            m.generate(np.array([0]), n=1, topk=True)

    def test_topk_locks_the_best_letter(self):
        m = GPT(V=6, n_embd=8, n_head=2, n_layer=1, block=4, seed=0)
        prompt = np.array([1, 2])
        m.head.b.v[:] = 0
        m.head.b.v[4] = 2.0
        best = int(np.argmax(m.forward(prompt[None, :])[0, -1]))
        self.assertEqual(best, 4)
        for s in range(12):
            # high temp would wander without the cap
            out = m.generate(prompt, 1, temp=5.0, seed=s, topk=1)
            self.assertEqual(int(out[-1]), best)

    def test_clip_shrinks_a_huge_grad(self):
        m = GPT(V=4, n_embd=4, n_head=2, n_layer=1, block=3, seed=0)
        m.zero_grad()
        m.tok.w.g[0, 0] = 50
        m.head.b.g[1] = 50
        norm = clip_grads(m, 1.0)
        self.assertGreater(norm, 1.0)
        total = 0.0
        for p in m.params():
            total += float(np.sum(p.g * p.g))
        self.assertAlmostEqual(math.sqrt(total), 1.0, places=5)
        with self.assertRaises(ValueError):
            clip_grads(m, 0)
        with self.assertRaises(ValueError):
            clip_grads(m, True)

    def test_holdout_and_perplexity(self):
        ids = np.tile(np.array([0, 1, 2]), 40)
        train_ids, held = hold_out(ids, block=8, frac=0.2)
        self.assertIsNotNone(held)
        self.assertEqual(len(train_ids) + len(held), len(ids))
        self.assertGreaterEqual(len(held), 9)
        short, none = hold_out(np.arange(10), block=4)
        self.assertIsNone(none)
        self.assertEqual(len(short), 10)
        with self.assertRaises(ValueError):
            hold_out(ids, 4, frac=0)
        m = GPT(V=3, n_embd=8, n_head=2, n_layer=1, block=8, seed=0)
        before = perplexity(m, ids)
        train(m, ids, steps=40, lr=0.08, batch=8, seed=1)
        after = perplexity(m, ids)
        self.assertGreater(before, 2.0)
        self.assertLess(after, before * 0.7)
        with self.assertRaises(ValueError):
            perplexity(m, np.array([1]))


    def test_loss_rejects_a_bad_target(self):
        m = GPT(V=4, n_embd=4, n_head=2, n_layer=1, block=3, seed=0)
        idx = np.array([[0, 1]])
        with self.assertRaises(ValueError):
            m.loss(idx, np.array([[1, 2, 3]]))
        with self.assertRaises(ValueError):
            m.loss(idx, np.array([[1, 9]]))


class TestMain(unittest.TestCase):
    def test_cli_sample(self):
        import contextlib
        import io
        import os
        import tempfile

        from main import main

        text = "the rain and the bus. " * 20
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                main([
                    path,
                    "--steps", "4",
                    "--block", "8",
                    "--embd", "8",
                    "--heads", "2",
                    "--layers", "1",
                    "--batch", "4",
                    "--chars", "10",
                    "--seed", "1",
                    "--prompt", "the",
                    "--next", "the ",
                ])
        lines = buf.getvalue().splitlines()
        self.assertTrue(lines[0].startswith("trained on"))
        self.assertIn("vocab", lines[0])
        self.assertTrue(any(line.startswith("loss") for line in lines))
        self.assertTrue(any(line.startswith("perplexity") for line in lines))
        self.assertTrue(any(line.startswith("held-out") for line in lines))
        self.assertIn("next:", lines)
        self.assertTrue(lines[-1].startswith("the"))
        self.assertEqual(len(lines[-1]), len("the") + 10)

    def test_cli_empty_and_short(self):
        import os
        import tempfile

        from main import main

        with tempfile.TemporaryDirectory() as d:
            empty = os.path.join(d, "e.txt")
            with open(empty, "w", encoding="utf-8") as f:
                f.write("")
            with self.assertRaises(SystemExit):
                main([empty, "--steps", "1"])
            short = os.path.join(d, "s.txt")
            with open(short, "w", encoding="utf-8") as f:
                f.write("hi")
            with self.assertRaises(SystemExit):
                main([short, "--steps", "1", "--block", "8"])
            with self.assertRaises(SystemExit):
                main([short, "--steps", "1", "--block", "1", "--next", "z"])


if __name__ == "__main__":
    unittest.main()
