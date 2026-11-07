import unittest

import numpy as np

from gpt import GPT, Vocab, gelu, gelu_prime, layernorm, layernorm_back, softmax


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


if __name__ == "__main__":
    unittest.main()
