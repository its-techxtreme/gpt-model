import unittest

import numpy as np

from gpt import Vocab, gelu, gelu_prime, layernorm, layernorm_back, softmax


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


if __name__ == "__main__":
    unittest.main()
