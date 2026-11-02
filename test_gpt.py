import unittest

from gpt import Vocab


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


if __name__ == "__main__":
    unittest.main()
