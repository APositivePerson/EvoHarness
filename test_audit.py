"""Checks for decision gates, exact tests and sealed-record integrity."""
import hashlib
import io
import itertools
import unittest
import zipfile

from verify import improve, probability, sealed


class Checks(unittest.TestCase):
    def test_improvement_lexicographic(self):
        base = dict(success=[1, 1, 0], utility=.5, soft=.5)
        self.assertFalse(improve(base, base))
        self.assertFalse(improve(base, dict(base, success=[1, 0, 0], utility=.9)))
        self.assertTrue(improve(base, dict(base, success=[1, 1, 1], utility=.4)))
        self.assertTrue(improve(base, dict(base, soft=.6)))
        self.assertFalse(improve(base, dict(base, utility=.4, soft=.6)))

    def test_exact_p(self):
        d = [2, 1, -1, 0, 3, 1]
        hits = sum(abs(sum(a*b for a,b in zip(d, signs))) >= abs(sum(d))
                   for signs in itertools.product((-1,1), repeat=len(d)))
        self.assertEqual(probability(d), hits/(2**len(d)))
        self.assertEqual(probability([0]*20), 1)

    def test_changed_record_is_rejected(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as z:
            z.writestr("example.json", b'{"J":1}')
            z.writestr("example.sha256", hashlib.sha256(b'{"J":0}').hexdigest())
        with zipfile.ZipFile(stream) as z:
            with self.assertRaises(AssertionError):
                sealed(z, "example")


if __name__ == "__main__":
    unittest.main()
