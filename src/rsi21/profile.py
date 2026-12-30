from functools import lru_cache
import numpy as np
from .prepare import out


@lru_cache(None)
def profiles(name):
    x = np.load(out / (name + ".npz"))["xy"]
    return x[np.random.default_rng(21311).permutation(len(x))]


def sample(i):
    if i >= 10000:
        i -= 10000
    if i < 256:
        return profiles("magni_train" if i % 8 < 4 else "thor_train")[
            i // 8 * 4 + i % 4
        ]
    return profiles("ethucy_test")[i - 256]
