"""Fixed per-image robust intensity window. No fitting, labels, RNG or local filters."""
import numpy as np

RECIPE = 'non_saturated_p01_p99_min256_width32_uint8'


def bounds(image):
    assert image.dtype == np.uint8 and image.ndim == 2
    h = np.bincount(image.reshape(-1), minlength=256)
    h[0] = h[255] = 0
    n = int(h.sum())
    if n < 256:
        return 0, 255, True
    cdf = h.cumsum()
    low = int(np.searchsorted(cdf, (n + 99)//100))
    high = int(np.searchsorted(cdf, (99*n + 99)//100))
    return low, high, high-low < 32


def window(image):
    low, high, fallback = bounds(image)
    if fallback:
        return image.copy()
    lut = np.rint(np.clip((np.arange(256, dtype=np.float64)-low)/(high-low), 0, 1)*255).astype(np.uint8)
    return lut[image]


class WindowCache:
    def __init__(self, base):
        self._base = base

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_base'), name)

    def __getstate__(self):
        return {'base': self._base}

    def __setstate__(self, state):
        self._base = state['base']

    def image(self, i):
        return window(self._base.image(i))


def wrap_cache(base):
    return WindowCache(base)
