"""C-MAPSS v3b. Keep the 26 original A tokens and interpolate targets on the 5-cycle grid."""

from cmapss_common import run, np


def encode(y):
    # Integer division and remainder avoid a floating-point boundary decision at 125.
    left, remainder = np.divmod(y.astype(np.int64), 5)
    q = np.zeros((len(y), 26), dtype=np.float32)
    q[np.arange(len(y)), left] = (5 - remainder) / 5
    between = np.flatnonzero(remainder)
    q[between, left[between] + 1] = remainder[between] / 5
    return q


if __name__ == "__main__":
    run("cmapss_v3b", list(range(0, 126, 5)), {}, encode, __doc__)
