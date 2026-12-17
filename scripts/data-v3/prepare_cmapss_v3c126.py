"""C-MAPSS v3c126. Hard 126-way targets with the existing bare token '126' encoding RUL 112."""

from cmapss_common import run, np


def encode(y):
    # Candidate position 112 remains 112. Only the vocabulary row used for it changes.
    return y.astype(np.int64)


if __name__ == "__main__":
    run("cmapss_v3c126", list(range(126)), {112: "126"}, encode, __doc__)
