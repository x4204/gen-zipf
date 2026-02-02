from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import zeta

MX = 100
S = 1.5


def reference_zipf():
    z = zeta(S)
    d = []

    for n in range(1, MX + 1):
        f = 1.0 / (z * (n ** S))
        d.append((n, f))

    return np.array(d, dtype='float64')


def from_file_zipf(path):
    with open(path) as file:
        d = Counter(int(line) for line in file)
        d = list(d.items())

    return np.array(d, dtype='float64')


def main():
    path = 'postgres.txt'
    # path = 'numpy-legacy.txt'
    # path = 'numpy.txt'
    # path = 'llm.txt'

    reference = reference_zipf()
    total = sum(b for _, b in reference)
    reference[:,1] = reference[:,1] / total

    frequencies = from_file_zipf(path)
    total = sum(b for _, b in frequencies)
    frequencies[:,1] = frequencies[:,1] / total

    plt.figure(figsize=(10, 10))
    plt.suptitle(path, family='monospace')
    plt.scatter(reference[:, 0], reference[:, 1], color='b')
    plt.scatter(frequencies[:, 0], frequencies[:, 1], color='r')
    plt.show()


if __name__ == '__main__':
    main()
