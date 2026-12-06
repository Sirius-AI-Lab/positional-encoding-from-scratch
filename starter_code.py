import numpy as np

# Semantic embeddings for the sentence "The cat sat on mat"
E = np.array([
    [0, 1],  # The
    [2, 1],  # cat
    [1, 2],  # sat
    [1, 1],  # on
    [2, 0],  # mat
], dtype=float)

# Token positions (zero‑indexed)
p = np.arange(len(E))

# TODO 1: Compute naive positional addition X_naive = E + p[:, None]
# TODO 2: Compute normalized positions p_norm = p / (len(E) - 1) and add to E
# TODO 3: Build sinusoidal positional encoding PE(p) = [sin(p), cos(p)] and add to E

# Shape checks (uncomment when TODOs are completed)
assert E.shape == (5, 2)
# assert X_naive.shape == (5, 2)
# assert X_norm.shape == (5, 2)
# assert X_sin.shape == (5, 2)

