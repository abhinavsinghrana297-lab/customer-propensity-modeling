import numpy as np

CONTACT_RATE = 20_000 / 127_037

# recall_precision_at_k(...)   
def recall_precision_at_k(y_true, scores, rate=CONTACT_RATE, seed=42):
    k = int(round(rate * len(y_true)))
    tiebreak = np.random.default_rng(seed).random(len(scores))
    order = np.lexsort((tiebreak, -scores))   # sort by score (high first), ties in random order
    top = order[:k]
    hits = y_true[top].sum()
    return hits / y_true.sum(), hits / k