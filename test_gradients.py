"""Gradient check: compares backprop gradients with numerical gradients.
A max relative error below ~1e-5 means the hand-written BPTT is correct.
Usage: python test_gradients.py
"""
import numpy as np
from nn_model import LSTMIntentClassifier, softmax, tokenize

texts = ["where is my order", "hi", "i want to cancel my purchase please", "thanks", "do you ship abroad"]
y = np.array([0, 1, 2, 1, 0])

m = LSTMIntentClassifier(emb_dim=6, hidden=5, dropout=0.0)
m.classes_ = np.array(["a", "b", "c"])
m.word2id = {w: i + 2 for i, w in enumerate(sorted({w for t in texts for w in tokenize(t)}))}
rng = np.random.default_rng(1)
m._init_params(m.ngram_offset + 3000, 3, rng)
for k in ("Wo", "bo", "b"):                      # make every parameter matter
    m.p[k] += rng.normal(0, 0.3, m.p[k].shape)

enc = m.encode(texts)
logits, state = m.forward(enc)
analytic = m.backward(softmax(logits), y, state)

def loss():
    return m._loss(softmax(m.forward(enc)[0]), y)

worst = 0.0
eps = 1e-5
for name, arr in m.p.items():
    nz = np.argwhere(analytic[name] != 0) if name == "E" else np.argwhere(np.ones_like(arr))
    for pos in nz[rng.permutation(len(nz))[:12]]:
        pos = tuple(pos)
        old = arr[pos]
        arr[pos] = old + eps; lp = loss()
        arr[pos] = old - eps; lm = loss()
        arr[pos] = old
        num = (lp - lm) / (2 * eps)
        ana = analytic[name][pos]
        rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
        worst = max(worst, rel)
    print(f"{name:3s} checked, worst relative error so far: {worst:.2e}")
print("PASS" if worst < 1e-5 else "FAIL", f"(max relative error {worst:.2e})")
