"""A recurrent neural network (LSTM) intent classifier written in plain NumPy.

Why NumPy: it runs on any Python version (no TensorFlow/PyTorch install needed) and every
step of training is visible: forward pass, backpropagation through time, Adam optimiser.

Architecture
    text -> tokens -> each token = mean of [word embedding + hashed character n-gram embeddings]
         -> LSTM (reads left to right) -> last hidden state -> dropout -> softmax over intents

The character n-grams (fastText style) let the model handle typos and words it never saw
("smashd" shares n-grams with "smashed"), which matters because the dataset is small.
"""
import json
import re
import zlib
import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9']+")
PAD, UNK = 0, 1
N_BUCKETS = 3000     # hash buckets for character n-grams
MAX_LEN = 20         # tokens kept per message


def tokenize(text):
    return TOKEN_RE.findall(text.lower())[:MAX_LEN] or ["<empty>"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class LSTMIntentClassifier:
    def __init__(self, emb_dim=48, hidden=64, dropout=0.2, smoothing=0.0):
        self.D, self.H, self.dropout, self.smoothing = emb_dim, hidden, dropout, smoothing
        self.p = {}
        self.classes_ = np.array([])
        self.word2id = {}
        self.best_epoch = None
        self._cache = {}

    # ------------------------------------------------------------------ text -> ids
    @property
    def ngram_offset(self):
        return 2 + len(self.word2id)

    def _token_ids(self, word):
        ids = self._cache.get(word)
        if ids is None:
            w = "<" + word + ">"
            grams = [w[i:i + n] for n in (3, 4) for i in range(len(w) - n + 1)]
            ids = [self.word2id.get(word, UNK)] + \
                  [self.ngram_offset + zlib.crc32(g.encode()) % N_BUCKETS for g in grams]
            self._cache[word] = ids
        return ids

    def encode(self, texts, word_drop=0.0, rng=None):
        """Return (ids[B,T,K], kmask[B,T,K], tmask[B,T])."""
        seqs = []
        for t in texts:
            toks = tokenize(t)
            row = []
            for w in toks:
                if word_drop and rng.random() < word_drop and len(toks) > 1:
                    row.append([UNK])           # word dropout: hide this word from the model
                else:
                    row.append(self._token_ids(w))
            seqs.append(row)
        B = len(seqs)
        T = max(len(r) for r in seqs)
        K = max(len(ids) for r in seqs for ids in r)
        ids = np.zeros((B, T, K), dtype=np.int64)
        kmask = np.zeros((B, T, K))
        tmask = np.zeros((B, T))
        for b, row in enumerate(seqs):
            for t, tok in enumerate(row):
                ids[b, t, :len(tok)] = tok
                kmask[b, t, :len(tok)] = 1
                tmask[b, t] = 1
        return ids, kmask, tmask

    # ------------------------------------------------------------------ parameters
    def _init_params(self, n_emb, n_classes, rng):
        D, H = self.D, self.H
        b = np.zeros(4 * H)
        b[H:2 * H] = 1.0                        # forget-gate bias = 1 helps memory early in training
        self.p = {
            "E": rng.normal(0, 0.1, (n_emb, D)),
            "Wx": rng.normal(0, 1 / np.sqrt(D), (D, 4 * H)),
            "Wh": rng.normal(0, 1 / np.sqrt(H), (H, 4 * H)),
            "b": b,
            "Wo": rng.normal(0, 1 / np.sqrt(H), (H, n_classes)),
            "bo": np.zeros(n_classes),
        }
        self.p["E"][PAD] = 0

    # ------------------------------------------------------------------ forward
    def forward(self, enc, train=False, rng=None):
        ids, kmask, tmask = enc
        p, H = self.p, self.H
        B, T, _ = ids.shape
        cnt = np.maximum(kmask.sum(2, keepdims=True), 1)
        X = (p["E"][ids] * kmask[..., None]).sum(2) / cnt          # B,T,D

        h = np.zeros((B, H))
        c = np.zeros((B, H))
        steps = []
        for t in range(T):
            m = tmask[:, t:t + 1]
            z = X[:, t] @ p["Wx"] + h @ p["Wh"] + p["b"]
            i = sigmoid(z[:, :H]); f = sigmoid(z[:, H:2 * H])
            g = np.tanh(z[:, 2 * H:3 * H]); o = sigmoid(z[:, 3 * H:])
            c_new = f * c + i * g
            tc = np.tanh(c_new)
            h_new = o * tc
            steps.append((X[:, t], h, c, i, f, g, o, tc, m))
            c = m * c_new + (1 - m) * c                              # padding keeps old state
            h = m * h_new + (1 - m) * h

        if train and self.dropout > 0:
            dmask = (rng.random(h.shape) >= self.dropout) / (1 - self.dropout)
        else:
            dmask = np.ones_like(h)
        hd = h * dmask
        logits = hd @ p["Wo"] + p["bo"]
        return logits, (ids, kmask, cnt, steps, hd, dmask)

    # ------------------------------------------------------------------ backward (BPTT)
    def backward(self, probs, y, state):
        ids, kmask, cnt, steps, hd, dmask = state
        p, H, D = self.p, self.H, self.D
        B, T, _ = ids.shape
        g = {k: np.zeros_like(v) for k, v in p.items()}

        C = probs.shape[1]
        target = np.full((B, C), self.smoothing / (C - 1))        # label smoothing
        target[np.arange(B), y] = 1 - self.smoothing
        dlog = (probs - target) / B
        g["Wo"] = hd.T @ dlog
        g["bo"] = dlog.sum(0)

        dh = (dlog @ p["Wo"].T) * dmask
        dc = np.zeros((B, H))
        dX = np.zeros((B, T, D))
        for t in reversed(range(T)):
            x, h_prev, c_prev, i, f, gg, o, tc, m = steps[t]
            dh_new = dh * m
            dh_keep = dh * (1 - m)
            dc_new = dc * m + dh_new * o * (1 - tc ** 2)
            dc_keep = dc * (1 - m)
            do = dh_new * tc
            di = dc_new * gg
            dg = dc_new * i
            df = dc_new * c_prev
            dz = np.concatenate([di * i * (1 - i), df * f * (1 - f),
                                 dg * (1 - gg ** 2), do * o * (1 - o)], axis=1)
            g["Wx"] += x.T @ dz
            g["Wh"] += h_prev.T @ dz
            g["b"] += dz.sum(0)
            dX[:, t] = dz @ p["Wx"].T
            dh = dz @ p["Wh"].T + dh_keep
            dc = dc_new * f + dc_keep

        contrib = (dX / cnt)[:, :, None, :] * kmask[..., None]     # B,T,K,D
        np.add.at(g["E"], ids.reshape(-1), contrib.reshape(-1, D))
        g["E"][PAD] = 0
        return g

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _loss(probs, y):
        return float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())

    def _evaluate(self, enc, y):
        probs = softmax(self.forward(enc)[0])
        return self._loss(probs, y), float((probs.argmax(1) == y).mean())

    # ------------------------------------------------------------------ training
    def fit(self, texts, labels, val_texts=None, val_labels=None, epochs=300, batch_size=32,
            lr=0.005, word_drop=0.1, patience=40, clip=5.0, weight_decay=0.0, seed=0, verbose=10):
        rng = np.random.default_rng(seed)
        self.classes_ = np.array(sorted(set(labels)))
        cls_idx = {c: i for i, c in enumerate(self.classes_)}
        y = np.array([cls_idx[l] for l in labels])
        words = sorted({w for t in texts for w in tokenize(t)})
        self.word2id = {w: i + 2 for i, w in enumerate(words)}
        self._cache = {}
        self._init_params(self.ngram_offset + N_BUCKETS, len(self.classes_), rng)

        enc_train_clean = self.encode(texts)
        have_val = val_texts is not None
        if have_val:
            enc_val = self.encode(val_texts)
            yv = np.array([cls_idx[l] for l in val_labels])

        m_ = {k: np.zeros_like(v) for k, v in self.p.items()}
        v_ = {k: np.zeros_like(v) for k, v in self.p.items()}
        step, history = 0, []
        best_loss, best_params, bad = np.inf, None, 0
        n = len(texts)

        for epoch in range(1, epochs + 1):
            order = rng.permutation(n)
            for s in range(0, n, batch_size):
                idx = order[s:s + batch_size]
                enc = self.encode([texts[i] for i in idx], word_drop=word_drop, rng=rng)
                logits, state = self.forward(enc, train=True, rng=rng)
                grads = self.backward(softmax(logits), y[idx], state)

                norm = np.sqrt(sum((gr ** 2).sum() for gr in grads.values()))
                scale = min(1.0, clip / (norm + 1e-9))               # gradient clipping
                step += 1
                for k in self.p:                                      # Adam update
                    gr = grads[k] * scale
                    m_[k] = 0.9 * m_[k] + 0.1 * gr
                    v_[k] = 0.999 * v_[k] + 0.001 * gr ** 2
                    mh = m_[k] / (1 - 0.9 ** step)
                    vh = v_[k] / (1 - 0.999 ** step)
                    self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
                    if weight_decay and k in ("E", "Wx", "Wh", "Wo"):   # decoupled weight decay (AdamW)
                        self.p[k] -= lr * weight_decay * self.p[k]
                self.p["E"][PAD] = 0

            tr_loss, tr_acc = self._evaluate(enc_train_clean, y)
            rec = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc}
            if have_val:
                rec["val_loss"], rec["val_acc"] = self._evaluate(enc_val, yv)
                if rec["val_loss"] < best_loss - 1e-4:
                    best_loss, bad = rec["val_loss"], 0
                    best_params = {k: v.copy() for k, v in self.p.items()}
                    self.best_epoch = epoch
                else:
                    bad += 1
            history.append(rec)
            if verbose and (epoch % verbose == 0 or epoch == 1):
                msg = f"epoch {epoch:3d}  train loss {tr_loss:.4f} acc {tr_acc:.3f}"
                if have_val:
                    msg += f"  |  val loss {rec['val_loss']:.4f} acc {rec['val_acc']:.3f}"
                print(msg)
            if have_val and bad >= patience:
                print(f"early stopping at epoch {epoch} (best val loss at epoch {self.best_epoch})")
                break

        if have_val and best_params is not None:
            self.p = best_params                                      # restore best weights
        return history

    # ------------------------------------------------------------------ inference + saving
    def predict_proba(self, texts):
        return softmax(self.forward(self.encode(list(texts)))[0])

    def save(self, path):
        meta = {"D": self.D, "H": self.H, "dropout": self.dropout,
                "classes": [str(c) for c in self.classes_], "words": sorted(self.word2id, key=self.word2id.get),
                "best_epoch": self.best_epoch}
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **self.p)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        m = cls(meta["D"], meta["H"], meta["dropout"])
        m.classes_ = np.array(meta["classes"])
        m.word2id = {w: i + 2 for i, w in enumerate(meta["words"])}
        m.best_epoch = meta.get("best_epoch")
        m.p = {k: z[k] for k in ("E", "Wx", "Wh", "b", "Wo", "bo")}
        return m
