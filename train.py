"""Train the LSTM intent classifier on intents.json.

Stage 1: split the data 85/15, train with early stopping on the validation loss to find the
         best number of epochs (and to watch for over-fitting).
Stage 2: retrain a fresh model on ALL the data for that many epochs and save it.

Outputs: model/intent_model.npz, model/training_history.json, model/training_curves.png
Usage:   python train.py
"""
import json
import os
import time

from sklearn.model_selection import train_test_split

from nn_model import LSTMIntentClassifier

DATA_PATH = "intents.json"
MODEL_PATH = "model/intent_model.npz"
SEED = 42
# Hyper-parameters chosen by a small sweep on the validation split (never on test_set.json)
MODEL_ARGS = dict(emb_dim=48, hidden=64, dropout=0.5, smoothing=0.15)
FIT_ARGS = dict(lr=0.002, word_drop=0.3, weight_decay=0.1, seed=SEED)


def load_dataset(path=DATA_PATH):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    X, y = [], []
    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            X.append(pattern.lower())
            y.append(intent["tag"])
    return X, y


def plot_curves(history, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    return True


if __name__ == "__main__":
    X, y = load_dataset()
    print(f"Dataset: {len(X)} utterances, {len(set(y))} intents\n")
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    # ---- Stage 1: find the right number of epochs on a validation split
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.15, stratify=y, random_state=SEED)
    print(f"Stage 1: train on {len(Xtr)}, validate on {len(Xva)}")
    t0 = time.time()
    probe = LSTMIntentClassifier(**MODEL_ARGS)
    history = probe.fit(Xtr, ytr, Xva, yva, epochs=300, patience=30, verbose=10, **FIT_ARGS)
    best = probe.best_epoch
    print(f"\nBest epoch: {best}  (validation accuracy there: "
          f"{history[best - 1]['val_acc']:.3f}, took {time.time() - t0:.0f}s)")
    with open("model/training_history.json", "w") as f:
        json.dump(history, f)
    if plot_curves(history, "model/training_curves.png"):
        print("Saved training curves to model/training_curves.png")

    # ---- Stage 2: retrain on all data for the best epoch count and save
    print(f"\nStage 2: retraining on all {len(X)} utterances for {best} epochs")
    final = LSTMIntentClassifier(**MODEL_ARGS)
    final.fit(X, y, epochs=best, verbose=25, **FIT_ARGS)
    final.best_epoch = best
    final.save(MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
