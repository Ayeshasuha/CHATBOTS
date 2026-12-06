# CHATBOTS

# Northwind Support Chatbot

A customer-support chatbot for a fictional online store. It classifies what the user wants (intent),
asks follow-up questions when information is missing (order number), and answers through a REST API
and a small web chat UI.

![demo](demo.gif)

## Quick start
```bash
pip install -r requirements.txt
python train.py        # trains the LSTM (about 40 s) -> model/intent_model.npz
python evaluate.py     # held-out accuracy report
python app.py          # open http://127.0.0.1:5000
```
Terminal-only demo: `python bot.py`

## Architecture
```
intents.json ──► train.py ──► model/intent_model.npz   (+ training_curves.png)
                                   │
 Browser (static/index.html) ──► app.py (Flask) ──► bot.py
        POST /api/chat                               ├─ predict(): LSTM neural network (nn_model.py)
                                                     ├─ confidence threshold -> fallback
                                                     └─ dialogue manager: per-session slot filling
```

| File | Role |
|---|---|
| `intents.json` | 18 intents + an off-topic class, 499 sample utterances, responses, slot prompts |
| `train.py` | Trains the LSTM: stage 1 validates and finds the best epoch, stage 2 retrains on all data and saves |
| `nn_model.py` | The neural network in NumPy: embeddings, LSTM, backpropagation through time, Adam, early stopping |
| `test_gradients.py` | Gradient check proving the hand-written backprop is correct |
| `train_baseline.py` | The earlier TF-IDF + Logistic Regression model, kept for comparison |
| `bot.py` | Intent prediction, fallback, slot filling, topic switching |
| `app.py` | Flask endpoints: `GET /`, `GET /api/health`, `POST /api/chat` |
| `evaluate.py` + `test_set.json` | 76 hand-written utterances not used in training (7 are off-topic) |
| `static/index.html` (or next to `app.py`) | Chat UI that shows the detected intent and confidence per reply |

**Model.** A recurrent neural network, as the brief suggests. Each word becomes a vector (the mean of a word
embedding and hashed character n-gram embeddings, so typos and unseen words still get a sensible vector);
an LSTM reads the sentence left to right; its final state goes through dropout and a softmax over the intents.
It is written in plain NumPy so it runs on any Python version without TensorFlow or PyTorch, and all of
training is visible in `nn_model.py`. Regularisation (dropout, word dropout, label smoothing, weight decay)
is needed because the dataset is small: without it the network memorised the training sentences.

**Training.** 424/75 train/validation split to watch loss and pick the best epoch (early stopping, best
validation loss at epoch 83), then a fresh model is trained on all 499 sentences for that many epochs.
Curves are saved to `model/training_curves.png`. Hyper-parameters were chosen on the validation split only.

## Dialogue management
- **Slot filling:** `order_status` and `cancel_order` need an order number. If the user gives it up front
  ("cancel order 5521") the bot answers immediately; otherwise it asks, and the next message is parsed for it.
- **Topic switching:** if the user changes subject while the bot is waiting for a slot, the new intent wins.
- **Fallback:** if the top-class probability is below `CONFIDENCE_THRESHOLD` (0.35), the bot says it didn't understand.
- **Sessions:** state is kept per `session_id` in memory.

## API
```
POST /api/chat   {"message": "where is my order", "session_id": "abc"}
-> {"response": "...", "intent": "order_status", "confidence": 0.97, "awaiting": "order_id", "session_id": "abc"}
```
Empty or over-500-character messages return HTTP 400.

## Evaluation
| Model | Held-out accuracy (76 unseen sentences) |
|---|---|
| **LSTM (current)** | **97.4%** |
| TF-IDF + Logistic Regression (`train_baseline.py`) | 94.7% |

The validation accuracy during training is lower (about 80%) because that model sees 15% less data and
the validation sentences are chosen at random from the training set, so some are the only example of their
phrasing. The gap between train accuracy (100%) and validation accuracy in `training_curves.png` shows the
model would still improve with more data.

Caveats: the test set is small and was written by the same author as the training sentences, and some
training sentences were added after looking at earlier test errors, so 97.4% is optimistic. Expect lower
accuracy on real customer messages. Remaining misses: "how can i call off my purchase" (cancel order) falls
below the confidence threshold, and "you sent me the wrong product" is read as a change of address.

## Limitations and next steps
- Order status and cancellation responses are canned; connect `bot.py` to a real order database or API.
- Sessions live in memory and reset on server restart (use Redis in production).
- Add more utterances per intent, and re-run `evaluate.py` after every change to `intents.json`.
- Collect real customer messages to retrain on; that will help more than any model change.
- Optional: swap in a pretrained sentence-embedding model (e.g. sentence-transformers).
