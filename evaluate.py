"""Evaluate the trained model on test_set.json (hand-written, NOT in the training data).

Utterances tagged OUT_OF_SCOPE should fall below the confidence threshold.
Usage: python evaluate.py
"""
import json
from sklearn.metrics import classification_report
from bot import Chatbot, CONFIDENCE_THRESHOLD

bot = Chatbot()
with open("test_set.json", encoding="utf-8") as f:
    tests = json.load(f)

y_true, y_pred, errors = [], [], []
for text, expected in tests:
    tag, conf = bot.predict(text)
    pred = tag if (conf >= CONFIDENCE_THRESHOLD and tag != "out_of_scope") else "OUT_OF_SCOPE"
    y_true.append(expected); y_pred.append(pred)
    if pred != expected:
        errors.append((text, expected, pred, round(conf, 2)))

acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(tests)
print(f"Held-out accuracy: {acc:.1%} on {len(tests)} utterances "
      f"({len(bot.intents)} intents + out-of-scope)\n")
print(classification_report(y_true, y_pred, zero_division=0))
if errors:
    print("Misclassified:")
    for e in errors:
        print(f"  {e[0]!r}: expected {e[1]}, got {e[2]} (conf {e[3]})")
