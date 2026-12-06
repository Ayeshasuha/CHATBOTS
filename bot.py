"""Chatbot core: intent prediction + a small dialogue manager with slot filling."""
import json
import random
import re
from nn_model import LSTMIntentClassifier

CONFIDENCE_THRESHOLD = 0.35   # below this the bot says it did not understand
ORDER_ID_RE = re.compile(r"\b(?:ORD-?)?(\d{4,8})\b", re.IGNORECASE)


class Chatbot:
    def __init__(self, intents_path="intents.json", model_path="model/intent_model.npz"):
        with open(intents_path, encoding="utf-8") as f:
            data = json.load(f)
        self.fallback = data["fallback"]
        self.intents = {i["tag"]: i for i in data["intents"]}
        self.model = LSTMIntentClassifier.load(model_path)
        self.sessions = {}   # session_id -> {"intent": tag, "slots": {...}}

    # ---- NLU -------------------------------------------------------------
    def predict(self, text):
        """Return (intent_tag, confidence)."""
        probs = self.model.predict_proba([text.lower()])[0]
        best = probs.argmax()
        return self.model.classes_[best], float(probs[best])

    @staticmethod
    def extract_order_id(text):
        m = ORDER_ID_RE.search(text)
        return f"ORD-{m.group(1)}" if m else None

    # ---- Dialogue management --------------------------------------------
    def reply(self, text, session_id="default"):
        state = self.sessions.setdefault(session_id, {"intent": None, "slots": {}})

        # 1) If we are mid-conversation waiting for a slot, try to fill it first.
        pending = state["intent"]
        if pending:
            needed = self._missing_slot(pending, state)
            if needed == "order_id":
                order_id = self.extract_order_id(text)
                if order_id:
                    state["slots"]["order_id"] = order_id
                    return self._finish(pending, state, confidence=1.0)
                # Not an order number: let the user switch topic, else re-ask.
                tag, conf = self.predict(text)
                if conf < CONFIDENCE_THRESHOLD or tag == pending:
                    return self._result(self.intents[pending]["prompts"]["order_id"],
                                        pending, conf, awaiting="order_id")
                state["intent"], state["slots"] = None, {}

        # 2) Normal turn: classify.
        tag, conf = self.predict(text)
        if conf < CONFIDENCE_THRESHOLD:
            return self._result(self.fallback, None, conf)

        if tag == "out_of_scope":
            return self._result(self.fallback, None, conf)

        intent = self.intents[tag]
        state["intent"], state["slots"] = tag, {}

        # 3) Slot filling for task-style intents.
        if intent.get("slots"):
            order_id = self.extract_order_id(text)   # user may give it up front
            if order_id:
                state["slots"]["order_id"] = order_id
                return self._finish(tag, state, conf)
            return self._result(intent["prompts"]["order_id"], tag, conf, awaiting="order_id")

        return self._finish(tag, state, conf)

    def _missing_slot(self, tag, state):
        for slot in self.intents[tag].get("slots", []):
            if slot not in state["slots"]:
                return slot
        return None

    def _finish(self, tag, state, confidence):
        response = random.choice(self.intents[tag]["responses"])
        response = response.format(**state["slots"])
        state["intent"], state["slots"] = None, {}
        return self._result(response, tag, confidence)

    @staticmethod
    def _result(text, intent, confidence, awaiting=None):
        return {"response": text, "intent": intent,
                "confidence": round(confidence, 3), "awaiting": awaiting}


if __name__ == "__main__":     # tiny terminal demo
    bot = Chatbot()
    print("Northwind bot (type 'quit' to exit)")
    while (msg := input("you> ").strip()) != "quit":
        print("bot>", bot.reply(msg)["response"])
