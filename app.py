"""Flask API for the chatbot.

Run:   python app.py        (then open http://127.0.0.1:5000)
Endpoints:
  GET  /            chat UI
  GET  /api/health  liveness check
  POST /api/chat    {"message": "...", "session_id": "..."} -> reply JSON
"""
import os
import uuid
from flask import Flask, jsonify, request, send_from_directory
from bot import Chatbot

app = Flask(__name__, static_folder="static")
bot = Chatbot()


@app.get("/")
def index():
    # Works whether index.html is in static/ or next to app.py
    here = os.path.dirname(os.path.abspath(__file__))
    folder = app.static_folder if os.path.exists(os.path.join(app.static_folder, "index.html")) else here
    return send_from_directory(folder, "index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok", intents=len(bot.intents))


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    if not message:
        return jsonify(error="'message' is required and cannot be empty"), 400
    if len(message) > 500:
        return jsonify(error="'message' must be 500 characters or fewer"), 400
    session_id = payload.get("session_id") or str(uuid.uuid4())
    result = bot.reply(message, session_id)
    result["session_id"] = session_id
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
