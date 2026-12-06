
import os
from flask import Flask, render_template, request, jsonify
from groq import Groq

app = Flask(__name__)

api_key = os.environ.get("GROQ_API_KEY")
client = Groq(api_key=api_key) if api_key else None

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    if not client:
        return jsonify({"error": "Groq API key is missing"}), 500

    data = request.get_json(silent=True) or {}
    messages = data.get("messages", [])

    if not isinstance(messages, list) or not messages:
        return jsonify({"error": "Please enter a message"}), 400

    # Limit history and validate message structure
    safe_messages = []
    for item in messages[-20:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        if len(content) > 10000:
            return jsonify({"error": "Message too long"}), 400
        safe_messages.append({"role": role, "content": content})

    if not safe_messages or safe_messages[-1]["role"] != "user":
        return jsonify({"error": "A user message is required"}), 400

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful, friendly AI assistant."
                },
                *safe_messages
            ],
            temperature=0.7,
            max_tokens=1024
        )

        return jsonify({
            "reply": response.choices[0].message.content
        })

    except Exception:
        app.logger.exception("Groq API error")
        return jsonify({"error": "AI response failed. Please try again."}), 502


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
