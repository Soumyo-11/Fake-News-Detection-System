import os
import re
import json
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = "gemini-3.5-flash-lite"

app = Flask(__name__)
CORS(app)

client = genai.Client(api_key=API_KEY) if API_KEY else None

PROMPT = """You are a fact-checking assistant. Analyze the news text below for credibility.

Look at: sensational or emotional language, missing sources, unrealistic claims,
clickbait style, logical inconsistencies, and whether the claim matches widely known facts.

Respond ONLY with JSON in exactly this format:
{
  "verdict": "REAL" or "FAKE" or "UNCERTAIN",
  "confidence": a number from 0 to 100,
  "explanation": "2-4 simple sentences explaining your reasoning",
  "red_flags": ["short point 1", "short point 2"]
}
If there are no red flags, use an empty list.

NEWS TEXT:
\"\"\"%s\"\"\"
"""

SENSATIONAL = [
    "shocking", "you won't believe", "miracle", "secret", "exposed",
    "bombshell", "share before", "they don't want you to know",
    "100% guaranteed", "forward this", "breaking!!!", "must watch",
]

TRUSTED = [
    "bbc.com", "reuters.com", "apnews.com", "thehindu.com",
    "ndtv.com", "pib.gov.in", "indianexpress.com",
]


def apply_checks(text, result):
    """Combine Gemini's answer with simple rule-based checks."""
    t = text.lower()
    flags = []

    hits = [w for w in SENSATIONAL if w in t]
    if hits:
        flags.append("Sensational wording: " + ", ".join(hits))
    if text.count("!") >= 3:
        flags.append("Excessive exclamation marks")
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.4:
        flags.append("Too much CAPITAL LETTERS")
    if not re.search(r"https?://", t):
        flags.append("No source link provided")

    trusted_source = any(d in t for d in TRUSTED)

    try:
        conf = int(float(result.get("confidence", 50)))
    except (ValueError, TypeError):
        conf = 50
    verdict = str(result.get("verdict", "UNCERTAIN")).upper()
    if verdict not in ("REAL", "FAKE", "UNCERTAIN"):
        verdict = "UNCERTAIN"

    if verdict == "FAKE":
        conf += 5 * len(flags)          # rules agree with the AI
    elif verdict == "REAL":
        conf -= 8 * len(flags)          # rules disagree with the AI
        if trusted_source:
            conf += 10
        if conf < 60:
            verdict = "UNCERTAIN"

    result["confidence"] = max(0, min(100, conf))
    result["verdict"] = verdict
    result["explanation"] = result.get("explanation", "No explanation provided.")
    result["red_flags"] = list(result.get("red_flags", [])) + flags
    result["trusted_source"] = trusted_source
    return result


def ask_gemini(prompt):
    """Call Gemini asking for JSON. If the JSON settings are rejected, retry without them."""
    try:
        return client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
    except Exception as e:
        if "404" in str(e) or "NOT_FOUND" in str(e):
            raise
        return client.models.generate_content(model=MODEL, contents=prompt)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "api_key_loaded": bool(API_KEY), "model": MODEL})


@app.route("/gemini-test")
def gemini_test():
    if not client:
        return jsonify({"error": "GEMINI_API_KEY missing in .env"}), 500
    try:
        r = client.models.generate_content(
            model=MODEL, contents="Say hello in one short sentence."
        )
        return jsonify({"response": r.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/verify", methods=["POST"])
def verify():
    if not client:
        return jsonify({"error": "GEMINI_API_KEY missing in .env"}), 500

    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if len(text) < 20:
        return jsonify({"error": "Please enter at least 20 characters of news text."}), 400
    if len(text) > 8000:
        return jsonify({"error": "Text too long (max 8000 characters)."}), 400

    try:
        response = ask_gemini(PROMPT % text)
        raw = response.text.strip().replace("```json", "").replace("```", "").strip()
        result = json.loads(raw)
        result = apply_checks(text, result)
        return jsonify(result)
    except json.JSONDecodeError:
        return jsonify({"error": "AI returned an unreadable answer. Try again."}), 502
    except Exception as e:
        return jsonify({"error": f"Gemini error: {e}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)