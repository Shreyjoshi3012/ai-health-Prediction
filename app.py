from flask import Flask, render_template, request, jsonify, session
import numpy as np
import pickle
import os
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables (optional if using .env file)
load_dotenv()

app = Flask(__name__)
app.secret_key = "super_secret_key_change_this"

# -------------------------------
# Load ML Model
# -------------------------------
model = pickle.load(open("heart_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# -------------------------------
# Load OpenAI Client
# -------------------------------
client = OpenAI(api_key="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")

# -------------------------------
# Routes
# -------------------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predictor")
def predictor():
    return render_template("predictor.html")


@app.route("/features")
def features():
    return render_template("features.html")


# -------------------------------
# Heart Disease Prediction Route
# -------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = [float(x) for x in request.form.values()]
        final_features = scaler.transform([features])

        prediction = model.predict(final_features)
        probability = model.predict_proba(final_features)[0][1] * 100

        if prediction[0] == 1:
            result = f"⚠ High Risk of Heart Disease ({probability:.2f}% probability)"
        else:
            result = f"✅ Low Risk of Heart Disease ({100 - probability:.2f}% safe)"

        return render_template("predictor.html", prediction_text=result)

    except Exception as e:
        return render_template("predictor.html",
                               prediction_text="Error in input data. Please check values.")


# -------------------------------
# AI Chatbot Route (With Memory)
# -------------------------------
@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message")

    if "chat_history" not in session:
        session["chat_history"] = []

    # Add user message to memory
    session["chat_history"].append({"role": "user", "content": user_message})

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful AI medical assistant for heart health. "
                               "Provide short, clear educational answers. "
                               "Do NOT give medical diagnosis or prescriptions."
                }
            ] + session["chat_history"],
            max_tokens=200,
            temperature=0.7
        )

        reply = response.choices[0].message.content

        # Save assistant reply in memory
        session["chat_history"].append({"role": "assistant", "content": reply})

    except Exception as e:
        reply = "⚠ AI service temporarily unavailable. Please try again."

    return jsonify({"reply": reply})


# -------------------------------
# Clear Chat Memory Route
# -------------------------------
@app.route("/clear_chat", methods=["POST"])
def clear_chat():
    session.pop("chat_history", None)
    return jsonify({"status": "Chat cleared"})


# -------------------------------
# Run App
# -------------------------------
if __name__ == "__main__":
    app.run()
