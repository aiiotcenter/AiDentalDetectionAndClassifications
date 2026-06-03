import os
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from flask import Flask, render_template, request, redirect, url_for, jsonify
from werkzeug.utils import secure_filename

from inference.classify import classify
from inference.assist import assist
from inference.ai_chatbot import chatbot

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

last_result = {
    "image_url": None,
    "condition": None,
    "confidence": None,
    "explanation": None,
    "advice": None,
    "speech": None,
    "chat_history": [],
    "datetime": None,
    "recommendation": None
}


def get_recommendation(condition):
    recommendations = {
        "caries": "Brush twice daily, reduce sugar intake, and visit a dentist for early treatment.",
        "deep_caries": "Immediate dental care is needed. Advanced treatment such as a root canal may be required.",
        "healthy": "Maintain good oral hygiene, brush regularly, floss, and continue routine dental checkups.",
        "lesion": "Consult a dentist for further examination and avoid irritating the affected area.",
        "deep_lesion": "Urgent dental consultation is recommended to prevent further complications.",
        "deeper_caries": "Severe decay is suspected. Seek professional dental treatment immediately."
    }
    return recommendations.get(condition, "Consult a dentist for proper evaluation.")


@app.route("/", methods=["GET", "POST"])
def home():
    global last_result

    error = None
    auto_speech = None

    if request.method == "POST":
        action = request.form.get("action", "analyze")

        try:
            if action == "analyze":
                if "image" not in request.files:
                    error = "No image uploaded."
                else:
                    file = request.files["image"]

                    if file.filename == "":
                        error = "No file selected."
                    else:
                        filename = secure_filename(file.filename)
                        filepath = os.path.join(UPLOAD_FOLDER, filename)
                        file.save(filepath)

                        condition, confidence = classify(filepath)
                        result = assist(condition, confidence)

                        last_result = {
                            "image_url": "/" + filepath.replace("\\", "/"),
                            "condition": result["condition"],
                            "confidence": round(result["confidence"], 2),
                            "explanation": result["explanation"],
                            "advice": result["advice"],
                            "speech": result["speech"],
                            "chat_history": [],
                            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "recommendation": get_recommendation(result["condition"])
                        }

                        auto_speech = result["speech"]

        except Exception as e:
            print("APP ERROR:", e)
            error = f"Error: {e}"

    return render_template(
        "index.html",
        image_url=last_result["image_url"],
        condition=last_result["condition"],
        confidence=last_result["confidence"],
        explanation=last_result["explanation"],
        advice=last_result["advice"],
        auto_speech=auto_speech,
        chat_history=last_result["chat_history"],
        error=error,
        result=last_result
    )


@app.route("/chat", methods=["POST"])
def chat_api():
    global last_result

    try:
        data = request.get_json(silent=True) or {}
        question = data.get("question", "").strip()

        if question == "":
            return jsonify({"answer": "Please type a question."})

        if last_result["condition"] is None:
            return jsonify({"answer": "Please analyze an image first."})

        context = {
            "condition": last_result["condition"],
            "confidence": last_result["confidence"],
            "advice": last_result["advice"],
            "explanation": last_result["explanation"]
        }

        answer = chatbot(
            question,
            context,
            last_result["condition"],
            last_result["confidence"],
            last_result["advice"],
            last_result["chat_history"]
        )

        return jsonify({"answer": answer})

    except Exception as e:
        print("CHAT API ERROR:", e)
        return jsonify({"answer": f"Error: {e}"})


@app.route("/report")
def report():
    if last_result["condition"] is None:
        return redirect(url_for("home"))

    return render_template("report.html", result=last_result)


if __name__ == "__main__":
    app.run(debug=True)