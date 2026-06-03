from google import genai

# =========================
# GEMINI CLIENT
# =========================
client = genai.Client(
    api_key="AIzaSyCSEX7tVBfhX6tqedzabsR-JhT5i2lftC0"
)

# =========================
# SYSTEM PROMPT
# =========================
SYSTEM_PROMPT = """
You are Dental AI, an intelligent dental assistant.

Rules:
- Answer clearly and simply.
- Use the provided diagnosis context.
- Be helpful and educational.
- Encourage seeing a dentist when needed.
- Keep answers short but informative.
- Return plain text only.
"""

# =========================
# FALLBACK BOT
# =========================
def local_response(question):
    q = question.lower()

    if "caries" in q or "tooth decay" in q:
        return "Tooth decay is caused by bacteria damaging the tooth. Brush twice daily and reduce sugar intake."

    if "gum" in q:
        return "Gum disease can result from plaque buildup. Brush, floss, and consult a dentist."

    if "pain" in q:
        return "Tooth pain may indicate infection or decay. Please consult a dentist."

    return "Please maintain good oral hygiene and consult a dentist for professional advice."

# =========================
# CHATBOT FUNCTION
# =========================
def chatbot(question, context, condition, confidence, advice, chat_history):

    explanation = context.get("explanation", "")

    prompt = f"""
Patient diagnosis:
Condition: {condition}
Confidence: {confidence}
Explanation: {explanation}
Advice: {advice}

User question:
{question}
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=SYSTEM_PROMPT + "\n\n" + prompt
        )

        answer = response.text.strip()

    except Exception:
        answer = local_response(question)

    chat_history.append({
        "question": question,
        "answer": answer
    })

    return answer