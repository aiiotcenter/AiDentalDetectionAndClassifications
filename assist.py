def assist(condition, confidence):
    condition = condition.lower()

    if condition == "caries":
        explanation = "Caries is a form of tooth decay caused by bacteria damaging the tooth surface."
        advice = "You should visit a dentist for early treatment and reduce sugar intake."

    elif condition == "deep_caries":
        explanation = "Deep caries is advanced tooth decay that has reached the inner layers of the tooth and may affect the nerve."
        advice = "You should see a dentist urgently, as treatment like a root canal may be needed."

    elif condition == "lesion":
        explanation = "A lesion is an abnormal area in the oral tissue that may require further medical examination."
        advice = "It is recommended to consult a dentist or specialist for proper diagnosis."

    elif condition == "healthy":
        explanation = "Healthy means no major dental problem was detected in the image."
        advice = "Maintain good oral hygiene and continue regular dental checkups."

    else:
        explanation = "The system could not clearly identify the condition."
        advice = "Please consult a dentist for further examination."

    speech = f"The system detected {condition}. {explanation} My advice is: {advice} Do you have any questions?"

    return {
        "condition": condition,
        "confidence": confidence,
        "explanation": explanation,
        "advice": advice,
        "speech": speech
    }