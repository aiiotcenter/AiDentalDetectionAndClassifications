import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
warnings.filterwarnings("ignore")


def main():
    while True:
        image_path = input("\nEnter image path (or type exit): ").strip().replace('"', "")

        if image_path.lower() == "exit":
            print("Goodbye.")
            break

        if not os.path.exists(image_path):
            print("File not found. Please check the path.")
            continue

        try:
            from inference.classify import classify
            from inference.assist import assist
            from inference.ai_chatbot import chatbot
            from voice.voice_assist import speak
        except Exception as e:
            print(f"Import error: {e}")
            continue

        try:
            condition, confidence = classify(image_path)
            advice = assist(condition, confidence)
        except Exception as e:
            print(f"Prediction error: {e}")
            continue

        if condition == "healthy":
            print("\nNo problem detected.")
        else:
            print("\nProblem detected.")

        print(f"\nDetected condition: {condition}")
        print(f"Confidence: {confidence:.2f}%")
        print("Advice:", advice)

        try:
            speak(advice)
        except Exception:
            print("(Voice not working)")

        context = {
            "condition": condition,
            "confidence": confidence,
            "advice": advice
        }
        chat_history = []

        while True:
            q = input("\nAsk question (or exit): ").strip()

            if q.lower() == "exit":
                break

            try:
                answer = chatbot(
                    q,
                    context,
                    condition,
                    confidence,
                    advice
                )
            except Exception as e:
                answer = f"Chatbot error: {e}"

            print("Chatbot:", answer)

            try:
                speak(answer)
            except Exception:
                pass


if __name__ == "__main__":
    main()