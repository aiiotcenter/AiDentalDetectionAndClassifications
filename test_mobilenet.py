from inference.classify import classify

def main():
    image_path = input("Enter image path: ").strip().replace('"', "")

    label, confidence = classify(image_path)

    print("\nMobileNet Prediction")
    print("Condition:", label)
    print(f"Confidence: {confidence:.2f}%")

if __name__ == "__main__":
    main()