from inference.hybrid_classify import hybrid_classify

def main():
    image_path = input("Enter image path: ").strip().replace('"', "")

    label, confidence = hybrid_classify(image_path)

    print("\nHybrid Prediction")
    print("Condition:", label)
    print(f"Confidence: {confidence:.2f}%")

if __name__ == "__main__":
    main()