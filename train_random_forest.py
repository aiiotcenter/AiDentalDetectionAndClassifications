import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

os.makedirs("models", exist_ok=True)

data = {
    "caries": [1, 0, 0, 0],
    "deep_caries": [0, 1, 0, 0],
    "healthy": [0, 0, 1, 0],
    "lesion": [0, 0, 0, 1],
    "advice": [
        "Dental caries detected. A dental filling may be required. Reduce sugar intake and consult a dentist.",
        "Deep caries detected. Root canal treatment may be necessary. Visit a dentist as soon as possible.",
        "No treatment needed. Maintain good oral hygiene, brush twice daily, floss regularly, and visit a dentist regularly.",
        "Oral lesion detected. It is recommended to consult a dentist or oral specialist for proper examination."
    ]
}

df = pd.DataFrame(data)

X = df[["caries", "deep_caries", "healthy", "lesion"]]
y = df["advice"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

joblib.dump(model, "models/random_forest.pkl")
print("Random Forest model saved successfully.")