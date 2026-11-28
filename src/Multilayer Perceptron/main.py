import os
import sys

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from helper import *

print("1. Loading datasets from local csv...")
df = load_local_datasets()

X = df["text_clean"].values
y = df["label"].values

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=69
)

print("2. Converting text to TF-IDF features...")
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("3. Training Multilayer Perceptron (MLP) model...")
model = MLPClassifier(
    hidden_layer_sizes=(128,),
    activation="relu",
    solver="adam",
    max_iter=300,
    random_state=69,
)
model.fit(X_train_vec, y_train)

print("4. Evaluating model performance & calculating measurements...")
y_pred = model.predict(X_test_vec)
y_scores = model.predict_proba(X_test_vec)[
    :, 1
]  # Probability of being spam (positive class)

print("5. Exporting model to 'model' directory...")
script_dir = os.path.dirname(os.path.abspath(__file__))
export_dir = os.path.join(script_dir, "model")
os.makedirs(export_dir, exist_ok=True)

# Export standalone model and vectorizer
model_path = os.path.join(export_dir, "model.joblib")
vectorizer_path = os.path.join(export_dir, "vectorizer.joblib")
joblib.dump(model, model_path)
joblib.dump(vectorizer, vectorizer_path)

# Also export with explicit descriptive names
joblib.dump(model, os.path.join(export_dir, "mlp_model.joblib"))
joblib.dump(vectorizer, os.path.join(export_dir, "tfidf_vectorizer.joblib"))

# Export end-to-end Pipeline for convenient inference on raw text
pipeline = Pipeline(
    [
        ("vectorizer", vectorizer),
        ("classifier", model),
    ]
)
pipeline_path = os.path.join(export_dir, "pipeline.joblib")
joblib.dump(pipeline, pipeline_path)

print(f"Files saved in '{export_dir}':")
print(f" - {model_path}")
print(f" - {vectorizer_path}")
print(f" - {pipeline_path}")

print("\n6. Generating and saving 4 individual plot images...")
gen_reports(export_dir, y_test, y_pred, y_scores)
