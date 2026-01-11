import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from pipeline import run_pipeline
from features import extract_features


df = pd.read_csv("data/train.csv")

X = []
y = []

vector_cache = {}

for _, row in df.iterrows():
    stances = run_pipeline(row, vector_cache)
    feats = extract_features(stances)

    X.append(list(feats.values()))
    y.append(row["label"])   # assumes train.csv has `label` column

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

preds = model.predict(X_val)
acc = accuracy_score(y_val, preds)

print("Validation Accuracy:", acc)
