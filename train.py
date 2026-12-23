import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

df = pd.read_csv("terrain.csv")
X, y = df.drop(columns="label"), df.label
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

model = RandomForestClassifier(max_depth=10, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)          # training happens here

print(classification_report(y_test, model.predict(X_test)))
joblib.dump(model, "model.joblib", compress=3)   # save only after fit