from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix


root = Path(__file__).resolve().parents[1]
data_path = root / 'data' / 'heart.csv'
model_dir = root / 'models'
model_dir.mkdir(exist_ok=True)

df = pd.read_csv(data_path)

y = df['HeartDisease']
X = df.drop(columns=['HeartDisease'])

num_cols = ["Age","RestingBP","Cholesterol","FastingBS","MaxHR","Oldpeak"]
cat_cols = ["Sex","ChestPainType","RestingECG","ExerciseAngina","ST_Slope"]

preprocess = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
    ],
    remainder='drop',
)

model = Pipeline(steps=[
    ('prep', preprocess),
    ('clf', LogisticRegression(max_iter=2000)),
])

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42, stratify=y)

t = 0.35
model.fit(X_train, y_train)

test_proba = model.predict_proba(X_test)[:,1]
test_pred = (test_proba >= t).astype(int)

metrics = {
    'threshold': float(t),
    'precision': float(precision_score(y_test, test_pred)),
    'recall': float(recall_score(y_test, test_pred)),
    'f1': float(f1_score(y_test, test_pred)),
    'confusion_matrix': confusion_matrix(y_test, test_pred).tolist(),
}

# 6) Guardar bundle deployable (atómico)
bundle = {
    "model": model,
    "threshold": float(t),
    "feature_names": list(X.columns),
    "metrics_test": metrics,
}

tmp_path = model_dir / "heart_lr_pipeline.tmp"
final_path = model_dir / "heart_lr_pipeline.joblib"

joblib.dump(bundle, tmp_path)
tmp_path.replace(final_path)

print("Saved:", final_path)
