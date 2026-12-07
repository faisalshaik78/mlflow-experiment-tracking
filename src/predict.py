"""Load the registered champion model and predict on a few rows.  python -m src.predict"""
import mlflow
import mlflow.pyfunc

from src.load_data import load_dataframe

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pyfunc.load_model("models:/wine-best-model@champion")
df = load_dataframe()
X = df.drop(columns="target").head(5)
print("Predictions:", model.predict(X).tolist(), "| Actual:", df["target"].head(5).tolist())
