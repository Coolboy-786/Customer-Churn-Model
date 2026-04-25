from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

with open("churn_model.pkl", "rb") as f:
    artifact = pickle.load(f)

clf      = artifact["model"]
encoders = artifact["encoders"]
features = artifact["features"]

def predict_single(customer_dict):
    row = pd.DataFrame([customer_dict])
    if "TotalCharges" in row.columns:
        row["TotalCharges"] = pd.to_numeric(row["TotalCharges"], errors="coerce").fillna(0)
    for col, le in encoders.items():
        if col in row.columns:
            val = str(row.at[0, col])
            row[col] = le.transform([val])[0] if val in le.classes_ else 0
    row  = row.reindex(columns=features, fill_value=0)
    pred = int(clf.predict(row)[0])
    prob = float(clf.predict_proba(row)[0][1])
    return {"churn": pred, "churn_probability": round(prob, 4)}

@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "Churn API is running"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data   = request.get_json()
        result = predict_single(data)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)
