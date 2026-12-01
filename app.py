from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")
model_columns = joblib.load("model_columns.pkl")


def predict_churn(customer):
    row = pd.DataFrame([customer])
    row = pd.get_dummies(row, dtype=int)
    row = row.reindex(columns=model_columns, fill_value=0)
    scaled = scaler.transform(row)
    return model.predict_proba(scaled)[0, 1]


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        tenure = int(request.form["tenure"])
        monthly = float(request.form["MonthlyCharges"])
        customer = {
            "SeniorCitizen": int(request.form["SeniorCitizen"]),
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": tenure * monthly,
            "Contract": request.form["Contract"],
            "InternetService": request.form["InternetService"],
            "PaymentMethod": request.form["PaymentMethod"],
            "PaperlessBilling": request.form["PaperlessBilling"],
            "TechSupport": request.form["TechSupport"],
            "StreamingTV": request.form["StreamingTV"],
            "StreamingMovies": request.form["StreamingMovies"],
        }
        prob = predict_churn(customer)
        result = {
            "percent": round(prob * 100, 1),
            "label": "High churn risk" if prob >= 0.5 else "Low churn risk",
        }
    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)