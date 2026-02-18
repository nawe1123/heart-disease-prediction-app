from flask import Flask, request, jsonify, render_template
from src.predict import predict_one

app = Flask(__name__)

@app.get("/health")
def health():
    return jsonify(status="ok")

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "GET":
        return render_template("index.html", result=None, error=None, form_data={})

    # POST: viene del formulario
    try:
        payload = {
            "Age": int(request.form["Age"]),
            "Sex": request.form["Sex"],
            "ChestPainType": request.form["ChestPainType"],
            "RestingBP": int(request.form["RestingBP"]),
            "Cholesterol": int(request.form["Cholesterol"]),
            "FastingBS": int(request.form["FastingBS"]),
            "RestingECG": request.form["RestingECG"],
            "MaxHR": int(request.form["MaxHR"]),
            "ExerciseAngina": request.form["ExerciseAngina"],
            "Oldpeak": float(request.form["Oldpeak"]),
            "ST_Slope": request.form["ST_Slope"],
        }
        result = predict_one(payload)
        return render_template("index.html", result=result, error=None, form_data=request.form)

    except Exception as e:
        return render_template("index.html", result=None, error=str(e), form_data=request.form)

@app.post("/predict")
def predict_api():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify(error="Body JSON inválido o faltante"), 400
    try:
        return jsonify(predict_one(payload))
    except Exception as e:
        return jsonify(error=str(e)), 400

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
