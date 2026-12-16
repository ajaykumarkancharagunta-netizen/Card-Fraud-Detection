from flask import Flask, render_template, request
from inference import FraudPredictor, InputError

app = Flask(__name__)
predictor = None
startup_error = None

def load_predictor():
    global predictor, startup_error
    if predictor is None and startup_error is None:
        try:
            predictor = FraudPredictor()
        except Exception as exc:
            startup_error = str(exc)
    return predictor

@app.route("/", methods=["GET", "POST"])
def home():
    result, erro
    r = None, None
    service = load_predictor()

    if request.method == "POST":
        if service is None:
            error = ("Model files are missing. Export the model from Colab and copy "
                     "the artefacts into the artifacts folder. " + str(startup_error))
        else:
            try:
                result = service.predict_json(request.form.get("transaction_json", ""))
            except InputError as exc:
                error = str(exc)
            except Exception:
                app.logger.exception("Unexpected inference error")
                error = "Prediction failed. Please check the model artefacts and input."

    return render_template(
        "index.html",
        result=result,
        error=error,
        model_ready=(service is not None)
    )


@app.get("/health")
def health():
    service = load_predictor()
    return ({"status": "ready" if service else "model_files_missing"},
            200 if service else 503)

if __name__ == "__main__":
    # Local development only. Do not expose Flask's development server publicly.
    app.run(host="127.0.0.1", port=5000, debug=False)
