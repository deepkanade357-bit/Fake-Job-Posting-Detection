from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(
    __name__,
    template_folder="website/templates",
    static_folder="website/static"
)

model = joblib.load("models/fake_job_model.pkl")
@app.route("/")
def home():
    return render_template("index.html")
@app.route("/predict", methods=["POST"])
def predict():

    data = {
        "telecommuting": [int(request.form["telecommuting"])],
        "has_company_logo": [int(request.form["has_company_logo"])],
        "has_questions": [int(request.form["has_questions"])],
        "employment_type": [request.form["employment_type"]],
        "required_experience": [request.form["required_experience"]],
        "required_education": [request.form["required_education"]],
        "industry": [request.form["industry"]],
        "function": [request.form["function"]]
    }

    input_data = pd.DataFrame(data)

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    fake_probability = probability[1] * 100

    if prediction == 1:
        result = "⚠️ FAKE JOB POSTING"
    else:
        result = "✅ GENUINE JOB POSTING"

    return f"""
    <html>
    <head>
        <title>Prediction Result</title>
        <style>
            body {{
                font-family: Arial;
                text-align: center;
                background: #f4f7fb;
                padding: 80px;
            }}

            .result {{
                background: white;
                padding: 40px;
                border-radius: 15px;
                max-width: 600px;
                margin: auto;
            }}

            h1 {{
                color: #172554;
            }}

            a {{
                display: inline-block;
                margin-top: 20px;
                padding: 12px 20px;
                background: #2563eb;
                color: white;
                text-decoration: none;
                border-radius: 8px;
            }}
        </style>
    </head>

    <body>

        <div class="result">

            <h1>{result}</h1>

            <h2>Fake Probability: {fake_probability:.2f}%</h2>

            <p>
                This prediction is generated using a Machine Learning model.
                Please verify job postings using official company sources.
            </p>

            <a href="/">Check Another Job</a>

        </div>

    </body>
    </html>
    """
if __name__ == "__main__":
    app.run(debug=True)