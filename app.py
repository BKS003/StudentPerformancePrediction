from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load model
model = joblib.load("models/student_model.pkl")

# Feature names
features = [
    "Hours Studied",
    "Attendance",
    "Previous Score",
    "Sleep Hours",
    "Extracurricular Activities"
]

# Feature importance
importances = model.feature_importances_

feature_data = []

for name, value in zip(features, importances):
    feature_data.append({
        "name": name,
        "value": round(value * 100, 2)
    })

feature_data = sorted(
    feature_data,
    key=lambda x: x["value"],
    reverse=True
)


@app.route("/")
def home():
    return render_template(
        "index.html",
        feature_data=feature_data
    )


@app.route("/predict", methods=["POST"])
def predict():

    hours_studied = float(request.form["hours"])
    attendance = float(request.form["attendance"])
    previous_score = float(request.form["previous_score"])
    sleep_hours = float(request.form["sleep_hours"])
    extracurricular = int(request.form["extracurricular"])

    prediction = model.predict([[
        hours_studied,
        attendance,
        previous_score,
        sleep_hours,
        extracurricular
    ]])

    result = round(prediction[0], 2)

    # Grade
    if result >= 90:
        grade = "A+"
        recommendation = """
        Outstanding performance! Maintain your current study habits,
        continue getting sufficient sleep, and keep participating in
        extracurricular activities.
        """

    elif result >= 80:
        grade = "A"
        recommendation = """
        Very good performance. Increasing study hours slightly and
        maintaining consistent attendance can help you achieve an A+.
        """

    elif result >= 70:
        grade = "B"
        recommendation = """
        Good performance. Focus on improving attendance and revising
        previous concepts regularly to score higher.
        """

    elif result >= 60:
        grade = "C"
        recommendation = """
        Average performance. Increase study hours, maintain at least
        85% attendance, and ensure 7-8 hours of sleep daily.
        """

    else:
        grade = "D"
        recommendation = """
        Significant improvement is needed. Create a study schedule,
        avoid skipping classes, and seek help on difficult topics.
        """

    return render_template(
        "index.html",
        prediction=result,
        grade=grade,
        recommendation=recommendation,
        feature_data=feature_data
    )


if __name__ == "__main__":
    app.run(debug=True)