from flask import Flask, render_template, request, redirect
import pandas as pd
import joblib
import sqlite3
from datetime import datetime

app = Flask(__name__)

# =========================================
# LOAD MACHINE LEARNING MODEL
# =========================================

model = joblib.load("model/scholarship_model.pkl")


# =========================================
# DATABASE INITIALIZATION
# =========================================

def init_db():

    conn = sqlite3.connect("scholarship.db")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_name TEXT,
            student_id TEXT,
            income REAL,
            cgpa REAL,
            attendance REAL,
            previous_marks REAL,
            family_members INTEGER,
            backlogs INTEGER,
            category TEXT,
            result TEXT,
            probability REAL,
            date TEXT
        )
    """)

    conn.commit()
    conn.close()


# =========================================
# HOME / SCHOLARSHIP FORM
# =========================================

@app.route("/")
def home():

    return render_template("index.html")


# =========================================
# PREDICTION
# =========================================

@app.route("/predict", methods=["POST"])
def predict():

    # Student details

    student_name = request.form["student_name"]

    student_id = request.form["student_id"]

    income = float(request.form["income"])

    cgpa = float(request.form["cgpa"])

    attendance = float(request.form["attendance"])

    previous_marks = float(
        request.form["previous_marks"]
    )

    family_members = int(
        request.form["family_members"]
    )

    backlogs = int(
        request.form["backlogs"]
    )

    category = request.form["category"]


    # =========================================
    # CREATE DATA FOR ML MODEL
    # =========================================

    student = pd.DataFrame([{

        "income": income,

        "cgpa": cgpa,

        "attendance": attendance,

        "previous_marks": previous_marks,

        "family_members": family_members,

        "backlogs": backlogs,

        "category": category

    }])


    # =========================================
    # REASONS
    # =========================================

    reasons = []


    if cgpa >= 8:

        reasons.append(
            "Good CGPA"
        )


    if attendance >= 80:

        reasons.append(
            "Good attendance"
        )


    if previous_marks >= 75:

        reasons.append(
            "Good previous academic performance"
        )


    if income <= 300000:

        reasons.append(
            "Family income is within the preferred range"
        )


    if backlogs == 0:

        reasons.append(
            "No backlogs"
        )


    # =========================================
    # MACHINE LEARNING PREDICTION
    # =========================================

    prediction = model.predict(student)[0]


    probability = model.predict_proba(student)[0][1]

    probability = round(
        probability * 100,
        2
    )


    # =========================================
    # RESULT
    # =========================================

    if prediction == 1:

        result = "Eligible"

    else:

        result = "Not Eligible"


    # =========================================
    # SAVE APPLICATION TO DATABASE
    # =========================================

    conn = sqlite3.connect(
        "scholarship.db"
    )


    conn.execute("""
        INSERT INTO applications
        (
            student_name,
            student_id,
            income,
            cgpa,
            attendance,
            previous_marks,
            family_members,
            backlogs,
            category,
            result,
            probability,
            date
        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (

        student_name,

        student_id,

        income,

        cgpa,

        attendance,

        previous_marks,

        family_members,

        backlogs,

        category,

        result,

        probability,

        datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    ))


    conn.commit()

    conn.close()


    # =========================================
    # SHOW RESULT
    # =========================================

    return render_template(

        "result.html",

        result=result,

        probability=probability,

        student_name=student_name,

        student_id=student_id,

        reasons=reasons

    )


# =========================================
# ADMIN DASHBOARD
# =========================================

@app.route("/dashboard")
def dashboard():

    conn = sqlite3.connect(
        "scholarship.db"
    )

    conn.row_factory = sqlite3.Row


    applications = conn.execute("""
        SELECT *
        FROM applications
        ORDER BY id DESC
    """).fetchall()


    conn.close()


    return render_template(
        "dashboard.html",
        applications=applications
    )


# =========================================
# DELETE APPLICATION
# =========================================

@app.route(
    "/delete/<int:application_id>",
    methods=["POST"]
)
def delete_application(application_id):

    conn = sqlite3.connect(
        "scholarship.db"
    )


    conn.execute(
        """
        DELETE FROM applications
        WHERE id = ?
        """,
        (application_id,)
    )


    conn.commit()

    conn.close()


    # Return to dashboard

    return redirect("/dashboard")


# =========================================
# START APPLICATION
# =========================================

if __name__ == "__main__":

    init_db()

    print(
        "Starting Smart Scholarship System..."
    )

    app.run(
        debug=True
    )