import pandas as pd
import random

data = []

for i in range(1000):

    hours_studied = random.randint(1, 10)
    attendance = random.randint(50, 100)
    previous_score = random.randint(40, 100)
    sleep_hours = random.randint(4, 9)
    extracurricular = random.randint(0, 1)

    final_score = (
        0.30 * previous_score +
        0.25 * attendance +
        3 * hours_studied +
        1.5 * sleep_hours +
        2 * extracurricular +
        random.randint(-5, 5)
    )

    final_score = round(min(100, max(35, final_score)), 2)

    data.append([
        hours_studied,
        attendance,
        previous_score,
        sleep_hours,
        extracurricular,
        final_score
    ])

df = pd.DataFrame(
    data,
    columns=[
        "Hours_Studied",
        "Attendance",
        "Previous_Score",
        "Sleep_Hours",
        "Extracurricular",
        "Final_Score"
    ]
)

df.to_csv("dataset/student_data.csv", index=False)

print("Dataset with 1000 rows generated successfully!")