from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)

model = joblib.load('model.pkl')
df = pd.read_csv('Student_Performance_Dataset.csv')

CLASS_AVG_FINAL = round(float(df['Final_Percentage'].mean()), 2)
CLASS_AVG_STUDY = round(float(df['Study_Hours_Per_Day'].mean()), 2)
CLASS_AVG_ATTENDANCE = round(float(df['Attendance_Percentage'].mean()), 2)
CLASS_AVG_PREV = round(float(df['Previous_Year_Score'].mean()), 2)

FEATURE_COLS = [
    'Gender',
    'Parental_Education',
    'Internet_Access',
    'Extracurricular_Activities',
    'Age',
    'Class',
    'Study_Hours_Per_Day',
    'Attendance_Percentage',
    'Previous_Year_Score'
]

def classify_performance(score):
    pass_fail = "Pass" if score >= 50.0 else "Fail"
    if score >= 81.0:
        level = "Excellent"
    elif score >= 66.0:
        level = "Good"
    elif score >= 50.0:
        level = "Average"
    else:
        level = "Poor"
    return level, pass_fail

def compute_impact_and_tip(study_hours, attendance, prev_score, internet, extra, parent_edu):
    # Relative point impact compared to class baseline
    prev_impact = round((prev_score - CLASS_AVG_PREV) * 0.42, 1)
    att_impact = round((attendance - CLASS_AVG_ATTENDANCE) * 0.25, 1)
    study_impact = round((study_hours - CLASS_AVG_STUDY) * 2.4, 1)

    edu_bonus = {'High School': 0.0, 'Graduate': 2.0, 'Postgraduate': 3.5, 'Other': 1.0}.get(parent_edu, 1.0)
    env_impact = round(
        (2.0 if internet == 'Yes' else 0.0)
        + (1.5 if extra == 'Yes' else 0.0)
        + edu_bonus - 3.5,
        1
    )

    if attendance < 75:
        gap = 85 - attendance
        gain = round(gap * 0.25, 1)
        tip = f"Boosting attendance from {attendance}% to 85% can add ~+{gain}% to your final score."
    elif study_hours < 5.0:
        target_h = min(8.0, round(study_hours + 2.0, 1))
        gain = round((target_h - study_hours) * 2.4, 1)
        tip = f"Increasing daily study from {study_hours}h to {target_h}h can raise your score by ~+{gain}%."
    elif prev_score < 65:
        tip = "Focus on foundational revision and weekly mock tests to bridge previous-year gaps."
    else:
        tip = "Strong academic habits! Maintain consistency and aim for 85%+ with timed practice papers."

    return {
        'Previous Score': prev_impact,
        'Attendance': att_impact,
        'Study Hours': study_impact,
        'Support & Activities': env_impact,
    }, tip

@app.route('/predict', methods=['POST'])
def predict_api():
    try:
        data = request.get_json(force=True)

        key_map = {
            'study_hours': 'Study_Hours_Per_Day',
            'attendance': 'Attendance_Percentage',
            'previous_score': 'Previous_Year_Score',
            'age': 'Age',
            'class': 'Class',
            'gender': 'Gender',
            'parental_education': 'Parental_Education',
            'internet_access': 'Internet_Access',
            'extracurriculars': 'Extracurricular_Activities',
        }
        for src, dst in key_map.items():
            if src in data and dst not in data:
                data[dst] = data[src]

        study_hours = float(data['Study_Hours_Per_Day'])
        attendance = int(round(float(data['Attendance_Percentage'])))
        prev_score = int(round(float(data['Previous_Year_Score'])))
        internet = str(data['Internet_Access'])
        extra = str(data['Extracurricular_Activities'])
        parent_edu = str(data['Parental_Education'])

        input_data = pd.DataFrame([{
            'Age': int(data['Age']),
            'Gender': str(data['Gender']),
            'Class': int(data['Class']),
            'Study_Hours_Per_Day': study_hours,
            'Attendance_Percentage': attendance,
            'Parental_Education': parent_edu,
            'Internet_Access': internet,
            'Extracurricular_Activities': extra,
            'Previous_Year_Score': prev_score
        }])[FEATURE_COLS]

        pred_value = model.predict(input_data)[0]
        prediction = round(float(pred_value), 2)
        level, pass_fail = classify_performance(prediction)
        percentile = round(float((df['Final_Percentage'] < prediction).mean() * 100), 1)
        contributions, recommendation = compute_impact_and_tip(
            study_hours, attendance, prev_score, internet, extra, parent_edu
        )

        return jsonify({
            'status': 'success',
            'predicted_score': prediction,
            'category': f"{level} ({pass_fail})",
            'percentile': percentile,
            'class_avg': CLASS_AVG_FINAL,
            'contributions': contributions,
            'recommendation': recommendation,
            'Final_Percentage': prediction,
            'Performance_Level': level,
            'Pass_Fail': pass_fail,
            'Percentile': percentile,
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)