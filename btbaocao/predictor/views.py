import os
import json

import joblib
import numpy as np
import pandas as pd
from django.http import HttpResponseRedirect
from django.shortcuts import render

from .models import TrainingResult

# Tên cột trong form HTML, theo đúng thứ tự feature lúc train model.
FORM_FIELDS = [
    'Age',
    'Gender',
    'Ethnicity',
    'ParentalEducation',
    'StudyTimeWeekly',
    'Absences',
    'Tutoring',
    'ParentalSupport',
    'Extracurricular',
    'Sports',
    'Music',
    'Volunteering',
]

# ── Load model một lần khi Django khởi động ─────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.join(BASE_DIR, "ml")
MODEL_PATH = os.path.join(ML_DIR, "model.pkl")

model = None
scaler = None
load_error = ""

if os.path.exists(MODEL_PATH):
    try:
        # train_model lưu bằng joblib: {'model': ..., 'scaler': ..., 'features': [...]}
        bundle = joblib.load(MODEL_PATH)
        if isinstance(bundle, dict):
            model = bundle.get("model")
            scaler = bundle.get("scaler")
        else:
            model = bundle
    except Exception as e:
        load_error = f"Không load được model: {e}"
else:
    load_error = "Chưa có model.pkl. Chạy: python manage.py train_model"

# ── Load dataset cho biểu đồ ────────────────────────────────────────────────
_csv_path = os.path.join(BASE_DIR, "data", "Students_performance_data.csv")
df = pd.read_csv(_csv_path)


def _get_chart_data():
    """Trả về (labels, values) cho biểu đồ GPA trung bình theo giờ học."""
    df_copy = df.copy()
    df_copy["StudyTimeGroup"] = df_copy["StudyTimeWeekly"].astype(int)
    avg_gpa = df_copy.groupby("StudyTimeGroup")["GPA"].mean()
    return list(avg_gpa.index), [round(v, 3) for v in avg_gpa.values]


def _label(pred):
    if pred >= 3.5:
        return "Xuất sắc 🔥"
    elif pred >= 3.0:
        return "Giỏi 🎉"
    elif pred >= 2.5:
        return "Khá 👍"
    elif pred >= 2.0:
        return "Trung bình 😐"
    else:
        return "Cần cải thiện ⚠️"


def home(request):
    study, gpa = _get_chart_data()
    return render(request, "predictor/index.html", {
        "features":   FORM_FIELDS,
        "study":      json.dumps(study),
        "gpa":        json.dumps(gpa),
        "prediction": "",
        "pred_value": "",
        "error":      load_error,
    })


def predict(request):
    if request.method != "POST":
        return HttpResponseRedirect("/")

    prediction_msg = ""
    pred_value = ""
    error = ""

    try:
        if model is None:
            raise RuntimeError(load_error or "Model chưa sẵn sàng.")

        missing = [f for f in FORM_FIELDS if not request.POST.get(f, "").strip()]
        if missing:
            raise ValueError("Thiếu dữ liệu ở các trường: " + ", ".join(missing))

        input_data = [float(request.POST[f]) for f in FORM_FIELDS]

        X = np.array([input_data], dtype=float)
        if scaler is not None:
            # Model được train trên dữ liệu đã scale nên input cũng phải scale.
            X = scaler.transform(X)

        pred = float(model.predict(X)[0])
        pred = max(0.0, min(4.0, pred))   # clamp về khoảng [0, 4]

        pred_value = f"{pred:.2f}"
        prediction_msg = f"GPA dự đoán: {pred_value} — {_label(pred)}"
    except Exception as e:
        error = f"Lỗi khi dự đoán: {e}"

    study, gpa = _get_chart_data()
    return render(request, "predictor/index.html", {
        "features":   FORM_FIELDS,
        "study":      json.dumps(study),
        "gpa":        json.dumps(gpa),
        "prediction": prediction_msg,
        "pred_value": pred_value,
        "error":      error,
        # Giữ lại giá trị người dùng vừa nhập
        "posted":     {f: request.POST.get(f, "") for f in FORM_FIELDS},
    })


def training_result(request):
    result = TrainingResult.objects.last()
    return render(
        request,
        'predictor/training_result.html',
        {
            'result': result
        }
    )
