# 🎓 GPA Predictor - Django App

Ứng dụng Django dự đoán GPA của học sinh từ 12 đặc trưng (tuổi, giới tính,
thời gian học mỗi tuần, số buổi vắng, hỗ trợ gia đình, hoạt động ngoại khóa...)
bằng model Random Forest.

## Cài đặt & chạy

```bash
pip install -r requirements.txt
cd btbaocao
python manage.py migrate
python manage.py runserver
```

Mở trình duyệt: http://127.0.0.1:8000

## Train lại model (tùy chọn)

Model đã được train sẵn và lưu ở `btbaocao/predictor/ml/model.pkl`
(gồm `model`, `scaler` và danh sách `features`).

Muốn train lại thì nạp dữ liệu vào DB trước, rồi train:

```bash
cd btbaocao
python manage.py import_csv predictor/data/Students_performance_data.csv
python manage.py train_model
```

Thêm `--plots` nếu muốn xem biểu đồ phân tích dữ liệu trước khi train:

```bash
python manage.py train_model --plots
```

Kết quả train (RMSE, R²) được lưu vào DB và xem tại
http://127.0.0.1:8000/training-result/

## Phân tích dữ liệu

Script độc lập vẽ các biểu đồ khám phá dữ liệu:

```bash
cd btbaocao
python analysis.py
```

## Cấu trúc

```
.
├── README.md
└── btbaocao/
    ├── manage.py
    ├── analysis.py
    ├── requirements.txt
    ├── gpa_project/
    │   ├── settings.py
    │   ├── urls.py
    │   └── wsgi.py
    └── predictor/
        ├── views.py
        ├── urls.py
        ├── models.py
        ├── apps.py
        ├── management/commands/
        │   ├── import_csv.py
        │   └── train_model.py
        ├── templates/predictor/
        │   ├── index.html
        │   └── training_result.html
        ├── data/
        │   └── Students_performance_data.csv
        └── ml/
            └── model.pkl
```
