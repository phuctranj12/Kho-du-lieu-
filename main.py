# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from reportlab.lib.pagesizes import A4
# from reportlab.pdfgen import canvas
#
# # ======== 1️⃣ Đọc dữ liệu và nhân bản để có nhiều dòng ========
# # data = pd.read_csv("data/student-mat.csv")
# data = pd.read_csv("data/student_100k.csv")
#
# # Nhân bản dữ liệu 10 lần để tạo dữ liệu lớn (1000 -> 10,000 dòng)
# data = pd.concat([data]*1000, ignore_index=True)
# data.reset_index(drop=True, inplace=True)
#
# print("📘 5 dòng đầu tiên:")
# print(data.head())
# print("\n📈 Thống kê mô tả:")
# print(data.describe())
#
# # ======== 2️⃣ Vẽ biểu đồ ========
# sns.set(style="whitegrid")
#
# # Phân phối điểm Toán
# plt.figure(figsize=(8, 5))
# sns.histplot(data["math score"], kde=True, color="skyblue")
# plt.title("Phân phối điểm Toán")
# plt.xlabel("Điểm Toán")
# plt.ylabel("Số lượng học sinh")
# plt.savefig("reports/plot1_math_distribution.png")
# plt.close()
#
# # Điểm trung bình theo giới tính
# plt.figure(figsize=(6, 4))
# sns.barplot(x="gender", y="math score", data=data, hue="gender", palette="pastel", estimator="mean", dodge=False)
# plt.title("Điểm Toán trung bình theo giới tính")
# plt.legend([], [], frameon=False)
# plt.savefig("reports/plot2_gender_avg.png")
# plt.close()
#
# # Ảnh hưởng của khóa luyện thi
# plt.figure(figsize=(6, 4))
# sns.boxplot(x="test preparation course", y="math score", data=data, hue="test preparation course", palette="Set2")
# plt.title("Ảnh hưởng của khóa luyện thi đến điểm Toán")
# plt.legend([], [], frameon=False)
# plt.savefig("reports/plot3_test_prep_effect.png")
# plt.close()
#
# # ======== 3️⃣ Tạo PDF báo cáo ========
# pdf_path = "reports/student_report.pdf"
# c = canvas.Canvas(pdf_path, pagesize=A4)
# width, height = A4
#
# c.setFont("Helvetica-Bold", 16)
# c.drawString(50, height - 50, "Báo cáo Phân tích Điểm Học Sinh")
#
# c.setFont("Helvetica", 12)
# c.drawString(50, height - 80, f"Tổng số bản ghi: {len(data)}")
# c.drawString(50, height - 100, f"Điểm Toán trung bình: {data['math score'].mean():.2f}")
# c.drawString(50, height - 120, f"Điểm Reading trung bình: {data['reading score'].mean():.2f}")
# c.drawString(50, height - 140, f"Điểm Writing trung bình: {data['writing score'].mean():.2f}")
#
# # Thêm hình ảnh biểu đồ
# c.drawImage("reports/plot1_math_distribution.png", 50, height - 400, width=500, height=200)
# c.drawImage("reports/plot2_gender_avg.png", 50, height - 620, width=250, height=150)
# c.drawImage("reports/plot3_test_prep_effect.png", 320, height - 620, width=250, height=150)
#
# c.save()
# print(f"✅ Báo cáo PDF đã được lưu tại {pdf_path}")
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# === Load data ===
df = pd.read_csv("data/student_100k.csv")

# === Làm sạch dữ liệu (CHẶN LỖI STRING/INT) ===
# Chuẩn hóa tên cột
df = df.rename(columns={
    "gender": "gender",
    "race/ethnicity": "race",
    "parental level of education": "education",
    "lunch": "lunch",
    "test preparation course": "prep",
    "math score": "math",
    "reading score": "reading",
    "writing score": "writing"
})

# Xử lý các cột điểm để tránh lỗi TypeError
score_cols = ["math", "reading", "writing"]

for col in score_cols:
    df[col] = df[col].astype(str).str.strip()                     # xoá khoảng trắng
    df[col] = pd.to_numeric(df[col], errors="coerce")             # ép về số, lỗi -> NaN

# Xoá các hàng NaN ở các cột điểm
df = df.dropna(subset=score_cols)

# Lọc điểm hợp lệ từ 0–100
for col in score_cols:
    df = df[(df[col] >= 0) & (df[col] <= 100)]

# === Mã hoá dữ liệu ===
encoders = {}
for col in ["gender", "race", "education", "lunch", "prep"]:
    df[col] = df[col].astype(str).str.strip()        # xoá lỗi kiểu dữ liệu text
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# === Train/Test split để tính Accuracy ===
X = df.drop(columns=["math"])
y = df["math"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === Train model ===
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# === Evaluation ===
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# === Streamlit UI ===
st.set_page_config(page_title="🎓 Dự đoán điểm Toán", page_icon="📊")

st.title("🎓 Dự đoán điểm Toán của sinh viên")
st.write("Điền thông tin để dự đoán điểm Toán:")

gender = st.selectbox("Giới tính", encoders["gender"].classes_)
race = st.selectbox("Chủng tộc", encoders["race"].classes_)
education = st.selectbox("Trình độ phụ huynh", encoders["education"].classes_)
lunch = st.selectbox("Bữa trưa", encoders["lunch"].classes_)
prep = st.selectbox("Ôn luyện", encoders["prep"].classes_)
reading = st.slider("Điểm Đọc", 0, 100, 70)
writing = st.slider("Điểm Viết", 0, 100, 70)

# === Predict ===
if st.button(" Dự đoán"):
    input_data = pd.DataFrame({
        "gender": [encoders["gender"].transform([gender])[0]],
        "race": [encoders["race"].transform([race])[0]],
        "education": [encoders["education"].transform([education])[0]],
        "lunch": [encoders["lunch"].transform([lunch])[0]],
        "prep": [encoders["prep"].transform([prep])[0]],
        "reading": [reading],
        "writing": [writing]
    })

    predicted_score = model.predict(input_data)[0]

    st.success(f" Điểm Toán dự đoán: **{predicted_score:.2f}**")

    if predicted_score >= 85:
        st.info(" Thành tích rất tốt!")
    elif predicted_score >= 70:
        st.warning(" Khá tốt — có thể cải thiện thêm!")
    else:
        st.error("⚠ Cần cố gắng hơn!")

# === Accuracy Section ===
st.subheader("📊 Đánh giá độ chính xác mô hình")
st.write(f"**MAE:** {mae:.2f}")
st.write(f"**RMSE:** {rmse:.2f}")
st.write(f"**R² Score:** {r2:.3f}")

# === Feature Importance Chart ===
st.subheader(" Tầm quan trọng của các thuộc tính")

feature_imp = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

fig, ax = plt.subplots()
ax.bar(feature_imp["Feature"], feature_imp["Importance"])
plt.xticks(rotation=45)
st.pyplot(fig)
st.subheader(" Quan hệ giữa điểm đọc/viết và điểm Toán")
fig2, ax2 = plt.subplots()
ax2.scatter(df["reading"], df["math"], label="Reading")
ax2.scatter(df["writing"], df["math"], label="Writing")
ax2.legend()
ax2.set_xlabel("Reading/Writing")
ax2.set_ylabel("Math")
st.pyplot(fig2)

st.caption("2025 - Trần Phúc | E-Student Predictor App")
