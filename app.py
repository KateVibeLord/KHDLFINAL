import os
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Hệ thống Dự báo Nguy cơ Đột quỵ",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for clean clinical UI
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .triage-banner {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .triage-low {
        background-color: #ecfdf5;
        border-color: #10b981;
        color: #065f46;
    }
    .triage-med {
        background-color: #fffbeb;
        border-color: #f59e0b;
        color: #92400e;
    }
    .triage-high {
        background-color: #fef2f2;
        border-color: #ef4444;
        color: #991b1b;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.84rem;
        color: #6b7280;
        margin-bottom: 0.25rem;
        font-weight: 500;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #111827;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #4b5563;
        margin-top: 0.3rem;
    }
    .rec-item {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #3b82f6;
        padding: 0.6rem 0.9rem;
        border-radius: 8px;
        margin-bottom: 0.45rem;
        font-size: 0.92rem;
        color: #1e293b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "healthcare-dataset-stroke-data.csv")
CACHE_PATH = os.path.join(os.path.dirname(__file__), ".stroke_artifacts_cache.pkl")


@st.cache_resource(show_spinner="Đang khởi tạo dữ liệu & huấn luyện mô hình từ dataset...")
def load_pipeline_artifacts():
    """Tái hiện chính xác pipeline tiền xử lý, mô hình và đánh giá từ notebook."""
    data_mtime = os.path.getmtime(DATA_PATH)
    cache_key = (sklearn.__version__, data_mtime)

    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "rb") as f:
                cached = pickle.load(f)
            if cached.get("_cache_key") == cache_key:
                return cached["artifacts"]
        except Exception:
            pass

    df_raw = pd.read_csv(DATA_PATH)

    # 1. Clean dataset cho EDA & K-Means (Cells 9, 11, 42)
    df_clean = df_raw.drop(columns=["id"]).copy()
    df_clean = df_clean[df_clean["gender"] != "Other"].reset_index(drop=True)
    df_clean["age_bin_tmp"] = pd.cut(
        df_clean["age"],
        bins=[-1, 18, 40, 60, 120],
        labels=["<=18", "19-40", "41-60", ">60"],
    )
    df_clean["bmi"] = df_clean["bmi"].fillna(
        df_clean.groupby(["gender", "age_bin_tmp"], observed=True)["bmi"].transform("median")
    )
    df_clean = df_clean.drop(columns=["age_bin_tmp"])

    cluster_scaler = StandardScaler()
    X_cluster = cluster_scaler.fit_transform(df_clean[["age", "avg_glucose_level", "bmi"]])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df_clean["cluster"] = kmeans.fit_predict(X_cluster)

    cluster_summary = (
        df_clean.groupby("cluster")
        .agg(
            so_benh_nhan=("stroke", "count"),
            tuoi_tb=("age", "mean"),
            duong_huyet_tb=("avg_glucose_level", "mean"),
            bmi_tb=("bmi", "mean"),
            ty_le_dot_quy_pct=("stroke", lambda x: x.mean() * 100),
        )
        .round(2)
    )

    # 2. Pipeline 7 cột thuần y khoa & lối sống (Cells 44, 46, 48)
    clinical_cols = [
        "gender",
        "age",
        "hypertension",
        "heart_disease",
        "avg_glucose_level",
        "bmi",
        "smoking_status",
    ]
    df_7 = df_raw[clinical_cols + ["stroke"]].copy()
    df_7 = df_7[df_7["gender"] != "Other"].reset_index(drop=True)

    df_7["risk_factor_count"] = df_7["hypertension"] + df_7["heart_disease"]
    df_7["diabetes_flag"] = (df_7["avg_glucose_level"] >= 126).astype(int)
    df_7["age_x_glucose"] = df_7["age"] * df_7["avg_glucose_level"]

    X_7 = pd.get_dummies(
        df_7.drop(columns=["stroke"]),
        columns=["gender", "smoking_status"],
        drop_first=True,
        dtype=int,
    )
    y_7 = df_7["stroke"]

    X7_train, X7_test, y7_train, y7_test = train_test_split(
        X_7, y_7, test_size=0.30, stratify=y_7, random_state=42
    )

    bmi7_med = X7_train["bmi"].median()
    X7_train = X7_train.copy()
    X7_test = X7_test.copy()
    X7_train["bmi"] = X7_train["bmi"].fillna(bmi7_med)
    X7_test["bmi"] = X7_test["bmi"].fillna(bmi7_med)

    X7_train["obese_flag"] = (X7_train["bmi"] >= 30).astype(int)
    X7_test["obese_flag"] = (X7_test["bmi"] >= 30).astype(int)

    scale7_cols = ["age", "avg_glucose_level", "bmi", "risk_factor_count", "age_x_glucose"]
    scaler_7 = StandardScaler()
    X7_train_sc = X7_train.copy()
    X7_test_sc = X7_test.copy()
    X7_train_sc[scale7_cols] = scaler_7.fit_transform(X7_train[scale7_cols])
    X7_test_sc[scale7_cols] = scaler_7.transform(X7_test[scale7_cols])

    # Mô hình A: Calibrated Risk Probability (Logistic Regression)
    lr_prob = LogisticRegression(max_iter=1000, random_state=42)
    lr_prob.fit(X7_train_sc, y7_train)
    prob_real = lr_prob.predict_proba(X7_test_sc)[:, 1]

    lr_metrics = {
        "roc_auc": roc_auc_score(y7_test, prob_real),
        "pr_auc": average_precision_score(y7_test, prob_real),
        "brier": brier_score_loss(y7_test, prob_real),
        "mean_pred_pct": prob_real.mean() * 100,
        "mean_true_pct": y7_test.mean() * 100,
    }

    prob_buckets = pd.cut(
        prob_real,
        bins=[0, 0.02, 0.05, 0.15, 1.0],
        labels=["< 2%", "2% - 5%", "5% - 15%", ">= 15%"],
    )
    cal_table = (
        pd.DataFrame({"Khoang_xac_suat_du_bao": prob_buckets, "stroke": y7_test.values})
        .groupby("Khoang_xac_suat_du_bao", observed=True)["stroke"]
        .agg(
            so_benh_nhan="count",
            so_ca_dot_quy="sum",
            ty_le_thuc_te_pct=lambda x: round(x.mean() * 100, 2),
        )
    )

    # Mô hình B: Triage 3 cấp (Random Forest balanced)
    rf_triage = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
    )
    rf_triage.fit(X7_train_sc, y7_train)
    prob_triage = rf_triage.predict_proba(X7_test_sc)[:, 1]

    th_records = []
    for t in np.arange(0.15, 0.85, 0.05):
        yp = (prob_triage >= t).astype(int)
        th_records.append(
            {
                "threshold": round(t, 2),
                "precision": precision_score(y7_test, yp, zero_division=0),
                "recall": recall_score(y7_test, yp, zero_division=0),
                "f2": fbeta_score(y7_test, yp, beta=2, zero_division=0),
            }
        )
    th_df_7 = pd.DataFrame(th_records)
    best_f2_7 = th_df_7.loc[th_df_7["f2"].idxmax()]

    tiers_7 = pd.cut(
        prob_triage,
        bins=[-0.01, 0.30, 0.60, 1.01],
        labels=["Thấp (<0.30)", "Trung bình (0.30-0.60)", "Cao (>=0.60)"],
    )
    triage_tbl_7 = (
        pd.DataFrame({"Tang_Triage": tiers_7, "stroke": y7_test.values})
        .groupby("Tang_Triage", observed=True)["stroke"]
        .agg(
            so_benh_nhan="count",
            so_ca_dot_quy="sum",
            ty_le_thuc_te_pct=lambda x: round(x.mean() * 100, 2),
        )
    )
    triage_tbl_7["ty_trong_benh_nhan_pct"] = (
        triage_tbl_7["so_benh_nhan"] / len(y7_test) * 100
    ).round(1)
    triage_tbl_7["bat_duoc_ca_dot_quy_pct"] = (
        triage_tbl_7["so_ca_dot_quy"] / y7_test.sum() * 100
    ).round(1)

    # Cosine k-NN (k=25) trên tập Train
    knn_cols = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease"]
    knn_scaler = StandardScaler()
    X7_train_knn = knn_scaler.fit_transform(X7_train[knn_cols])
    knn_sim = NearestNeighbors(n_neighbors=25, metric="cosine")
    knn_sim.fit(X7_train_knn)

    # Bảng so sánh ML đầy đủ & Best RF (Cells 33, 35, 37, 39)
    df_ml = df_raw.drop(columns=["id"]).copy()
    df_ml = df_ml[df_ml["gender"] != "Other"].reset_index(drop=True)
    df_ml["risk_factor_count"] = df_ml["hypertension"] + df_ml["heart_disease"]
    X_raw_ml = df_ml.drop(columns=["stroke"])
    y_ml = df_ml["stroke"]
    cat_cols_ml = ["gender", "ever_married", "work_type", "residence_type", "smoking_status"]
    X_encoded = pd.get_dummies(X_raw_ml, columns=cat_cols_ml, drop_first=True, dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y_ml, test_size=0.30, stratify=y_ml, random_state=42
    )
    train_bmi_median = X_train["bmi"].median()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train["bmi"] = X_train["bmi"].fillna(train_bmi_median)
    X_test["bmi"] = X_test["bmi"].fillna(train_bmi_median)
    scale_cols = ["age", "avg_glucose_level", "bmi", "risk_factor_count"]
    scaler_full = StandardScaler()
    X_train[scale_cols] = scaler_full.fit_transform(X_train[scale_cols])
    X_test[scale_cols] = scaler_full.transform(X_test[scale_cols])

    models = {
        "Naive Bayes (GaussianNB)": GaussianNB(),
        "Decision Tree (balanced)": DecisionTreeClassifier(
            max_depth=5, class_weight="balanced", random_state=42
        ),
        "SVM - RBF (balanced)": SVC(
            kernel="rbf", C=1.0, class_weight="balanced", probability=True, random_state=42
        ),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=150, max_depth=8, class_weight="balanced", random_state=42
        ),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, random_state=42
        ),
    }

    ml_results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        yp = model.predict(X_test)
        yprob = model.predict_proba(X_test)[:, 1]
        ml_results.append(
            {
                "Mô hình": name,
                "Accuracy": accuracy_score(y_test, yp),
                "Precision (Lớp 1)": precision_score(y_test, yp, zero_division=0),
                "Recall (Lớp 1)": recall_score(y_test, yp, zero_division=0),
                "F1-score (Lớp 1)": f1_score(y_test, yp, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, yprob),
            }
        )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_rf = GridSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=42),
        param_grid={"n_estimators": [100, 200], "max_depth": [4, 6, 8], "min_samples_leaf": [2, 5]},
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
    )
    grid_rf.fit(X_train, y_train)
    best_rf = grid_rf.best_estimator_
    yp_best = best_rf.predict(X_test)
    yprob_best = best_rf.predict_proba(X_test)[:, 1]

    ml_results.append(
        {
            "Mô hình": "Random Forest (GridSearchCV - Tối ưu)",
            "Accuracy": accuracy_score(y_test, yp_best),
            "Precision (Lớp 1)": precision_score(y_test, yp_best, zero_division=0),
            "Recall (Lớp 1)": recall_score(y_test, yp_best, zero_division=0),
            "F1-score (Lớp 1)": f1_score(y_test, yp_best, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, yprob_best),
        }
    )

    results_df = (
        pd.DataFrame(ml_results)
        .sort_values("ROC-AUC", ascending=False)
        .reset_index(drop=True)
    )
    feat_importances = (
        pd.Series(best_rf.feature_importances_, index=X_train.columns)
        .sort_values(ascending=True)
        .tail(10)
    )

    # Bảng tham chiếu hồ sơ Train cho k-NN (giữ giá trị gốc trước khi scale)
    train_ref_df = df_7.loc[X7_train.index, clinical_cols + ["stroke"]].copy()
    train_ref_df["bmi"] = X7_train["bmi"].values

    artifacts = {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "cluster_scaler": cluster_scaler,
        "kmeans": kmeans,
        "cluster_summary": cluster_summary,
        "feature_cols_7": list(X7_train_sc.columns),
        "scale7_cols": scale7_cols,
        "scaler_7": scaler_7,
        "lr_prob": lr_prob,
        "lr_metrics": lr_metrics,
        "cal_table": cal_table,
        "rf_triage": rf_triage,
        "rf_triage_auc": roc_auc_score(y7_test, prob_triage),
        "best_f2_7": best_f2_7,
        "triage_tbl_7": triage_tbl_7,
        "knn_scaler": knn_scaler,
        "knn_sim": knn_sim,
        "y7_train": y7_train,
        "train_ref_df": train_ref_df,
        "results_df": results_df,
        "best_rf_params": grid_rf.best_params_,
        "feat_importances": feat_importances,
        "baseline_stroke_pct": y7_train.mean() * 100,
    }
    try:
        with open(CACHE_PATH, "wb") as f:
            pickle.dump({"_cache_key": cache_key, "artifacts": artifacts}, f)
    except Exception:
        pass
    return artifacts


def build_feature_row(
    art, gender, age, hypertension, heart_disease, avg_glucose_level, bmi, smoking_status
):
    row = {col: 0 for col in art["feature_cols_7"]}
    row["age"] = age
    row["hypertension"] = int(hypertension)
    row["heart_disease"] = int(heart_disease)
    row["avg_glucose_level"] = avg_glucose_level
    row["bmi"] = bmi
    row["risk_factor_count"] = int(hypertension) + int(heart_disease)
    row["diabetes_flag"] = int(avg_glucose_level >= 126)
    row["age_x_glucose"] = age * avg_glucose_level
    row["obese_flag"] = int(bmi >= 30)
    if gender == "Male" and "gender_Male" in row:
        row["gender_Male"] = 1
    smoke_col = f"smoking_status_{smoking_status}"
    if smoke_col in row:
        row[smoke_col] = 1
    df_row = pd.DataFrame([row])[art["feature_cols_7"]]
    df_row[art["scale7_cols"]] = art["scaler_7"].transform(df_row[art["scale7_cols"]])
    return df_row


def predict_patient(
    art, gender, age, hypertension, heart_disease, avg_glucose_level, bmi, smoking_status
):
    x_row = build_feature_row(
        art, gender, age, hypertension, heart_disease, avg_glucose_level, bmi, smoking_status
    )
    risk_pct = float(art["lr_prob"].predict_proba(x_row)[0, 1] * 100)
    triage_score = float(art["rf_triage"].predict_proba(x_row)[0, 1])

    if triage_score >= 0.60:
        tier_code = "high"
        tier_title = "NGUY CƠ CAO — Khám chuyên khoa sớm"
        tier_desc = "Điểm sàng lọc ≥ 0.60. Bệnh nhân thuộc nhóm ưu tiên khám chuyên khoa Thần kinh / Tim mạch sớm."
    elif triage_score >= 0.30:
        tier_code = "med"
        tier_title = "NGUY CƠ TRUNG BÌNH — Theo dõi định kỳ 3 tháng"
        tier_desc = "Điểm sàng lọc từ 0.30 đến < 0.60. Cần theo dõi chỉ số sinh học và điều chỉnh lối sống."
    else:
        tier_code = "low"
        tier_title = "NGUY CƠ THẤP — Duy trì lối sống lành mạnh"
        tier_desc = "Điểm sàng lọc < 0.30. Tiếp tục duy trì chế độ ăn uống, vận động và kiểm tra sức khỏe định kỳ."

    # 25 hồ sơ tương đồng nhất (Cosine k-NN)
    x_knn = art["knn_scaler"].transform(
        pd.DataFrame(
            [
                {
                    "age": age,
                    "avg_glucose_level": avg_glucose_level,
                    "bmi": bmi,
                    "hypertension": int(hypertension),
                    "heart_disease": int(heart_disease),
                }
            ]
        )
    )
    distances, idx = art["knn_sim"].kneighbors(x_knn)
    neighbors_df = art["train_ref_df"].iloc[idx[0]].copy()
    neighbors_df.insert(0, "Độ tương đồng", (1 - distances[0]).round(3))
    neighbor_stroke_pct = float(art["y7_train"].iloc[idx[0]].mean() * 100)

    # Cụm K-Means
    x_cl = art["cluster_scaler"].transform(
        pd.DataFrame([{"age": age, "avg_glucose_level": avg_glucose_level, "bmi": bmi}])
    )
    cluster_id = int(art["kmeans"].predict(x_cl)[0])

    # Khuyến nghị can thiệp theo ngưỡng lâm sàng
    recs = []
    if avg_glucose_level >= 126:
        recs.append("Khám Nội tiết & Kiểm soát đường huyết (Glucose ≥ 126 mg/dL — ngưỡng tiểu đường).")
    elif avg_glucose_level >= 100:
        recs.append("Tầm soát tiền tiểu đường & tiết chế tinh bột/đường (Glucose 100–125 mg/dL).")
    if hypertension == 1 or heart_disease == 1:
        recs.append("Theo dõi Tim mạch & Huyết áp định kỳ, tuân thủ phác đồ điều trị bệnh nền.")
    if bmi >= 30:
        recs.append("Can thiệp Dinh dưỡng & Giảm cân khoa học (BMI ≥ 30 — ngưỡng béo phì WHO).")
    if smoking_status in ["smokes", "formerly smoked"]:
        recs.append("Hỗ trợ Cai thuốc lá hoàn toàn & Kiểm tra sức khỏe hô hấp – mạch máu.")
    if age >= 60:
        recs.append("Tầm soát nguy cơ đột quỵ định kỳ do yếu tố tuổi cao (≥ 60 tuổi).")
    if not recs:
        recs.append("Duy trì chế độ ăn lành mạnh, vận động tối thiểu 150 phút/tuần và khám tổng quát định kỳ.")

    return {
        "risk_pct": risk_pct,
        "triage_score": triage_score,
        "tier_code": tier_code,
        "tier_title": tier_title,
        "tier_desc": tier_desc,
        "neighbor_stroke_pct": neighbor_stroke_pct,
        "neighbors_df": neighbors_df,
        "cluster_id": cluster_id,
        "recs": recs,
    }


def render_gauge_svg(risk_pct: float, triage_score: float, tier_code: str) -> str:
    """Tạo đồng hồ đo bán nguyệt SVG trực quan cho % rủi ro và điểm Triage."""
    capped = min(max(risk_pct, 0.0), 50.0)
    angle = -90 + (capped / 50.0) * 180
    color = {"low": "#10b981", "med": "#f59e0b", "high": "#ef4444"}[tier_code]
    return f"""
    <div style="text-align:center; padding: 0.4rem 0;">
      <svg viewBox="0 0 220 130" width="240" height="142">
        <path d="M 20 110 A 90 90 0 0 1 200 110" fill="none" stroke="#e5e7eb" stroke-width="18" stroke-linecap="round"/>
        <path d="M 20 110 A 90 90 0 0 1 74 28" fill="none" stroke="#10b981" stroke-width="18" stroke-linecap="round" opacity="0.35"/>
        <path d="M 78 26 A 90 90 0 0 1 142 26" fill="none" stroke="#f59e0b" stroke-width="18" opacity="0.35"/>
        <path d="M 146 28 A 90 90 0 0 1 200 110" fill="none" stroke="#ef4444" stroke-width="18" stroke-linecap="round" opacity="0.35"/>
        <g transform="translate(110, 110) rotate({angle:.1f})">
          <line x1="0" y1="0" x2="0" y2="-74" stroke="{color}" stroke-width="4" stroke-linecap="round"/>
          <circle cx="0" cy="0" r="7" fill="{color}"/>
        </g>
        <text x="110" y="90" text-anchor="middle" font-size="22" font-weight="700" fill="#111827">{risk_pct:.2f}%</text>
        <text x="110" y="108" text-anchor="middle" font-size="11" fill="#6b7280">Triage Score: {triage_score:.2f}</text>
        <text x="20" y="126" text-anchor="middle" font-size="10" fill="#6b7280">0%</text>
        <text x="200" y="126" text-anchor="middle" font-size="10" fill="#6b7280">50%+</text>
      </svg>
    </div>
    """


# ---------------------------------------------------------------------------
# Load models & data
# ---------------------------------------------------------------------------
if not os.path.exists(DATA_PATH):
    st.error(f"Không tìm thấy file dữ liệu `{DATA_PATH}`.")
    st.stop()

art = load_pipeline_artifacts()

# ---------------------------------------------------------------------------
# Sidebar: Demo Presets & Project Info
# ---------------------------------------------------------------------------
PRESETS = {
    "Tùy chỉnh (nhập tay)": None,
    "🔴 Mẫu Nguy cơ Cao (Demo 1 trong Notebook)": {
        "gender": "Male",
        "age": 72,
        "hypertension": True,
        "heart_disease": True,
        "avg_glucose_level": 210.0,
        "bmi": 31.0,
        "smoking_status": "smokes",
    },
    "🟡 Mẫu Nguy cơ Trung bình": {
        "gender": "Female",
        "age": 60,
        "hypertension": True,
        "heart_disease": False,
        "avg_glucose_level": 135.0,
        "bmi": 28.5,
        "smoking_status": "formerly smoked",
    },
    "🟢 Mẫu Nguy cơ Thấp (Demo 2 trong Notebook)": {
        "gender": "Female",
        "age": 32,
        "hypertension": False,
        "heart_disease": False,
        "avg_glucose_level": 88.0,
        "bmi": 22.0,
        "smoking_status": "never smoked",
    },
}

with st.sidebar:
    st.title("🩺 Stroke Risk AI")
    st.caption("Đồ án Cuối kỳ: Nhập môn Khoa học Dữ liệu")
    st.markdown("---")

    selected_preset = st.selectbox(
        "⚡ Chọn nhanh hồ sơ Demo:",
        options=list(PRESETS.keys()),
        index=1,
        help="Dùng để điền nhanh các ca mẫu từ Notebook khi thuyết trình.",
    )

    defaults = PRESETS["🔴 Mẫu Nguy cơ Cao (Demo 1 trong Notebook)"]
    for k_state, k_p in [
        ("in_gender", "gender"),
        ("in_age", "age"),
        ("in_hyp", "hypertension"),
        ("in_heart", "heart_disease"),
        ("in_glu", "avg_glucose_level"),
        ("in_bmi", "bmi"),
        ("in_smoke", "smoking_status"),
    ]:
        if k_state not in st.session_state:
            st.session_state[k_state] = defaults[k_p]

    if PRESETS[selected_preset] is not None and st.session_state.get("last_preset") != selected_preset:
        p = PRESETS[selected_preset]
        st.session_state["in_gender"] = p["gender"]
        st.session_state["in_age"] = p["age"]
        st.session_state["in_hyp"] = p["hypertension"]
        st.session_state["in_heart"] = p["heart_disease"]
        st.session_state["in_glu"] = float(p["avg_glucose_level"])
        st.session_state["in_bmi"] = float(p["bmi"])
        st.session_state["in_smoke"] = p["smoking_status"]
        st.session_state["last_preset"] = selected_preset
    elif PRESETS[selected_preset] is None:
        st.session_state["last_preset"] = selected_preset

    st.markdown("---")
    st.markdown("**📌 Thông số Tập dữ liệu**")
    st.write(f"- Tổng hồ sơ gốc: **{len(art['df_raw']):,}**")
    st.write(f"- Sau làm sạch: **{len(art['df_clean']):,}**")
    st.write(f"- Tỷ lệ đột quỵ thực tế: **{art['baseline_stroke_pct']:.2f}%**")
    st.write("- Bộ đặc trưng ứng dụng: **7 cột thuần y khoa**")

    st.markdown("---")
    st.warning(
        "**Miễn trừ trách nhiệm:** Ứng dụng chỉ phục vụ mục đích học tập, minh họa mô hình "
        "Khoa học Dữ liệu và sàng lọc tham khảo; không thay thế chẩn đoán của bác sĩ."
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🧠 Hệ thống Dự báo Nguy cơ Đột quỵ & Tư vấn Cá nhân hóa")
st.caption(
    "Giao diện trực quan hóa kết quả từ bộ dữ liệu Healthcare Stroke Dataset "
    "(Calibrated Risk Probability • Triage 3 cấp • Cosine k-NN • What-If Simulation • K-Means)"
)

tab1, tab2, tab3 = st.tabs(
    [
        "🩺 Sàng lọc & Dự báo Bệnh nhân",
        "📊 Khám phá Dữ liệu & Phân cụm K-Means",
        "🤖 Hiệu năng Mô hình & Kiểm chứng",
    ]
)

# ===========================================================================
# TAB 1: PATIENT PREDICTION & WHAT-IF
# ===========================================================================
with tab1:
    col_input, col_output = st.columns([1.05, 1.55], gap="large")

    GENDER_LABELS = {"Male": "Nam (Male)", "Female": "Nữ (Female)"}
    SMOKE_LABELS = {
        "never smoked": "Không hút thuốc (never smoked)",
        "formerly smoked": "Đã từng hút thuốc (formerly smoked)",
        "smokes": "Đang hút thuốc (smokes)",
        "Unknown": "Chưa rõ (Unknown)",
    }

    with col_input:
        st.subheader("1. Nhập 7 thông số Y khoa & Lối sống")

        gender = st.radio(
            "Giới tính",
            options=["Male", "Female"],
            format_func=lambda x: GENDER_LABELS[x],
            horizontal=True,
            key="in_gender",
        )

        age = st.slider("Tuổi (Age)", min_value=1, max_value=100, key="in_age")

        c_b1, c_b2 = st.columns(2)
        with c_b1:
            hypertension = st.toggle("Cao huyết áp", key="in_hyp")
        with c_b2:
            heart_disease = st.toggle("Bệnh tim", key="in_heart")

        avg_glucose_level = st.number_input(
            "Đường huyết trung bình (mg/dL)",
            min_value=40.0,
            max_value=350.0,
            step=1.0,
            key="in_glu",
            help="Bình thường < 100 | Tiền tiểu đường 100–125 | Tiểu đường ≥ 126 mg/dL",
        )

        use_bmi_calc = st.checkbox("Tính nhanh BMI từ Chiều cao & Cân nặng", value=False)
        if use_bmi_calc:
            h_col, w_col = st.columns(2)
            with h_col:
                height_cm = st.number_input("Chiều cao (cm)", min_value=100.0, max_value=220.0, value=168.0, step=1.0)
            with w_col:
                weight_kg = st.number_input("Cân nặng (kg)", min_value=25.0, max_value=180.0, value=70.0, step=0.5)
            bmi = round(weight_kg / ((height_cm / 100.0) ** 2), 1)
            st.info(f"BMI tính được: **{bmi:.1f}** kg/m²")
        else:
            bmi = st.number_input(
                "Chỉ số khối cơ thể (BMI)",
                min_value=10.0,
                max_value=70.0,
                step=0.5,
                key="in_bmi",
                help="Ngưỡng béo phì WHO: BMI ≥ 30",
            )

        smoking_status = st.selectbox(
            "Tình trạng hút thuốc",
            options=["never smoked", "formerly smoked", "smokes", "Unknown"],
            format_func=lambda x: SMOKE_LABELS[x],
            key="in_smoke",
        )

    res = predict_patient(
        art, gender, age, hypertension, heart_disease, avg_glucose_level, bmi, smoking_status
    )

    with col_output:
        st.subheader("2. Kết quả Sàng lọc & Tư vấn Cá nhân hóa")

        st.markdown(
            f"""
            <div class="triage-banner triage-{res['tier_code']}">
                <div style="font-size:1.1rem; font-weight:700;">{res['tier_title']}</div>
                <div style="font-size:0.9rem; margin-top:0.25rem;">{res['tier_desc']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        g_col, k_col1, k_col2 = st.columns([1.1, 1.0, 1.0])
        with g_col:
            st.markdown(
                render_gauge_svg(res["risk_pct"], res["triage_score"], res["tier_code"]),
                unsafe_allow_html=True,
            )

        ratio_vs_avg = res["risk_pct"] / art["baseline_stroke_pct"]
        with k_col1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Xác suất đột quỵ (Calibrated LR)</div>
                    <div class="kpi-value">{res['risk_pct']:.2f}%</div>
                    <div class="kpi-sub">Gấp <b>{ratio_vs_avg:.1f}x</b> mức TB dataset ({art['baseline_stroke_pct']:.2f}%)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        cluster_info = art["cluster_summary"].loc[res["cluster_id"]]
        with k_col2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Đối chiếu 25 hồ sơ giống nhất (k-NN)</div>
                    <div class="kpi-value">{res['neighbor_stroke_pct']:.1f}%</div>
                    <div class="kpi-sub">Thuộc <b>Cụm {res['cluster_id']}</b> (Tỷ lệ đột quỵ cụm: {cluster_info['ty_le_dot_quy_pct']:.2f}%)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### 💡 Gợi ý Can thiệp Lâm sàng")
        for rec in res["recs"]:
            st.markdown(f"<div class='rec-item'>• {rec}</div>", unsafe_allow_html=True)

        # What-If Simulation (tương tác + mặc định đúng logic Notebook)
        st.markdown("#### 🔄 Mô phỏng What-If (Nếu thay đổi lối sống thì rủi ro giảm bao nhiêu?)")
        wf_c1, wf_c2, wf_c3 = st.columns([1.2, 1.0, 1.0])
        with wf_c1:
            target_glu = st.slider(
                "Mục tiêu đường huyết (mg/dL)",
                min_value=40.0,
                max_value=max(250.0, float(avg_glucose_level)),
                value=float(min(avg_glucose_level, 95.0)),
                step=1.0,
            )
        with wf_c2:
            target_bmi = st.slider(
                "Mục tiêu BMI",
                min_value=10.0,
                max_value=max(45.0, float(bmi)),
                value=float(bmi),
                step=0.5,
            )
        with wf_c3:
            smoke_default = "never smoked" if smoking_status == "smokes" else smoking_status
            target_smoke = st.selectbox(
                "Mục tiêu hút thuốc",
                options=["never smoked", "formerly smoked", "smokes", "Unknown"],
                index=["never smoked", "formerly smoked", "smokes", "Unknown"].index(smoke_default),
                format_func=lambda x: x,
            )

        x_cf = build_feature_row(
            art, gender, age, hypertension, heart_disease, target_glu, target_bmi, target_smoke
        )
        cf_pct = float(art["lr_prob"].predict_proba(x_cf)[0, 1] * 100)
        cf_triage = float(art["rf_triage"].predict_proba(x_cf)[0, 1])
        delta_pct = cf_pct - res["risk_pct"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Rủi ro hiện tại", f"{res['risk_pct']:.2f}%")
        m2.metric("Rủi ro sau điều chỉnh", f"{cf_pct:.2f}%", delta=f"{delta_pct:+.2f} điểm %", delta_color="inverse")
        m3.metric(
            "Điểm Triage sau điều chỉnh",
            f"{cf_triage:.2f}",
            delta=f"{cf_triage - res['triage_score']:+.2f}",
            delta_color="inverse",
        )

    with st.expander("🔍 Xem chi tiết 25 hồ sơ bệnh nhân tương đồng nhất trong tập Train (Cosine k-NN)"):
        disp_nn = res["neighbors_df"].rename(
            columns={
                "gender": "Giới tính",
                "age": "Tuổi",
                "hypertension": "Cao HA",
                "heart_disease": "Bệnh tim",
                "avg_glucose_level": "Đường huyết",
                "bmi": "BMI",
                "smoking_status": "Hút thuốc",
                "stroke": "Đột quỵ (Thực tế)",
            }
        )
        st.dataframe(disp_nn.reset_index(drop=True), width="stretch", height=280)

# ===========================================================================
# TAB 2: EDA & K-MEANS CLUSTERING
# ===========================================================================
with tab2:
    st.subheader("Khám phá Dữ liệu & Phân cụm Bệnh nhân (K-Means, k=3)")
    df_clean = art["df_clean"].copy()

    # Interactive filter
    f1, f2 = st.columns(2)
    with f1:
        filter_gender = st.multiselect(
            "Lọc theo giới tính",
            options=["Male", "Female"],
            default=["Male", "Female"],
        )
    with f2:
        age_range = st.slider("Lọc khoảng tuổi", 0, 85, (0, 85))

    df_view = df_clean[
        (df_clean["gender"].isin(filter_gender))
        & (df_clean["age"] >= age_range[0])
        & (df_clean["age"] <= age_range[1])
    ].copy()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Số hồ sơ đang xem", f"{len(df_view):,}")
    k2.metric("Số ca đột quỵ", f"{int(df_view['stroke'].sum()):,}")
    k3.metric(
        "Tỷ lệ đột quỵ",
        f"{(df_view['stroke'].mean() * 100 if len(df_view) else 0):.2f}%",
    )
    both_cond = df_view[(df_view["hypertension"] == 1) & (df_view["heart_disease"] == 1)]
    k4.metric(
        "Nhóm mắc cả Cao HA & Bệnh tim",
        f"{(both_cond['stroke'].mean() * 100 if len(both_cond) else 0):.2f}%",
        help="Tỷ lệ đột quỵ khi mắc đồng thời cả 2 bệnh nền",
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("**Tỷ lệ đột quỵ theo Nhóm tuổi**")
        df_view["age_group"] = pd.cut(
            df_view["age"],
            bins=[-1, 18, 35, 50, 65, 100],
            labels=["<=18", "19-35", "36-50", "51-65", ">65"],
        )
        age_rate = (
            df_view.groupby("age_group", observed=True)["stroke"]
            .agg(count="count", rate=lambda s: s.mean() * 100)
            .reset_index()
        )
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(age_rate["age_group"].astype(str), age_rate["rate"], color="#2563eb")
        ax.set_xlabel("Nhóm tuổi")
        ax.set_ylabel("Tỷ lệ đột quỵ (%)")
        ax.set_ylim(0, max(age_rate["rate"].max() * 1.25, 1.0))
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.3,
                f"{b.get_height():.2f}%",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with ch2:
        st.markdown("**Tác động cộng hưởng của Bệnh nền (Cao HA & Bệnh tim)**")
        df_view["benh_nen"] = np.select(
            [
                (df_view["hypertension"] == 0) & (df_view["heart_disease"] == 0),
                (df_view["hypertension"] == 1) & (df_view["heart_disease"] == 0),
                (df_view["hypertension"] == 0) & (df_view["heart_disease"] == 1),
                (df_view["hypertension"] == 1) & (df_view["heart_disease"] == 1),
            ],
            ["Không bệnh nền", "Chỉ Cao HA", "Chỉ Bệnh tim", "Cả hai bệnh nền"],
            default="Khác",
        )
        cond_rate = (
            df_view.groupby("benh_nen")["stroke"]
            .mean()
            .mul(100)
            .reindex(["Không bệnh nền", "Chỉ Cao HA", "Chỉ Bệnh tim", "Cả hai bệnh nền"])
            .dropna()
        )
        fig, ax = plt.subplots(figsize=(6, 4))
        colors_c = ["#10b981", "#f59e0b", "#fb923c", "#ef4444"][: len(cond_rate)]
        bars = ax.bar(cond_rate.index, cond_rate.values, color=colors_c)
        ax.set_ylabel("Tỷ lệ đột quỵ (%)")
        ax.set_ylim(0, max(cond_rate.values.max() * 1.25, 1.0))
        plt.xticks(rotation=12)
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.3,
                f"{b.get_height():.2f}%",
                ha="center",
                fontsize=9,
                fontweight="bold",
            )
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")
    st.markdown("**Phân cụm Không giám sát K-Means (k=3) trên không gian Tuổi & Đường huyết**")
    km_c1, km_c2 = st.columns([1.3, 1.0])
    with km_c1:
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        sns.scatterplot(
            data=df_view,
            x="age",
            y="avg_glucose_level",
            hue="cluster",
            palette="Set1",
            alpha=0.55,
            ax=ax,
        )
        ax.set_xlabel("Tuổi (age)")
        ax.set_ylabel("Đường huyết trung bình (avg_glucose_level)")
        ax.set_title("3 Cụm bệnh nhân theo Tuổi, Đường huyết & BMI")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with km_c2:
        st.markdown("**Thống kê đặc trưng 3 cụm (toàn bộ tập dữ liệu sạch)**")
        cl_disp = art["cluster_summary"].rename(
            columns={
                "so_benh_nhan": "Số BN",
                "tuoi_tb": "Tuổi TB",
                "duong_huyet_tb": "Glucose TB",
                "bmi_tb": "BMI TB",
                "ty_le_dot_quy_pct": "Tỷ lệ đột quỵ (%)",
            }
        )
        st.dataframe(cl_disp, width="stretch")
        st.caption(
            "Nhận xét: Cụm lớn tuổi & đường huyết cao có tỷ lệ đột quỵ vượt trội so với cụm trẻ tuổi."
        )

# ===========================================================================
# TAB 3: MODEL PERFORMANCE & VALIDATION
# ===========================================================================
with tab3:
    st.subheader("So sánh Mô hình & Kiểm chứng Độ tin cậy")

    m_c1, m_c2, m_c3, m_c4 = st.columns(4)
    m_c1.metric("LR Calibrated ROC-AUC", f"{art['lr_metrics']['roc_auc']:.4f}")
    m_c2.metric("LR Brier Score", f"{art['lr_metrics']['brier']:.4f}")
    m_c3.metric("RF Triage ROC-AUC", f"{art['rf_triage_auc']:.4f}")
    m_c4.metric(
        "Đỉnh F2-Score (Triage)",
        f"{art['best_f2_7']['f2']:.4f}",
        f"Ngưỡng {art['best_f2_7']['threshold']:.2f}",
    )

    st.markdown("**1. Bảng so sánh các mô hình Học có giám sát (Tập Test 30%)**")
    st.dataframe(
        art["results_df"].style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision (Lớp 1)": "{:.4f}",
                "Recall (Lớp 1)": "{:.4f}",
                "F1-score (Lớp 1)": "{:.4f}",
                "ROC-AUC": "{:.4f}",
            }
        ),
        width="stretch",
    )
    st.caption(f"Tham số tối ưu của Random Forest (GridSearchCV 5-Fold): `{art['best_rf_params']}`")

    v1, v2 = st.columns(2)
    with v1:
        st.markdown("**2. Kiểm chứng Hiệu chỉnh Xác suất (Logistic Regression - 7 cột)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        cal = art["cal_table"]
        bars = ax.bar(
            cal.index.astype(str),
            cal["ty_le_thuc_te_pct"],
            color=["#2ca02c", "#6baed6", "#ff7f0e", "#d62728"],
        )
        ax.set_xlabel("Khoảng xác suất dự báo")
        ax.set_ylabel("Tỷ lệ đột quỵ thực tế (%)")
        ax.set_ylim(0, cal["ty_le_thuc_te_pct"].max() * 1.25)
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.4,
                f"{b.get_height():.2f}%",
                ha="center",
                fontweight="bold",
            )
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with v2:
        st.markdown("**3. Hiệu quả Phân tầng Triage 3 cấp trên Tập Test (n = 1.533)**")
        fig, ax = plt.subplots(figsize=(6, 4))
        tt = art["triage_tbl_7"]
        bars = ax.bar(
            tt.index.astype(str),
            tt["ty_le_thuc_te_pct"],
            color=["#2ca02c", "#ff7f0e", "#d62728"],
        )
        ax.set_ylabel("Tỷ lệ đột quỵ thực tế (%)")
        ax.set_ylim(0, tt["ty_le_thuc_te_pct"].max() * 1.32)
        for b, (_, r) in zip(bars, tt.iterrows()):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.4,
                f"{r['ty_le_thuc_te_pct']}%\n({int(r['so_ca_dot_quy'])}/{int(r['so_benh_nhan'])} ca | {r['bat_duoc_ca_dot_quy_pct']}% tổng ca)",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**4. Top 10 đặc trưng quan trọng nhất (Random Forest GridSearchCV)**")
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    art["feat_importances"].plot(kind="barh", color="#2b8cbe", ax=ax)
    ax.set_xlabel("Feature Importance")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
