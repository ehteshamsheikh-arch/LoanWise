import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
)

st.set_page_config(
    page_title="LoanWise | Smart Lending Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- DESIGN SYSTEM ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #14213d;
        --muted: #718096;
        --blue: #3157d5;
        --cyan: #22b8cf;
        --line: #e8edf5;
        --surface: #ffffff;
        --bg: #f5f7fc;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp { background: #f5f7fc; }
    [data-testid="stHeader"] { background: rgba(245,247,252,0.88); }
    [data-testid="stSidebar"] {
        background: #101a35;
        border-right: 1px solid #253253;
    }
    [data-testid="stSidebar"] * { color: #eef3ff; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 9px 12px;
        border-radius: 10px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #26365e;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #aab8d5;
    }

    .brand {
        display: flex; align-items: center; gap: 11px;
        padding: 9px 4px 22px 4px;
    }
    .brand-icon {
        width: 43px; height: 43px; display:flex; align-items:center;
        justify-content:center; border-radius: 14px;
        background: linear-gradient(135deg,#5578ff,#22b8cf);
        font-size: 23px; box-shadow: 0 8px 22px rgba(49,87,213,.3);
    }
    .brand-name { font-family: Manrope,sans-serif; font-size: 21px; font-weight: 800; color: white; }
    .brand-sub { font-size: 10px; letter-spacing: 2px; color: #9fb1d8; text-transform: uppercase; }
    .side-note {
        background: #1b294b; border: 1px solid #2d3d64;
        padding: 13px; border-radius: 13px; color: #bdc9e2;
        font-size: 12px; line-height: 1.6; margin-top: 25px;
    }
    .eyebrow {
        color: #3157d5; text-transform: uppercase; letter-spacing: 2px;
        font-size: 11px; font-weight: 800; margin-bottom: 8px;
    }
    .hero {
        background: linear-gradient(115deg,#14244b 0%,#243e83 58%,#247b9a 100%);
        padding: 30px 34px; border-radius: 22px; color: white;
        margin: 4px 0 25px 0; position: relative; overflow: hidden;
        box-shadow: 0 14px 34px rgba(24,49,105,.15);
    }
    .hero:after {
        content: ''; position: absolute; width: 230px; height: 230px;
        border: 1px solid rgba(255,255,255,.13); border-radius: 50%;
        right: 8%; top: -110px; box-shadow: 0 0 0 28px rgba(255,255,255,.035),
        0 0 0 58px rgba(255,255,255,.025);
    }
    .hero h1 { font-family: Manrope,sans-serif; font-size: 31px; margin: 0 0 8px 0; color:white; font-weight:800; }
    .hero p { color: #d7e4ff; font-size: 14px; margin:0; max-width:650px; line-height:1.65; }
    .hero-tag {
        display:inline-block; background:rgba(255,255,255,.13);
        border:1px solid rgba(255,255,255,.18); border-radius:30px;
        padding:5px 11px; font-size:10px; letter-spacing:1.2px;
        margin-bottom:14px; color:#eaf2ff; text-transform:uppercase;
    }
    .section-title {
        font-family: Manrope,sans-serif; font-weight:800; color:#172544;
        font-size:19px; margin: 8px 0 4px 0;
    }
    .section-sub { color:#8290a8; font-size:12px; margin-bottom:17px; }
    .metric-card {
        background:white; border:1px solid #e8edf5; border-radius:16px;
        padding:17px 18px; min-height:105px; box-shadow:0 4px 16px rgba(26,43,84,.035);
    }
    .metric-label { color:#7b879c; font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:1px; }
    .metric-value { color:#172544; font-family:Manrope,sans-serif; font-size:26px; font-weight:800; margin-top:7px; }
    .metric-foot { color:#9aa5b7; font-size:11px; margin-top:2px; }
    .panel {
        background:white; border:1px solid #e8edf5; border-radius:18px;
        padding:22px 23px; box-shadow:0 4px 18px rgba(26,43,84,.035);
    }
    .result-approved {
        background:linear-gradient(120deg,#e8fbf3,#f5fffb);
        border:1px solid #bcebd5; border-radius:17px; padding:22px;
    }
    .result-declined {
        background:linear-gradient(120deg,#fff1f0,#fff9f8);
        border:1px solid #f4ceca; border-radius:17px; padding:22px;
    }
    .result-title { font-family:Manrope,sans-serif; font-size:22px; font-weight:800; margin-bottom:4px; color:#172544; }
    .result-small { font-size:12px; color:#66758e; }
    .prob-number { font-family:Manrope,sans-serif; font-size:36px; font-weight:800; color:#172544; }
    .pill {
        display:inline-block; border-radius:30px; padding:5px 10px;
        font-size:10px; font-weight:800; letter-spacing:.7px;
        background:#eaf0ff; color:#3157d5;
    }
    div.stButton > button {
        background:linear-gradient(100deg,#3157d5,#267da5); color:white;
        border:0; border-radius:11px; padding: .72rem 1rem;
        font-weight:700; box-shadow:0 7px 16px rgba(49,87,213,.18);
    }
    div.stButton > button:hover { color:white; border:0; filter:brightness(1.06); }
    div[data-testid="stForm"] {
        background:white; border:1px solid #e8edf5; padding:22px;
        border-radius:18px;
    }
    .footer {
        color:#9aa5b7; font-size:11px; text-align:center;
        padding:22px 0 8px 0; border-top:1px solid #e8edf5; margin-top:30px;
    }
    [data-testid="stDataFrame"] { border:1px solid #e8edf5; border-radius:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "bank_loan.csv")


# ---------- DATA + MODEL ----------
@st.cache_data
def load_data(path):
    data = pd.read_csv(path)
    required = ["Age", "Income", "CreditScore", "EmploymentStatus", "Approved"]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Missing columns in bank_loan.csv: {', '.join(missing)}")

    data = data[required].copy()
    data["Approved"] = pd.to_numeric(data["Approved"], errors="coerce")
    data["Age"] = pd.to_numeric(data["Age"], errors="coerce")
    data["Income"] = pd.to_numeric(data["Income"], errors="coerce")
    data["CreditScore"] = pd.to_numeric(data["CreditScore"], errors="coerce")
    data = data.dropna(subset=required)
    data["Approved"] = data["Approved"].astype(int)

    if not set(data["Approved"].unique()).issubset({0, 1}):
        raise ValueError("Approved must contain only 0 and 1.")
    if data["Approved"].nunique() != 2:
        raise ValueError("The dataset must contain both approval classes (0 and 1).")
    if data.empty:
        raise ValueError("The dataset has no usable records after cleaning.")
    return data


@st.cache_resource
def train_model(data):
    work = data.copy()
    encoder = LabelEncoder()
    work["EmploymentEncoded"] = encoder.fit_transform(
        work["EmploymentStatus"].astype(str)
    )

    feature_columns = ["Age", "Income", "CreditScore", "EmploymentEncoded"]
    X = work[feature_columns]
    y = work["Approved"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)
    probabilities = model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "auc": roc_auc_score(y_test, probabilities),
        "cm": confusion_matrix(y_test, predictions, labels=[0, 1]),
        "report": classification_report(
            y_test, predictions, labels=[0, 1],
            target_names=["Not approved", "Approved"],
            output_dict=True, zero_division=0
        ),
        "y_test": y_test,
        "probabilities": probabilities,
    }
    return model, encoder, scaler, metrics, feature_columns


def metric_card(label, value, foot):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>',
        unsafe_allow_html=True,
    )


def section_heading(title, subtitle):
    st.markdown(f'<div class="section-title">{title}</div><div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


try:
    df = load_data(DATA_PATH)
    model, encoder, scaler, metrics, feature_columns = train_model(df)
except FileNotFoundError:
    st.error("bank_loan.csv was not found. Keep it in the same folder as app.py.")
    st.stop()
except Exception as exc:
    st.error(f"Unable to load the dataset or train the model: {exc}")
    st.stop()


# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-icon">🏦</div>
            <div><div class="brand-name">LoanWise</div>
            <div class="brand-sub">Smart lending analytics</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**WORKSPACE**")
    page = st.radio(
        "Navigate",
        ["Loan Predictor", "Model Insights", "Dataset Explorer"],
        label_visibility="collapsed",
    )
    st.markdown(
        f"""
        <div class="side-note">
            <b>MODEL STATUS</b><br>
            <span style="color:#67e3bd">●</span> Logistic Regression ready<br>
            <span style="color:#9fb1d8">◈</span> {len(df):,} records loaded<br>
            <span style="color:#9fb1d8">◈</span> 4 input features
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div style="color:#7184ad;font-size:10px;margin-top:28px;">LOANWISE • STUDENT PROJECT</div>',
        unsafe_allow_html=True,
    )


# ---------- PAGE HEADER ----------
if page == "Loan Predictor":
    hero_title = "Make smarter loan assessments."
    hero_text = "Explore a machine-learning estimate using applicant income, credit score, age and employment status."
    hero_tag = "AI-POWERED LOAN ANALYSIS"
elif page == "Model Insights":
    hero_title = "Understand your model."
    hero_text = "Review test-set performance, classification quality and how well the model separates approval outcomes."
    hero_tag = "MODEL PERFORMANCE"
else:
    hero_title = "Your data, made clearer."
    hero_text = "Explore the dataset behind LoanWise, review its records and understand the approval distribution."
    hero_tag = "DATA EXPLORER"

st.markdown(
    f'<div class="hero"><div class="hero-tag">{hero_tag}</div>'
    f'<h1>{hero_title}</h1><p>{hero_text}</p></div>',
    unsafe_allow_html=True,
)


# ---------- LOAN PREDICTOR ----------
if page == "Loan Predictor":
    total = len(df)
    approval_rate = (df["Approved"] == 1).mean() * 100
    avg_score = df["CreditScore"].mean()
    avg_income = df["Income"].mean()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        metric_card("Applicants in dataset", f"{total:,}", "Available records")
    with k2:
        metric_card("Historical approval rate", f"{approval_rate:.1f}%", "In supplied dataset")
    with k3:
        metric_card("Average credit score", f"{avg_score:.0f}", "Across all applicants")
    with k4:
        metric_card("Average income", f"₹{avg_income:,.0f}", "Dataset currency assumed INR")

    st.write("")
    section_heading("Applicant profile", "Enter the applicant details below to generate a model estimate.")

    with st.form("loan_prediction_form"):
        col_a, col_b = st.columns(2)
        with col_a:
            age = st.number_input(
                "Applicant age",
                min_value=int(max(18, df["Age"].min())),
                max_value=int(max(df["Age"].max(), 18)),
                value=int(np.clip(35, max(18, df["Age"].min()), max(df["Age"].max(), 18))),
                step=1,
                help="Age range is based on the supplied dataset.",
            )
            income = st.number_input(
                "Annual income (₹)",
                min_value=0,
                max_value=int(max(10_000_000, df["Income"].max() * 2)),
                value=int(np.clip(avg_income, 0, max(10_000_000, df["Income"].max() * 2))),
                step=1000,
            )
        with col_b:
            credit_score = st.number_input(
                "Credit score",
                min_value=0,
                max_value=int(max(1000, df["CreditScore"].max())),
                value=int(np.clip(avg_score, 0, max(1000, df["CreditScore"].max()))),
                step=1,
            )
            employment_options = sorted(df["EmploymentStatus"].astype(str).unique())
            employment = st.selectbox("Employment status", employment_options)

        submitted = st.form_submit_button(
            "✦  Analyse loan application", use_container_width=True
        )

    if submitted:
        encoded_employment = encoder.transform([employment])[0]
        applicant = pd.DataFrame(
            [[age, income, credit_score, encoded_employment]],
            columns=feature_columns,
        )
        applicant_scaled = scaler.transform(applicant)
        probability = float(model.predict_proba(applicant_scaled)[0][1])
        prediction = int(probability >= 0.5)
        st.session_state["last_prediction"] = {
            "probability": probability,
            "prediction": prediction,
            "age": age,
            "income": income,
            "credit_score": credit_score,
            "employment": employment,
        }

    result = st.session_state.get("last_prediction")
    if result:
        st.write("")
        section_heading("Analysis result", "The result below is generated by your trained Logistic Regression model.")
        approved = result["prediction"] == 1
        css_class = "result-approved" if approved else "result-declined"
        result_label = "Higher approval likelihood" if approved else "Lower approval likelihood"
        status = "PREDICTED: APPROVED" if approved else "PREDICTED: NOT APPROVED"
        accent = "#15966b" if approved else "#cf5b52"

        st.markdown(
            f'<div class="{css_class}"><span class="pill">{status}</span>'
            f'<div style="height:12px"></div><div class="result-title">{result_label}</div>'
            f'<div class="result-small">Estimated probability of approval</div>'
            f'<div class="prob-number">{result["probability"]:.1%}</div>'
            f'<div style="height:9px;background:#e5eaf1;border-radius:20px;overflow:hidden;">'
            f'<div style="width:{result["probability"]*100:.1f}%;height:9px;background:{accent};border-radius:20px;"></div></div>'
            f'<div class="result-small" style="margin-top:12px;">Decision threshold: 50% • Applicant: {result["employment"]}, age {result["age"]}</div></div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "This is a probability estimate from a small sample dataset, not a bank decision or a guarantee of approval. "
            "The model uses a 50% threshold."
        )
    else:
        st.info("Complete the applicant profile and select **Analyse loan application** to see the prediction.")


# ---------- MODEL INSIGHTS ----------
elif page == "Model Insights":
    section_heading("Performance at a glance", "Metrics calculated on the held-out 25% test dataset.")
    cols = st.columns(5)
    metric_items = [
        ("Accuracy", metrics["accuracy"], "Overall correctness"),
        ("Precision", metrics["precision"], "Approval prediction quality"),
        ("Recall", metrics["recall"], "Approved cases identified"),
        ("F1 score", metrics["f1"], "Precision / recall balance"),
        ("ROC AUC", metrics["auc"], "Class separation"),
    ]
    for col, (label, value, foot) in zip(cols, metric_items):
        with col:
            metric_card(label, f"{value:.2%}" if label != "ROC AUC" else f"{value:.3f}", foot)

    st.write("")
    left, right = st.columns(2)
    with left:
        section_heading("Confusion matrix", "Actual vs predicted outcomes.")
        cm = metrics["cm"]
        fig, ax = plt.subplots(figsize=(5.2, 4))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("#f7f9fd")
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["Not approved", "Approved"])
        ax.set_yticks([0, 1], ["Not approved", "Approved"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Prediction outcomes", fontweight="bold", pad=14)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=15, fontweight="bold", color="#14213d")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        section_heading("ROC curve", "Trade-off between true and false positive rates.")
        fpr, tpr, _ = roc_curve(metrics["y_test"], metrics["probabilities"])
        fig, ax = plt.subplots(figsize=(5.2, 4))
        fig.patch.set_facecolor("white")
        ax.plot(fpr, tpr, linewidth=2.7, label=f"Logistic Regression · AUC {metrics['auc']:.2f}")
        ax.plot([0, 1], [0, 1], "--", color="#aab4c5", label="Random baseline")
        ax.fill_between(fpr, tpr, alpha=.10)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC performance", fontweight="bold", pad=14)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    section_heading("Classification report", "Precision, recall and F1 score by outcome.")
    report = pd.DataFrame(metrics["report"]).transpose()
    st.dataframe(report.style.format("{:.3f}"), use_container_width=True)

    st.markdown(
        '<div class="panel"><b>How to read these metrics</b><br>'
        '<span style="color:#718096;font-size:13px;">Accuracy measures total correct predictions. Precision measures how often predicted approvals were correct. Recall measures how many actual approvals were identified. F1 combines precision and recall. ROC AUC measures how well the model distinguishes the two classes.</span></div>',
        unsafe_allow_html=True,
    )


# ---------- DATASET EXPLORER ----------
elif page == "Dataset Explorer":
    section_heading("Dataset summary", "A quick overview of the data used to train and test LoanWise.")
    approved_count = int((df["Approved"] == 1).sum())
    rejected_count = int((df["Approved"] == 0).sum())
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total records", f"{len(df):,}", "Clean records")
    with c2:
        metric_card("Approved", f"{approved_count:,}", f"{approved_count/len(df):.1%} of records")
    with c3:
        metric_card("Not approved", f"{rejected_count:,}", f"{rejected_count/len(df):.1%} of records")
    with c4:
        metric_card("Features", "4", "Model input columns")

    left, right = st.columns([1.15, 1])
    with left:
        section_heading("Applicant records", "Preview of the first 25 rows.")
        st.dataframe(df.head(25), use_container_width=True, height=390)
    with right:
        section_heading("Approval distribution", "Number of records in each outcome.")
        distribution = pd.DataFrame({
            "Applicants": [rejected_count, approved_count]
        }, index=["Not approved", "Approved"])
        st.bar_chart(distribution, height=260)
        section_heading("Employment breakdown", "Records by employment status.")
        employment_counts = df["EmploymentStatus"].value_counts()
        st.bar_chart(employment_counts, height=200)

    section_heading("Data quality", "Missing values in the cleaned dataset.")
    missing = df.isna().sum().rename("Missing values").to_frame()
    st.dataframe(missing, use_container_width=True)


# ---------- FOOTER ----------
st.markdown(
    '<div class="footer">LOANWISE · SMART LENDING ANALYTICS<br>'
    'Educational machine-learning project · Logistic Regression</div>',
    unsafe_allow_html=True,
)
