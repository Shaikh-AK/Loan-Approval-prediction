import streamlit as st
import plotly.express as px
from model import predict_loan, accuracy, df

# Page Configuration
st.set_page_config(
    page_title="LoanPro | Loan Prediction",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
[data-testid="stSidebar"] {
    background-color: #102a43;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #102a43;
}
.card {
    background: white;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #e2e8f0;
    margin-bottom: 20px;
}
.stButton > button {
    background-color: #2563eb;
    color: white;
    width: 100%;
    height: 48px;
    border-radius: 10px;
    font-size: 17px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# Sidebar
with st.sidebar:
    st.title("🏦 LoanPro")
    st.write("Loan Prediction System")
    st.divider()

    menu = st.radio(
        "Navigation",
        ["Dashboard", "Loan Prediction", "About Project"]
    )

    st.divider()
    st.caption("Machine Learning Project")
    st.caption("Version 3.0")


# Dashboard
# Dashboard
if menu == "Dashboard":
    st.markdown(
        '<div class="main-title">Dashboard</div>',
        unsafe_allow_html=True
    )

    st.write("Welcome to LoanPro Prediction System")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", len(df))
    col2.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
    col3.metric("ML Algorithm", "Random Forest")

    st.markdown("""
    <div class="card">
        <h2>Welcome to LoanPro 🏦</h2>
        <p>LoanPro is a Machine Learning based loan approval prediction system.</p>
        <h3>How It Works</h3>
        <p>1. Enter applicant information, including the requested loan amount.</p>
        <p>2. Submit the loan prediction form.</p>
        <p>3. The trained ML model predicts loan approval or rejection.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 📊 Loan Analysis Dashboard")

    g1, g2 = st.columns(2)

    # Graph 1 - Loan Approval Distribution
    with g1:
        approval_counts = df["Loan_Approved"].value_counts()

        fig1 = px.pie(
            values=approval_counts.values,
            names=approval_counts.index,
            title="Loan Approval Distribution",
            color=approval_counts.index,
            color_discrete_map={
                "Yes": "green",
                "No": "red"
            }
        )

        st.plotly_chart(fig1, use_container_width=True)

    # Graph 2 - Income vs Loan Amount
    with g2:
        fig2 = px.scatter(
            df,
            x="Income",
            y="Loan_Amount",
            color="Loan_Approved",
            title="Income vs Loan Amount",
            color_discrete_map={
                "Yes": "green",
                "No": "red"
            }
        )

        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("## 📈 Dataset Insights")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Approved Loans",
        len(df[df["Loan_Approved"] == "Yes"])
    )

    c2.metric(
        "Rejected Loans",
        len(df[df["Loan_Approved"] == "No"])
    )

    c3.metric(
        "Average Income",
        f"₹{int(df['Income'].mean()):,}"
    )

# Loan Prediction
elif menu == "Loan Prediction":
    st.markdown(
        '<div class="main-title">Loan Application</div>',
        unsafe_allow_html=True
    )
    st.write("Enter applicant details and the requested loan amount.")

    with st.form("loan_form"):
        st.subheader("👤 Applicant Information")
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Person Age", min_value=18, max_value=100, value=25
            )
            income = st.number_input(
                "Monthly Income (₹)", min_value=1, value=30000, step=1000
            )
            loan_amount = st.number_input(
                "Requested Loan Amount (₹)",
                min_value=1, value=300000, step=10000
            )
            education = st.selectbox(
                "Education",
                ["High School", "Diploma", "Bachelor", "Master", "PhD"]
            )

        with col2:
            gender = st.selectbox("Gender", ["Male", "Female"])
            experience = st.number_input(
                "Employment Experience (Years)",
                min_value=0, max_value=60, value=5
            )
            ownership = st.selectbox(
                "Home Ownership", ["Rent", "Own", "Mortgage"]
            )

        submit = st.form_submit_button("🔍 Predict Loan Approval")

    if submit:
        if income <= 0 or loan_amount <= 0:
            st.warning("Please enter valid income and loan amount.")
        else:
            result = predict_loan(
                age,
                income,
                education,
                gender,
                experience,
                ownership,
                loan_amount
            )

            st.write("")
            st.subheader("Prediction Result")

            if result == "Yes":
                st.success("✅ LOAN APPROVED")
            else:
                st.error("❌ LOAN REJECTED")

            st.subheader("Application Summary")
            col1, col2, col3 = st.columns(3)
            col1.metric("Age", age)
            col2.metric("Monthly Income", f"₹{income:,.0f}")
            col3.metric("Experience", f"{experience} Years")

            st.metric("Requested Loan Amount", f"₹{loan_amount:,.0f}")


# About Project
elif menu == "About Project":
    st.markdown(
        '<div class="main-title">About Project</div>',
        unsafe_allow_html=True
    )

    st.markdown(f"""
    <div class="card">
        <h2>Loan Approval Prediction System</h2>
        <p>This project uses Machine Learning to predict loan approval
        based on applicant information and requested loan amount.</p>
        <h3>Technologies Used</h3>
        <p>Python - Programming Language</p>
        <p>Pandas - Dataset Processing</p>
        <p>Scikit-learn - Machine Learning</p>
        <p>Random Forest - ML Algorithm</p>
        <p>Streamlit - User Interface</p>
        <h3>Dataset Information</h3>
        <p>Total Records: {len(df)}</p>
        <p>Total Columns: {len(df.columns)}</p>
        <p>Target Column: Loan_Approved</p>
        <p>Input Feature: Loan_Amount</p>
    </div>
    """, unsafe_allow_html=True)

st.divider()
st.caption("© 2026 LoanPro | Machine Learning Prediction System")
