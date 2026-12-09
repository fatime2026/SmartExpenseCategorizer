import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Smart Expense Categorizer",
    page_icon="💰",
    layout="wide"
)

st.title("Smart Expense Categorizer")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Menu",
    [
        "Dashboard",
        "Scan Receipt",
        "History",
        "AI Analysis"
    ]
)


# Dashboard
if page == "Dashboard":

    st.header("Dashboard")
    st.write("Monthly expense overview")


# Scan Receipt
elif page == "Scan Receipt":

    st.header("Scan Receipt")

    st.write("Upload your receipt to categorize expenses automatically.")

    uploaded_file = st.file_uploader(
        "Upload receipt",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        st.image(
            uploaded_file,
            caption="Uploaded receipt",
            width=350
        )


# History
elif page == "History":

    st.header("Expense History")


elif page == "AI Analysis":

    st.header("AI Model Analysis")

    st.write(
        "Performance evaluation of Naive Bayes "
        "and Logistic Regression."
    )

    # Dataset information
    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Samples", "5,431")
    col2.metric("Categories", "12")
    col3.metric("Algorithms", "2")

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Model Comparison",
        "Feature Ablation",
        "Date Analysis",
        "Confusion Matrix"
    ])

    # Model Comparison
    with tab1:

        st.subheader("Validation Results")

        validation = pd.read_csv(
            "results/model_comparison.csv"
        )

        st.dataframe(validation, hide_index=True)

        st.bar_chart(
            validation.set_index("Model")[
                "Accuracy (%)"
            ]
        )

        st.subheader("Final Testing Results")

        testing = pd.read_csv(
            "results/final_comparison.csv"
        )

        st.dataframe(testing, hide_index=True)

        st.bar_chart(
            testing.set_index("Model")[
                [
                    "Accuracy (%)",
                    "Balanced Accuracy (%)",
                    "Macro F1 (%)"
                ]
            ]
        )

    # Feature Ablation
    with tab2:

        st.subheader("Feature Ablation Study")

        ablation = pd.read_csv(
            "results/feature_ablation.csv"
        )

        st.dataframe(ablation, hide_index=True)

        chart_data = ablation.pivot(
            index="Experiment",
            columns="Algorithm",
            values="Accuracy (%)"
        )

        st.bar_chart(chart_data)

        st.info(
            "Description is the most important feature. "
            "Amount improves performance, while Language "
            "has a relatively small impact."
        )

    # Date Analysis
    with tab3:

        st.subheader("Date Ablation Study")

        date_results = pd.read_csv(
            "results/date_ablation.csv"
        )

        st.dataframe(date_results, hide_index=True)

        date_chart = date_results.pivot(
            index="Experiment",
            columns="Algorithm",
            values="Accuracy (%)"
        )

        st.bar_chart(date_chart)

        st.info(
            "Date is used for monthly expense statistics, "
            "not for product classification."
        )

    # Confusion Matrix
    with tab4:

        st.subheader("Confusion Matrices")

        algorithm = st.selectbox(
            "Select algorithm",
            ["Naive Bayes", "Logistic Regression"]
        )

        if algorithm == "Naive Bayes":

            st.image(
                "results/naive_bayes_confusion_matrix.png"
            )

        else:

            st.image(
                "results/logistic_regression_confusion_matrix.png"
            )