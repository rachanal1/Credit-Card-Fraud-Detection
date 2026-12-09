
import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# --------------------------------------------------
# 1. Load saved model and supporting files
# --------------------------------------------------

model = joblib.load("fraud_detection_model.pkl")

feature_columns = joblib.load(
    "fraud_feature_columns.pkl"
)

threshold = joblib.load(
    "fraud_threshold.pkl"
)

# --------------------------------------------------
# 2. Streamlit page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")

st.write(
    "An end-to-end Machine Learning application "
    "using Tuned XGBoost to identify fraudulent "
    "credit card transactions."
)

st.info(
    f"Final Model: Tuned XGBoost | "
    f"Optimized Threshold: {threshold}"
)

st.divider()

# --------------------------------------------------
# 3. Upload CSV file
# --------------------------------------------------

st.header("Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload your credit card transaction CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        # Read uploaded CSV
        data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset")

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Transactions",
            len(data)
        )

        col2.metric(
            "Total Features",
            len(data.columns)
        )

        st.dataframe(
            data.head(),
            use_container_width=True
        )

        # --------------------------------------------------
        # 4. Validate input columns
        # --------------------------------------------------

        missing_columns = [
            col for col in feature_columns
            if col not in data.columns
        ]

        if missing_columns:

            st.error(
                f"Missing required columns: {missing_columns}"
            )

        else:

            # Keep actual labels separately if available
            y_true = (
                data["Class"].copy()
                if "Class" in data.columns
                else None
            )

            # Select model input features
            X = data[feature_columns].copy()

            # Check missing values
            if X.isnull().any().any():

                st.error(
                    "Dataset contains missing values. "
                    "Please clean the data before uploading."
                )

            elif not all(
                pd.api.types.is_numeric_dtype(X[col])
                for col in X.columns
            ):

                st.error(
                    "All model input features must be numeric."
                )

            else:

                # --------------------------------------------------
                # 5. Generate predictions
                # --------------------------------------------------

                probabilities = model.predict_proba(X)[:, 1]

                predictions = (
                    probabilities >= threshold
                ).astype(int)

                # --------------------------------------------------
                # 6. Prepare prediction results
                # --------------------------------------------------

                results = data.copy()

                results["Fraud Probability"] = probabilities

                results["Prediction"] = predictions

                results["Result"] = results["Prediction"].map({
                    0: "Legitimate Transaction",
                    1: "Fraudulent Transaction"
                })

                # --------------------------------------------------
                # 7. Display prediction summary
                # --------------------------------------------------

                st.divider()

                st.header("Prediction Summary")

                fraud_count = int(
                    (predictions == 1).sum()
                )

                legitimate_count = int(
                    (predictions == 0).sum()
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Transactions",
                    len(data)
                )

                col2.metric(
                    "Fraudulent Transactions",
                    fraud_count
                )

                col3.metric(
                    "Legitimate Transactions",
                    legitimate_count
                )

                st.subheader("Prediction Distribution")

                distribution = pd.DataFrame({
                    "Transaction Type": [
                        "Legitimate",
                        "Fraudulent"
                    ],
                    "Count": [
                        legitimate_count,
                        fraud_count
                    ]
                })

                st.bar_chart(
                    distribution.set_index(
                        "Transaction Type"
                    )
                )

                # --------------------------------------------------
                # 8. Display detailed predictions
                # --------------------------------------------------

                st.divider()

                st.header("Detailed Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                # --------------------------------------------------
                # 9. Actual model evaluation
                # --------------------------------------------------

                if y_true is not None:

                    st.divider()

                    st.header("Model Evaluation")

                    if not y_true.isin([0, 1]).all():

                        st.error(
                            "Class column must contain only 0 and 1."
                        )

                    else:

                        y_true = y_true.astype(int)

                        # Evaluation metrics
                        accuracy = accuracy_score(
                            y_true,
                            predictions
                        )

                        precision = precision_score(
                            y_true,
                            predictions,
                            zero_division=0
                        )

                        recall = recall_score(
                            y_true,
                            predictions,
                            zero_division=0
                        )

                        f1 = f1_score(
                            y_true,
                            predictions,
                            zero_division=0
                        )

                        col1, col2, col3, col4 = st.columns(4)

                        col1.metric(
                            "Accuracy",
                            f"{accuracy:.4f}"
                        )

                        col2.metric(
                            "Precision",
                            f"{precision:.4f}"
                        )

                        col3.metric(
                            "Recall",
                            f"{recall:.4f}"
                        )

                        col4.metric(
                            "F1 Score",
                            f"{f1:.4f}"
                        )

                        # Classification report
                        st.subheader(
                            "Classification Report"
                        )

                        report = classification_report(
                            y_true,
                            predictions,
                            target_names=[
                                "Legitimate",
                                "Fraud"
                            ],
                            output_dict=True,
                            zero_division=0
                        )

                        report_df = pd.DataFrame(
                            report
                        ).transpose()

                        st.dataframe(
                            report_df,
                            use_container_width=True
                        )

                        # Confusion matrix
                        st.subheader("Confusion Matrix")

                        cm = confusion_matrix(
                            y_true,
                            predictions
                        )

                        cm_df = pd.DataFrame(
                            cm,
                            index=[
                                "Actual Legitimate",
                                "Actual Fraud"
                            ],
                            columns=[
                                "Predicted Legitimate",
                                "Predicted Fraud"
                            ]
                        )

                        st.dataframe(cm_df)

                        st.caption(
                            "Rows represent actual classes; "
                            "columns represent predicted classes."
                        )

                else:

                    st.warning(
                        "No actual Class column found. "
                        "Only prediction results are available; "
                        "actual evaluation metrics cannot be calculated."
                    )

                # --------------------------------------------------
                # 10. Download results
                # --------------------------------------------------

                st.divider()

                st.header("Download Results")

                csv = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Prediction Results",
                    data=csv,
                    file_name="fraud_predictions.csv",
                    mime="text/csv"
                )

                st.success(
                    "Transaction prediction completed successfully!"
                )

    except Exception as e:

        st.error(
            f"An error occurred: {e}"
        )

else:

    st.info(
        "Please upload a CSV file to start fraud detection."
    )
