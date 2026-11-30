
import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Flash Flood Risk for Hilly Terrain",
    page_icon="🌊",
    layout="wide"
)

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

DATA_PATH = "data/prepared_flood_data.csv"
MODEL_PATH = "models/best_flood_model.pkl"
ENCODER_PATH = "models/label_encoder.pkl"
FEATURE_PATH = "models/feature_columns.pkl"

# --------------------------------------------------
# LOAD SAVED FILES
# --------------------------------------------------

@st.cache_resource
def load_model_files():
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    features = joblib.load(FEATURE_PATH)
    return model, encoder, features


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


# --------------------------------------------------
# CHECK REQUIRED FILES
# --------------------------------------------------

required_files = [
    DATA_PATH,
    MODEL_PATH,
    ENCODER_PATH,
    FEATURE_PATH
]

missing_files = [
    path for path in required_files
    if not os.path.exists(path)
]

if missing_files:
    st.error("Some required project files are missing:")
    for path in missing_files:
        st.write("- " + path)
    st.stop()

model, encoder, feature_columns = load_model_files()
df = load_dataset()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🌊 Flood Risk System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Dataset Analysis",
        "Model Evaluation",
        "Flood Classification",
        "Explainable AI"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("INT395 | Machine Learning Project")
st.sidebar.caption("Flash Flood Risk for Hilly Terrain")

# --------------------------------------------------
# PROJECT OVERVIEW
# --------------------------------------------------

if page == "Project Overview":

    st.title("🌊 Flash Flood Risk for Hilly Terrain")

    st.subheader(
        "Machine Learning-Based Flood Severity Classification"
    )

    st.write(
        "This project uses machine learning techniques to "
        "classify recorded flood events into Flood and Severe Flood "
        "categories using catchment, terrain, soil and climate "
        "characteristics."
    )

    st.warning(
        "Research limitation: The available dataset contains "
        "recorded flood events. This system classifies the severity "
        "of recorded events; it does not predict whether a flood "
        "will occur on a future day."
    )

    st.markdown("### Project statistics")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Flood Events", f"{len(df):,}")
    col2.metric("Catchment Stations", f"{df['GaugeID'].nunique():,}")
    col3.metric("Input Features", len(feature_columns))
    col4.metric("ML Models Compared", "3")

    st.markdown("---")

    st.markdown("### Machine Learning Algorithms")

    c1, c2, c3 = st.columns(3)

    c1.info("**Decision Tree**\n\nTree-based classification model.")
    c2.success("**Random Forest**\n\nSelected model based on Macro F1.")
    c3.info("**Gradient Boosting**\n\nEnsemble learning classifier.")

    st.markdown("### Explainable AI Techniques")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**SHAP**")
        st.write(
            "Explains how input features influence model predictions."
        )

    with c2:
        st.markdown("**LIME**")
        st.write(
            "Explains the factors contributing to an individual prediction."
        )

# --------------------------------------------------
# DATASET ANALYSIS
# --------------------------------------------------

elif page == "Dataset Analysis":

    st.title("📊 Dataset Analysis")

    st.write(
        "The system uses the INDOFLOODS flood event and "
        "catchment characteristics datasets."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Features", len(feature_columns))
    col3.metric("Unique Gauges", df["GaugeID"].nunique())

    st.markdown("### Flood Type Distribution")

    counts = df["Flood Type"].value_counts()

    st.bar_chart(counts)

    st.markdown("### Flood Type Summary")

    st.dataframe(
        counts.rename("Number of Events").reset_index(),
        
        use_container_width=True
    )

    st.markdown("### Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.markdown("### Missing Values")

    missing = df[feature_columns].isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    if len(missing) > 0:
        st.dataframe(
            missing.rename("Missing Values"),
            use_container_width=True
        )
    else:
        st.success("No missing values in the selected input features.")

# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

elif page == "Model Evaluation":

    st.title("📈 Model Evaluation")

    st.write(
        "The saved Random Forest model is evaluated using "
        "a gauge-based train-test split."
    )

    groups = df["GaugeID"]
    y = df["Flood Type"]

    current_encoder = LabelEncoder()
    y_encoded = current_encoder.fit_transform(y)

    X = df[feature_columns]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y_encoded, groups)
    )

    X_test = X.iloc[test_idx]
    y_test = y_encoded[test_idx]

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    balanced_acc = balanced_accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("Balanced Accuracy", f"{balanced_acc * 100:.2f}%")
    col3.metric("Macro F1", f"{macro_f1:.4f}")

    st.markdown("### Classification Report")

    report = classification_report(
        y_test,
        predictions,
        target_names=current_encoder.classes_,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose().round(3),
        use_container_width=True
    )

    st.markdown("### Confusion Matrix")

    cm = confusion_matrix(y_test, predictions)

    fig, ax = plt.subplots(figsize=(7, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=current_encoder.classes_
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title("Random Forest Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Evaluation uses the same 80:20 group-based split "
        "used during model training."
    )

    st.markdown("### Model Comparison")

    comparison = pd.DataFrame({
        "Model": [
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting"
        ],
        "Macro F1": [
            0.4071,
            0.5575,
            0.4910
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        comparison.set_index("Model")
    )

    st.caption(
        "The comparison scores are from the recorded training "
        "experiment. The Random Forest is selected based on Macro F1."
    )

# --------------------------------------------------
# FLOOD CLASSIFICATION
# --------------------------------------------------


elif page == "Flood Classification":

    st.title("🔍 Flood Severity Classification")

    st.write(
        "Upload a CSV file containing input features to classify "
        "recorded flood events using the trained Random Forest model."
    )

    st.info(
        "Your CSV must contain the same input feature columns used "
        "during training. Extra columns are ignored."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"],
        key="flood_classification_upload"
    )

    # Store uploaded data separately from the uploader widget
    if uploaded_file is not None:
        try:
            st.session_state["flood_classification_data"] = pd.read_csv(
                uploaded_file
            )
            st.session_state["flood_classification_filename"] = (
                uploaded_file.name
            )
        except Exception as error:
            st.error(f"Unable to read CSV: {error}")

    # Display saved data even after switching dashboard pages
    if "flood_classification_data" in st.session_state:

        try:
            input_df = st.session_state["flood_classification_data"]

            st.caption(
                "Uploaded file: "
                + st.session_state["flood_classification_filename"]
            )

            missing_columns = [
                col for col in feature_columns
                if col not in input_df.columns
            ]

            if missing_columns:

                st.error(
                    "Your file is missing these required features:"
                )
                st.write(missing_columns)

            elif input_df.empty:

                st.warning("The uploaded CSV contains no records.")

            else:

                input_features = input_df[feature_columns].copy()

                predictions = model.predict(input_features)
                probabilities = model.predict_proba(input_features)

                results = input_df.copy()

                results["Predicted Flood Type"] = encoder.inverse_transform(
                    predictions
                )

                for index, class_name in enumerate(encoder.classes_):
                    results[
                        f"Probability - {class_name}"
                    ] = probabilities[:, index]

                st.success("Classification completed!")

                st.markdown("### Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                st.download_button(
                    "Download Prediction Results",
                    data=results.to_csv(index=False).encode("utf-8"),
                    file_name="flood_classification_results.csv",
                    mime="text/csv"
                )

        except Exception as error:
            st.error(f"Unable to process the uploaded CSV: {error}")

# --------------------------------------------------
# EXPLAINABLE AI
# --------------------------------------------------

elif page == "Explainable AI":

    st.title("🧠 Explainable Artificial Intelligence")

    st.write(
        "SHAP and LIME are used to understand how the "
        "trained Random Forest model makes its predictions."
    )

    st.markdown("### SHAP - Global Feature Explanation")

    shap_path = "visualizations/shap_summary.png"
    shap_bar_path = "visualizations/shap_feature_importance.png"

    if os.path.exists(shap_path):
        st.image(
            shap_path,
            caption="SHAP Summary Plot",
            use_container_width=True
        )
    else:
        st.warning("SHAP summary image is not available.")

    if os.path.exists(shap_bar_path):
        st.image(
            shap_bar_path,
            caption="SHAP Feature Importance",
            use_container_width=True
        )
    else:
        st.warning("SHAP feature importance image is not available.")

    st.markdown("---")

    st.markdown("### LIME - Individual Prediction Explanation")

    lime_path = "visualizations/lime_explanation.png"
    lime_text_path = "visualizations/lime_explanation.txt"

    if os.path.exists(lime_path):
        st.image(
            lime_path,
            caption="LIME Individual Prediction Explanation",
            use_container_width=True
        )
    else:
        st.warning("LIME explanation image is not available.")

    if os.path.exists(lime_text_path):

        with open(
            lime_text_path,
            "r",
            encoding="utf-8"
        ) as file:
            lime_text = file.read()

        with st.expander("View LIME explanation details"):
            st.text(lime_text)

    st.markdown("---")

    st.info(
        "SHAP provides global feature influence information, "
        "while LIME explains one individual prediction. "
        "These techniques explain model behaviour; they do not "
        "increase model accuracy."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.markdown("---")
st.sidebar.caption("Flash Flood Risk for Hilly Terrain")
st.sidebar.caption("Machine Learning + Explainable AI")
