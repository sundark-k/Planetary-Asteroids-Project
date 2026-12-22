import streamlit as st
import pandas as pd
import joblib
import os
import xgboost as xgb

st.set_page_config(
    page_title="Planetary Defense Analytics",
    page_icon="🌌",
    layout="wide"
)

st.title("🌌 Planetary Defense Analytics")

st.write("Welcome to the Asteroid Classification and Prediction App!")

st.success("Streamlit App Started Successfully!")

# Get project folder path
project_path = os.path.dirname(__file__)

# Load classification model
classification_model = xgb.XGBClassifier()
classification_model.load_model(
    os.path.join(project_path, "xgb_classification_model.json")
)

# Load regression model
regression_model = xgb.XGBRegressor()
regression_model.load_model(
    os.path.join(project_path, "xgb_regression_model.json")
)

# Load preprocessors
classification_preprocessor = joblib.load(
    os.path.join(project_path, "classification_preprocessor.pkl")
)

regression_preprocessor = joblib.load(
    os.path.join(project_path, "regression_preprocessor.pkl")
)
# Asteroid Input Form

st.divider()

st.header("🪨 Asteroid Details")

st.write("Enter the asteroid properties below to predict its PHA status and diameter.")

# Load asteroid dataset from Hugging Face
@st.cache_data
def load_asteroid_data():

    dataset_url = "https://huggingface.co/datasets/Sundareyy/planetary-asteroids-dataset/resolve/main/pha_dataset.csv"

    data = pd.read_csv(dataset_url)

    return data


data = load_asteroid_data()

# Check the 29 model input features
feature_columns = classification_preprocessor.feature_names_in_

st.subheader("Model Input Feature Details")

# Asteroid Input Form

feature_columns = classification_preprocessor.feature_names_in_

with st.form("asteroid_form"):

    st.subheader("Enter Asteroid Properties")

    input_values = {}

    columns = st.columns(3)

    for i, column in enumerate(feature_columns):

        with columns[i % 3]:

            if column == "orbit_id":
                default_value = str(data[column].mode()[0])

                input_values[column] = st.text_input(
                    column,
                    value=default_value
                )

            elif column == "equinox":
                input_values[column] = st.selectbox(
                    column,
                    data[column].dropna().unique()
                )

            else:
                default_value = float(data[column].median())

                input_values[column] = st.number_input(
                    column,
                    value=default_value
                )

    submitted = st.form_submit_button("Predict Asteroid Properties")
    
    if submitted:

        input_data = pd.DataFrame(
            [input_values],
            columns=feature_columns
        )

        # PHA Classification
        classification_input = classification_preprocessor.transform(input_data)
        pha_prediction = classification_model.predict(classification_input)[0]
        st.write("Preprocessed shape:", classification_input.shape)
        st.write("Expected features:", classification_model.n_features_in_)

        # Diameter Prediction
        regression_input = regression_preprocessor.transform(input_data)
        diameter_prediction = regression_model.predict(regression_input)[0]

        st.subheader("Prediction Results")

        if pha_prediction == 1:
            st.error("Potentially Hazardous Asteroid (PHA)")
        else:
            st.success("Non-Potentially Hazardous Asteroid")

        st.metric(
            "Predicted Asteroid Diameter",
            f"{diameter_prediction:.4f} km"
        )
