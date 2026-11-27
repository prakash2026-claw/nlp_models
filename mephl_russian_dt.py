import pandas as pd
from pycaret.classification import load_model, predict_model
import streamlit as st

# Set page configurations
st.set_page_config(page_title="Item Category From Description Predictor", layout="centered")

# 1. Load the trained PyCaret model (cached so it only loads once)
@st.cache_resource
def get_model():
    # Make sure model is in the same directory as this script
    # mephl_russian
    return load_model("mephl_russian_dt")

model = get_model()

st.title("🏥 Item Category From Description Prediction Dashboard")
#st.link_button("Go to kaggle completion page", "https://www.kaggle.com/competitions/prediksi-biaya-operasional-cabang-odp-b-2-2026")
st.write("Visit [Kaggle competition page](https://www.kaggle.com/competitions/mephi-product-title-subject-detection/leaderboard) for more details.")

mephl_russian_sample_train = pd.read_csv("mephl_russian_sample_train.csv")
mephl_russian_sample_test = pd.read_csv("mephl_russian_sample_test.csv")

with st.expander("View Sample Train Data. Target column name: subject"):
    st.info("Copy & paste values below to test")
    st.dataframe(mephl_russian_sample_train, hide_index=True, use_container_width=True)

with st.expander("View Sample Unseen Data"):
    st.info("Copy & paste values below to test")
    st.dataframe(mephl_russian_sample_test, hide_index=True, use_container_width=True)

st.write("Fill out the client realted details below to check the Item Category From Description prediction.")

# 2. Build the Form Interface
with st.form("prediction_form"):
    st.subheader("Text Inputs")
    col3,col4 = st.columns(2)
    
    with col3:
        text = st.text_input("text", "Брюки с заниженной посадкой в молочном цвете")     

    with col4:

    # Submit button for the form
    submit_button = st.form_submit_button("Predict Item Category From Description")

# 3. Handle Prediction Logic upon form submission
if submit_button:
    # Compile the form inputs into a dictionary matching your PyCaret model's features
    input_data = {'text': text}    
    
    # Convert input dict to DataFrame
    df = pd.DataFrame([input_data])
    
    with st.spinner("Calculating risk..."):
        # Make the prediction using PyCaret
        predictions = predict_model(model, data=df,round=2,raw_score=True)
        # predictions = predict_model(model, data=df,round=2)
        prediction_label = predictions["prediction_label"].iloc[0]
        # prediction_score_1 = predictions["prediction_score_1"].iloc[0]
        # prediction_score_0 = predictions["prediction_score_0"].iloc[0]
        
        # Display the result to the user
        st.success("### Prediction Complete!")
        st.metric(label="Item Category From Description Result", value=f"Response: {prediction_label}")
        # st.metric(label="Risk Status Result", value=f"Class: {prediction_label}")
        # st.metric(label="Prediction Confidence Scores", value=f"Class 0 Score:{prediction_score_0}, Class 1 Score:{prediction_score_1}")
        st.info("Few useful plots:")
        st.image("mephl_russian_feature.png")
      
