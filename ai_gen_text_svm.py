import pandas as pd
from pycaret.classification import load_model, predict_model
import streamlit as st

# Set page configurations
st.set_page_config(page_title="AI Generated Text  Predictor", layout="centered")

# 1. Load the trained PyCaret model (cached so it only loads once)
@st.cache_resource
def get_model():
    # Make sure model is in the same directory as this script
    # ai_gen_text
    return load_model("ai_gen_text_svm")

model = get_model()

st.title("🏥 AI Generated Text  Prediction Dashboard")
#st.link_button("Go to kaggle completion page", "https://www.kaggle.com/competitions/prediksi-biaya-operasional-cabang-odp-b-2-2026")
st.write("Visit [Kaggle competition page](https://www.kaggle.com/competitions/kaggle-community-olympiad-ai-generated-text-generation/leaderboard) for more details.")

ai_gen_text_sample_train = pd.read_csv("ai_gen_text_sample_train.csv")
ai_gen_text_sample_test = pd.read_csv("ai_gen_text_sample_test.csv")

with st.expander("View Sample Train Data. Target column name: label , 1: AI generated, 0: Human written "):
    st.info("Copy & paste values below to test")
    st.dataframe(ai_gen_text_sample_train, hide_index=True, use_container_width=True)

with st.expander("View Sample Unseen Data"):
    st.info("Copy & paste values below to test")
    st.dataframe(ai_gen_text_sample_test, hide_index=True, use_container_width=True)

st.write("Fill out the client realted details below to check the AI Generated Text  prediction.")

# 2. Build the Form Interface
with st.form("prediction_form"):
    st.subheader("Text Inputs")
    col3, = st.columns(1)
    
    with col3:
        text = st.text_input("text", "tbh I didn't expect much from this restaurant but the pasta was fire.")     

    # Submit button for the form
    submit_button = st.form_submit_button("Predict AI Generated Text ")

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
        st.metric(label="AI Generated Text  Result", value=f"Prediction : {prediction_label}")
        # st.metric(label="Risk Status Result", value=f"Class: {prediction_label}")
        # st.metric(label="Prediction Confidence Scores", value=f"Class 0 Score:{prediction_score_0}, Class 1 Score:{prediction_score_1}")
        st.info("Few useful plots:")
        st.image("ai_gen_text_feature.png")
        st.image("ai_gen_text_matrix.png")
      
