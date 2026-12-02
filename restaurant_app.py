import pandas as pd
from pycaret.regression import load_model, predict_model
import streamlit as st
import streamlit.components.v1 as components

# Set page configurations
st.set_page_config(page_title="Popularity Score of Restaurant Dishes Predictor", layout="wide")

# 1. Load the trained PyCaret model (cached so it only loads once)
@st.cache_resource
def get_model():
    # Make sure model is in the same directory as this script
    # restaurant_app
    return load_model("restaurant_app_catboost")

model = get_model()

st.title("🏥 Popularity Score of Restaurant Dishes Prediction Dashboard")
#st.link_button("Go to kaggle completion page", "https://www.kaggle.com/competitions/prediksi-biaya-operasional-cabang-odp-b-2-2026")
st.write("Visit [Kaggle competition page](https://www.kaggle.com/competitions/app-of-deep-learning-wustl-summer-2026) for more details.")

restaurant_app_sample_train = pd.read_csv("restaurant_app_sample_train.csv")
restaurant_app_sample_test = pd.read_csv("restaurant_app_sample_test.csv")

with st.expander("View Sample Train Data. Target column name: subject"):
    st.info("chose rows from below selection box to test model")
    st.dataframe(restaurant_app_sample_train, hide_index=True, use_container_width=True)

with st.expander("View Sample Unseen Data"):
    st.info("chose rows from below selection box to test model")
    st.dataframe(restaurant_app_sample_test, hide_index=True, use_container_width=True)

# st.write("Fill out the client realted details below to check the Popularity Score of Restaurant Dishes prediction.")

# 1. Let user choose between Train or Test sample
dataset_choice = st.radio("Choose dataset:", ["Train", "Test"], horizontal=True)
sample_df = restaurant_app_sample_train if dataset_choice == "Train" else restaurant_app_sample_test

# sample_df = elec_gen_sample_train  #for only train case. for both cases see above.

# 2. Let the user pick a row index
selected_idx = st.selectbox("Select a row to predict:", sample_df.index)
selected_row = sample_df.loc[selected_idx]

left_col, right_col = st.columns([2, 1])

with left_col:
    # 1. Reserve a spot ABOVE the form
    result_box = st.empty()

with right_col:
    # 3. Dynamically build the form with all columns from that row
    with st.form("prediction_form"):
    
        # Submit button for the form
        submit_button = st.form_submit_button(label="🚀 Predict",type="primary")
        st.write("Selected data is ...",dataset_choice,", row is...",selected_idx)
        
        user_inputs = {}
        
        for col in sample_df.columns:
            val = selected_row[col]
            is_null = pd.isna(val)
            
            if pd.api.types.is_integer_dtype(sample_df[col]):
                user_inputs[col] = st.number_input(col, value=None if is_null else int(val), step=1)
            elif pd.api.types.is_float_dtype(sample_df[col]):
                user_inputs[col] = st.number_input(col, value=None if is_null else float(val), step=0.01)
            else:
                user_inputs[col] = st.text_input(col, value="" if is_null else str(val)) 
    
        # # Submit button for the form  #this button moved to top of form.
        # submit_button = st.form_submit_button("Predict")

# 3. Handle Prediction Logic upon form submission
if submit_button:
    # Compile the form inputs into a dictionary matching your PyCaret model's features
    # input_data = {'text': text}    
    
    # Convert input dict to DataFrame
    df = pd.DataFrame([user_inputs])
    
    # with st.spinner("Calculating risk..."):
    with result_box.container():        
        # Make the prediction using PyCaret
        # predictions = predict_model(model, data=df,round=2,raw_score=True)
        predictions = predict_model(model, data=df,round=2)
        prediction_label = predictions["prediction_label"].iloc[0]
        # prediction_score_1 = predictions["prediction_score_1"].iloc[0]
        # prediction_score_0 = predictions["prediction_score_0"].iloc[0]
        
        # Display the result to the user
        st.success("### Prediction Complete!")
        st.metric(label="Popularity Score of Restaurant Dishes Result", value=f"dish_market_success_score: {prediction_label}")
        # st.metric(label="Risk Status Result", value=f"Class: {prediction_label}")
        # st.metric(label="Prediction Confidence Scores", value=f"Class 0 Score:{prediction_score_0}, Class 1 Score:{prediction_score_1}")
        st.info("Few useful plots:")
        st.image("restaurant_app_feature.png")
        st.image("restaurant_app_error.png")
        st.image("restaurant_app_residuals.png")
      
