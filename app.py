import streamlit as st
import pickle
from tokenizer import stemming_tokenizer # Import the function from the tokenizer.py file
import time
from scipy.special import expit # IMPORT expit directly from scipy

# --- Page Configuration ---
st.set_page_config(
    page_title="AuthentiCheck",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed" # Sidebar is now collapsed by default and can be removed entirely
)

# --- Load Model and Vectorizer ---
@st.cache_resource
def load_model():
    try:
        with open('vectorizer.pkl', 'rb') as vectorizer_file:
            vectorizer = pickle.load(vectorizer_file)
        with open('model.pkl', 'rb') as model_file:
            model = pickle.load(model_file)
        return vectorizer, model
    except FileNotFoundError:
        return None, None

vectorizer, model = load_model()

# --- Custom CSS for a Refined High-Tech Theme ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Major+Mono+Display&family=Roboto+Mono:wght@400;700&display=swap');

    html, body, [class*="st-"] {
        font-family: 'Roboto Mono', monospace;
    }

    /* Animated Grid Background */
    .stApp {
        background-color: #010409;
        background-image: 
            linear-gradient(rgba(13, 17, 23, 0.95), rgba(13, 17, 23, 0.95)),
            linear-gradient(0deg, transparent 24%, rgba(34, 255, 255, 0.05) 25%, rgba(34, 255, 255, 0.05) 26%, transparent 27%, transparent 74%, rgba(34, 255, 255, 0.05) 75%, rgba(34, 255, 255, 0.05) 76%, transparent 77%, transparent),
            linear-gradient(90deg, transparent 24%, rgba(34, 255, 255, 0.05) 25%, rgba(34, 255, 255, 0.05) 26%, transparent 27%, transparent 74%, rgba(34, 255, 255, 0.05) 75%, rgba(34, 255, 255, 0.05) 76%, transparent 77%, transparent);
        background-size: 100% 100%, 50px 50px, 50px 50px;
        background-position: 0 0, 0 0, 0 0;
        animation: moveGrid 4s linear infinite;
    }

    @keyframes moveGrid {
        from { background-position: 0 0, 0 0, 0 0; }
        to { background-position: 0 0, -50px -50px, -50px -50px; }
    }

    /* Title styling with a unique font and reduced glow */
    h1 {
        font-family: 'Major Mono Display', monospace;
        color: #00ffff;
        text-align: center;
        text-shadow: 0 0 5px #00ffff, 0 0 10px #00ffff; /* Reduced glow */
    }

    /* Text area styling */
    .stTextArea>div>div>textarea {
        background-color: rgba(13, 17, 23, 0.8);
        color: #e0e0e0;
        border-radius: 0px;
        border: 1px solid #00ffff;
        box-shadow: 0 0 8px rgba(0, 255, 255, 0.2) inset; /* Reduced glow */
    }

    /* Button styling */
    .stButton>button {
        display: block;
        margin: 1.5rem auto 0 auto;
        background-color: transparent;
        color: #00ffff;
        border-radius: 0px;
        padding: 12px 35px;
        border: 2px solid #00ffff;
        font-family: 'Major Mono Display', monospace;
        font-size: 18px;
        font-weight: 700;
        transition: all 0.3s ease;
        box-shadow: 0 0 8px rgba(0, 255, 255, 0.3); /* Reduced glow */
    }
    .stButton>button:hover {
        background-color: #00ffff;
        color: #010409;
        box-shadow: 0 0 15px rgba(0, 255, 255, 0.6); /* Slightly more glow on hover */
    }

    /* Result styling */
    .result-container {
        margin-top: 2rem;
        text-align: center;
    }
    .result-text {
        font-family: 'Roboto Mono', monospace; /* UPDATED FONT */
        font-size: 2.2em; /* Adjusted font size */
        padding: 1rem;
        display: inline-block;
        font-weight: 700; /* Bolder text */
    }
    .confidence-text {
        font-size: 0.6em;
        font-weight: 400;
        opacity: 0.8;
    }
    .real-news-text {
        color: #00ff7f; /* Spring Green */
        text-shadow: 0 0 8px #00ff7f, 0 0 12px #00ff7f; /* Reduced glow */
    }
    .fake-news-text {
        color: #ff4d4d; /* Bright Red */
        text-shadow: 0 0 8px #ff4d4d, 0 0 12px #ff4d4d; /* Reduced glow */
    }
    
    /* Hide the sidebar */
    .st-emotion-cache-16txtl3 {
        display: none;
    }

</style>
""", unsafe_allow_html=True)


# --- Main Application ---
st.title("AuthentiCheck")

if model is None or vectorizer is None:
    st.error("Model or vectorizer not found. Please run the training script `fake_news_detector.py` first.")
else:
    user_input = st.text_area("", height=250, placeholder="Initiate verification... paste news text here.")

    if st.button("Analyze"):
        if user_input:
            with st.spinner('Analyzing data stream...'):
                # Vectorize the user input
                input_vectorized = vectorizer.transform([user_input])
                
                # Make a prediction and get probabilities
                prediction = model.predict(input_vectorized)
                # The decision_function gives a confidence score
                confidence_score = model.decision_function(input_vectorized)
                
                # Convert the score to a percentage
                # Using scipy's expit (logistic sigmoid) to map score to a 0-1 range
                probability = expit(confidence_score[0]) # FIXED: Use expit from scipy
                
                # Simulate a short delay for a better UX
                time.sleep(1)

            # Display the result
            st.markdown('<div class="result-container">', unsafe_allow_html=True)
            if prediction[0] == 1:
                confidence_percent = probability * 100
                st.markdown(f'<span class="result-text real-news-text">Status: Verified REAL<br><span class="confidence-text">Confidence: {confidence_percent:.2f}%</span></span>', unsafe_allow_html=True)
            else:
                confidence_percent = (1 - probability) * 100
                st.markdown(f'<span class="result-text fake-news-text">Status: Anomaly Detected (FAKE)<br><span class="confidence-text">Confidence: {confidence_percent:.2f}%</span></span>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.warning("Input required. Please provide text for analysis.")

# --- Expander for Project Info ---
with st.expander("About This Project"):
    st.write("""
        This application uses a machine learning model to detect fake news.
        The model is a `PassiveAggressiveClassifier` trained on the WELFake dataset.
    """)
    st.write("""
        **How It Works:**
        1.  **Input Text:** You provide a news article's text.
        2.  **Preprocessing:** The text is cleaned and vectorized using TF-IDF.
        3.  **Prediction:** The trained model analyzes the numerical data and predicts whether the news is real or fake.
    """)
    st.write("UI Design: Cyberpunk Theme")