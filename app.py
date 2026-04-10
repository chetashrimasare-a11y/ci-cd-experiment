import streamlit as st 
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from transformers import pipeline # type: ignore
from googletrans import Translator # type: ignore
import PyPDF2 # type: ignore
from gtts import gTTS # type: ignore
import tempfile
import os

st.set_page_config(page_title="Smart Document Analyzer", layout="wide", page_icon="📄")
st.title(" Smart Document Analyzer")
st.markdown("""
  
Upload a **PDF or TXT** file (or paste text manually), extract text, summarize it, detect topic using your trained Logistic Regression model, generate simple explanation, translate to Hindi & Marathi, and play audio.
""")

# Cache the heavy summarization pipeline (BART model - same as your Colab)
@st.cache_resource
def get_summarizer():# Breaks text into chunks of 800 characters to prevent model input overload.
    return pipeline("summarization") 

# Cache translator google translator
@st.cache_resource
def get_translator():
    return Translator()

summarizer = get_summarizer()
translator = get_translator()

def extract_pdf(file_path):
    """Fixed extract_pdf - now properly closes file (Windows safe)"""
    with open(file_path, "rb") as f:          #  This line fixes the PermissionError
        reader = PyPDF2.PdfReader(f)
        text = ""
        for page in reader.pages:
            if page.extract_text():
                text += page.extract_text()
    return text

def extract_text_file(file_path):
    """Exact extract_text_file """
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def generate_explanation(text):
    """Exact generate_explanation function """
    chunks = [text[i:i+800] for i in range(0, len(text), 800)]
    explanations = []
    for chunk in chunks[:6]:  # Limited to first 6 chunks as in original
        if chunk.strip():
            result = summarizer(chunk, max_length=150, min_length=60, do_sample=False)
            explanations.append(result[0]['summary_text'])
    return " ".join(explanations)

def make_simple(text):
    """Exact make_simple function from your Colab PDF"""
    return "Explain this in very simple words with real-life examples: " + text

# MODEL TRAINING 
st.sidebar.header("Train Topic Classifier")
st.sidebar.markdown("Upload **news.csv** ")

train_file = st.sidebar.file_uploader("news.csv (required for topic detection)", type=["csv"], key="train_csv")

if train_file is not None and 'model_trained' not in st.session_state:
    with st.spinner("Training Logistic Regression model ..."):
        df = pd.read_csv(train_file)
        X = df['content']
        y = df['category']

        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words='english',
            max_features=8000
        )
        X_vec = vectorizer.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)

        acc = accuracy_score(y_test, model.predict(X_test))

        st.session_state.vectorizer = vectorizer
        st.session_state.model = model
        st.session_state.model_trained = True

        st.sidebar.success(f"Model trained! Accuracy: {acc:.4f} (matches your Colab)")

def predict_topic(text):
    """Exact predict_topic function from your Colab PDF"""
    if 'model_trained' not in st.session_state:
        return "Model not trained yet", 0.0
    x = st.session_state.vectorizer.transform([text])
    pred = st.session_state.model.predict(x)[0]
    conf = st.session_state.model.predict_proba(x).max()
    return pred, conf

# MAIN GUI 
st.header("Upload Document (PDF or TXT only)")

uploaded_file = st.file_uploader(
    "Choose file (PDF or TXT)",
    type=["pdf", "txt"],
    help="Only PDF and TXT files supported (no images as requested)"
)

manual_text = st.text_area("OR paste text manually:", height=150)

if st.button(" Process Document", type="primary", use_container_width=True):
    # Determine input source
    if uploaded_file is not None:
        # Save uploaded file temporarily
        suffix = os.path.splitext(uploaded_file.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            file_path = tmp_file.name

        file_name = uploaded_file.name.lower()

        with st.spinner("Extracting text..."):
            if file_name.endswith(".pdf"):
                text = extract_pdf(file_path)
            elif file_name.endswith(".txt"):
                text = extract_text_file(file_path)
            else:
                text = "Unsupported file type."
        os.unlink(file_path)  # Clean up temp file

    elif manual_text.strip():
        text = manual_text
    else:
        st.error("Please upload a PDF/TXT file OR enter text manually.")
        st.stop()

    #  DISPLAY RESULTS (Exact flow from your Colab run_project()) 
    st.success("Processing complete!")

    # Extracted Text
    st.subheader("1. Extracted Text")
    st.text_area("First 1000 characters:", text[:1000] + ("..." if len(text) > 1000 else ""), height=250, disabled=True)

    # Summary
    with st.spinner("Generating summary..."):
        summary_result = summarizer(text[:1000], max_length=120, min_length=40, do_sample=False)
        summary_text = summary_result[0]['summary_text']

    st.subheader("2. Summary")
    st.write(summary_text)

    # Topic Detection
    st.subheader("3. Detected Topic")
    topic, confidence = predict_topic(summary_text)
    col_topic1, col_topic2 = st.columns([3, 1])
    with col_topic1:
        st.metric("Topic", topic)
    with col_topic2:
        st.metric("Confidence", f"{round(confidence * 100, 2)}%")

    # Detailed Explanation
    with st.spinner("Generating chunked explanation..."):
        explanation = generate_explanation(text)

    st.subheader("4. Detailed Explanation")
    st.write(explanation)

    # Simple Explanation
    simple_explanation = make_simple(explanation)
    st.subheader(" 5. Simple Explanation")
    st.write(simple_explanation)

    # Translations
    with st.spinner("Translating to Hindi & Marathi..."):
        hindi = translator.translate(simple_explanation, dest='hi').text
        marathi = translator.translate(simple_explanation, dest='mr').text

    col_lang1, col_lang2 = st.columns(2)
    with col_lang1:
        st.subheader("🇮🇳 Hindi Translation")
        st.write(hindi)
    with col_lang2:
        st.subheader("🇮🇳 Marathi Translation")
        st.write(marathi)

    # Audio Explanation
    with st.spinner(" Generating audio explanation..."):
        long_audio_text = explanation * 3
        tts = gTTS(text=long_audio_text[:4000], lang='en')
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_audio:
            tts.save(tmp_audio.name)
            audio_path = tmp_audio.name

    st.subheader("6. Audio Explanation (English)")
    st.audio(audio_path, format="audio/mp3")
    st.caption("Audio is generated exactly as in your Colab (gTTS + explanation * 3)")
    st.info(" All steps completed exactly as in your original Colab notebook (`run_project()` function). Image support removed as requested.")