import streamlit as st
import librosa
import numpy as np
import joblib
import os

# --- Page Configuration ---
st.set_page_config(page_title="Carnatic Emotion AI", page_icon="🎵", layout="centered")

# --- Bilingual Dictionaries ---
lang_dict = {
    "English": {
        "title": "🎵 Carnatic Music Emotion Classifier",
        "subtitle": "Audio analysis using MFCC, Chroma STFT, and Spectral Contrast",
        "sidebar_title": "Settings",
        "upload_prompt": "Upload a Carnatic music audio file (.wav, .mp3)",
        "analyze_btn": "Analyze Emotion",
        "analyzing": "Analyzing audio features...",
        "prediction": "Predicted Emotion:",
        "confidence": "Class Probabilities:",
        "error": "Failed to extract features. Please try a different audio file.",
        "emotions": {"angry": "Angry", "happy": "Happy", "relax": "Relax", "sad": "Sad"}
    },
    "Tamil": {
        "title": "🎵 கர்நாடக இசை உணர்வு வகைப்படுத்தி",
        "subtitle": "MFCC, Chroma STFT மற்றும் Spectral Contrast மூலம் ஆடியோ பகுப்பாய்வு",
        "sidebar_title": "அமைப்புகள்",
        "upload_prompt": "கர்நாடக இசை ஆடியோ கோப்பைப் பதிவேற்றவும் (.wav, .mp3)",
        "analyze_btn": "உணர்வைக் கணிக்கவும்",
        "analyzing": "ஆடியோ அம்சங்கள் பகுப்பாய்வு செய்யப்படுகின்றன...",
        "prediction": "கணிக்கப்பட்ட உணர்வு:",
        "confidence": "வகுப்பு நிகழ்தகவுகள் (Probabilities):",
        "error": "அம்சங்களைப் பிரித்தெடுக்க முடியவில்லை. வேறு கோப்பை முயற்சிக்கவும்.",
        "emotions": {"angry": "கோபம் (Angry)", "happy": "மகிழ்ச்சி (Happy)", "relax": "அமைதி (Relax)", "sad": "சோகம் (Sad)"}
    }
}

# --- Load Models ---
@st.cache_resource
def load_models():
    scaler = joblib.load('carnatic_scaler.pkl')
    model = joblib.load('carnatic_svm_model.pkl')
    return scaler, model

scaler, svm_model = load_models()

# --- Feature Extraction Function ---
def extract_carnatic_features(audio_data, sr):
    try:
        mfccs = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=20)
        mfccs_mean = np.mean(mfccs.T, axis=0)
        
        chroma = librosa.feature.chroma_stft(y=audio_data, sr=sr)
        chroma_mean = np.mean(chroma.T, axis=0)
        
        contrast = librosa.feature.spectral_contrast(y=audio_data, sr=sr)
        contrast_mean = np.mean(contrast.T, axis=0)
        
        return np.hstack([mfccs_mean, chroma_mean, contrast_mean])
    except Exception as e:
        return None

# --- UI Layout ---
# Sidebar for Language Selection
st.sidebar.title("Language / மொழி")
language = st.sidebar.radio("", ["English", "Tamil"])
t = lang_dict[language] # Get translations

st.sidebar.markdown("---")
st.sidebar.write(t["sidebar_title"])
st.sidebar.info("This model is trained on an 80-song dataset using Support Vector Machines (SVM).")

# Main Content
st.title(t["title"])
st.markdown(f"**{t['subtitle']}**")
st.markdown("---")

uploaded_file = st.file_uploader(t["upload_prompt"], type=['wav', 'mp3'])

if uploaded_file is not None:
    # Display the audio player
    st.audio(uploaded_file, format='audio/wav')
    
    if st.button(t["analyze_btn"], type="primary"):
        with st.spinner(t["analyzing"]):
            # Load audio using librosa
            y, sr = librosa.load(uploaded_file, duration=30)
            
            # Extract features
            features = extract_carnatic_features(y, sr)
            
            if features is not None:
                features_reshaped = features.reshape(1, -1)
                features_scaled = scaler.transform(features_reshaped)
                
                # Predict
                probs = svm_model.predict_proba(features_scaled)[0]
                predicted_idx = np.argmax(probs)
                predicted_emotion_raw = svm_model.classes_[predicted_idx]
                
                # Translate prediction
                translated_emotion = t["emotions"][predicted_emotion_raw.lower()]
                
                # Display Results
                st.success(f"### {t['prediction']} {translated_emotion}")
                st.markdown(f"#### {t['confidence']}")
                
                # Create neat progress bars for researchers to see model confidence
                for label, prob in zip(svm_model.classes_, probs):
                    translated_label = t["emotions"][label.lower()]
                    col1, col2 = st.columns([1, 4])
                    with col1:
                        st.write(f"**{translated_label}**")
                    with col2:
                        st.progress(float(prob), text=f"{(prob*100):.1f}%")
            else:
                st.error(t["error"])