import streamlit as st
import os
import time
from components.layout import render_title, render_footer, render_waveform_gif
from components.recorder import record_audio
from components.prediction import run_inference
from utils.audio import MelBuffer
from utils.model import ChordModel
from utils.config import idx_to_chords

# Load custom CSS with dynamic path
css_path = os.path.join(os.path.dirname(__file__), 'assets', 'styles.css')
with open(css_path) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.set_page_config(page_title="🎸 Chord Classifier", page_icon="🎶", layout="centered")

render_title()
render_waveform_gif()

# --- Recording State Logic ---
if "recording" not in st.session_state:
    st.session_state["recording"] = False
if "mel_buffer" not in st.session_state:
    st.session_state["mel_buffer"] = MelBuffer()
if "model" not in st.session_state:
    st.session_state["model"] = ChordModel()
if "pred_history" not in st.session_state:
    st.session_state["pred_history"] = []

# --- Microphone Button ---
if st.session_state["recording"]:
    btn_label = "❌ Stop Recording"
    btn_color = "danger"
else:
    btn_label = "🎤 Start Recording"
    btn_color = "primary"

col1, col2, col3 = st.columns([1,2,1])
with col2:
    if st.button(btn_label, key="record_btn", help="Toggle recording"):
        st.session_state["recording"] = not st.session_state["recording"]

rec = st.session_state["recording"]

# --- Info Box ---
if rec:
    st.markdown('<div class="info-box">🔴 Recording... Streaming 1 second audio clips.</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="info-box">Press <b>Start Recording</b> to begin streaming audio.</div>', unsafe_allow_html=True)

# --- Live Prediction ---
if rec:
    audio = record_audio()
    preds, buffer = run_inference(audio, st.session_state["mel_buffer"], st.session_state["model"])
    chord_idx = preds.argmax()
    confidence = preds[chord_idx]
    chord_name = idx_to_chords[chord_idx] if chord_idx < len(idx_to_chords) else str(chord_idx)
    st.markdown(f'<div class="prediction">{chord_name}</div>', unsafe_allow_html=True)
    st.progress(float(confidence))
    # Optionally: show mel or history
    # Add to prediction history
    st.session_state["pred_history"].append({"chord": chord_name, "confidence": float(confidence)})
    if len(st.session_state["pred_history"]) > 5:
        st.session_state["pred_history"] = st.session_state["pred_history"][-5:]
    # Wait for 1 second, then rerun
    time.sleep(1)
    st.rerun()

show_mel = st.toggle("Show last Mel-spectrogram", value=False)
show_history = st.toggle("Show last 5 predictions", value=False)
if show_mel and rec:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6,2))
    plt.imshow(buffer[-1], aspect='auto', origin='lower')
    st.pyplot(plt)
if show_history:
    st.write(st.session_state["pred_history"][-5:])

render_footer()