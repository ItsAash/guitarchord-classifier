import streamlit as st

def render_title():
    st.markdown('<div class="main-title">🎸 Chord Classifier</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Stream real-time audio and classify chords <span style="font-size:1.5em;">🔊</span></div>', unsafe_allow_html=True)

def render_waveform_gif():
    st.markdown('<img src="https://media.giphy.com/media/3o7aD2saalBwwftBIY/giphy.gif" class="wave-gif">', unsafe_allow_html=True)

def render_footer():
    st.markdown('<div class="footer">Made with <span style="color:#e25555;">&#10084;</span> using Streamlit &nbsp;|&nbsp; <span style="font-size:1.2em;">🎵</span></div>', unsafe_allow_html=True)