import numpy as np
import librosa
from utils.config import SR, N_MELS, N_FFT, HOP_LENGTH, ROLLING_WINDOW

def audio_to_mel(audio):
    mel = librosa.feature.melspectrogram(
        y=audio, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # Ensure shape is (128, 63)
    if mel_db.shape != (N_MELS, 63):
        # Pad or trim time axis to 63
        if mel_db.shape[1] < 63:
            pad_width = 63 - mel_db.shape[1]
            mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)), mode='constant')
        else:
            mel_db = mel_db[:, :63]
    return mel_db.astype(np.float32)  # shape: (128, 63)

class MelBuffer:
    def __init__(self, window=ROLLING_WINDOW):
        self.window = window
        # Initialize buffer with 8 zero mel spectrograms (128, 63)
        self.buffer = [np.zeros((N_MELS, 63), dtype=np.float32) for _ in range(self.window)]

    def add(self, mel):
        # Only add if correct shape
        if mel.shape != (N_MELS, 63):
            print(f"Warning: Skipping mel with shape {mel.shape}")
            return
        if len(self.buffer) >= self.window:
            self.buffer.pop(0)
        self.buffer.append(mel)

    def get(self):
        # Always return a numpy array of shape (8, 128, 63)
        return np.stack(self.buffer, axis=0)
