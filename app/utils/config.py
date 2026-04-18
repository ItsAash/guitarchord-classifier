idx_to_chords = ["Am", "Bb", "Bdim", "C", "Dm", "Em", "F", "G"]
SR = 16000
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 256  # ~1s for 22050Hz, 128 mels, 63 frames
SEGMENT_SECONDS = 1
ROLLING_WINDOW = 8
MODEL_PATH = "models/best_model.keras"