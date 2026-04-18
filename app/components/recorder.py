import sounddevice as sd
import numpy as np
from utils.config import SR, SEGMENT_SECONDS

def record_audio():
    audio = sd.rec(int(SR * SEGMENT_SECONDS), samplerate=SR, channels=1, dtype='float32')
    sd.wait()
    return np.squeeze(audio)