from utils.audio import  audio_to_mel

def run_inference(audio, mel_buffer, model):
    mel = audio_to_mel(audio)
    mel_buffer.add(mel)
    buffer = mel_buffer.get()  # shape: (8, 128, 63)
    preds = model.predict(buffer)  # shape: (8,)
    return preds, buffer