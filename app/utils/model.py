import tensorflow as tf
import numpy as np
from .config import MODEL_PATH
from .custom_func import compute_segment_mask, apply_attention_mask, sum_weighted_segments

# Import your custom layers/functions here
# from my_custom_layers import AttentionLayer

class ChordModel:
    def __init__(self, model_path=MODEL_PATH):
        self.model = tf.keras.models.load_model(
            model_path,
            custom_objects={
                "compute_segment_mask": compute_segment_mask,
                "apply_attention_mask": apply_attention_mask,
                "sum_weighted_segments": sum_weighted_segments,
            }
        )

    def predict(self, mel_buffer):
        x = np.stack(mel_buffer, axis=0)        # (8, 128, 63)
        x = np.expand_dims(x, axis=0)           # (1, 8, 128, 63)
        x = np.expand_dims(x, axis=-1)          # (1, 8, 128, 63, 1)
        preds = self.model.predict(x)
        return preds[0]