import tensorflow as tf
from tensorflow.keras.utils import register_keras_serializable

@register_keras_serializable()
def compute_segment_mask(x):
    return tf.reduce_any(tf.math.not_equal(x, 0.0), axis=[2, 3, 4])

@register_keras_serializable()
def apply_attention_mask(inputs):
    att, mask = inputs
    very_negative = -1e9
    return tf.where(mask, att, very_negative * tf.ones_like(att))

@register_keras_serializable()
def sum_weighted_segments(x):
    return tf.reduce_sum(x, axis=1)