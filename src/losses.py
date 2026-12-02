"""BCE + Tversky loss."""
import tensorflow as tf
from .config import BCE_WEIGHT, TVERSKY_ALPHA, TVERSKY_BETA, TVERSKY_SMOOTH

def bce_tversky_loss(bce_weight=BCE_WEIGHT, alpha=TVERSKY_ALPHA,
                     beta=TVERSKY_BETA, smooth=TVERSKY_SMOOTH):
    bce_fn = tf.keras.losses.BinaryCrossentropy()

    def loss(y_true, y_pred):
        y_true = tf.reshape(tf.cast(y_true, tf.float32), [-1, 1])
        y_pred = tf.reshape(tf.cast(y_pred, tf.float32), [-1, 1])
        tp = tf.reduce_sum(y_true * y_pred)
        fp = tf.reduce_sum((1.0 - y_true) * y_pred)
        fn = tf.reduce_sum(y_true * (1.0 - y_pred))
        tv = 1.0 - (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
        return bce_weight * bce_fn(y_true, y_pred) + (1.0 - bce_weight) * tv

    return loss
