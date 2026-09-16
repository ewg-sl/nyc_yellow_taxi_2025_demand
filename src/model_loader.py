"""
Загрузка модели и сопутствующих артефактов для инференса.
Определяет все кастомные слои и функции, использованные при обучении.
"""
import os
import joblib
import tensorflow as tf
import keras
from tensorflow.keras.models import load_model
from tcn import TCN


@keras.saving.register_keras_serializable(package='Custom')
class SqueezeAxis1(keras.layers.Layer):
    """Убирает ось длины 1: (batch, 1, emb_dim) -> (batch, emb_dim)."""
    def call(self, x):
        return tf.squeeze(x, axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[2])


@keras.saving.register_keras_serializable(package='Custom')
class ClipOutput(keras.layers.Layer):
    """Ограничивает выход значениями [min_val, max_val]."""
    def __init__(self, min_val=0.0, max_val=8.0, **kwargs):
        super().__init__(**kwargs)
        self.min_val = min_val
        self.max_val = max_val

    def call(self, x):
        return tf.clip_by_value(x, self.min_val, self.max_val)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        config = super().get_config()
        config.update({'min_val': self.min_val, 'max_val': self.max_val})
        return config


@keras.saving.register_keras_serializable(package='Custom')
def weighted_mae_loss(y_true, y_pred):
    y_true_orig = tf.math.expm1(y_true)
    y_pred_orig = tf.math.expm1(y_pred)
    y_pred_orig = tf.maximum(y_pred_orig, 0.0)
    weights = tf.math.sqrt(y_true_orig + 1.0)
    return tf.reduce_mean(weights * tf.abs(y_true_orig - y_pred_orig))


@keras.saving.register_keras_serializable(package='Custom')
def mae_original(y_true, y_pred):
    y_true_orig = tf.math.expm1(y_true)
    y_pred_orig = tf.math.expm1(y_pred)
    y_pred_orig = tf.maximum(y_pred_orig, 0.0)
    return tf.reduce_mean(tf.abs(y_true_orig - y_pred_orig))


@keras.saving.register_keras_serializable(package='Custom')
def wape_original(y_true, y_pred):
    y_true_orig = tf.math.expm1(y_true)
    y_pred_orig = tf.math.expm1(y_pred)
    y_pred_orig = tf.maximum(y_pred_orig, 0.0)
    num = tf.reduce_sum(tf.abs(y_true_orig - y_pred_orig))
    den = tf.maximum(tf.reduce_sum(tf.abs(y_true_orig)), 1.0)
    return num / den * 100


def load_artifacts(artifacts_dir: str):
    """Загружает модель, scaler и metadata из папки artifacts/."""
    custom_objects = {
        'TCN': TCN,
        'SqueezeAxis1': SqueezeAxis1,
        'ClipOutput': ClipOutput,
        'weighted_mae_loss': weighted_mae_loss,
        'mae_original': mae_original,
        'wape_original': wape_original,
    }

    model = load_model(
        os.path.join(artifacts_dir, 'best_model.keras'),
        custom_objects=custom_objects,
        compile=False,          
    )
    scaler = joblib.load(os.path.join(artifacts_dir, 'scaler.pkl'))
    metadata = joblib.load(os.path.join(artifacts_dir, 'metadata.pkl'))
    return model, scaler, metadata