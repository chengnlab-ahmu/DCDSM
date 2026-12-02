"""Periodic embeddings and FT-Transformer encoders for DCDSM."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from .config import (FT_D_MODEL, FT_NUM_HEADS, FT_NUM_BLOCKS, FT_FFN_DIM,
    FT_ATTENTION_DROPOUT, FT_FFN_DROPOUT, FT_RESIDUAL_DROPOUT,
    PERIODIC_N_FREQUENCIES, PERIODIC_FREQUENCY_SIGMA, PERIODIC_USE_RELU,
    FUSION_D_MODEL, FUSION_NUM_HEADS, FUSION_DROPOUT, LEARNING_RATE, DECISION_THRESHOLD)
from .fusion import fusion_bidirectional_cross_attention
from .losses import bce_tversky_loss

@tf.keras.utils.register_keras_serializable(package='DCDSM')
class NumericalFeatureTokenizer(layers.Layer):
    """Independent parameters per feature: t_j = x_j * w_j + b_j; (B,F,1) -> (B,F,d)."""
    def __init__(self, d_model=64, **kwargs):
        super().__init__(**kwargs)
        self.d_model = int(d_model)

    def build(self, input_shape):
        if len(input_shape) != 3 or input_shape[-1] != 1:
            raise ValueError('Tokenizer expects (batch, n_features, 1)')
        n_features = int(input_shape[1])
        bound = self.d_model ** -0.5
        self.feature_weight = self.add_weight(
            name='feature_weight', shape=(n_features, self.d_model),
            initializer=tf.keras.initializers.RandomUniform(-bound, bound),
            trainable=True)
        self.feature_bias = self.add_weight(
            name='feature_bias', shape=(n_features, self.d_model),
            initializer=tf.keras.initializers.RandomUniform(-bound, bound),
            trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        return inputs * self.feature_weight + self.feature_bias

    def get_config(self):
        return {**super().get_config(), 'd_model': self.d_model}


@tf.keras.utils.register_keras_serializable(package='DCDSM')
class PeriodicFeatureTokenizer(layers.Layer):
    """Feature-wise periodic encoding following Gorishniy et al. (NeurIPS 2022, Sec. 3.3).

    x_j -> [cos(2*pi*c_{j,:}*x_j), sin(2*pi*c_{j,:}*x_j)]
        -> feature-specific linear projection -> optional ReLU -> (B,F,d_model).
    The design follows PeriodicEmbeddings(lite=False), with ReLU enabled by default for PLR.
    """
    def __init__(self, d_model=64, n_frequencies=16,
                 frequency_sigma=0.01, activation=True, **kwargs):
        super().__init__(**kwargs)
        self.d_model = int(d_model)
        self.n_frequencies = int(n_frequencies)
        self.frequency_sigma = float(frequency_sigma)
        self.activation = bool(activation)
        if self.d_model < 1 or self.n_frequencies < 1 or self.frequency_sigma <= 0:
            raise ValueError('Invalid periodic embedding hyperparameters')

    def build(self, input_shape):
        if len(input_shape) != 3 or input_shape[-1] != 1:
            raise ValueError('Periodic tokenizer expects (batch,features,1)')
        n_features = int(input_shape[1])
        dim = 2 * self.n_frequencies

        self.frequencies = self.add_weight(
            name='frequencies', shape=(n_features, self.n_frequencies),
            initializer=tf.keras.initializers.RandomNormal(
                mean=0.0, stddev=self.frequency_sigma), trainable=True)
        bound = dim ** -0.5
        self.proj_weight = self.add_weight(
            name='projection_weight', shape=(n_features, dim, self.d_model),
            initializer=tf.keras.initializers.RandomUniform(-bound, bound),
            trainable=True)
        self.proj_bias = self.add_weight(
            name='projection_bias', shape=(n_features, self.d_model),
            initializer=tf.keras.initializers.RandomUniform(-bound, bound),
            trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        x = tf.cast(inputs[..., 0], tf.float32)  # (B,F)
        phase = (2.0 * np.pi) * x[..., None] * self.frequencies[None, :, :]
        periodic = tf.concat([tf.cos(phase), tf.sin(phase)], axis=-1)
        embedded = tf.einsum('bfk,fkd->bfd', periodic, self.proj_weight)
        embedded = embedded + self.proj_bias[None, :, :]
        return tf.nn.relu(embedded) if self.activation else embedded

    def get_config(self):
        return {**super().get_config(), 'd_model': self.d_model,
                'n_frequencies': self.n_frequencies,
                'frequency_sigma': self.frequency_sigma,
                'activation': self.activation}


@tf.keras.utils.register_keras_serializable(package='DCDSM')
class ReGLU(layers.Layer):
    """ReGLU(a,b) = a * ReLU(b)."""
    def call(self, inputs):
        half = int(inputs.shape[-1]) // 2
        return inputs[..., :half] * tf.keras.activations.relu(inputs[..., half:])


def ft_transformer_block(tokens, d_model, num_heads, ffn_dim, prefix,
                         first_block=False, attention_dropout=0.1,
                         ffn_dropout=0.1, residual_dropout=0.1):
    """PreNorm multi-head self-attention and ReGLU FFN, without convolution or recurrence along an arbitrary feature order."""
    if d_model % num_heads:
        raise ValueError('d_model must be divisible by num_heads')

    h = tokens if first_block else layers.LayerNormalization(
        epsilon=1e-6, name=prefix + '_attn_ln')(tokens)
    h = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=d_model // num_heads,
        dropout=attention_dropout, attention_axes=(1,),
        name=prefix + '_self_attention')(h, h, key=h)
    h = layers.Dropout(residual_dropout, name=prefix + '_attn_drop')(h)
    tokens = layers.Add(name=prefix + '_attn_residual')([tokens, h])
    h = layers.LayerNormalization(epsilon=1e-6, name=prefix + '_ffn_ln')(tokens)
    h = layers.Dense(2 * ffn_dim, name=prefix + '_ffn_in')(h)
    h = ReGLU(name=prefix + '_reglu')(h)
    h = layers.Dropout(ffn_dropout, name=prefix + '_ffn_drop')(h)
    h = layers.Dense(d_model, name=prefix + '_ffn_out')(h)
    h = layers.Dropout(residual_dropout, name=prefix + '_res_drop')(h)
    return layers.Add(name=prefix + '_ffn_residual')([tokens, h])


def ft_transformer_encoder(inputs, prefix, embedding='periodic',
                           d_model=FT_D_MODEL, num_heads=FT_NUM_HEADS,
                           num_blocks=FT_NUM_BLOCKS, ffn_dim=FT_FFN_DIM,
                           n_frequencies=PERIODIC_N_FREQUENCIES,
                           frequency_sigma=PERIODIC_FREQUENCY_SIGMA,
                           periodic_relu=PERIODIC_USE_RELU):
    """(B,F,1) -> (B,F,d); retain all feature tokens after numerical embedding.

    periodic + relu: Transformer-PLR; periodic + no relu: Transformer-PL.
    linear: original FT numerical tokenizer for the baseline.
    """
    if embedding == 'periodic':
        x = PeriodicFeatureTokenizer(
            d_model=d_model, n_frequencies=n_frequencies,
            frequency_sigma=frequency_sigma, activation=periodic_relu,
            name=prefix + '_periodic_tokenizer')(inputs)
    elif embedding == 'linear':
        x = NumericalFeatureTokenizer(d_model, name=prefix + '_tokenizer')(inputs)
    else:
        raise ValueError('embedding must be periodic or linear')
    for i in range(num_blocks):
        x = ft_transformer_block(
            x, d_model, num_heads, ffn_dim, f'{prefix}_block{i+1}',
            first_block=(i == 0), attention_dropout=FT_ATTENTION_DROPOUT,
            ffn_dropout=FT_FFN_DROPOUT, residual_dropout=FT_RESIDUAL_DROPOUT)
    return layers.LayerNormalization(epsilon=1e-6, name=prefix + '_encoding')(x)


def create_ft_transformer_model(bert_feature_dim, manual_feature_dim,
                                embedding='periodic', n_frequencies=PERIODIC_N_FREQUENCIES,
                                frequency_sigma=PERIODIC_FREQUENCY_SIGMA,
                                periodic_relu=PERIODIC_USE_RELU, compile_model=True):
    input_bert = tf.keras.Input(shape=(bert_feature_dim, 1), name='bert_features')
    input_manual = tf.keras.Input(shape=(manual_feature_dim, 1), name='manual_features')
    bert_output = ft_transformer_encoder(
        input_bert, prefix='bert', embedding=embedding, n_frequencies=n_frequencies,
        frequency_sigma=frequency_sigma, periodic_relu=periodic_relu)
    manual_output = ft_transformer_encoder(
        input_manual, prefix='manual', embedding=embedding, n_frequencies=n_frequencies,
        frequency_sigma=frequency_sigma, periodic_relu=periodic_relu)
    fused = fusion_bidirectional_cross_attention(
        bert_output, manual_output, d_model=FUSION_D_MODEL,
        num_heads=FUSION_NUM_HEADS, dropout=FUSION_DROPOUT)

    d = layers.Dense(256, activation='relu')(fused)
    d = layers.Dropout(0.1)(d)
    d = layers.Dense(128, activation='relu')(d)
    output = layers.Dense(1, activation='sigmoid', name='prediction')(d)
    model = tf.keras.Model([input_bert, input_manual], output, name='DCDSM_FT')
    if compile_model:
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                      loss=bce_tversky_loss(),
                      metrics=[tf.keras.metrics.BinaryAccuracy(threshold=DECISION_THRESHOLD,
                                                               name='accuracy')])
    return model


def attention_probe(model):
    """Extract bidirectional attention (B,H,F_query,F_key) from the trained model without reinitializing its parameters."""
    return tf.keras.Model(model.inputs, [model.get_layer('xa_b2m').output[1],
                                        model.get_layer('xa_m2b').output[1]])
