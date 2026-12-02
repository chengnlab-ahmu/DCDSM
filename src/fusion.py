"""Bidirectional full-token cross-attention and adaptive gating."""
import tensorflow as tf
from tensorflow.keras import layers

@tf.keras.utils.register_keras_serializable(package='DCDSM')
class GatedFusion(layers.Layer):
    """Element-wise gating: g*b + (1-g)*m."""
    def call(self, inputs):
        g, b, m = inputs
        return g * b + (1.0 - g) * m


def fusion_bidirectional_cross_attention(bert_output, manual_output,
                                         d_model=128, num_heads=4, dropout=0.1):
    """Inputs: (B,F_b,d_b) and (B,F_m,d_m); output: (B,d_model).

    Retain all feature tokens until bidirectional cross-attention is complete. Both directions operate in parallel using the original channel representations for queries, keys, and values.
    """
    if d_model % num_heads:
        raise ValueError('Fusion d_model must be divisible by num_heads')
    for t in (bert_output, manual_output):
        if len(t.shape) != 3 or t.shape[1] is None or int(t.shape[1]) < 2:
            raise ValueError('Bidirectional cross-attention requires >=2 tokens per channel')
    b = layers.Dense(d_model, name='xa_proj_b')(bert_output)
    m = layers.Dense(d_model, name='xa_proj_m')(manual_output)

    b2m, _ = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=d_model // num_heads,
        dropout=dropout, attention_axes=(1,), name='xa_b2m')(
            query=b, value=m, key=m, return_attention_scores=True)
    m2b, _ = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=d_model // num_heads,
        dropout=dropout, attention_axes=(1,), name='xa_m2b')(
            query=m, value=b, key=b, return_attention_scores=True)

    b2m = layers.Dropout(dropout, name='xa_b2m_drop')(b2m)
    m2b = layers.Dropout(dropout, name='xa_m2b_drop')(m2b)
    b_out = layers.LayerNormalization(epsilon=1e-6, name='xa_b_ln')(
        layers.Add(name='xa_b_residual')([b, b2m]))
    m_out = layers.LayerNormalization(epsilon=1e-6, name='xa_m_ln')(
        layers.Add(name='xa_m_residual')([m, m2b]))

    b_out = layers.GlobalAveragePooling1D(name='xa_b_pool')(b_out)
    m_out = layers.GlobalAveragePooling1D(name='xa_m_pool')(m_out)
    gate = layers.Dense(d_model, activation='sigmoid', name='xa_gate')(
        layers.Concatenate(name='xa_concat')([b_out, m_out]))
    return GatedFusion(name='fused_repr')([gate, b_out, m_out])
