"""CSV validation, ID alignment and feature scaling for DCDSM."""
import csv
import numpy as np
import pandas as pd


def _read_channel(path, name):
    with open(path, encoding='utf-8-sig', newline='') as handle:
        header = next(csv.reader(handle), [])
    if len(header) != len(set(header)):
        raise ValueError(f'{name}: duplicate column names')
    frame = pd.read_csv(path, dtype={'sequence_id': str})
    if frame.empty:
        raise ValueError(f'{name}: empty input')
    if 'sequence_id' not in frame or frame.sequence_id.isna().any() or frame.sequence_id.str.strip().eq('').any():
        raise ValueError(f'{name}: missing sequence_id')
    if frame.sequence_id.duplicated().any():
        raise ValueError(f'{name}: duplicate sequence_id')
    return frame


def _features(frame, cols, name):
    if cols is None:
        cols = [c for c in frame.columns if c not in ('sequence_id', 'LABEL')]
    cols = list(cols)
    if len(cols) < 2 or len(set(cols)) != len(cols) or set(cols) & {'sequence_id', 'LABEL'}:
        raise ValueError(f'{name}: expected at least two unique numerical feature columns')
    missing = set(cols) - set(frame.columns)
    if missing:
        raise ValueError(f'{name}: missing required feature columns: {sorted(missing)}')
    try:
        arr = frame[cols].to_numpy(dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name}: nonnumeric features') from exc
    if not np.isfinite(arr).all():
        raise ValueError(f'{name}: non-finite features; complete appropriate imputation first')
    return arr, cols


def load_pair(manual_path, bert_path, manual_cols=None, bert_cols=None, require_labels=True):
    """Align the language-model channel to the handcrafted channel using sequence_id.

    LABEL: 1 = deleterious, 0 = benign. In inference mode labels are optional.
    Returns (language_features, handcrafted_features, labels_or_None, ids,
             language_column_names, handcrafted_column_names).
    """
    manual = _read_channel(manual_path, 'handcrafted')
    bert = _read_channel(bert_path, 'language-model')
    if set(manual.sequence_id) != set(bert.sequence_id):
        raise ValueError('Two channels have different sequence_id sets')
    bert = bert.set_index('sequence_id').loc[manual.sequence_id].reset_index()
    if require_labels and 'LABEL' not in manual:
        raise ValueError('LABEL is required in the handcrafted channel for training/evaluation')
    y = None
    for name, frame in [('handcrafted', manual), ('language-model', bert)]:
        if 'LABEL' in frame:
            labels = frame['LABEL'].to_numpy()
            if not np.isin(labels, [0, 1]).all():
                raise ValueError(f'{name}: LABEL must be binary 0/1')
            if y is not None and not np.array_equal(y, labels):
                raise ValueError('Labels of two channels differ after ID alignment')
            y = labels.astype(int)
    m, mc = _features(manual, manual_cols, 'handcrafted')
    b, bc = _features(bert, bert_cols, 'language-model')
    return b, m, y, manual.sequence_id.to_numpy(), bc, mc


def to_model_inputs(b, m, scaler_b, scaler_m):
    return {'bert_features': scaler_b.transform(b).astype(np.float32)[..., None],
            'manual_features': scaler_m.transform(m).astype(np.float32)[..., None]}
