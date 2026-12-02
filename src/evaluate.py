"""Evaluation or prediction using matched FT-Transformer weights and scalers."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_curve, roc_auc_score, confusion_matrix, accuracy_score, f1_score,
                             matthews_corrcoef, precision_recall_curve, auc)
from .config import (DECISION_THRESHOLD, BATCH_SIZE, TEST_MANUAL_CSV, TEST_BERT_CSV,
                     OUTPUT_DIR, MODEL_TAG)
from .data_utils import load_pair, to_model_inputs
from .compat import check_weights

def evaluate_binary(y, proba):
    y = np.asarray(y).ravel()
    proba = np.asarray(proba).ravel()
    if len(y) != len(proba) or not np.isfinite(proba).all():
        raise ValueError('Invalid prediction array')
    pred = (proba > DECISION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sn = tp / (tp + fn) if tp + fn else np.nan
    sp = tn / (tn + fp) if tn + fp else np.nan
    acc = accuracy_score(y, pred)
    assert np.isclose(acc, (tp + tn) / len(y))
    if tp + fn == tn + fp:
        assert np.isclose(acc, (sn + sp) / 2), 'Balanced ACC inconsistent with SN/SP'
    precision, recall, _ = precision_recall_curve(y, proba)
    return dict(ACC=acc, AUC=roc_auc_score(y, proba), AUPRC=auc(recall, precision),
                SN=sn, SP=sp, F1=f1_score(y, pred, zero_division=0),
                MCC=matthews_corrcoef(y, pred),
                Precision=tp / (tp + fp) if tp + fp else 0.0,
                TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def print_metrics(title, metrics):
    print(title + ' - ' + ', '.join(f'{k}={metrics[k]:.4f}' for k in
                                  ('ACC', 'AUC', 'AUPRC', 'SN', 'SP', 'F1', 'MCC')))
    print('TN/FP/FN/TP:', *(metrics[k] for k in ('TN','FP','FN','TP')))


def main(args):
    from .model import create_ft_transformer_model
    if args.batch_size < 1:
        raise ValueError('batch-size must be positive')
    weights = check_weights(args.weights)
    # joblib uses pickle: only load trusted bundles.
    bundle = joblib.load(args.scalers)
    required = {'bert_scaler', 'manual_scaler', 'bert_cols', 'manual_cols',
                'embedding', 'n_frequencies', 'frequency_sigma', 'periodic_relu'}
    if not required.issubset(bundle):
        raise ValueError('Incompatible FT-Transformer scaler bundle')
    b, m, y, ids, _, _ = load_pair(args.test_manual, args.test_bert,
                                  bundle['manual_cols'], bundle['bert_cols'],
                                  require_labels=False)
    model = create_ft_transformer_model(
        b.shape[1], m.shape[1], embedding=bundle['embedding'],
        n_frequencies=bundle['n_frequencies'], frequency_sigma=bundle['frequency_sigma'],
        periodic_relu=bundle['periodic_relu'], compile_model=False)
    model.load_weights(str(weights))
    x = to_model_inputs(b, m, bundle['bert_scaler'], bundle['manual_scaler'])
    p = model.predict(x, batch_size=args.batch_size, verbose=0).ravel()
    if not np.isfinite(p).all():
        raise ValueError('Non-finite predictions')
    pred = (p > DECISION_THRESHOLD).astype(int)
    results = pd.DataFrame({'sequence_id': ids, 'probability': p, 'prediction': pred,
                            'predicted_class': np.where(pred == 1, 'deleterious', 'benign')})
    if y is not None:
        results.insert(1, 'LABEL', y)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    print(f'Predictions saved: {output}')
    if y is not None and len(np.unique(y)) == 2:
        metrics = evaluate_binary(y, p)
        print_metrics('Independent test', metrics)
        pd.DataFrame([metrics]).to_csv(output.with_name(output.stem + '_metrics.csv'), index=False)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        for xx, yy, xlabel, ylabel, label, suffix in (
            (fpr, tpr, 'False Positive Rate', 'True Positive Rate', f'AUC={metrics["AUC"]:.4f}', 'roc'),
            (recall, precision, 'Recall', 'Precision', f'AUPRC={metrics["AUPRC"]:.4f}', 'pr'),
        ):
            plt.figure(figsize=(8, 6))
            plt.plot(xx, yy, label=label)
            if suffix == 'roc':
                plt.plot([0, 1], [0, 1], '--', label='Random classifier')
            plt.xlabel(xlabel); plt.ylabel(ylabel); plt.legend(); plt.grid(alpha=0.3)
            plt.savefig(output.with_name(output.stem + '_' + suffix + '.png'), dpi=100, bbox_inches='tight')
            plt.close()
    elif y is not None:
        print('Both classes required for AUROC/AUPRC; metrics skipped.')

def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-manual', default=TEST_MANUAL_CSV, type=Path)
    parser.add_argument('--test-bert', default=TEST_BERT_CSV, type=Path)
    parser.add_argument('--weights', default=Path(OUTPUT_DIR) / f'best_model_{MODEL_TAG}.weights.h5', type=Path)
    parser.add_argument('--scalers', default=Path(OUTPUT_DIR) / f'best_model_{MODEL_TAG}_scalers.joblib', type=Path)
    parser.add_argument('--output', default=Path(OUTPUT_DIR) / 'external_predictions.csv', type=Path)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    main(parser.parse_args())
