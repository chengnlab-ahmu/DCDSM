"""Ten-fold stratified CV and independent test evaluation for DCDSM."""
import argparse
import random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, precision_recall_curve
import joblib
from .config import (RANDOM_SEED, EXPERIMENT, BCE_WEIGHT, TVERSKY_ALPHA, TVERSKY_BETA,
    NUM_FOLDS, EARLY_STOPPING_PATIENCE, FUSION_TAG, DECISION_THRESHOLD,
    TRAIN_MANUAL_CSV, TRAIN_BERT_CSV, TEST_MANUAL_CSV, TEST_BERT_CSV, OUTPUT_DIR,
    PERIODIC_N_FREQUENCIES, PERIODIC_FREQUENCY_SIGMA, BATCH_SIZE, EPOCHS)
from .data_utils import load_pair, to_model_inputs
from .model import create_ft_transformer_model, attention_probe
from .evaluate import evaluate_binary, print_metrics

def main(args):
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    method_tag = (f'periodic_k{args.frequencies}_s{args.frequency_sigma:g}_'
                  f'{"PLR" if not args.periodic_no_relu else "PL"}'
                  if args.embedding == 'periodic' else 'linear')
    tag = f'ft_{method_tag}_cross_attn_exp{EXPERIMENT}'
    print(f'FT-Transformer embedding={args.embedding} + full-token cross-attention + gated fusion')
    print(f'Periodic: k={args.frequencies}, sigma={args.frequency_sigma}, relu={not args.periodic_no_relu}')
    print(f'BCE={BCE_WEIGHT}, alpha={TVERSKY_ALPHA}, beta={TVERSKY_BETA}, batch_size={args.batch_size}')
    b, m, y, ids, bc, mc = load_pair(args.train_manual, args.train_bert)
    bt, mt, yt, idt, _, _ = load_pair(args.test_manual, args.test_bert, mc, bc)
    if set(ids) & set(idt):
        raise ValueError('Train/test sequence_id overlap')

    print('WARNING: row-level StratifiedKFold (not gene-grouped); verify data provenance and feature selection fit scope.')
    print('Shapes: train', b.shape, m.shape, 'test', bt.shape, mt.shape)
    perm = np.random.RandomState(RANDOM_SEED).permutation(len(y))
    b, m, y, ids = b[perm], m[perm], y[perm], ids[perm]
    skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    oof = np.full(len(y), np.nan)
    records = []
    best_acc, best_fold = -np.inf, None
    for fold, (tr, va) in enumerate(skf.split(b, y), 1):
        print(f'\n===== Fold {fold}/{NUM_FOLDS} =====')
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(RANDOM_SEED + fold)

        sb = StandardScaler().fit(b[tr])
        sm = StandardScaler().fit(m[tr])
        xtr = to_model_inputs(b[tr], m[tr], sb, sm)
        xva = to_model_inputs(b[va], m[va], sb, sm)
        model = create_ft_transformer_model(
            b.shape[1], m.shape[1], embedding=args.embedding,
            n_frequencies=args.frequencies, frequency_sigma=args.frequency_sigma,
            periodic_relu=not args.periodic_no_relu)
        if fold == 1:
            model.summary()
        history = model.fit(xtr, y[tr, None], epochs=args.epochs,
                            batch_size=args.batch_size, validation_data=(xva, y[va, None]),
                            callbacks=[EarlyStopping(monitor='val_loss', patience=EARLY_STOPPING_PATIENCE,
                                                     restore_best_weights=True)], verbose=1)
        pv = model.predict(xva, batch_size=args.batch_size, verbose=0).ravel()
        oof[va] = pv
        metrics = evaluate_binary(y[va], pv)
        records.append({'Fold': fold, **metrics})
        print_metrics('Validation', metrics)
        model.save_weights(str(output_dir / f'fold_{fold}_{tag}.weights.h5'))
        joblib.dump({'bert_scaler': sb, 'manual_scaler': sm,
                     'bert_cols': bc, 'manual_cols': mc,
                     'embedding': args.embedding, 'n_frequencies': args.frequencies,
                     'frequency_sigma': args.frequency_sigma,
                     'periodic_relu': not args.periodic_no_relu},
                    output_dir / f'fold_{fold}_{tag}_scalers.joblib')
        plt.figure(figsize=(10, 4))
        plt.plot(history.history['loss'], label='train_loss')
        plt.plot(history.history['val_loss'], label='val_loss')
        plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title(f'Fold {fold} - {FUSION_TAG}')
        plt.legend(); plt.grid(True)
        plt.savefig(output_dir / f'loss_fold_{fold}_{tag}.png', dpi=100, bbox_inches='tight')
        plt.close()
        if metrics['ACC'] > best_acc:
            best_acc, best_fold = metrics['ACC'], fold
        del model, history
    assert np.isfinite(oof).all()
    df = pd.DataFrame(records)
    df.to_csv(output_dir / f'cv_metrics_{tag}.csv', index=False)
    np.save(output_dir / f'oof_proba_{tag}.npy', oof)
    pd.DataFrame({'sequence_id': ids, 'LABEL': y, 'probability': oof,
                  'prediction': (oof > DECISION_THRESHOLD).astype(int)}).to_csv(
                      output_dir / f'oof_predictions_{tag}.csv', index=False)
    print('\nCV mean ± SD (population SD, same as original script):')
    for k in ('ACC', 'AUC', 'AUPRC', 'SN', 'SP', 'F1', 'MCC'):
        print(f'{k}: {df[k].mean():.4f} ± {df[k].std(ddof=0):.4f}')
    print_metrics('Pooled OOF', evaluate_binary(y, oof))

    tf.keras.backend.clear_session()
    bundle = joblib.load(output_dir / f'fold_{best_fold}_{tag}_scalers.joblib')
    best = create_ft_transformer_model(
        b.shape[1], m.shape[1], embedding=bundle['embedding'],
        n_frequencies=bundle['n_frequencies'],
        frequency_sigma=bundle['frequency_sigma'],
        periodic_relu=bundle['periodic_relu'])
    best.load_weights(str(output_dir / f'fold_{best_fold}_{tag}.weights.h5'))
    best.save_weights(str(output_dir / f'best_model_{tag}.weights.h5'))
    joblib.dump(bundle, output_dir / f'best_model_{tag}_scalers.joblib')
    xt = to_model_inputs(bt, mt, bundle['bert_scaler'], bundle['manual_scaler'])
    pt = best.predict(xt, batch_size=args.batch_size, verbose=0).ravel()
    mtc = evaluate_binary(yt, pt)
    print_metrics(f'Independent test (selected fold {best_fold})', mtc)
    pd.DataFrame([{'Fold': best_fold, **mtc}]).to_csv(output_dir / f'test_metrics_{tag}.csv', index=False)
    pd.DataFrame({'sequence_id': idt, 'LABEL': yt, 'probability': pt,
                  'prediction': (pt > DECISION_THRESHOLD).astype(int)}).to_csv(
                      output_dir / f'test_predictions_{tag}.csv', index=False)

    n = min(3, len(yt))
    a, c = attention_probe(best)({k: v[:n] for k, v in xt.items()}, training=False)
    np.savez_compressed(output_dir / f'attention_examples_{tag}.npz',
                        bert_queries_manual_keys=a.numpy(), manual_queries_bert_keys=c.numpy(),
                        bert_cols=np.asarray(bc, dtype=str), manual_cols=np.asarray(mc, dtype=str),
                        sequence_id=np.asarray(idt[:n], dtype=str))
    fpr, tpr, _ = roc_curve(yt, pt)
    plt.figure(figsize=(8, 6)); plt.plot(fpr, tpr, label=f'AUC={mtc["AUC"]:.4f}')
    plt.plot([0, 1], [0, 1], '--', label='Random classifier')
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate'); plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(output_dir / f'roc_curve_test_{tag}.png', dpi=100, bbox_inches='tight'); plt.close()
    precision, recall, _ = precision_recall_curve(yt, pt)
    plt.figure(figsize=(8, 6)); plt.plot(recall, precision, label=f'AUPRC={mtc["AUPRC"]:.4f}')
    plt.xlabel('Recall'); plt.ylabel('Precision'); plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(output_dir / f'pr_curve_test_{tag}.png', dpi=100, bbox_inches='tight'); plt.close()
    print(f'Finished. Output: {output_dir.resolve()}')


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-manual', default=TRAIN_MANUAL_CSV)
    parser.add_argument('--train-bert', default=TRAIN_BERT_CSV)
    parser.add_argument('--test-manual', default=TEST_MANUAL_CSV)
    parser.add_argument('--test-bert', default=TEST_BERT_CSV)
    parser.add_argument('--output-dir', default=OUTPUT_DIR)
    parser.add_argument('--embedding', choices=['periodic', 'linear'], default='periodic')
    parser.add_argument('--frequencies', type=int, default=PERIODIC_N_FREQUENCIES)
    parser.add_argument('--frequency-sigma', type=float, default=PERIODIC_FREQUENCY_SIGMA)
    parser.add_argument('--periodic-no-relu', action='store_true',
                        help='Disable the final ReLU to compare Transformer-PL with Transformer-PLR.')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.frequencies < 1 or args.frequency_sigma <= 0:
        parser.error('batch-size, epochs, frequencies must be positive and sigma > 0')
    main(args)
