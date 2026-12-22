# Role 3 — CNN Training and Hyperparameter Optimization

Branch: `role3-cnn-training` · Notebook: `notebooks/03_cnn_training/cnn_training.ipynb` · Starting point: the Role 2 CNN (v1.2).

## What is here

| Path | Purpose |
|---|---|
| `notebooks/03_cnn_training/cnn_training.ipynb` | Colab notebook: diagnostics, phases P0–P7, results table, export |
| `src/models/smoke_cnn.py` | The Role 2 architecture with options (default = the Role 2 model exactly) |
| `src/training/batching.py` | One-time image loading, ordering, class weights, augmentation |
| `src/training/experiment.py` | Train / evaluate / log one config; best-model export |
| `src/training/plan.py` | Base config, the Role 2 baseline config, the phased plan |
| `src/training/diagnostics.py`, `metrics.py`, `export.py` | Plateau diagnostics, metrics, test-prediction writer |
| `tests/test_role3.py` | Tests that need no TensorFlow (20 checks) |
| `docs/role3/ARCHITECTURE_CHANGES.md` | What changed vs. the Role 2 baseline and why |

## How to run (Colab, T4 GPU)

1. Get the repo onto Colab (clone, or copy the folder to Drive) and open `notebooks/03_cnn_training/cnn_training.ipynb`.
2. Run sections 1–5 (setup, paths, load metadata, data-order analysis, load images once).
3. **Run section 6 (smoke test) before anything long.**
4. Run phases P0 → P7 in order. Each run appends a row to `results/cnn_role3/experiment_log.csv` on the Drive project folder; re-running a phase skips finished runs, so a disconnect is cheap.
5. Section 9 builds the report table; section 10 exports the best model.

Use the shared root `requirements.txt`. Final repository integration added explicit notebook validation and testing dependencies.

## Historical preliminary diagnostics of the 0.693 plateau

The following discussion preserves the original pre-training diagnostic hypotheses. These observations should not be interpreted as experimentally established causes of the final model's limited performance.

The Role 2 v1.2 log, quoted from the Role 2 notebook: training loss 0.707 → 0.691 and training accuracy 50–53% over 7 epochs; validation ROC-AUC 0.49–0.55; validation recall jumping between 0.05 and 1.00 from epoch to epoch (the signature of near-constant outputs whose average sits near the 0.5 threshold); the restored "best" weights are from epoch 3. So the network is **under-fitting**, not over-fitting, and the baseline notebook's 16-image memorisation test shows the code itself is wired correctly.

What was measured from the dataset (reproducible: notebook section 4, or `diagnostics.simulate_batch_composition`):

| One epoch, batch 32 | The baseline shuffle (`shuffle(1000)` on file list) | Global permutation |
|---|---|---|
| Correlation of batch number with file position | **0.991** | 0.007 |
| Fire sequences seen in first 20 batches (of 86) | **23** | 86 |
| Smoke fraction inside each sequence | mean 0.495, range 0.36–0.53 (same for both) | |

Reading: the training list is sorted by fire event, so the baseline epochs sweep through events in file order (this is a simulation of `tf.data.shuffle` semantics; that code was not re-run). Because each sequence is ~50% smoke, the camera/scene gives no label information, so the network must find the smoke itself — a hard from-scratch problem that a drifting training distribution makes harder. This is **one candidate cause, not a proven one**. The other candidates (global-average dilution of faint plumes, five pools, too few steps, noisy early stopping) are each isolated by a phase: P1 changes only the data order; P2 the pooling; P3/P4/P5 optimisation, dropout and stopping. Label timing noise is not the explanation for chance-level accuracy: only 5.9% of smoke images are within 5 minutes of onset.

## Final research results

The CNN training and optimization research was completed
during Fall 2026.

The study investigated 41 training and tuning runs, including
data ordering, architecture, pooling, optimization,
regularization, early stopping, and class imbalance.

Validation discrimination remained limited despite extensive
experimentation. The completed research notebook preserves
the detailed experiment records and phase-specific results.

### Final matched held-out evaluation

The following results originate from the final Role 6 team
evaluation using 1,080 matched held-out observations from
15 recording sequences and a classification threshold of 0.50.

| Metric | Custom CNN |
|---|---:|
| Accuracy | 48.80% |
| Precision | 52.05% |
| Recall | 39.93% |
| Specificity | 58.74% |
| F1 score | 0.452 |
| ROC-AUC | 0.469 |
| Average precision | 0.501 |
| False-positive rate | 41.26% |

| Confusion matrix component | Count |
|---|---:|
| True negatives | 299 |
| False positives | 210 |
| False negatives | 343 |
| True positives | 228 |

Source: [Final matched model performance](../../results/evaluation/role6/role6_consolidated_model_performance.csv).

The evaluated custom CNN did not demonstrate reliable
above-chance discrimination in the matched held-out
evaluation.

These results are distinct from the validation metrics used
during hyperparameter optimization.

The detailed phase-specific results remain in the completed
research notebook and shared experimental records rather
than being reconstructed from incomplete documentation.

## Handoff

- **Role 5 (CNN-LSTM):** `model_checkpoints/cnn_role3/best/role3_best_feature_extractor.keras` on Drive. Input `(288, 384, 3)`, raw 0–255 pixels. Output length = `feature_vector_length` in `role3_best_handoff.json` (256 for avg/max pooling, **512 for avgmax**). Layer `feature_vector`; load with `keras.models.load_model(path, compile=False)`.
- **Role 6 (evaluation):** `role3_best_cnn.keras` — one sigmoid P(smoke) per image, same input. The notebook's optional last cell writes `cnn_predictions.csv` in the required format (test split read once, inference only).
- Checkpoints are not in Git (`*.keras` is ignored); share the Drive folder.

## Known limitations

- Unit tests cover everything except the Keras/TensorFlow code, which must be exercised by the notebook's smoke test (section 6).
- Single seed per run until P7; differences below ~0.02 ROC-AUC are not reliable.
- Labels are timestamp-derived and unverified (`label_status = unverified` for all 8,996 images).
- The greedy one-factor-at-a-time search can miss interactions (e.g. best learning rate depends on pooling depth).


## Final integration and verification — December 22, 2026

The Role 3 development branch has been integrated into
the project's main branch.

All 20 Role 3 automated tests passed during final repository
verification. The tests cover architecture configuration,
batching, class weighting, augmentation, evaluation metrics,
experiment planning, and training manifest consistency.

The completed research notebook and original source code
have been preserved.

The automated tests do not independently reproduce the
historical training experiments.

Review saved notebook outputs before executing new
experiments. Preserve original model checkpoints, training
histories, and held-out predictions.

### Project documentation

- [Main project README](../../README.md)
- [Final repository verification](../FINAL_VERIFICATION.md)
- [Completed CNN training notebook](../../notebooks/03_cnn_training/cnn_training.ipynb)
- [Architecture changes](ARCHITECTURE_CHANGES.md)
