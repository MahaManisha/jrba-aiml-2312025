# Bug Log – `ml_utils.py`

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
| :- | :--- | :--- | :--- | :--- | :--- |
| 1 | `encode_labels()` | Raises `KeyError` on valid mixed-case or padded inputs like `'Yes'` or `' no '` | Looked up `LABELS[v]` directly without normalizing whitespace or case | Normalized each value with `LABELS[v.strip().lower()]` | Wrote `test_encode_labels()` in `tests/test_ml.py` |
| 2 | `apply_threshold()` | Returns `0` instead of `1` when probability equals `threshold` (e.g. `0.5`) | Used strict `p > threshold` instead of `p >= threshold` | Changed comparison to `p >= threshold` | Starter test `test_threshold_equal_counts_as_churn()` failed |
| 3 | `confusion_counts()` | Swaps `fp` and `fn` counts in returned `(tn, fp, fn, tp)` tuple | Incremented `fp` when `actual == 1 and predicted == 0` and `fn` in `else` | Swapped `fp += 1` and `fn += 1` to match `(actual=0, pred=1)` and `(actual=1, pred=0)` | Wrote `test_confusion_counts()` with unequal FP and FN |
| 4 | `precision_recall()` | Crashes with `ZeroDivisionError` when predicted or actual positives are `0` | Divided `tp / (tp + fp)` and `tp / (tp + fn)` without zero-denominator guards | Returned `0.0` when `(tp + fp) == 0` or `(tp + fn) == 0` | Wrote `test_precision_recall()` with zero-positive cases |
| 5 | `f1()` | Computes arithmetic mean (`0.7`) instead of harmonic mean (`0.686`) | Returned `(precision + recall) / 2` | Changed formula to `2 * precision * recall / (precision + recall)` | Wrote `test_f1()` with `precision=0.8, recall=0.6` |
| 6 | `split_and_scale()` | Leaks test-set mean and variance into training scaling | Fitted `StandardScaler().fit(X)` on the full dataset before `train_test_split` | Split first, then fitted `StandardScaler().fit(X_train)` on training rows only | Wrote `test_split_and_scale()` checking `X_tr.mean(axis=0) ≈ 0` |
