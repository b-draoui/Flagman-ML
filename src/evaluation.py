# Scoring the models: confusion matrix, per-class scores, calibration,
# detection rate, and helpers used by notebooks 02, 03 and 05.

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data import CLASS_ORDER, N_CLASSES, SEED

# In CLASS_ORDER, class 0 is Normal and classes 1 to 9 are attacks.
ATTACK_START = 1


def confusion(y_true, y_pred, k=N_CLASSES):
    """Confusion matrix k x k: row = real class, column = predicted class.

    Trick: each (real, predicted) pair is turned into one number,
    real * k + predicted (a cell index from 0 to k*k - 1). bincount counts how
    many times each number appears, and reshape puts the counts back into a grid.
    """
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def per_class(cm):
    """Precision, recall and F1 for each class, read from the confusion matrix."""
    tp = np.diag(cm).astype(float)   # diagonal = rows predicted correctly
    predicted = cm.sum(axis=0)       # column sums = how many times each class was predicted
    actual = cm.sum(axis=1)          # row sums = how many rows really belong to each class
    # precision: among rows predicted as class c, the share that really is c.
    # recall: among rows that really are class c, the share that was found.
    # np.divide(..., where=...) puts 0 instead of dividing by zero when a class
    # is never predicted or absent.
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    # F1 = harmonic mean of precision and recall: high only if both are high.
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1


def macro_f1(y_true, y_pred):
    """Average of the 10 per-class F1 scores, each class counting the same.

    This is the main metric of the project: accuracy would look good by only
    getting Normal and Generic right, macro-F1 punishes ignoring rare classes.
    """
    return per_class(confusion(y_true, y_pred))[2].mean()


def detection_scores(cm):
    """The two numbers an IDS user cares about, ignoring which attack it is.

    detection rate: share of attacks not labelled Normal (any attack label counts).
    false alarm rate: share of Normal traffic labelled as some attack.
    """
    attacks = cm[ATTACK_START:]                               # rows of the 9 attack classes
    detection = 1 - attacks[:, 0].sum() / attacks.sum()       # column 0 = predicted Normal = missed
    false_alarm = 1 - cm[0, 0] / cm[0].sum()                  # Normal rows not predicted Normal
    return detection, false_alarm


def expected_calibration_error(y_true, proba, bins=15):
    """How far the model's confidence is from its real accuracy (0 = perfect).

    If the model says "90 % sure" on many rows, it should be right on about
    90 % of them. Rows are put into 15 bins by confidence; in each bin we compare
    the average confidence with the share of correct answers, and average the
    gaps, weighted by how many rows fall in each bin.
    """
    confidence = proba.max(axis=1)              # probability of the predicted class
    correct = proba.argmax(axis=1) == y_true    # True where the prediction is right
    edges = np.linspace(0, 1, bins + 1)         # bin limits 0, 1/15, ..., 1
    idx = np.clip(np.digitize(confidence, edges[1:-1]), 0, bins - 1)   # bin number of each row
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():   # skip empty bins
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return ece


def macro_roc_auc(y_true, proba):
    """ROC AUC averaged over the classes, each class taken as "this class vs the rest".

    AUC measures how well the probabilities rank the rows (1 = perfect,
    0.5 = random). A class is skipped if it is absent, since AUC needs both
    positive and negative rows.
    """
    aucs = [roc_auc_score(y_true == k, proba[:, k]) for k in range(N_CLASSES)
            if 0 < (y_true == k).sum() < len(y_true)]
    return float(np.mean(aucs))


def full_proba(proba, classes):
    """Put the probabilities into a table with all 10 class columns.

    If a class was missing from the training rows (possible in leave-one-attack-out,
    notebook 05), the model only outputs 9 columns. This places each column at
    the right class number and leaves 0 for the missing one.
    """
    out = np.zeros((proba.shape[0], N_CLASSES))
    out[:, classes] = proba
    return out


def evaluate(y_true, proba):
    """All the scores of one model on one set of rows, plus its confusion matrix."""
    y_pred = proba.argmax(axis=1)      # predicted class = the most probable one
    cm = confusion(y_true, y_pred)
    precision, recall, f1 = per_class(cm)
    present = cm.sum(axis=1) > 0       # classes that actually appear in y_true
    detection, false_alarm = detection_scores(cm)
    scores = {
        "accuracy": np.trace(cm) / cm.sum(),             # share of correct rows (diagonal / total)
        "balanced_accuracy": recall[present].mean(),     # average recall over the present classes
        "macro_precision": precision.mean(),
        "macro_f1": f1.mean(),
        "roc_auc": macro_roc_auc(y_true, proba),
        # Brier score: squared distance between the probabilities and the right
        # answer written as 0/1 (one-hot). Lower is better.
        "brier": np.mean(np.sum((proba - np.eye(N_CLASSES)[y_true]) ** 2, axis=1)),
        "ece": expected_calibration_error(y_true, proba),
        "detection_rate": detection,
        "false_alarm_rate": false_alarm,
    }
    # One F1 and one recall per class, named f1_Normal, recall_Worms, etc.
    scores.update({f"f1_{c}": v for c, v in zip(CLASS_ORDER, f1)})
    scores.update({f"recall_{c}": v for c, v in zip(CLASS_ORDER, recall)})
    return scores, cm


def fit_evaluate(model, X_train, y_train, X_eval, y_eval):
    """Train a model, predict on the evaluation rows and score it, timings included."""
    model.fit(X_train, y_train)
    proba = full_proba(model.predict_proba(X_eval), model.classes_)
    scores, cm = evaluate(y_eval, proba)
    scores.update({"fit_s": model.fit_seconds, "predict_ms_per_1k": model.predict_ms_per_1k})
    return scores, cm, proba


def bootstrap_diff(y_true, pred_a, pred_b, n=1000, seed=SEED):
    """95 % confidence interval of the macro-F1 gap between model B and model A.

    Bootstrap: draw rows at random with replacement (same size as the test set),
    compute the gap on that sample, and repeat 1,000 times. The 2.5th and 97.5th
    percentiles of the 1,000 gaps form the interval. If it does not contain 0,
    the gap is unlikely to be luck.
    """
    rng = np.random.default_rng(seed)
    n_rows = len(y_true)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, n_rows, n_rows)   # row numbers drawn with replacement
        diffs[i] = macro_f1(y_true[idx], pred_b[idx]) - macro_f1(y_true[idx], pred_a[idx])
    return np.percentile(diffs, [2.5, 97.5])


def summarize(df, by, metrics):
    """Mean and standard deviation of each metric per group (for example per model
    over the 10 folds), in columns named <metric>_mean and <metric>_std."""
    grouped = df.groupby(by, sort=False)[metrics]
    return grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std"))
