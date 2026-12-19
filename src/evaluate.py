import numpy as np
from sklearn.metrics import average_precision_score

EMOTION_IDS = list(range(27))   # label 27 (neutral) is reported separately

def per_label_pr_auc(y_true, y_score):
    """Average precision for each label. nan if a label has no positives."""
    scores = []
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() == 0:
            scores.append(np.nan)
        else:
            scores.append(average_precision_score(y_true[:, j], y_score[:, j]))
    return np.array(scores)

def macro_pr_auc(y_true, y_score, label_ids=EMOTION_IDS):
    per_label = per_label_pr_auc(y_true, y_score)
    return np.nanmean(per_label[label_ids])

from sklearn.metrics import f1_score

def per_label_f1(y_true, y_pred):
    """F1 for each label. nan if a label has no positives in y_true."""
    f1s = f1_score(y_true, y_pred, average=None, zero_division=0)
    no_positives = y_true.sum(axis=0) == 0
    f1s[no_positives] = np.nan
    return f1s

def macro_f1(y_true, y_pred, label_ids=EMOTION_IDS):
    return np.nanmean(per_label_f1(y_true, y_pred)[label_ids])