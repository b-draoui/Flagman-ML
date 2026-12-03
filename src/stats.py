# Statistical tests used in notebook 04 to check whether the gap between two
# models over the 10 cross-validation folds is real or could be luck.

import numpy as np
from scipy import stats


def wilcoxon_p(a, b):
    """Wilcoxon signed-rank test on paired scores (same 10 folds for both models).

    Looks at the fold-by-fold differences and asks whether they lean clearly to
    one side. Makes no assumption that the scores follow a normal distribution.
    Returns the p-value: small (below 0.05) means the gap is unlikely to be luck.
    """
    return stats.wilcoxon(a, b, alternative="two-sided").pvalue


def corrected_ttest_p(a, b, test_fraction):
    """Nadeau-Bengio corrected t-test on paired fold scores.

    A plain t-test is too optimistic with cross-validation, because the
    training sets of the folds share most of their rows, so the fold scores
    are not independent. The correction makes the variance larger by the term
    test_fraction / (1 - test_fraction) (1/9 for 10 folds).
    """
    d = np.asarray(a) - np.asarray(b)   # difference fold by fold
    k = len(d)                          # number of folds
    var = d.var(ddof=1)                 # sample variance of the differences
    if var == 0:
        # Same difference on every fold: no spread, so the formula would divide
        # by zero. A constant non-zero gap counts as significant, no gap as not.
        return 0.0 if d.mean() != 0 else 1.0
    t = d.mean() / np.sqrt((1 / k + test_fraction / (1 - test_fraction)) * var)
    # Two-sided p-value from the Student t distribution with k - 1 degrees of freedom.
    return 2 * stats.t.sf(abs(t), k - 1)


def holm(pvalues):
    """Holm correction when several tests are run at once.

    Comparing many pairs of models raises the chance that one comparison looks
    significant by luck. Holm sorts the p-values from smallest to largest,
    multiplies the smallest by m, the next by m - 1, and so on, and makes sure
    the adjusted values never go down along that order. Capped at 1.
    """
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)   # positions of the p-values from smallest to largest
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])   # max() keeps the order monotone
        adjusted[i] = min(1.0, running)
    return adjusted


def cliffs_delta(a, b):
    """Cliff's delta: effect size, i.e. how big the gap is (a p-value only says if it exists).

    Compares every score of a with every score of b:
    (number of pairs where a wins - number where b wins) / number of pairs.
    Goes from -1 (b always better) to +1 (a always better); 0 = no difference.
    """
    diff = np.asarray(a)[:, None] - np.asarray(b)[None, :]   # all pairs at once (a grid)
    return ((diff > 0).sum() - (diff < 0).sum()) / diff.size


def cliffs_magnitude(delta):
    """Turn Cliff's delta into a word, using the usual thresholds (Romano et al., 2006)."""
    d = abs(delta)
    if d < 0.147:
        return "negligible"
    if d < 0.33:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"
