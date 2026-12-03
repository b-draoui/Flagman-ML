# The six models compared in the project, and a wrapper that chains
# preprocessing, optional SMOTE and the model in one pipeline.

import time

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.data import CATEGORICAL_COLS, NUMERIC_COLS, SEED
from src.preprocessing import build_preprocessor

# Dummy always answers the most frequent class: the floor every model must beat.
MODEL_NAMES = ["Dummy", "LogReg", "kNN", "NaiveBayes", "RandomForest", "XGBoost"]

# Models that compute distances or weights on the numbers, so they need
# log + resizing. Trees do not.
SCALED_MODELS = {"LogReg", "kNN", "NaiveBayes"}

# Models that cannot take class_weight: they get one weight per row in fit()
# instead, which has the same effect.
SAMPLE_WEIGHTED_MODELS = {"NaiveBayes", "XGBoost"}

# Settings tried for each model in notebook 02. Every combination is tested on a
# 80/20 split of the training set and the one with the best macro-F1 is kept.
# Example: XGBoost tries 2 depths x 2 learning rates = 4 combinations.
PARAM_GRIDS = {
    "Dummy": [{}],
    "LogReg": [{"C": c} for c in (0.1, 1.0, 10.0)],
    "kNN": [{"n_neighbors": k, "weights": w} for k in (1, 5, 15) for w in ("uniform", "distance")],
    "NaiveBayes": [{"var_smoothing": v} for v in (1e-9, 1e-6, 1e-3)],
    "RandomForest": [{"max_features": m, "min_samples_leaf": n} for m in ("sqrt", 0.3) for n in (1, 3)],
    "XGBoost": [{"max_depth": d, "learning_rate": lr} for d in (6, 10) for lr in (0.1, 0.3)],
}


def make_estimator(name, params, balanced=True):
    """Create the model called `name` (not trained yet).

    The settings fixed for the whole project are written here; `params` adds
    the ones from the grid (**params unpacks the dict into keyword arguments).
    Writing them once here means every notebook uses exactly the same models.

    balanced: give more weight to mistakes on rare classes (Worms, Shellcode...)
    so the model does not ignore them. kNN has no such option.
    """
    class_weight = "balanced" if balanced else None
    if name == "Dummy":
        return DummyClassifier(strategy="most_frequent")
    if name == "LogReg":
        return LogisticRegression(max_iter=2000, class_weight=class_weight, **params)
    if name == "kNN":
        return KNeighborsClassifier(n_jobs=-1, **params)
    if name == "NaiveBayes":
        return GaussianNB(**params)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=200, class_weight=class_weight, n_jobs=-1,
                                      random_state=SEED, **params)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=300, tree_method="hist", n_jobs=-1, random_state=SEED, **params)
    # Unknown name (a typo, for instance): stop with a clear error.
    raise ValueError(name)


class Model:
    """One model ready to use: preprocessing -> (SMOTE) -> model.

    smote: instead of weights, create synthetic examples of the rare classes.
    When SMOTE is on, weights are turned off so the classes are not balanced twice.
    """

    def __init__(self, name, params=None, balanced=True, log=True, smote=False,
                 numeric_cols=NUMERIC_COLS, categorical_cols=CATEGORICAL_COLS):
        self.name = name
        self.balanced = balanced
        # Step 1: preprocessing, resizing the numbers only for the models that need it.
        steps = [("pre", build_preprocessor(scale=name in SCALED_MODELS, log=log,
                                            numeric_cols=numeric_cols, categorical_cols=categorical_cols))]
        # Step 2 (optional): SMOTE.
        if smote:
            steps.append(("smote", SMOTE(random_state=SEED)))
        # Step 3: the model itself.
        steps.append(("model", make_estimator(name, params or {}, balanced and not smote)))
        # SMOTE needs imblearn's Pipeline: it must only add examples during
        # training, never during prediction.
        self.pipeline = ImbPipeline(steps) if smote else Pipeline(steps)
        # True for Naive Bayes and XGBoost when balancing with weights.
        self.sample_weighted = balanced and not smote and name in SAMPLE_WEIGHTED_MODELS
        self.fit_seconds = None

    def fit(self, X, y):
        """Train the whole pipeline and record how long it took."""
        start = time.perf_counter()
        if self.sample_weighted:
            # One weight per row, larger for rows of rare classes.
            # "model__sample_weight" sends it to the step named "model" only.
            self.pipeline.fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))
        else:
            self.pipeline.fit(X, y)
        self.fit_seconds = time.perf_counter() - start
        return self

    @property
    def classes_(self):
        """The class numbers the model knows (0 to 9)."""
        return self.pipeline.classes_

    def predict_proba(self, X):
        """Probability of each class for each row, plus prediction time per 1,000 rows."""
        start = time.perf_counter()
        proba = self.pipeline.predict_proba(X)
        # Seconds per row x 1e6 = milliseconds per 1,000 rows.
        self.predict_ms_per_1k = (time.perf_counter() - start) / len(X) * 1e6
        return proba
