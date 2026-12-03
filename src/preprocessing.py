# Preparing the 42 features before they go into a model.

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data import CATEGORICAL_COLS, NUMERIC_COLS


def build_preprocessor(scale=True, log=True, numeric_cols=NUMERIC_COLS, categorical_cols=CATEGORICAL_COLS):
    """Build the preprocessing step: numbers and text columns are treated apart.

    scale            resize the numbers (needed by LogReg, kNN, Naive Bayes;
                     trees only compare values, so they get the raw numbers)
    log              apply log(1 + x) before resizing
    numeric_cols     numeric columns to keep (fewer in the ablation of notebook 05)
    categorical_cols text columns to keep

    Everything here is fitted on the training data only (means, standard
    deviations, list of categories), then applied as is to the test data.
    """
    if scale:
        # log(1 + x) squeezes very large, skewed values such as sbytes (0 to
        # millions). The +1 avoids log(0). Then StandardScaler gives every
        # column a mean of 0 and a standard deviation of 1.
        steps = [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))] if log else []
        numeric = Pipeline(steps + [("scale", StandardScaler())])
    else:
        # Trees (Random Forest, XGBoost): numbers go through unchanged.
        numeric = "passthrough"

    transformers = []
    # The two checks below skip a part when its column list is empty, which
    # happens in the ablation when a whole group of features is removed.
    if numeric_cols:
        transformers.append(("num", numeric, list(numeric_cols)))
    if categorical_cols:
        # One-hot: service = "http" becomes service_http = 1, other service_* = 0.
        # min_frequency=10: categories seen fewer than 10 times share one "rare" column.
        # handle_unknown: a category seen only in the test goes to that column
        # instead of raising an error.
        one_hot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False)
        transformers.append(("cat", one_hot, list(categorical_cols)))

    # Bundle the kept steps into one object, each applied to its own columns.
    return ColumnTransformer(transformers)
