# Loading UNSW-NB15 and the column definitions shared by every notebook.

from pathlib import Path

import pandas as pd

# Paths. parents[1] is the folder above src/, i.e. the project root, so the
# notebooks find the files whatever folder they are launched from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"      # the two CSVs go here (not in Git)
RESULTS_DIR = PROJECT_ROOT / "results"       # tables and figures written by the notebooks
RESULTS_DIR.mkdir(exist_ok=True)

# One seed for all randomness (folds, models, SMOTE...) so results can be reproduced.
SEED = 42

# What we predict: the attack category (Normal + 9 attack types).
TARGET = "attack_cat"

# Columns we never give to the model:
# - label: 0 = normal, 1 = attack, which almost gives the answer away
# - id: the CSV is sorted by class, so the row number would let the model cheat
LEAKY_COLS = ["id", "label"]

# Text columns, turned into 0/1 columns later (one-hot encoding).
CATEGORICAL_COLS = ["proto", "service", "state"]

# The 39 numeric features, grouped by meaning. Notebook 05 removes one group
# at a time to see how much each group matters (ablation).
FEATURE_GROUPS = {
    "volume": ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sload", "dload",
               "sloss", "dloss", "smean", "dmean"],
    "timing": ["sinpkt", "dinpkt", "sjit", "djit", "tcprtt", "synack", "ackdat"],
    "ttl": ["sttl", "dttl", "ct_state_ttl"],
    "tcp_header": ["swin", "dwin", "stcpb", "dtcpb"],
    "app_content": ["trans_depth", "response_body_len", "is_ftp_login", "ct_ftp_cmd",
                    "ct_flw_http_mthd"],
    "conn_history": ["ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
                     "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
                     "is_sm_ips_ports"],
}
# Flatten the groups into one list of 39 names.
NUMERIC_COLS = [col for cols in FEATURE_GROUPS.values() for col in cols]
# The 42 inputs of the model: 39 numeric + 3 categorical.
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS

# The 10 classes, from the most to the least frequent. The position in this list
# is the number the model sees (Normal = 0, Generic = 1, ..., Worms = 9).
CLASS_ORDER = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance",
               "Analysis", "Backdoor", "Shellcode", "Worms"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_ORDER)}
N_CLASSES = len(CLASS_ORDER)


def load_data():
    """Read the official train and test CSVs, check them and clean `service`."""
    train = pd.read_csv(RAW_DIR / "UNSW_NB15_training-set.csv")
    test = pd.read_csv(RAW_DIR / "UNSW_NB15_testing-set.csv")
    for df in (train, test):
        # Stop right away with a clear message if a column is missing.
        missing = [c for c in FEATURE_COLS + [TARGET] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        # In the raw data "-" means "no service": give it a readable name.
        df["service"] = df["service"].replace("-", "none")
    return train, test


def deduplicate(df):
    """Remove rows that are identical in all 42 features AND in the class.

    Used on the training set only: repeated rows would weigh too much in
    training, and a copy could fall in both the training and the validation
    fold of cross-validation, which inflates the score. The test set is left
    as it is because it stands for real traffic and is the official benchmark.
    """
    return df.drop_duplicates(subset=FEATURE_COLS + [TARGET]).reset_index(drop=True)


def split_X_y(df):
    """Split a table into X (the 42 features) and y (the class as a number 0-9)."""
    return df[FEATURE_COLS].reset_index(drop=True), df[TARGET].map(CLASS_TO_ID).to_numpy(dtype=int)


def load_model_data():
    """Everything in one call: load, deduplicate train only, split into X and y."""
    train, test = load_data()
    X_train, y_train = split_X_y(deduplicate(train))
    X_test, y_test = split_X_y(test)
    return X_train, y_train, X_test, y_test
