import os
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.ensemble import RandomForestClassifier


#base path -- set your local dataset path here
base_path = (
    
)

SUBJECTS = ["S01", "S02", "S03", "S04"]
MODES    = ["silent", "vocalized"]

#participants say "start" before each command (protocol cue)
#-> run experiments with and without it
PROTOCOL_CUE = "start"

#FEATURE EXTRACTION
def extract_features(signal: np.ndarray) -> np.ndarray:
    """
    Extract 13 time-domain features per channel from a single
    (already normalized) event segment.

    Feature order: RMS, MAV, STD, WL, ZC, SSC, IAV, VAR, DASDV,
    MSR, MFL, WAMP, LS.
    """

    THRESHOLD_ZC = 0.01
    THRESHOLD_SSC = 0.01
    THRESHOLD_WAMP = 0.01

    d = np.diff(signal, axis=0)
    abs_d = np.abs(d)

    rms = np.sqrt(np.mean(signal**2, axis=0))
    mav = np.mean(np.abs(signal), axis=0)
    std = np.std(signal, axis=0, ddof=1)
    wl = np.sum(abs_d, axis=0)

    d_sign = np.diff(np.sign(signal), axis=0)
    zc = np.sum(
        (d_sign != 0) & (abs_d >= THRESHOLD_ZC),
        axis=0
    ).astype(float)

    d_sign2 = np.diff(np.sign(d), axis=0)
    ssc = np.sum(
        (d_sign2 != 0)
        & (
            (np.abs(d[:-1]) >= THRESHOLD_SSC)
            | (np.abs(d[1:]) >= THRESHOLD_SSC)
        ),
        axis=0
    ).astype(float)

    iav = np.sum(np.abs(signal), axis=0)

    var = np.var(signal, axis=0, ddof=1)

    dasdv = np.std(d, axis=0, ddof=1)

    msr = np.mean(
        np.sqrt(np.abs(signal)),
        axis=0
    )

    sum_sq_diff = np.sum(d ** 2, axis=0)

    mfl = np.log10(
        np.sqrt(
            np.maximum(
                sum_sq_diff,
                1e-10
            )
        )
    )

    wamp = np.sum(
        abs_d >= THRESHOLD_WAMP,
        axis=0
    ).astype(float)

    n = signal.shape[0]

    x_sorted = np.sort(signal, axis=0)

    weights = (
        np.arange(n) / (n - 1)
    )[:, np.newaxis]

    b0 = x_sorted.mean(axis=0)

    b1 = (
        weights * x_sorted
    ).mean(axis=0)

    ls = 2 * b1 - b0

    return np.concatenate([
        rms,
        mav,
        std,
        wl,
        zc,
        ssc,
        iav,
        var,
        dasdv,
        msr,
        mfl,
        wamp,
        ls
    ])

# DATA LOADING AND SEGMENTATION
def load_dataset(
    base_path: str,
    subjects: list,
    mode: str
) -> pd.DataFrame:
    """
    Load all .h5 files for the given subjects and speech mode,
    segment each recording into events based on label changes,
    normalize each event per channel, and extract features.

    Returns one row per event, with feature columns feat_0..feat_N.
    """

    records = []

    for subject in subjects:

        folder = os.path.join(
            base_path,
            subject,
            mode
        )

        files = sorted(
            f
            for f in os.listdir(folder)
            if f.endswith(".h5")
        )

        print(
            f"loading {subject}/{mode} --> "
            f"{len(files)} file(s)"
        )

        for file in files:

            path = os.path.join(
                folder,
                file
            )

            df = pd.read_hdf(path)

            if subject == "S01" and file == files[0]:

                print("\n===================================")
                print("FIRST FILE CHECK")
                print("===================================")

                print("File:", file)

                print("\nAll columns:")
                print(df.columns.tolist())

            # filtered EMG columns
            filt_cols = [
                c
                for c in df.columns
                if "filt" in c.lower()
            ]

            print("\nDetected channels:")
            print(filt_cols)

            if "Label_str" not in df.columns:

                print(
                    f"No Label_str column: {file} skipped."
                )

                continue

            labels = df["Label_str"].values

            signal_all = df[
                filt_cols
            ].values

            # detect event boundaries
            # via label changes
            event_ids = np.concatenate([
                [0],
                np.cumsum(
                    labels[1:] != labels[:-1]
                )
            ])

            change_pts = np.where(
                np.diff(event_ids)
            )[0] + 1

            starts = np.concatenate([
                [0],
                change_pts
            ])

            ends = np.concatenate([
                change_pts,
                [len(labels)]
            ])

            for ev_id, (s, e) in enumerate(
                zip(starts, ends)
            ):

                n_samples = e - s

                word = labels[s]

                # discard very short transitions
                # (<400 ms = 200 samples at 500 Hz)
                if n_samples < 200:
                    continue

                segment = signal_all[s:e]

                # PER-CHANNEL Z-SCORE NORMALIZATION WITHIN THE EVENT
                mean = segment.mean(axis=0)

                std = segment.std(axis=0)

                std[std == 0] = 1

                segment_norm = (
                    segment - mean
                ) / std

                # extract the 13 features
                feat = extract_features(
                    segment_norm
                )

                records.append({
                    "subject": subject,
                    "mode": mode,
                    "trial": file,
                    "event_id": ev_id,
                    "word": word,
                    "n_samples": n_samples,
                    **{
                        f"feat_{i}": v
                        for i, v in enumerate(feat)
                    },
                })

    return pd.DataFrame(records)


# PER-FOLD OUTLIER REMOVAL
def remove_outliers(
    X_train: np.ndarray,
    X_test: np.ndarray,
    pct: float = 99
):
    """
    Remove outliers using ONLY the training set to compute the
    threshold.

    The same threshold is then applied to both the training and
    the test set.

    This avoids data leakage, since no information from the test
    set is used to define the threshold.

    Returns:
        X_train_filtered
        X_test_filtered
        train_mask
        test_mask
        threshold
    """

    #Compute the maximum absolute value across all features of each event.
    train_max_feat = np.max(
        np.abs(X_train),
        axis=1
    )

    #Threshold computed ONLY on the training set
    threshold = np.percentile(
        train_max_feat,
        pct
    )

    #Training mask
    train_mask = (
        train_max_feat < threshold
    )

    #Test mask
    #The test set does NOT participate in computing the threshold. We only check which test events fall below the threshold learned from training.
    test_max_feat = np.max(
        np.abs(X_test),
        axis=1
    )

    test_mask = (
        test_max_feat < threshold
    )

    X_train_filtered = X_train[
        train_mask
    ]

    X_test_filtered = X_test[
        test_mask
    ]

    return (
        X_train_filtered,
        X_test_filtered,
        train_mask,
        test_mask,
        threshold
    )

#ACCURACY AND F1-SCORE
def compute_metrics(
    y_true,
    y_pred,
    labels=None
) -> dict:

    return {
        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
            labels=labels
        ),
    }


#CLASSIFIERS
def build_classifier(
    model_name: str
):
    """
    Build a classifier with scikit-learn default hyperparameters
    (no tuning), as described in the paper.
    """

    if model_name == "LDA":

        return LinearDiscriminantAnalysis(
            solver="svd"
        )

    elif model_name == "SVM":

        return SVC(
            kernel="rbf",
            C=1,
            gamma="scale"
        )

    elif model_name == "RF":

        return RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )

    else:

        raise ValueError(
            f"Unknown classifier: "
            f"{model_name}"
        )


#FOLD LOGGING
def print_fold_header(
    fold_name: str
):

    print(
        f"Fold: {fold_name}"
    )


def print_metrics(
    metrics: dict,
    n_train: int,
    n_test: int
):

    print(
        f"Train: {n_train} events --- "
        f"Test: {n_test} events"
    )

    print(
        f"Accuracy: "
        f"{metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro-F1: "
        f"{metrics['macro_f1']:.4f}"
    )


#LOSO -- Leave-One-Subject-Out
def run_loso(
    df: pd.DataFrame,
    feat_cols: list,
    classifier_name: str,
    label_col: str = "word"
) -> list:
    """
    LOSO cross-validation: for each subject, train on the
    remaining three subjects and test on the held-out one.
    """

    results = []

    for test_subj in sorted(
        df["subject"].unique()
    ):

        #Train / test split
        train_mask = (
            df["subject"] != test_subj
        )

        test_mask = (
            df["subject"] == test_subj
        )

        X_train = df.loc[
            train_mask,
            feat_cols
        ].values

        y_train = df.loc[
            train_mask,
            label_col
        ].values

        X_test = df.loc[
            test_mask,
            feat_cols
        ].values

        y_test = df.loc[
            test_mask,
            label_col
        ].values

        #OUTLIER REMOVAL
        #Threshold computed ONLY on the training set.
        (
            X_train,
            X_test,
            train_outlier_mask,
            test_outlier_mask,
            outlier_threshold
        ) = remove_outliers(
            X_train,
            X_test,
            pct=99
        )

        #Apply the same masks to the labels
        y_train = y_train[
            train_outlier_mask
        ]

        y_test = y_test[
            test_outlier_mask
        ]

        #Safety check
        if len(X_train) == 0:

            print(
                f"Fold {test_subj}: "
                f"no training events left after "
                f"outlier removal."
            )

            continue

        if len(X_test) == 0:

            print(
                f"Fold {test_subj}: "
                f"no test events left after "
                f"outlier removal."
            )

            continue

        #STANDARDIZATION
        #Fit ONLY on the training set.
        scaler = StandardScaler()

        X_train = scaler.fit_transform(
            X_train
        )

        X_test = scaler.transform(
            X_test
        )

        #CLASSIFIER
        clf = build_classifier(
            classifier_name
        )

        clf.fit(
            X_train,
            y_train
        )

        y_pred = clf.predict(
            X_test
        )

        #METRICS
        metrics = compute_metrics(
            y_test,
            y_pred
        )

        print_fold_header(
            f"Test = {test_subj}"
        )

        print_metrics(
            metrics,
            len(y_train),
            len(y_test)
        )

        print(
            f"Outliers removed from train: "
            f"{np.sum(~train_outlier_mask)}"
        )

        print(
            f"Outliers removed from test: "
            f"{np.sum(~test_outlier_mask)}"
        )

        print(
            f"Outlier threshold: "
            f"{outlier_threshold:.6f}"
        )

        print(
            "\n"
            + classification_report(
                y_test,
                y_pred,
                zero_division=0
            )
        )

        results.append({
            "fold": test_subj,
            "n_train": len(y_train),
            "n_test": len(y_test),
            "n_train_outliers": int(
                np.sum(~train_outlier_mask)
            ),
            "n_test_outliers": int(
                np.sum(~test_outlier_mask)
            ),
            "outlier_threshold":
                outlier_threshold,
            **metrics,
        })

    return results


#LOTO -- Leave-One-Trial-Out
def run_loto(
    df: pd.DataFrame,
    feat_cols: list,
    classifier_name: str,
    label_col: str = "word"
) -> list:
    """
    LOTO cross-validation: for each subject, evaluated
    separately, hold out one trial as the test set and train on
    all remaining trials from the same subject.
    """

    results = []

    for subject in sorted(
        df["subject"].unique()
    ):

        subj_df = df[
            df["subject"] == subject
        ].reset_index(drop=True)

        trials = sorted(
            subj_df["trial"].unique()
        )

        print(
            f"\n  Subject {subject} : "
            f"{len(trials)} trials"
        )

        for test_trial in trials:
            #Train / test split
            train_mask = (
                subj_df["trial"] != test_trial
            )

            test_mask = (
                subj_df["trial"] == test_trial
            )

            X_train = subj_df.loc[
                train_mask,
                feat_cols
            ].values

            y_train = subj_df.loc[
                train_mask,
                label_col
            ].values

            X_test = subj_df.loc[
                test_mask,
                feat_cols
            ].values

            y_test = subj_df.loc[
                test_mask,
                label_col
            ].values

            #Ensure every test class is present in training
            classes_train = set(
                np.unique(y_train)
            )

            classes_test = set(
                np.unique(y_test)
            )

            missing = (
                classes_test
                - classes_train
            )

            if missing:

                print(
                    f"{test_trial}: "
                    f"classes {missing} "
                    f"missing from training set, "
                    f"fold skipped."
                )

                continue

            #OUTLIER REMOVAL
            #Threshold computed ONLY on the training trials
            (
                X_train,
                X_test,
                train_outlier_mask,
                test_outlier_mask,
                outlier_threshold
            ) = remove_outliers(
                X_train,
                X_test,
                pct=99
            )

            #Apply the masks to the labels
            y_train = y_train[
                train_outlier_mask
            ]

            y_test = y_test[
                test_outlier_mask
            ]

            #Safety check
            if len(X_train) == 0:

                print(
                    f"{test_trial}: "
                    f"no training events left after "
                    f"outlier removal."
                )

                continue

            if len(X_test) == 0:

                print(
                    f"{test_trial}: "
                    f"no test events left after "
                    f"outlier removal."
                )

                continue

            #STANDARDIZATION
            #Fit ONLY on the training set.
            scaler = StandardScaler()

            X_train = scaler.fit_transform(
                X_train
            )

            X_test = scaler.transform(
                X_test
            )

            #CLASSIFIER
            clf = build_classifier(
                classifier_name
            )

            clf.fit(
                X_train,
                y_train
            )

            y_pred = clf.predict(
                X_test
            )

            #METRICS
            metrics = compute_metrics(
                y_test,
                y_pred
            )

            print_fold_header(
                f"Test = {test_trial}"
            )

            print_metrics(
                metrics,
                len(y_train),
                len(y_test)
            )

            print(
                f"Outliers removed from train: "
                f"{np.sum(~train_outlier_mask)}"
            )

            print(
                f"Outliers removed from test: "
                f"{np.sum(~test_outlier_mask)}"
            )

            print(
                f"Outlier threshold: "
                f"{outlier_threshold:.6f}"
            )

            results.append({
                "subject": subject,
                "fold": test_trial,
                "n_train": len(y_train),
                "n_test": len(y_test),
                "n_train_outliers": int(
                    np.sum(~train_outlier_mask)
                ),
                "n_test_outliers": int(
                    np.sum(~test_outlier_mask)
                ),
                "outlier_threshold":
                    outlier_threshold,
                **metrics,
            })

    return results

#SUMMARY
def summarize(
    results: list,
    label: str
):

    df_r = pd.DataFrame(
        results
    )

    print(
        f"\nSummary {label}"
    )

    print(
        f"Accuracy: "
        f"{df_r['accuracy'].mean() * 100:.2f}% "
        f"+- "
        f"{df_r['accuracy'].std() * 100:.2f}%"
    )

    print(
        f"Macro-F1: "
        f"{df_r['macro_f1'].mean():.4f} "
        f"+- "
        f"{df_r['macro_f1'].std():.4f}"
    )

    return df_r


#EXPERIMENT DEFINITIONS
def define_experiments(
    include_start: bool
) -> list:
    """
    Build the three classification scenarios (EXP1, EXP2, EXP3)
    for a given "with/without protocol cue" configuration.

    When include_start is True, "start" is treated as an
    additional target class rather than being excluded from
    the label set.
    """

    cue = (
        [PROTOCOL_CUE]
        if not include_start
        else []
    )

    nav_commands = [
        "up",
        "down",
        "left",
        "right",
        "stop",
        "forward",
        "backward"
    ]

    if include_start:
        nav_commands.append(
            "start"
        )

    experiments = [

        {
            "name": "EXP1_fala_vs_repouso",
            "description":
                "Speech (all commands) vs. rest",
            "exclude": cue,
            "binary_rest": True,
        },

        {
            "name": "EXP2_entre_frases",
            "description":
                "Between commands (no rest)",
            "exclude":
                cue + ["rest"],
            "binary_rest": False,
        },

        {
            "name": "EXP3_tudo",
            "description":
                "All classes (commands + rest)",
            "exclude": cue,
            "binary_rest": False,
        },

    ]

    return experiments

#MAIN
def main():

    all_results = []

    for mode in MODES:

        print(
            f"MODE: {mode.upper()}"
        )

        #load data and extract features
        df_mode = load_dataset(
            base_path,
            SUBJECTS,
            mode
        )

        #BUILD THE TWO FEATURE SETS
        #FEATURE SETS FOR THE ABLATION STUDY
        
        feat_cols_13 = [
            c
            for c in df_mode.columns
            if c.startswith("feat_")
        ]

        #This dataset has 14 channels.
        #Each channel has 13 features.

        n_channels = len(feat_cols_13) // 13

        print(
            f"\nNumber of detected channels: {n_channels}"
        )

        # Indices of the features (per channel)
        #
        #0 = RMS
        #1 = MAV
        #2 = STD
        #3 = WL
        #4 = ZC
        #5 = SSC
        #6 = IAV
        #7 = VAR
        #8 = DASDV
        #9 = MSR
        #10 = MFL
        #11 = WAMP
        #12 = LS


        #REMOVING RMS, STD AND VAR
        feat_cols_10 = []

        for feature_idx in range(13):

            #column indices for this feature type
            start = feature_idx * n_channels
            end = start + n_channels

            if feature_idx in {0, 2, 7}:
                continue

            feat_cols_10.extend(
                [
                    f"feat_{i}"
                    for i in range(start, end)
                ]
            )

        print(
            f"Features including RMS/STD/VAR: "
            f"{len(feat_cols_13)}"
        )

        print(
            f"Features excluding RMS/STD/VAR: "
            f"{len(feat_cols_10)}"
        )

        #ABLATION: 13 FEATURES vs 10 FEATURES
        feature_sets = {
            "13_features": feat_cols_13,
            "10_features": feat_cols_10
        }

        # WITH AND WITHOUT START
        for include_start in [False, True]:

            scenario_label = (
                "With Start"
                if include_start
                else "Without Start"
            )

            experiments = define_experiments(
                include_start
            )

            for exp in experiments:

                print(
                    "\n"
                    + "=" * 70
                )

                print(
                    f"{exp['name']} — "
                    f"{exp['description']}"
                )

                print(
                    f"[{scenario_label}]"
                )

                print(
                    "=" * 70
                )

                #CLASS FILTERING
                df_exp = df_mode[
                    ~df_mode["word"].isin(
                        exp["exclude"]
                    )
                ].copy()

                #speech vs rest
                if exp["binary_rest"]:

                    df_exp["word"] = (
                        df_exp["word"].apply(
                            lambda w:
                            "rest"
                            if w == "rest"
                            else "speech"
                        )
                    )

                classes_present = sorted(
                    df_exp["word"].unique()
                )

                print(
                    f"\nClasses: "
                    f"{classes_present}"
                )

                print(
                    f"Events: "
                    f"{len(df_exp)}"
                )

                #ABLATION
                for feature_set_name, feat_cols in feature_sets.items():

                    print(
                        "\n"
                        + "-" * 70
                    )

                    print(
                        f"FEATURE SET: {feature_set_name}"
                    )

                    print(
                        f"Number of features: "
                        f"{len(feat_cols)}"
                    )

                    print(
                        "-" * 70
                    )

                    #CLASSIFIERS
                    for classifier_name in [
                        "LDA",
                        "SVM",
                        "RF"
                    ]:

                        print(
                            f"\nCLASSIFIER: "
                            f"{classifier_name}"
                        )

                        #LOSO
                        print(
                            "\nLOSO "
                            "(inter-subject)"
                        )

                        loso_results = run_loso(
                            df_exp,
                            feat_cols,
                            classifier_name
                        )

                        summarize(
                            loso_results,
                            f"LOSO: "
                            f"{classifier_name} "
                            f"({feature_set_name})"
                        )

                        #LOTO
                        print(
                            "\nLOTO "
                            "(intra-subject)"
                        )

                        loto_results = run_loto(
                            df_exp,
                            feat_cols,
                            classifier_name
                        )

                        summarize(
                            loto_results,
                            f"LOTO: "
                            f"{classifier_name} "
                            f"({feature_set_name})"
                        )

                        # TAG RESULTS WITH METADATA
                        for r in loso_results:

                            r.update({
                                "classifier":
                                    classifier_name,
                                "mode":
                                    mode,
                                "scenario":
                                    scenario_label,
                                "experiment":
                                    exp["name"],
                                "cv":
                                    "LOSO",
                                "feature_set":
                                    feature_set_name
                            })

                        for r in loto_results:

                            r.update({
                                "classifier":
                                    classifier_name,
                                "mode":
                                    mode,
                                "scenario":
                                    scenario_label,
                                "experiment":
                                    exp["name"],
                                "cv":
                                    "LOTO",
                                "feature_set":
                                    feature_set_name
                            })

                        all_results.extend(
                            loso_results
                        )

                        all_results.extend(
                            loto_results
                        )

    #FINAL SUMMARY TABLE
    df_all = pd.DataFrame(
        all_results
    )

    summary = (
    df_all
    .groupby([
        "feature_set",
        "classifier",
        "mode",
        "scenario",
        "experiment",
        "cv"
    ])[[
        "accuracy",
        "macro_f1"
    ]]
    .agg([
        "mean",
        "std"
    ])
    .round(4)
)
    print(
        "\nOVERALL SUMMARY"
    )

    print(
        summary.to_string()
    )

    #SAVE RESULTS
    out_csv = os.path.join(
        os.path.dirname(
            os.path.abspath(__file__)
        ),
        "classifiers_results_all_folds.csv"
    )

    df_all.to_csv(
        out_csv,
        index=False
    )

    print(
        f"\nFull results saved to: {out_csv}"
    )

#ENTRY POINT
if __name__ == "__main__":
    main()