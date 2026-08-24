import os
import sklearn
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import umap

#set the dataset path here before running
base_path = (
    
)

#cap on the number of points, otherwise UMAP/t-SNE take too long to run
MAX_UMAP_PTS = 10000
MAX_TSNE_PTS = 5000

subjects = ["S01", "S02", "S03", "S04"]
modes    = ["silent", "vocalized"]

#colors used in the PCA / UMAP / t-SNE scatter plots
WORD_COLORS = {
    "up":       "#e6194b",
    "down":     "#3cb44b",
    "left":     "#4363d8",
    "right":    "#f58231",
    "start":    "#911eb4",
    "stop":     "#42d4f4",
    "forward":  "#f032e6",
    "backward": "#bfef45",
    "rest":     "#808080",
}
DEFAULT_COLOR = "#aaaaaa"

#Feature extraction (RMS, MAV, STD, WL, ZC, SSC, IAV, VAR, DASDV,
#MSR, MFL, WAMP, LS) per channel.
#13 features x N channels (14 channels in this dataset -> 182-dimensional vector)
def extract_features(signal: np.ndarray) -> np.ndarray:
    # thresholds used by ZC, SSC and WAMP
    THRESHOLD_ZC   = 0.01
    THRESHOLD_SSC  = 0.01
    THRESHOLD_WAMP = 0.01  

    d = np.diff(signal, axis=0)    #first difference (n-1, n_channels)
    d2 = np.diff(d, axis=0)    #second difference (n-2, n_channels) -- currently unused
    abs_d = np.abs(d)

    rms = np.sqrt(np.mean(signal**2, axis=0))
    mav = np.mean(np.abs(signal), axis=0)
    std = np.std(signal, axis=0, ddof=1)
    wl = np.sum(abs_d, axis=0)

    d_sign = np.diff(np.sign(signal), axis=0)
    zc = np.sum((d_sign != 0) & (abs_d >= THRESHOLD_ZC), axis=0).astype(float)

    d_sign2 = np.diff(np.sign(d), axis=0)
    ssc = np.sum((d_sign2 != 0) & ((np.abs(d[:-1]) >= THRESHOLD_SSC) | (np.abs(d[1:]) >= THRESHOLD_SSC)), axis=0).astype(float)


    iav = np.sum(np.abs(signal), axis=0)
    var = np.var(signal, axis=0, ddof=1)
    dasdv = np.std(d, axis=0, ddof=1)
    msr = np.mean(np.sqrt(np.abs(signal)), axis=0)

    sum_sq_diff = np.sum(d**2, axis=0)
    mfl = np.log10(np.sqrt(np.maximum(sum_sq_diff, 1e-10)))
    wamp = np.sum(abs_d >= THRESHOLD_WAMP, axis=0).astype(float)

    n = signal.shape[0]
    x_sorted = np.sort(signal, axis=0)                      
    weights = (np.arange(n) / (n-1))[:, np.newaxis]   
    b0 = x_sorted.mean(axis=0)
    b1 = (weights * x_sorted).mean(axis=0)
    ls = 2*b1-b0

    #concatenate all features into a single vector
    return np.concatenate([rms, mav, std, wl, zc, ssc, iav, var, dasdv, msr, mfl, wamp, ls])


#event segmentation and feature extraction for a single file
def process_file(df: pd.DataFrame, filt_cols: list, subject: str, file: str) -> tuple:
    feats = []
    metas = []

    #identify event boundaries via label changes
    labels = df["Label_str"].values
    event_ids = np.concatenate([[0], np.cumsum(labels[1:] != labels[:-1])])

    #indices where each event starts and ends
    change_pts = np.where(np.diff(event_ids))[0] + 1
    starts = np.concatenate([[0], change_pts])
    ends = np.concatenate([change_pts, [len(labels)]])

    #full filtered signal for this file
    signal_all = df[filt_cols].values   

    for ev_id, (s, e) in enumerate(zip(starts, ends)):
        n_samples = e - s
        word = labels[s]

        #discard very short transitions (<400 ms = 200 samples at 500 Hz)
        if n_samples < 200:
            continue

        segment = signal_all[s:e]  

        #per-channel normalization within the event
        mean = segment.mean(axis=0)
        std = segment.std(axis=0)
        std[std == 0] = 1
        signal_norm = (segment - mean) / std

        #extract features from the normalized signal
        feat = extract_features(signal_norm)

        feats.append(feat)
        metas.append({"subject": subject, "word": word, "file": file, "event_id": ev_id, "n_samples": n_samples,})
    return feats, metas

#stratified subsampling (keeps class proportions)
def stratified_sample(X, meta, n_max, seed=42):
    rng = np.random.default_rng(seed)
    n_tot = len(X)

    if n_tot <= n_max:
        return X, meta, np.arange(n_tot)

    idx_sub = []
    for word in meta["word"].unique():
        idx_word = np.where(meta["word"] == word)[0]
        n_word = max(1, round(n_max * len(idx_word) / n_tot))
        chosen = rng.choice(idx_word, min(n_word, len(idx_word)), replace=False)
        idx_sub.extend(chosen.tolist())

    idx_sub = np.array(idx_sub)
    return X[idx_sub], meta.iloc[idx_sub].reset_index(drop=True), idx_sub

#output containers
all_features = {m: [] for m in modes}
all_meta     = {m: [] for m in modes}

#load files and segment into events
for subject in subjects:
    for mode in modes:
        folder = os.path.join(base_path, subject, mode)
        files = sorted(f for f in os.listdir(folder) if f.endswith(".h5"))

        #just to track loading progress
        print(f"{subject}/{mode}: {len(files)} file(s)")

        for i, file in enumerate(files, 1):
            path = os.path.join(folder, file)
            df = pd.read_hdf(path)

            filt_cols = [c for c in df.columns if "filt" in c.lower()]

            if "Label_str" not in df.columns:
                print(f"No Label_str column: {file} skipped.")
                continue

            feats, metas = process_file(df, filt_cols, subject, file)

            all_features[mode].extend(feats)
            all_meta[mode].extend(metas)
            print(f"[{i}/{len(files)}] {file} --> {len(feats)} events", flush=True)

print("\nEvents extracted per mode:")
for mode in modes:
    print(f"{mode}: {len(all_features[mode])} events")

#run the dimensionality-reduction pipeline per mode
for mode in modes:
    print(f"MODE: {mode}")

    X = np.array(all_features[mode])
    meta = pd.DataFrame(all_meta[mode])

    #outlier removal (global, computed over the full dataset -- visualization only)
    max_feat = np.max(np.abs(X), axis=1)
    threshold = np.percentile(max_feat, 99)
    mask = max_feat < threshold

    X = X[mask]
    meta = meta[mask].reset_index(drop=True)

    print(f"Events after outlier removal: {X.shape[0]}")
    print(f"Feature vector dimension: {X.shape[1]} " f"({X.shape[1] // 13} channels x 13 features: " f"RMS, MAV, STD, WL, ZC, SSC, IAV, VAR, DASDV, MSR, MFL, WAMP, LS)")

    #global standardization (fit on the full dataset -- visualization only)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    #PCA (computed on the full dataset)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    print(f"Explained variance (PCA): {pca.explained_variance_ratio_.round(4)}")

    #shared subsample used for both UMAP and t-SNE
    n_shared = min(MAX_UMAP_PTS, MAX_TSNE_PTS)
    X_sub, meta_sub, idx_sub = stratified_sample(X_scaled, meta, n_shared)
    X_pca_sub = X_pca[idx_sub]
    print(f"Points used for UMAP and t-SNE: {len(X_sub)}")

    #UMAP
    X_umap = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="euclidean", low_memory=True, n_jobs=-1,).fit_transform(X_sub)
    print("UMAP completed")

    #t-SNE
    sk_version  = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    tsne_kwargs = dict(n_components=2, perplexity=30, init="pca", method="barnes_hut", random_state=42, n_jobs=-1,)
    tsne_kwargs["max_iter" if sk_version >= (1, 4) else "n_iter"] = 500
    X_tsne = TSNE(**tsne_kwargs).fit_transform(X_sub)
    print("t-SNE completed.")

    #plot PCA, UMAP and t-SNE side by side
    words_present = sorted(meta_sub["word"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    fig.suptitle(f"Per-event features: {mode} " f"(RMS, MAV, STD, WL, ZC, SSC, IAV, VAR, DASDV, MSR, MFL, WAMP, LS -- {len(X_sub)} events)", fontsize=12, fontweight="bold")

    plot_data = [(axes[0], X_pca_sub, "PCA", f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)"), (axes[1], X_umap, "UMAP", "Dimension 1", "Dimension 2"), (axes[2], X_tsne, "t-SNE", "Dimension 1", "Dimension 2"),]

    for ax, X_proj, title, xlabel, ylabel in plot_data:
        for word in words_present:
            mask_w = meta_sub["word"] == word
            color = WORD_COLORS.get(word, DEFAULT_COLOR)
            ax.scatter(X_proj[mask_w, 0], X_proj[mask_w, 1], label=word, color=color, alpha=0.7, s=30, linewidths=0,)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(markerscale=2, fontsize=8, title="Word")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"pca_umap_tsne_{mode}.png", dpi=150, bbox_inches="tight")
    plt.show(block=False)
    plt.pause(0.5)

    print(f"Plot saved: pca_umap_tsne_{mode}.png")

#wait for Enter before closing the plot windows
input("\nPress Enter to exit")