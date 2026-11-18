"""Fit, tune and evaluate agglomerative clustering as a CIFAKE detector."""

import csv
import json

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, silhouette_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from hierarchical_clustering_features import load_features


def balanced_rows(labels, limit, seed):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == label) for label in ("FAKE", "REAL")]
    per_class = min(limit, *(len(group) for group in groups))
    if per_class == 0:
        raise ValueError("Training requires both CIFAKE labels.")
    rows = np.concatenate([rng.choice(group, per_class, replace=False) for group in groups])
    return rng.permutation(rows)


def geometry(train, other, method):
    metric = "euclidean" if method == "ward" else "cosine"
    if metric == "cosine":
        train, other = normalize(train), normalize(other)
        if not np.any(train, axis=1).all():
            raise ValueError("Cosine linkage requires nonzero training vectors.")
    return train, other, metric


def merge_tree(train, method, metric):
    distances = np.maximum(pdist(train, metric=metric), 0)
    return linkage(distances, method=method), distances


def assign_clusters(train, labels, groups, other, method):
    """Attach each new image using the fitting linkage's distance to a singleton."""
    cluster_ids = np.unique(groups)
    members = [train[groups == key] for key in cluster_ids]
    fake_fraction = np.array([np.mean(labels[groups == key] == "FAKE") for key in cluster_ids])
    means = np.array([group.mean(axis=0) for group in members])
    if method == "average":
        # With unit vectors, the mean dot product gives the mean cosine similarity.
        nearest = np.argmax(other @ means.T, axis=1)
    elif method == "ward":
        sizes = np.array([len(group) for group in members])
        cost = cdist(other, means, metric="sqeuclidean") * (sizes / (sizes + 1))
        nearest = np.argmin(cost, axis=1)
    else:
        # Complete linkage uses the farthest member. Cap the temporary matrix size.
        nearest = np.empty(len(other), dtype=int)
        for start in range(0, len(other), 512):
            batch = other[start:start + 512]
            maximum_distances = [1 - (batch @ group.T).min(axis=1) for group in members]
            nearest[start:start + len(batch)] = np.argmin(maximum_distances, axis=0)
    return cluster_ids[nearest], fake_fraction[nearest]


def tune(vectors, labels, seed, out):
    """Select linkage and cut size using only training images."""
    if min(np.count_nonzero(labels == label) for label in ("FAKE", "REAL")) < 3:
        raise ValueError("Three-fold validation requires at least three images of each label.")
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
                 .split(labels, labels))
    sizes = [size for size in (2, 8, 16, 32, 64) if size < min(len(fit) for fit, _ in folds)]
    results = []
    for method in ("average", "complete", "ward"):
        fold_scores = {size: [] for size in sizes}
        for fit, valid in folds:
            train, other, metric = geometry(vectors[fit], vectors[valid], method)
            tree, _ = merge_tree(train, method, metric)
            # Reuse the same merge tree for every candidate number of clusters.
            cuts = cut_tree(tree, n_clusters=sizes)
            for size, groups in zip(sizes, cuts.T):
                _, scores = assign_clusters(train, labels[fit], groups, other, method)
                fold_scores[size].append(roc_auc_score(labels[valid] == "FAKE", scores))
        for size, scores in fold_scores.items():
            results.append({
                "representation": "resnet", "linkage": method, "clusters": size,
                "mean_validation_auc": float(np.mean(scores)),
                "fold_auc_std": float(np.std(scores)),
                **{f"fold_{index}_auc": score for index, score in enumerate(scores, 1)},
            })
    # Prefer the smaller cut when two configurations tie on mean validation AUC.
    results.sort(key=lambda row: (-row["mean_validation_auc"], row["clusters"]))
    with (out / "validation.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    write_json(results[0], out / "selected_config.json")
    return results[0]


def run_clustering(args):
    reference = load_features(args.features)
    if reference["split"].item() != "train":
        raise ValueError("Clustering requires a training archive.")
    rows = balanced_rows(reference["labels"], args.limit_per_class, args.seed)
    labels = reference["labels"][rows]
    paths = reference["paths"][rows]
    args.out.mkdir(parents=True, exist_ok=True)

    vectors = reference["embeddings"][rows]

    with threadpool_limits(limits=4, user_api="blas"):
        config = tune(vectors, labels, args.seed, args.out) if args.command == "tune" else {
            "representation": "resnet", "linkage": args.linkage, "clusters": args.clusters,
        }
        method, size = config["linkage"], config["clusters"]
        if not 2 <= size < len(rows):
            raise ValueError(f"Choose between 2 and {len(rows) - 1} clusters for this sample.")

        # Test data is loaded only after the configuration has been chosen.
        test = load_features(args.test or args.features.with_name("test.npz"))
        if test["split"].item() != "test" or set(test["labels"]) != {"FAKE", "REAL"}:
            raise ValueError("Evaluation requires a test archive with both CIFAKE labels.")
        if any(reference[key].item() != test[key].item() for key in ("encoder", "image_size")):
            raise ValueError("Train and test ResNet features must share the encoder and image size.")
        train, other, metric = geometry(vectors, test["embeddings"], method)
        tree, distances = merge_tree(train, method, metric)
        groups = cut_tree(tree, n_clusters=size).ravel() + 1
        assigned, scores = assign_clusters(train, labels, groups, other, method)

    np.save(args.out / "linkage.npy", tree)
    write_csv(args.out / "assignments.csv", ["path", "label", "cluster"], zip(paths, labels, groups))
    evaluate(test, assigned, scores, len(rows), config, args.out)
    summary = []
    for number in np.unique(groups):
        members = labels[groups == number]
        summary.append({
            "cluster": int(number), "size": len(members),
            "FAKE": int(np.count_nonzero(members == "FAKE")),
            "REAL": int(np.count_nonzero(members == "REAL")),
        })
    write_json({
        **config, "sample_size": len(rows), "seed": args.seed, "distance": metric,
        "silhouette": silhouette_score(squareform(distances), groups, metric="precomputed"),
        "adjusted_rand_vs_labels": adjusted_rand_score(labels, groups), "clusters": summary,
    }, args.out / "summary.json")
    plot_tree(tree, size, args.out)


def write_json(data, path):
    rendered = json.dumps(data, indent=2)
    path.write_text(rendered + "\n", encoding="utf-8")
    print(f"{path}\n{rendered}", flush=True)


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


def evaluate(test, clusters, scores, training_count, config, out):
    truth = test["labels"]
    predictions = np.where(scores >= 0.5, "FAKE", "REAL")
    write_csv(out / "predictions.csv", ["path", "true_label", "predicted_label", "fake_score", "cluster"],
              zip(test["paths"], truth, predictions, scores, clusters))
    write_json({
        **config, "training_sample_count": training_count, "test_count": len(truth),
        "fake_threshold": 0.5,
        "accuracy": accuracy_score(truth, predictions),
        "balanced_accuracy": balanced_accuracy_score(truth, predictions),
        "fake_precision": precision_score(truth, predictions, pos_label="FAKE", zero_division=0),
        "fake_recall": recall_score(truth, predictions, pos_label="FAKE", zero_division=0),
        "fake_f1": f1_score(truth, predictions, pos_label="FAKE", zero_division=0),
        "roc_auc": roc_auc_score(truth == "FAKE", scores),
        "confusion_matrix_labels": ["REAL", "FAKE"],
        "confusion_matrix": confusion_matrix(truth, predictions, labels=["REAL", "FAKE"]).tolist(),
    }, out / "detection_metrics.json")


def plot_tree(tree, size, out):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from scipy.cluster.hierarchy import dendrogram

    fig = Figure(figsize=(11, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    merges_at_cut = len(tree) + 1 - size
    cut_height = tree[merges_at_cut - 1:merges_at_cut + 1, 2].mean()
    dendrogram(tree, truncate_mode="lastp", p=min(max(24, size), 64), leaf_rotation=90,
               color_threshold=cut_height, above_threshold_color="0.3", ax=ax)
    ax.axhline(cut_height, color="0.45", linestyle="--", linewidth=1,
               label=f"Cut for {size} clusters")
    ax.set(title="CIFAKE hierarchical clustering", xlabel="Leaf index or subtree size in parentheses",
           ylabel="Linkage distance at merge")
    ax.legend(loc="lower right")
    fig.savefig(out / "dendrogram.png", dpi=160)
