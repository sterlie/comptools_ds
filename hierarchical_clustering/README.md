# Hierarchical clustering on CIFAKE

The [notebook](hierarchical_clustering.ipynb) compares an initial and a tuned hierarchical clustering detector using frozen ResNet-18 features.
Both runs use the same 20,000 training images, balanced between REAL and FAKE, and the separate 20,000-image test set.

## Run

Open `hierarchical_clustering.ipynb` in VS Code, select your Python environment and run all cells. Install dependencies from the repository root:

```sh
python -m pip install -r requirements.txt
```

All implementation code is included in the notebook.

- Default settings reuse saved features and results, then recreate tables and plots.
- Set `REFIT = True` to repeat validation and clustering using saved features.
- Set `REEXTRACT = True` to also regenerate image features.

## Data and saved files

Dataset: [CIFAKE on Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images).

The saved files are inside `hierarchical_clustering/outputs/`. Keep these paths relative to the repository root:

```text
hierarchical_clustering/outputs/features/test.npz
hierarchical_clustering/outputs/large/features/train.npz
hierarchical_clustering/outputs/large/initial/
hierarchical_clustering/outputs/large/tuned/
```

The result folders contain predictions, training cluster assignments, merge trees and metrics. The tuned folder also contains validation scores and the selected configuration. Figures are saved to `hierarchical_clustering/outputs/large/report_figures/`.

Fresh feature extraction requires the images and pretrained ResNet-18 weights, which the notebook downloads if needed. If Kaggle requires sign-in, download and unzip the dataset manually into `data/cifake/`, preserving `train/REAL`, `train/FAKE`, `test/REAL` and `test/FAKE`.

## Results

Three-fold training validation selects linkage and cluster count by mean ROC-AUC. Labels are used for selection and cluster scoring, but not for constructing the merge tree.

| Configuration            | Clusters | Test accuracy | FAKE F1 | Test ROC-AUC |
| ------------------------ | -------: | ------------: | ------: | -----------: |
| Initial: average, cosine |        8 |        51.72% |  64.29% |        0.541 |
| Tuned: Ward, Euclidean   |       64 |        73.95% |  74.00% |        0.818 |
