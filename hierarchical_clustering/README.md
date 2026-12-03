# Hierarchical clustering on CIFAKE

The [notebook](hierarchical_clustering.ipynb) compares an initial and a tuned hierarchical clustering detector using frozen ResNet-18 features.
Both runs use the same 20,000 training images, balanced between REAL and FAKE, and the same 4,000-image sample from the separate official test split, selected using seed 42.

## Run

Open `hierarchical_clustering.ipynb` in VS Code, select your Python environment and run all cells. Install dependencies from the repository root:

```sh
python -m pip install -r hierarchical_clustering/requirements.txt
```

All implementation code is included in the notebook.

- Default behavior is to reuse saved features, clusters and predictions.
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

## Results

Three-fold training validation selects linkage and cluster count by mean ROC-AUC. Labels are used for selection and cluster scoring, but not for constructing the merge tree.

| Configuration            | Clusters | Test Balanced Accuracy | FAKE F1 | Test ROC-AUC |
| ------------------------ | -------: | ---------------------: | ------: | -----------: |
| Initial: average, cosine |        8 |                 52.00% |  64.42% |        0.539 |
| Tuned: Ward, Euclidean   |       64 |                 75.25% |  75.14% |        0.820 |

Supplementary cluster ARI/NMI compare assigned test cluster IDs with REAL/FAKE labels before binary prediction mapping. Initial: ARI 0.0035, NMI 0.0133; tuned: ARI 0.0118, NMI 0.0772. These measure cluster-label agreement rather than detection accuracy. NMI is not adjusted for chance, so avoid ranking methods with different cluster counts using NMI alone. Test images are assigned to fitted training clusters; they are not clustered independently.
