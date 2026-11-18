# Detecting AI-generated images with hierarchical clustering

DTU 02807 · Computational Tools for Data Science 

We compare two agglomerative hierarchical-clustering configurations on CIFAKE using the same frozen ResNet-18 image embeddings.

[Course requirements](https://courses.compute.dtu.dk/02807/2026/project/project.pdf)

## Results

Each configuration uses the same balanced sample of 1,000 training images and all 20,000 official test images. Three-fold, training-only validation selects the tuned configuration by mean ROC AUC.

| Configuration | Linkage and distance | Clusters | Validation ROC AUC | Test accuracy | Test FAKE F1 | Test ROC AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Initial ResNet | Average, cosine | 8 | 0.5404 | 52.26% | 53.35% | 0.5218 |
| Tuned ResNet | Ward, Euclidean | 64 | 0.7566 | 69.16% | 70.43% | 0.7772 |

The tuned configuration improved accuracy by about 17 percentage points with the image representation held fixed. The experiment changes linkage, distance and cut size together. The results measure performance on CIFAKE's image sources and generator.

## Setup

Use Python 3.11 or newer with matching PyTorch and Torchvision builds. Run these commands from the repository root, the parent of this folder. To run the notebook interactively, install JupyterLab with `python -m pip install jupyterlab`. On Windows, activate the existing environment with `.\.venv\Scripts\Activate.ps1` or substitute `.\.venv\Scripts\python.exe` for `python`.

~~~sh
python -m pip install "torch>=2.5" "torchvision>=0.20" "numpy>=1.26" "Pillow>=10" "scipy>=1.12" "scikit-learn>=1.4" "matplotlib>=3.8" "threadpoolctl>=3.1"
python hierarchical_clustering/hierarchical_clustering.py download
~~~

The official CIFAKE release contains 50,000 training and 10,000 test images per label. If Kaggle asks for sign-in, download its ZIP and run `python hierarchical_clustering/hierarchical_clustering.py download --zip "/path/to/archive.zip"`. Images are installed in the repository's `data/cifake`. Embeddings, results, and cached weights are stored in the repository's `outputs/` and `.cache/` folders. [Dataset on Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)

### Quick run

~~~sh
python hierarchical_clustering/hierarchical_clustering.py extract --limit-per-class 100 --out outputs/quick
python hierarchical_clustering/hierarchical_clustering.py cluster --features outputs/quick/train.npz --out outputs/quick/initial
python hierarchical_clustering/hierarchical_clustering.py tune --features outputs/quick/train.npz --out outputs/quick/tuned
~~~

### Full evaluation

~~~sh
python hierarchical_clustering/hierarchical_clustering.py extract --split train --limit-per-class 500 --out outputs/demo
python hierarchical_clustering/hierarchical_clustering.py extract --split test
python hierarchical_clustering/hierarchical_clustering.py cluster --features outputs/demo/train.npz --test outputs/features/test.npz --out outputs/comparison
python hierarchical_clustering/hierarchical_clustering.py tune --features outputs/demo/train.npz --test outputs/features/test.npz
~~~

The [notebook](hierarchical_clustering_resnet.ipynb) contains the full evaluation and saved figures. It reuses local features and results when available. The first extraction caches about 45 MB of pretrained weights in `.cache/torch/hub/`. Full test extraction can take several minutes on CPU.

## Method

1. Extract one 512-dimensional, L2-normalized embedding per image with a frozen ImageNet ResNet-18. [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
2. Fit the hierarchy on a balanced training sample. Validation compares average and complete linkage with cosine distance, and Ward linkage with Euclidean distance, across cuts of 2, 8, 16, 32 and 64 clusters. Each fold fits its own tree. [SciPy linkage reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html)
3. Assign each test image to an existing training cluster using the same linkage rule. The cluster's training FAKE fraction is the image score. Scores of at least 0.5 predict FAKE.

## Outputs

- `outputs/comparison/` contains the initial configuration. `outputs/tune/` contains validation scores and the selected experiment.
- Each experiment saves `predictions.csv`, `detection_metrics.json`, training cluster assignments, the merge tree, and a dendrogram. Join predictions with teammates' results by image path.
- [hierarchical_clustering.py](hierarchical_clustering.py) defines the CLI. [hierarchical_clustering_features.py](hierarchical_clustering_features.py) downloads the data and extracts embeddings. [hierarchical_clustering_analysis.py](hierarchical_clustering_analysis.py) fits, tunes, and evaluates the detector.

[Bird and Lotfi, CIFAKE (2024)](https://doi.org/10.1109/ACCESS.2024.3356122) · [Krizhevsky and Hinton, CIFAR-10 (2009)](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf)
