# panelVI

Imaging spatial transcriptomics gene panel selection with sparse hierarchical scANVI. The workflow
pretrains scVI, learns gene gates with subclass and cluster supervision, and
selects a panel using gate scores or a greedy Spearman redundancy penalty.

## Documentation

Browse the [API reference](docs/api/index.rst) and
[tutorials](docs/tutorials/select-a-panel.rst). To build the HTML documentation
locally from the repository root, run:

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -W -b html docs build/docs
```

Open `build/docs/index.html` to view the site.


## Installation

Use Python 3.12 or newer.

```bash
pip install panelVI
```

## Prepare a collection and select a panel

```python
from panelvi import create_annbatch_collection, run_panel_selection

collection_path, backing_path = create_annbatch_collection(
    "reference.h5ad",
    "reference.zarr",
)

result = run_panel_selection(
    collection_path,
    output="results/panel.txt",
    top_k=1000,
    batch_key="feature_matrix_label",
    class_key="class",
    subclass_key="subclass",
    cluster_key="cluster",
    scvi_handoff_dir="results/scvi_handoff",
)

genes = result["selected_genes"]
scores = result["importance_scores"]
model = result["model"]
```

Collection preparation loads the input h5ad into memory and creates annbatch
metadata in `reference.zarr` with a backing AnnData store in
`reference_adata.zarr`. Keep both artifacts together. Set `shuffle=False` to
disable shuffling or `overwrite=True` to replace existing artifacts. If an
explicit `zarr_path` does not follow the default naming scheme, pass the returned
`backing_path` directly to `run_panel_selection`.

The count matrix is read from `adata.X`, or from the layer specified by `layer`.
By default, `adata.obs` must contain `feature_matrix_label`, `class`, `subclass`,
and `cluster`. Adapt the keyword arguments to your data. Gene names come from
`adata.var_names`.

For `results/panel.txt`, selection also writes `panel_elbo.tsv`, `panel_elbo.png`,
`panel_gene_scores.csv`, and `panel_gate_hist.png` in `results/`. Existing result
files require `overwrite=True`. An existing scVI handoff model is reused; use a new handoff directory for a new
pretraining run or different input data.

Training and selection parameters are explicit keyword arguments. For example,
use `selection_strategy="topk"` to select solely by gate score, or
`accelerator="cpu", precision="32-true"` to explicitly train on CPU. For Linux
multiprocessing, the original workflow recommends `multiprocessing_context="spawn"`.
Use `help(run_panel_selection)` to inspect the complete function signature.

## Train directly from AnnData

The original model and training API is preserved in
`panelvi.hierarchical_scanvi_panel`:

```python
import anndata as ad
from panelvi.hierarchical_scanvi_panel import (
    HierarchicalSCANVI,
    TrainingPhase,
    default_training_phases,
    select_top_k_genes,
    train_sparse_hierarchical_scanvi,
)

adata = ad.read_h5ad("reference.h5ad")
result = train_sparse_hierarchical_scanvi(
    adata,
    batch_key="feature_matrix_label",
    top_k=1000,
    scvi_handoff_dir="results/scvi_handoff",
)
```

The training function returns the selected genes, scores, trained model, ELBO
history, phase summaries, and scVI handoff paths. Use `run_panel_selection` when
you also want result tables and plots written automatically.

If you find this package helpful, please cite this repository.
