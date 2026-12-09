Select a gene panel from an h5ad reference
==========================================

Install panelVI in a Python 3.12 or newer environment:

.. code-block:: console

   $ python -m pip install panelVI

Prepare an AnnData file with raw counts in ``adata.X``, gene names in
``adata.var_names``, and annotations in ``adata.obs``. The example assumes
the annotation columns are named ``feature_matrix_label``, ``class``,
``subclass``, and ``cluster``.

Create the collection
---------------------

.. code-block:: python

   from panelvi import create_annbatch_collection, run_panel_selection

   collection, backing = create_annbatch_collection("reference.h5ad", "reference.zarr")

Conversion loads the reference into memory. Keep the collection
(``reference.zarr``) and its backing store (``reference_adata.zarr``) together.

Select and inspect the genes
----------------------------

.. code-block:: python

   result = run_panel_selection(collection, output="results/panel.txt", top_k=1000)
   print(result["selected_genes"][:10])

The gene list is saved in ``results/panel.txt``. Inspect
``results/panel_gene_scores.csv`` for gene scores and ``results/panel_elbo.png``
for the training and validation curves. If your counts are in a layer or your
annotation columns use different names, set the corresponding arguments in
:func:`panelvi.run_panel_selection`.
