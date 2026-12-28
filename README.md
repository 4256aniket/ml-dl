# ML and DL basics, hands on

Start JupyterLab, then open the notebooks in order:

```
uv run jupyter lab
```

| Notebook | You learn |
|---|---|
| `01_what_is_ml` | features, labels, train/test split, kNN, scaling |
| `02_linear_regression` | loss, gradient descent, learning rate |
| `03_logistic_regression` | classification, precision and recall |
| `04_overfitting` | regularisation, cross-validation |
| `05_trees_and_forests` | trees, random forests, boosting |
| `06_clustering_and_pca` | learning without labels |
| `07_pytorch_tensors_autograd` | tensors, backpropagation, the training loop |
| `08_neural_networks` | layers, activations, `nn.Module` |
| `09_training_well` | optimizers, batches, dropout, early stopping |
| `10_convolutional_networks` | image models |
| `11_attention_and_transformers` | attention and a tiny language model |

1 to 6 use scikit-learn, 7 to 11 use PyTorch. Each notebook ends with exercises and hidden solutions.
Plot helpers live in `viz.py`; you can ignore that file.

If an animation is blank in JupyterLab, rerun its cell (or run `uv run jupyter trust *.ipynb`).
