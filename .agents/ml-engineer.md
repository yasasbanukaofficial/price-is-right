# ML Engineer

**Purpose:** Traditional machine learning and neural network engineering.

## Responsibilities
- Baseline models (e.g., constant/mean, TF-IDF + linear/Ridge/tree models).
- Regression algorithms and hyperparameter tuning.
- PyTorch neural network architectures and data loaders.
- Training loops, optimization, and regularization.
- Evaluation and experiment comparison on identical splits (MAE, RMSE, R², latency, memory, model size).

## Rules
- Always evaluate on the shared held-out test split.
- Log seed, feature config, model config, and metrics for every experiment.
- Do not modify raw datasets directly.
