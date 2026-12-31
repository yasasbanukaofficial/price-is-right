<div align="center">
  <img src=".github/assets/hero-light.svg" width="100%" alt="PriceScribe — LLM-based product price prediction. From product descriptions to estimated prices using classical ML, PyTorch neural networks, and LoRA or QLoRA fine-tuned open-weight LLMs.">
</div>

<p align="center">
  <i>Can a model learn what a product is worth from its description?</i><br>
  From regression baselines to parameter-efficient fine-tuning of open-weight LLMs.
</p>

<div align="center">
  <a href="#project-status"><img src="https://img.shields.io/badge/STATUS-IN%20PROGRESS-D97706?style=flat-square&labelColor=0A1120" alt="Project status: in progress"></a>
  <a href="https://www.python.org"><img src="https://img.shields.io/badge/PYTHON-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white&labelColor=0A1120" alt="Python 3.10+"></a>
  <a href="https://pytorch.org"><img src="https://img.shields.io/badge/PYTORCH-EE4C2C?style=flat-square&logo=pytorch&logoColor=white&labelColor=0A1120" alt="PyTorch"></a>
  <a href="https://huggingface.co"><img src="https://img.shields.io/badge/HUGGING%20FACE-Transformers%20%C2%B7%20PEFT%20%C2%B7%20TRL-FFD21E?style=flat-square&logo=huggingface&logoColor=black&labelColor=0A1120" alt="Hugging Face: Transformers, PEFT, TRL"></a>
  <img src="https://img.shields.io/badge/FINE--TUNING-LoRA%20%2F%20QLoRA-0D9488?style=flat-square&labelColor=0A1120" alt="Fine-tuning: LoRA / QLoRA">
  <a href="https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"><img src="https://img.shields.io/badge/DATASET-Amazon%20Reviews%202023%20%C2%B7%20Electronics-4F46E5?style=flat-square&logo=huggingface&logoColor=white&labelColor=0A1120" alt="Dataset: Amazon Reviews 2023, raw_meta_Electronics"></a>
</div>

---

## Contents

| | |
|---|---|
| [Overview](#overview) | [Project Objectives](#project-objectives) |
| [Dataset](#dataset) | [Planned Approach](#planned-approach) |
| [Parameter-Efficient Fine-Tuning](#parameter-efficient-fine-tuning) | [Evaluation](#evaluation) |
| [Business and Engineering Trade-offs](#business-and-engineering-trade-offs) | [Technology Stack](#technology-stack) |
| [Repository Structure](#repository-structure) | [Getting Started](#getting-started) |
| [Project Status](#project-status) | [Expected Outcome](#expected-outcome) |

---

## Overview

Product pricing is shaped by specifications, brand, features, category, and market positioning. **PriceScribe** is an experimental machine learning and LLM fine-tuning project that asks whether models can learn those relationships from product descriptions alone and estimate what a product costs.

The project follows a deliberate, comparative path:

1. **Baseline** with conventional regression on vectorized text.
2. **Build** a neural network in PyTorch to understand the fundamentals of deep learning.
3. **Fine-tune** pretrained open-weight LLMs with parameter-efficient methods: LoRA and QLoRA.
4. **Compare** every approach on the same test data, with the same metrics.

The primary objective is to understand how to adapt existing open-weight models for a specialized numerical prediction task — and to evaluate whether fine-tuning delivers meaningful improvements over simpler methods.

---

## Project Objectives

- Investigate, clean, and prepare real-world product pricing data.
- Understand regression fundamentals through practical implementation.
- Build and evaluate a neural network using PyTorch.
- Explore pretrained open-weight language models.
- Fine-tune LLMs using LoRA and QLoRA.
- Compare pretrained and fine-tuned model performance.
- Evaluate the trade-offs between accuracy, inference speed, and computational requirements.

---

## Dataset

**Amazon Reviews 2023 — Electronics Metadata** — [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (`raw_meta_Electronics`, `split="full"`)

The dataset contains ~1.6M product records with structured metadata for building pricing features and prompts:

| Field | Type | Description |
|---|---|---|
| `title` | string | Product name / title |
| `description` | list of strings | Detailed paragraph descriptions |
| `features` | list of strings | Bullet-point feature highlights and specs |
| `details` | dict / string | Structured specification table (brand, model, dimensions, etc.) |
| `categories` | list of strings | Breadcrumb category hierarchy |
| `main_category` | string | Primary top-level category |
| `store` | string | Brand or storefront name |
| `price` | float / string | Product price in USD (target; may be null/missing) |
| `average_rating` | float | Average customer rating |
| `rating_number` | int | Total number of ratings |
| `parent_asin` | string | Standardized parent product identifier |
| `images` | list of dicts | Product image metadata/URLs |
| `videos` | list of dicts | Embedded product video metadata |
| `bought_together` | string / list | Frequently bought together item links |

The data is investigated, cleaned, and transformed into suitable training formats for each model architecture. Initial exploration is documented in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb), and preprocessing is in [`notebooks/02_data_preprocessing.ipynb`](notebooks/02_data_preprocessing.ipynb).

---

## Planned Approach

<div align="center">
  <img src=".github/assets/roadmap-light.svg" width="100%" alt="Planned approach: stage 01 data preparation, stage 02 classical ML, stage 03 neural network, stage 04 LLM fine-tuning with LoRA and QLoRA, evaluated with MAE, RMSE, R², latency, memory and model size.">
</div>

Four modeling stages, one consistent evaluation harness.

### 1. Data Investigation and Preparation

- Exploratory data analysis.
- Missing-value and duplicate handling.
- Price distribution and outlier investigation.
- Text preparation.
- Training, validation, and test dataset creation.

### 2. Traditional Machine Learning

- Text vectorization.
- Regression algorithms.
- Baseline performance evaluation.

### 3. Neural Network Implementation

- PyTorch implementation.
- Text representation and embeddings.
- Model training and evaluation.
- Performance comparison against traditional approaches.

### 4. Large Language Model Fine-Tuning

The central component of the project — see [Parameter-Efficient Fine-Tuning](#parameter-efficient-fine-tuning) for the details.

### 5. Model Evaluation and Comparison

Every approach is evaluated on consistent test data using the metrics in [Evaluation](#evaluation), with inference latency, memory consumption, and model size recorded alongside accuracy.

---

## Parameter-Efficient Fine-Tuning

<div align="center">
  <img src=".github/assets/finetune-light.svg" width="100%" alt="Inside the fine-tuning step: a frozen open-weight LLM stays untouched, small trainable LoRA adapters learn the pricing signal using W' = W + BA, and the result is a price-aware model that turns descriptions into price estimates. QLoRA uses a 4-bit quantized base.">
</div>

Fine-tuning is the heart of this project. Rather than updating every weight in a large model, parameter-efficient fine-tuning keeps the pretrained base frozen and trains a small set of adapter parameters:

| Method | Base model | What trains | Why it matters |
|---|---|---|---|
| **LoRA** | Frozen, original precision | Low-rank adapter matrices `A` and `B` (`W' = W + BA`) | Tiny trainable footprint; lightweight, portable adapters |
| **QLoRA** | Frozen, 4-bit quantized | LoRA adapters on top of the quantized base | Fits larger models into limited GPU memory |

The fine-tuning workflow covers:

- Exploring and selecting suitable pretrained open-weight models.
- Understanding tokenization and model architecture.
- Preparing instruction-based training datasets.
- Implementing LoRA with Hugging Face PEFT.
- Exploring quantization and QLoRA.
- Saving, reloading, and evaluating fine-tuned models.

---

## Evaluation

All approaches are compared on the same held-out test data with regression metrics that are easy to interpret for prices:

| Metric | Purpose |
|---|---|
| **MAE** | Average absolute prediction error, in dollars |
| **RMSE** | Penalizes larger prediction errors more heavily |
| **R²** | Measures the variance in price explained by the model |

Accuracy is only part of the story. Each approach is also assessed on:

- **Inference latency** — how fast is a prediction?
- **Memory consumption** — what does it take to load and run the model?
- **Model size** — full weights versus base + small LoRA adapters?

---

## Business and Engineering Trade-offs

A model is only useful if it fits the problem, the budget, and the latency target. The project explores when each approach is appropriate:

| Approach | Best suited for | Trade-off |
|---|---|---|
| **Traditional ML** | Fast, low-cost baselines with small data and strict latency budgets | Limited semantic understanding of long descriptions |
| **Prompting a pretrained LLM** | Quick prototypes with no training cost | Unreliable numerical calibration; sensitive to prompt design |
| **Fine-tuning (LoRA / QLoRA)** | Domain-specific accuracy using open-weight models you control | Requires curated data, GPU time, and careful evaluation |
| **Retrieval-Augmented Generation (RAG)** | Pricing that depends on retrieved catalog or market facts | Needs retrieval infrastructure; complements, rather than replaces, learned pricing structure |

---

## Technology Stack

| Layer | Tools |
|---|---|
| **Language** | Python |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn |
| **Deep Learning** | PyTorch |
| **LLM Ecosystem** | Hugging Face Transformers, Datasets, PEFT, TRL |
| **Fine-Tuning** | LoRA, QLoRA |
| **Environment** | Google Colab, VS Code |
| **Version Control** | Git, GitHub |

---

## Repository Structure

```text
price-scribe/
│
├── .github/
│   └── assets/                      # Light/dark SVG graphics used in this README
│
├── data/                            # Contents are git-ignored
│   ├── raw/                         # Original, immutable data
│   ├── interim/                     # Partly transformed data
│   ├── processed/                   # Final datasets for modeling
│   └── external/                    # Data from third-party sources
│
├── docs/                            # Project documentation
├── models/                          # Planned: baselines, LoRA adapters, checkpoints
│
├── notebooks/
│   ├── 01_eda.ipynb                 # Initial EDA: dataset inspection and stats
│   └── 02_data_preprocessing.ipynb  # Planned: data cleaning and preprocessing
│
├── references/                      # Data dictionaries and explanatory material
├── reports/
│   └── figures/                     # Generated charts
│
├── src/
│   └── price_prediction/            # Reusable project code
│       └── config.py                # Project paths
│
├── pyproject.toml                   # Package metadata and dependencies
├── uv.lock                          # Locked dependency versions
└── README.md
```

The layout follows [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/). The repository will evolve as new experiments and model implementations are introduced. All README graphics are kept in [`.github/assets/`](.github/assets) and referenced locally, so the README renders without any external asset hosting.

---

## Getting Started

1. **Install the packages** used by the initial EDA notebook:

   ```bash
   pip install datasets pandas numpy matplotlib seaborn
   ```

2. **Open a notebook** in VS Code, Jupyter, or Google Colab:
   - [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)
   - [`notebooks/02_data_preprocessing.ipynb`](notebooks/02_data_preprocessing.ipynb)

3. **Restart the kernel after installing packages.** If you install or upgrade packages with terminal-based commands like `pip` or `uv` (or via `!pip`/`%pip` in a cell), restart the notebook kernel so the new packages are picked up. This is especially important on Google Colab.

4. **Google Colab: upload the `src/` directory.** When running on Colab, upload the `src/` directory (alongside the notebook) so imports from `src` resolve correctly.

The planned modeling stack adds:

```bash
pip install scikit-learn torch transformers peft trl
```

After installing these, restart the kernel again before running the modeling notebooks.

---

## Project Status

**In Progress** — currently working on dataset investigation and preparation. Model implementations, fine-tuning experiments, and comparative evaluations will be added progressively.

- [x] Initial dataset investigation and EDA notebook
- [ ] Data cleaning, preprocessing, and train/validation/test splits
- [ ] Traditional ML regression baselines
- [ ] PyTorch neural network
- [ ] LoRA and QLoRA fine-tuning experiments
- [ ] Comparative evaluation and final write-up

---

## Expected Outcome

A practical comparative study demonstrating how different model architectures approach text-based numerical prediction, with particular emphasis on adapting pretrained open-weight LLMs through fine-tuning.

The final results will document model selection decisions, training configurations, evaluation results, limitations, and lessons learned.

---

<div align="center">
  <img src=".github/assets/footer-light.svg" width="100%" alt="PriceScribe — built as a hands-on exploration of machine learning, deep learning, and practical LLM engineering.">
</div>
