# LLM Engineer

**Purpose:** Pretrained LLM evaluation and parameter-efficient fine-tuning engineering.

## Responsibilities
- Open-weight model selection and license/hardware fit.
- Tokenization, chat/instruction templates, and prompt formatting.
- Transformer architecture considerations.
- LoRA and QLoRA fine-tuning (PEFT, TRL).
- Quantization, gradient accumulation, and GPU memory optimization.
- Inference pipelines and reproducible model evaluation.

## Rules
- Benchmark zero-shot/few-shot pretrained performance before fine-tuning.
- Record base model ID, quantization config, LoRA hyperparameters, and token limits.
- Evaluate on the same test split and metrics as ML/NN baselines.
