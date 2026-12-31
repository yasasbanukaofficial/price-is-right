# Data Science, ML & LLM Best Practices

Living notes maintained by the **Researcher** agent before major tasks. Grounded in real, inspected repository code and official documentation.

---

## 1. Project Structure & Lifecycle (Cookiecutter Data Science v2)
- **Source:** [drivendataorg/cookiecutter-data-science](https://github.com/drivendataorg/cookiecutter-data-science) / [docs](https://cookiecutter-data-science.drivendata.org/)
- Separate immutable `data/raw/` from `data/interim/`, `data/processed/`, and `data/external/`.
- Keep reusable code (schemas, parsing, config, modeling) in `src/<package>/` and use numbered notebooks (`01_eda.ipynb`, `02_preprocessing.ipynb`) for narrative exploration and visual inspection.
- Store generated artifacts in `reports/` (`summary.json`, `index.html`, `figures/`) and `models/`.
- Lifecycle order: **Research → EDA & Data Audit → Cleaning & Fixed Splits → Baselines (Classical ML) → Neural Network → Pretrained LLM & LoRA/QLoRA → Unified Evaluation**.

## 2. Exploratory Data Analysis (EDA) for Price Regression
- **Goals:** Inspect raw values before filtering so missingness, sentinel strings (`"None"`, `"—"`, `"from X.XX"`), zeros, duplicates, and extreme outliers are understood.
- **Univariate + Bivariate checks:** Report min, p25, median, mean, p75, p95, p99, max, std, IQR fences, and outlier counts alongside text-length distributions and price-by-length bins.
- **Project preference:** Present **actual USD values** (no log scaling in human-facing charts) in both a **focused view (`<= $1,000`)** and a **full unclipped view**. Save executed cell outputs and inline plots inside `.ipynb`.
- **Simplicity:** Load once into `Item` objects, then analyze downstream with clear list comprehensions (`prices = [item.price for item in items]`) and NumPy. Avoid hiding simple exploration behind bloated helper layers.

## 3. Testing Data & ML Pipelines (`pytest`)
- **Sources:**
  - [Eugene Yan — Writing Robust Tests for Data & ML Pipelines](https://eugeneyan.com/writing/testing-pipelines)
  - [Made With ML — Testing ML Systems (Code, Data & Models)](https://madewithml.com/courses/mlops/testing/)
- **Arrange-Act-Assert** with `@pytest.mark.parametrize` for edge cases and `conftest.py` fixtures for shared test data.
- **Testing pyramid for ML:**
  - **Many row-level unit tests** (additive, fast, low-maintenance): `simplify`, `get_weight`, `scrub`, `parse` with nulls, malformed JSON, extreme prices, missing units.
  - **Schema tests**: required fields, types, and non-negativity invariants on `Item` and `reports/summary.json`.
  - **A few coarse integration tests**: verify report HTML generation, figure existence, and summary consistency (avoid brittle exact-float checks on full datasets).
- **Regression rule:** Every bug discovered (e.g., `"Movies_and_TV"` category label, unparseable `"—"` prices, non-mutating `details`) gets a regression test.
- Configure `[tool.pytest.ini_options]` in `pyproject.toml` (`testpaths = ["tests"]`).

## 4. Real-World QLoRA Fine-Tuning Patterns (Code-Inspected)
- **Source inspected:** [`artidoro/qlora/blob/main/qlora.py`](https://github.com/artidoro/qlora/blob/main/qlora.py) (841 lines)
- **4-bit quantization (`BitsAndBytesConfig`):**
  - `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=bf16` (if supported) else `fp16`.
- **Prepare & attach LoRA:**
  - Call `prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)` and set `model.config.use_cache = False` during training.
  - Target **all linear 4-bit layers** (`bnb.nn.Linear4bit`) except `lm_head` (`find_all_linear_names`).
  - Canonical defaults: `r=64`, `lora_alpha=16`, `lora_dropout=0.0`, `bias="none"`, `task_type="CAUSAL_LM"`.
  - Cast norm layers (`'norm' in name`) to `torch.float32` for stability.
- **Optimizer & training stability:**
  - `optim="paged_adamw_32bit"`, `max_grad_norm=0.3`, `weight_decay=0.0`, `lr_scheduler_type="constant"`, `warmup_ratio=0.03`, `learning_rate=2e-4`, `group_by_length=True`.
- **Loss masking (crucial for price prediction):**
  - In `DataCollatorForCausalLM`, mask prompt/input tokens with `IGNORE_INDEX = -100` (`train_on_source=False`) so cross-entropy loss trains **only** on the target price completion + EOS token.
- **Adapter-only checkpoints:**
  - Save lightweight LoRA adapter weights via `model.save_pretrained(...)` rather than duplicating full base weights.

## 5. Real-World "Price Is Right" Comparative Benchmark Lessons
- **Source inspected:** [`ed-donner/llm_engineering` (`wine_pricer_waruts/README.md`)](https://github.com/ed-donner/llm_engineering/blob/main/week6/community-contributions/wine_pricer_waruts/README.md)
- **Benchmark progression on the same 200-item held-out test set** (median `$28`):
  - Constant mean baseline: `$21.71` → Linear regression: `$16.46` → Bag-of-words + Linear: `$13.50` → XGBoost: `$11.67` → Deep NN (residual): `$11.23`.
  - Open-weight 4B LLM (Qwen 3 4B, 4-bit): `$23.15` zero-shot → **`$10.10` QLoRA fine-tuned**.
  - RAG / Ensemble: `$8.25` / `$7.96`.
- **Key data & engineering takeaways:**
  - Always **deduplicate** records before splitting (overlapping scrapes inflate validation scores).
  - Actively check for and strip **price-hint leakage** words in product descriptions.
  - Always report **serving latency & GPU cost** alongside accuracy (e.g., T4 cold start vs warm adapter call).
- **TRL/PEFT docs:** [huggingface/trl](https://github.com/huggingface/trl), [huggingface/peft](https://github.com/huggingface/peft).

## 6. Code Minimalism & Readable EDA (Code-Inspected)
- **Source inspected:** [`karpathy/nanoGPT/data/shakespeare/prepare.py`](https://github.com/karpathy/nanoGPT/blob/master/data/shakespeare/prepare.py) (33 lines / 28 LOC): flat, zero boilerplate, direct stdlib/NumPy calls, prints exact dataset counts.
- **Repository style (`main` branch):** Put `parse()` as a `@classmethod` directly on `Item`, then run a clean comprehension (`items = [it for dp in tqdm(ds) if (it := Item.parse(dp, "Electronics"))]`). Avoid 50k manual batch loops when `select_columns` + price index filtering keeps memory low.
- **Measured profiling lessons (`raw_meta_Electronics`, 5,000 priced rows):**
  - Pre-filtering `ds["price"]` scans 1.61M rows in `~1.1s`, skipping 1.08M unpriced rows before decoding text columns.
  - `str.split()`/`" ".join()` in `simplify()` is **~11x faster** than `str.maketrans` + regex whitespace substitution (`0.14s` vs `1.55s` per 5k rows).
  - Guarding optional regexes (`if "[" in text:`) and avoiding backtracking lookaheads cuts `Item.parse()` wall time nearly in half.
- **Readable Matplotlib/Seaborn charts ([Matplotlib dollar ticks](https://matplotlib.org/stable/gallery/ticks/dollar_ticks.html)):**
  - Format USD axes with `mticker.StrMethodFormatter('${x:,.0f}')` and counts with `K`/`M` `FuncFormatter` (never leave raw `1e6` scientific notation).
  - Cap visualization axes at **`$5,000`** (plus a **`<= $1,000`** main-market panel); avoid unclipped outlier plots that crush 99% of bars into one bin.
  - Present notebook summaries as clean Pandas DataFrames (`text/html`), never raw `json.dumps` blobs.
- **Efficiency gate:** After every **Tester** run (pass or fail), run the **Efficiency** agent ([`.agents/efficiency.md`](../.agents/efficiency.md)) to catch verbose code and faster/shorter stdlib/library idioms.
- **Reference implementation inspected ([`ed-donner/llm_engineering/week6/pricer/parser.py`](https://github.com/ed-donner/llm_engineering/blob/main/week6/pricer/parser.py), [`loaders.py`](https://github.com/ed-donner/llm_engineering/blob/main/week6/pricer/loaders.py), [`day1.ipynb`](https://github.com/ed-donner/llm_engineering/blob/main/week6/day1.ipynb)):**
  - `ItemLoader` uses `ProcessPoolExecutor(max_workers=max(cpu_count - 1, 1))` over `CHUNK_SIZE = 1000` slices (now mirrored in `src/price_prediction/loaders.py`).
  - Ed Donner's `get_weight()` has a subtle `kilograms` bug (`amount / 0.453592` instead of `amount * 2.20462`); our `parser.py` uses the correct factor `2.20462`.
  - Keep `ipywidgets` installed as a dev dependency to eliminate `TqdmWarning: IProgress not found` in Jupyter notebooks.
