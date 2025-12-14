# modded-nanogpt — Custom NanoGPT Training Pipeline (Pretraining + Fine-tuning)

**TL;DR:** A modified NanoGPT-style training pipeline for **custom tokenizer pretraining** and **classification fine-tuning**, used in ongoing multilingual / phonetic (IPA) language modeling research.

> Status: **Active research repo** — scripts and configs evolve as experiments progress.  
> Large artifacts (datasets, checkpoints, tokenized `.bin` shards) are intentionally not committed.

---

## What this repo supports
- **Tokenizer training** (custom BPE tokenizers)
- **Dataset preprocessing** to NanoGPT `.bin` shards
- **GPT pretraining** (multi-GPU / SLURM-friendly)
- **Classification fine-tuning** (e.g., XNLI-style tasks)
- **Evaluation** utilities

---

## Repository Structure
```
modded-nanogpt/
├── jobs/                 # SLURM job scripts / templates
├── utils/                # Helper utilities
├── environment.yml       # Conda environment (reproducible)
├── train_tokenizer.py    # Train custom tokenizer
├── preprocessor.py       # HF dataset -> tokenized .bin shards
├── train_gpt_medium.py   # Pretraining entry point
├── finetune.py           # Classification fine-tuning
├── evaluate.py           # Evaluation utilities
├── merge_tok.py          # Tokenizer utilities
└── model.py              # Model definition
```

---

## Setup

### 1) Clone
```bash
git clone https://github.com/Kkoundinyaa/modded-nanogpt.git
cd modded-nanogpt
```

### 2) Create environment (Conda)
```bash
conda env create -f environment.yml
conda activate ipagpt_training
```

---

## Workflow

### Step A — Train a tokenizer
```bash
python train_tokenizer.py --help
```
(See script arguments for dataset/tokenizer settings.)

### Step B — Preprocess dataset into `.bin` shards
This converts a Hugging Face dataset split into sharded `.bin` files used by NanoGPT training.

```bash
python preprocessor.py \
  --dataset <HUGGINGFACE_DATASET_NAME> \
  --split train \
  --text_field text \
  --output_dir <OUTPUT_BIN_DIR> \
  --tokenizer <TOKENIZER_JSON_OR_NAME> \
  --shard_size 100000000
```

**Output (example):**
- `data_val_000000.bin`
- `data_train_000001.bin`, `data_train_000002.bin`, ...

### Step C — Pretrain (multi-GPU)
Pretraining is typically launched via SLURM. See `jobs/` for templates and examples.

```bash
python train_gpt_medium.py --help
```

### Step D — Fine-tune for classification
```bash
python finetune.py --help
```

### Step E — Evaluate
```bash
python evaluate.py --help
```

---

## Notes
- This pipeline assumes NanoGPT-style checkpointing and data formats.
- Checkpoints / `.bin` shards can be large; keep them in scratch storage and out of git.
- Some experiments use **phonetic (IPA) preprocessing** depending on the dataset/tokenizer setup.

---

## Related Work
Downstream evaluation notebooks and task-specific experiments live in the companion repo:
- `IPA_GPT` (fine-tuning experiments and analysis)
