# mini-gLM: A minimal genomic language model

## Purpose
mini-gLM is a minimal genomic language model trained on sequences from the hg38 human genome assembly. mini-gLM emphasizes practical model development: a compact architecture, efficient training, and reproducible sequence modeling with minimal compute.

## Model description
mini-gLM is an encoder-only language model trained using a bidirectional masked token prediction objective. Input DNA sequences were tokenized using byte-pair encoding (BPE), followed by relative positional encoding using ALiBi and RoPE. The model utilizes alternating linear and dense attention mechanisms.

## How it works
```text
hg38 sequences -> BPE tokens -> MLM masking -> alternating linear/dense attention encoder -> masked token prediction
```

## Layout
```text
mini-gLM/
├── configs/            # Experiment and data-loading configs
├── notebooks/          # Tokenization and training exploration
└── src/                # Model, data and training code
    ├── data.py         # Sequence sampling, datasets, batching, MLM masking
    ├── tokenize.py     # DNA byte-pair encoding tokenization
    ├── transformer.py  # Custom FlexAttention configuration, ALiBi, dense and linear attention
    ├── model.py        # Dense and MoE architectures
    ├── train.py        # Training + validation loop
    └── finetune.py     # Fine-tuning scaffold
```
## Data
Pre-training data consisted of 1 million sequences (400 million tokens) of length 500-5000 bp sampled from the 2013 [hg38](https://hgdownload.soe.ucsc.edu/goldenpath/hg38/bigZips/) human genome assembly. The annotated pre-training dataset is available on Hugging Face [here](https://huggingface.co/datasets/eddykang06/hg38-pretraining). 

## Quick start
Requires Python 3.10+, PyTorch 2.5+ (for FlexAttention) and, for GPU training, CUDA 12.1+.
```bash
git clone https://github.com/eddykang06/mini-gLM.git
cd mini-gLM
pip install torch numpy pandas pyarrow pyfaidx huggingface_hub linear-attention-transformer wandb jupyter
```

## Training
Run the notebooks in `notebooks/` in order: `01-tokenize` to tokenize the data, then `02-train-dense` or `03-train-linear`. Training features:
- A100 GPU using Google Cloud
- Dynamic batching for consistent token count per batch and minimal padding token usage
- Efficient, flexible attention map computation using FlexAttention
- Mixed precision training (bf16, fp32) to reduce memory and compute cost
- Adam optimizer with cosine annealing for dynamic learning rate adjustment

## Pre-trained weights
Coming soon!

## Fine-tuning
Coming soon!
