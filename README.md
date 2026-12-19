# Mini-GPT

A compact decoder-only Transformer language model implemented and trained from randomly initialized weights using PyTorch.

Mini-GPT is an end-to-end language modeling project covering dataset engineering, tokenizer training, Transformer implementation, training, evaluation, autoregressive generation, and application development.

**This is an experimental TinyStories model for short story generation, not a general-purpose conversational assistant.**

---

## 1. Project Overview

Mini-GPT implements a GPT-style decoder-only Transformer from scratch. It starts with randomly initialized parameters and learns autoregressive language modeling through next-token prediction.

### Key Features

- 5,273,088 trainable parameters.
- Custom ByteLevel BPE tokenizer.
- Multi-head causal self-attention.
- Four Pre-LayerNorm Transformer blocks.
- Weight tying between token embeddings and output head.
- FP16 mixed-precision training.
- AdamW optimizer with warmup and cosine decay.
- Checkpointing and training recovery.
- Temperature, top-k and top-p generation.
- Standalone inference module.
- Streamlit story-generation interface.

## 2. Model Architecture

| Component | Configuration |
|---|---:|
| Architecture | Decoder-only Transformer |
| Parameters | 5,273,088 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Embedding dimension | 256 |
| Head dimension | 64 |
| Feed-forward dimension | 1,024 |
| Vocabulary size | 8,000 |
| Context length | 256 tokens |
| Dropout | 0.1 |
| Activation | GELU |
| Normalization | Pre-LayerNorm |
| Position embeddings | Learned |
| Weight tying | Enabled |

Each decoder block contains causal multi-head self-attention and a feed-forward network, with LayerNorm and residual connections. The attention mechanism uses a combined QKV projection and a causal mask.

## 3. Dataset Engineering

Dataset: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).

| Split | Stories | Tokens |
|---|---:|---:|
| Training | 99,517 | 21,936,750 |
| Validation | 5,000 | 1,019,062 |
| Test | 5,000 | 1,071,700 |
| Total | 109,517 | 24,027,512 |

The training subset was acquired separately. Validation and test subsets were partitioned from the official Hugging Face validation split; the test split is not an official dataset test split.

The original training subset contained 483 duplicate stories, removed during preprocessing. Cross-split overlap checks passed.

Preprocessing preserves punctuation, capitalization, paragraph breaks and Unicode while applying conservative whitespace normalization. One EOS token is appended to each story.

## 4. Tokenizer

A custom ByteLevel BPE tokenizer was trained exclusively on the training split.

| Setting | Value |
|---|---|
| Algorithm | ByteLevel BPE |
| Vocabulary size | 8,000 |
| Minimum frequency | 2 |
| EOS token | `<|endoftext|>` |
| EOS ID | 0 |
| Unknown token | `<|unk|>` |
| Unknown ID | 1 |

EOS insertion is explicit rather than automatic. Token streams use little-endian uint16 binary files. Training samples 257-token windows to produce 256-token inputs and shifted targets.

## 5. Training

| Parameter | Value |
|---|---:|
| Successful optimizer updates | 5,000 |
| Batch size | 32 |
| Context length | 256 |
| Tokens per update | 8,192 |
| Initial learning rate | 3e-4 |
| Minimum learning rate | 3e-5 |
| Warmup steps | 200 |
| Scheduler | Cosine decay |
| Optimizer | AdamW |
| Weight decay | 0.1 |
| Betas | (0.9, 0.95) |
| Gradient clipping | 1.0 |
| Precision | FP16 autocast |
| Model weights | FP32 |

Training used FP16 automatic mixed precision with gradient scaling on an NVIDIA Tesla T4. Model weights and cross-entropy loss remained FP32.

The training run took approximately 307.52 seconds in the original Colab T4 environment. This is an environment-specific measurement.

## 6. Evaluation Results

| Metric | Result |
|---|---:|
| Initial validation loss | 9.0227 |
| Best validation loss | 2.4833 |
| Test loss | 2.4274 |
| Test perplexity | 11.3289 |
| Evaluation windows | 4,186 |
| Evaluated tokens | 1,071,616 |

Test evaluation used sequential, non-overlapping windows of 256 tokens. The final 84 tokens were excluded because they did not form a complete window.

Perplexity measures predictive uncertainty; it is not a direct measure of generated story quality.

## 7. Text Generation

Mini-GPT generates text autoregressively, predicting one token at a time.

Supported controls include temperature, top-k, top-p, maximum new tokens, random seed, EOS-based stopping and context cropping.

Prompts longer than 256 tokens are truncated to their most recent 256 tokens.

The model has learned basic story patterns, common vocabulary and simple dialogue. However, generation can exhibit repetition, character confusion, weak narrative progression and logical inconsistencies.

## 8. Streamlit Application

The Streamlit interface provides prompt input, generation controls, model information, prompt token counts, context warnings and generated text display.

The application uses a separate inference module to reconstruct the model from its exported state dictionary and configuration.

## 9. Installation and Usage

### Clone the repository

```bash
git clone https://github.com/rudrakshv9/Mini-GPT.git
cd Mini-GPT
```

### Install dependencies

```bash
pip install -r requirements.txt
```

Install a PyTorch build appropriate for your environment. Consult the official PyTorch installation instructions for GPU support.

### Download the trained model

Download `mini-gpt-v1.0.0-inference.zip` from the [Mini-GPT v1.0.0 release](https://github.com/rudrakshv9/Mini-GPT/releases/tag/v1.0.0).

Extract the archive and move its `inference_package` directory to `outputs/inference_package` inside the repository.

The package must contain:

- `model.pt`
- `config.json`
- `tokenizer.json`
- `metadata.json`

### Launch the application

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit.

Alternatively, set `MINI_GPT_PACKAGE_DIR` to the extracted inference package directory.

Linux/macOS:

```bash
export MINI_GPT_PACKAGE_DIR="/path/to/inference_package"
```

Windows PowerShell:

```powershell
$env:MINI_GPT_PACKAGE_DIR="C:\path\to\inference_package"
```

## 10. Repository Structure

```text
Mini-GPT/
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── notebooks/
│   ├── 01_data_engineering.ipynb
│   ├── 02_transformer_architecture.ipynb
│   └── 03_training_pipeline.ipynb
└── src/
    ├── __init__.py
    ├── model.py
    └── inference.py
```

| File | Description |
|---|---|
| `app.py` | Streamlit story-generation interface |
| `src/model.py` | Decoder-only Transformer architecture |
| `src/inference.py` | Model reconstruction and text generation |
| `requirements.txt` | Runtime dependencies |
| `notebooks/` | Dataset engineering, architecture and training notebooks |

Datasets, tokenized data, training checkpoints and logs are maintained separately in Google Drive and are not included in the source repository. The trained inference package is distributed through the GitHub v1.0.0 release.

## 11. Limitations

- Small parameter count and limited training duration.
- Training on a subset of TinyStories.
- Short context window of 256 tokens.
- Repetition and inconsistent narrative coherence.
- Weak long-range consistency.
- No instruction tuning or conversational fine-tuning.
- No retrieval-augmented generation.
- No claim of general-purpose reasoning or factual knowledge.

The project demonstrates implementation of a complete small-scale language modeling pipeline rather than competitive language generation performance.

## 12. Acknowledgements

- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) for the dataset.
- [PyTorch](https://pytorch.org/) for deep learning.
- [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) for tokenizer training.
- [Streamlit](https://streamlit.io/) for the application.

## 13. License

See the [LICENSE](LICENSE) file for license details.
