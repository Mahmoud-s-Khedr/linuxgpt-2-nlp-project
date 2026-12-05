# LinuxGPT-2 (Base Pretraining Project)

A from-scratch **GPT-2** decoder-only Transformer in PyTorch pretrained on a **1.37 GB** English-only Linux documentation and Q&A corpus (base causal language model only — no SFT).

See [`docs/GPT2_LINE_BY_LINE.md`](docs/GPT2_LINE_BY_LINE.md) for a complete, line-by-line architectural walkthrough of the model.

---

## Repository Layout

```text
linuxgpt-2-nlp-project/
├── data/
│   ├── data.001.zip .. data.006.zip   # Compressed Linux corpus (all parts <90 MB)
│   └── manifest.json                  # Source inventory & SHA-256 hashes
├── artifacts/
│   └── tokenizer.json                 # Trained 16,384-vocab ByteLevel BPE tokenizer
├── checkpoints/
│   ├── gpt2_15m/                      # Trained 15M base weights (45 MB) + metrics
│   └── gpt2_50m/                      # Trained 50M base weights (94 MB) + metrics
├── models/
│   ├── __init__.py                    # Size presets (tiny, 15m, 50m, 124m)
│   └── gpt2.py                        # From-scratch GPT-2 with KV cache
├── docs/
│   └── GPT2_LINE_BY_LINE.md           # Line-by-line GPT-2 architecture walkthrough
├── tokenizer.py                       # Train & wrap the ByteLevel BPE tokenizer
├── prepare_pretrain.py                # Build train.bin / val.bin uint16 memmaps
├── train_pretrain.py                  # Base GPT-2 causal LM training loop
├── infer.py                           # KV-cached streaming inference CLI & REPL
└── requirements.txt
```

---

## Model Presets & Included Checkpoints

| Preset | Layers | Heads | `n_embd` | `block_size` | Pretrain Tokens | Best Val Loss | Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `tiny` | 4 | 4 | 128 | 256 | *(CPU smoke test)* | — | — |
| `15m` | 6 | 6 | 384 | 512 | ~131.1M | `2.98` | `checkpoints/gpt2_15m/pretrain_bf16.pt` |
| `50m` | 10 | 8 | 512 | 1024 | ~196.6M | `2.54` | `checkpoints/gpt2_50m/pretrain_bf16.pt` |
| `124m` | 12 | 12 | 768 | 1024 | *(not yet trained)* | — | — |

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Full Reproducible Pipeline

### 1. Decompress the Data
Each `data/data.00*.zip` archive is an independent standard zip file under 90 MB. Extract all parts into `data/sources/`:

```bash
mkdir -p data/sources
for f in data/data.*.zip; do unzip -o "$f" -d data/sources; done
```

### 2. Train the Tokenizer *(optional — pretrained `artifacts/tokenizer.json` is included)*
```bash
python tokenizer.py \
    --data_dir data/sources \
    --out artifacts/tokenizer.json \
    --vocab_size 16384
```

### 3. Prepare Pretraining `.bin` Memmaps
Encodes all documents with `<|eos|>` separators into `uint16` memory-mapped binaries (`artifacts/pretrain/train.bin` and `val.bin`):

```bash
python prepare_pretrain.py \
    --data_dir data/sources \
    --tokenizer artifacts/tokenizer.json \
    --out_dir artifacts/pretrain
```

### 4. Train Base GPT-2
**Quick local CPU sanity run (`tiny`):**
```bash
python train_pretrain.py \
    --preset tiny \
    --data_dir artifacts/pretrain \
    --tokenizer artifacts/tokenizer.json \
    --max_steps 100 \
    --batch_size 8 \
    --grad_accum 1 \
    --eval_interval 25
```

**Full GPU pretraining (`50m`, ~196.6M tokens on L4/A100):**
```bash
python train_pretrain.py \
    --preset 50m \
    --data_dir artifacts/pretrain \
    --tokenizer artifacts/tokenizer.json \
    --max_steps 3000 \
    --batch_size 16 \
    --grad_accum 4 \
    --eval_interval 300 \
    --compile
```

At completion, `train_pretrain.py` writes `best.pt`, `latest.pt`, `metrics_pretrain.jsonl`, and an inference-ready `pretrain_bf16.pt` in `runs/gpt2_<preset>/`.

### 5. Run Inference
Run directly on the included `gpt2_50m` (default) or `gpt2_15m` base checkpoints with KV-cached streaming generation:

```bash
# Single prompt continuation (defaults to checkpoints/gpt2_50m/pretrain_bf16.pt)
python infer.py --stats "find /var/log -type f "

# Greedy decoding (temperature 0.0) with the 15M checkpoint
python infer.py -c checkpoints/gpt2_15m/pretrain_bf16.pt --temp 0.0 --max-tokens 32 "tar -xzf "

# Interactive warm REPL (keeps model loaded in RAM)
python infer.py --repl
```
