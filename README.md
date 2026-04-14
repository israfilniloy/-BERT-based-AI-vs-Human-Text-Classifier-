# BERT AI vs Human Text Classifier

<p align="center">
  <img src="https://img.shields.io/badge/Model-BERT--base--uncased-blueviolet?style=for-the-badge&logo=huggingface&logoColor=white"/>
  <img src="https://img.shields.io/badge/Task-Text%20Classification-blue?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Framework-HuggingFace%20Transformers-orange?style=for-the-badge&logo=huggingface&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-Enabled-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Python-3.8%2B-yellow?style=for-the-badge&logo=python"/>
  <img src="https://img.shields.io/badge/License-MIT-lightgrey?style=for-the-badge"/>
</p>

---

## 📌 Overview

As AI-generated content becomes increasingly indistinguishable from human writing, the ability to **automatically detect AI-generated text** is essential for academic integrity, journalism, and content moderation.

This project fine-tunes **BERT-base-uncased** (`bert-base-uncased`) — Google's Bidirectional Encoder Representations from Transformers — on the [AI and Human Generated Text dataset](https://huggingface.co/datasets/Ateeqq/AI-and-Human-Generated-Text) from Hugging Face for **binary text classification**:

- **Label 0** → Human-written text
- **Label 1** → AI-generated text

The model is trained for **10 epochs** using the HuggingFace `Trainer` API with **F1-score** as the primary optimization metric.

> 💡 Also check out the companion project: **[RoBERTa AI vs Human Text Classifier](https://github.com/israfilniloy/RoBERTa-AI-Human-Text-Classifier)** — a parallel experiment using RoBERTa-base on the same dataset for direct model comparison.

---

## 🏗️ Model Architecture

```
Input Text
    │
    ▼
┌─────────────────────────────┐
│     Text Preprocessing      │
│  • Lowercase                │
│  • Remove URLs              │
│  • Remove special chars     │
│  • Remove extra whitespace  │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│      BERT Tokenizer         │
│  • bert-base-uncased        │
│  • Max length: 512 tokens   │
│  • Padding & Truncation     │
│  • Vocab size: 30,522       │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│   BERT-base-uncased Encoder │
│  • 110M parameters          │
│  • 12 transformer layers    │
│  • 768 hidden dimensions    │
│  • 12 attention heads       │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│    Classification Head      │
│  • 2 output labels          │
│  • Softmax activation       │
└──────────────┬──────────────┘
               │
               ▼
    Human (0) / AI-Generated (1)
```

---

## ⚙️ Training Configuration

| Parameter | Value |
|---|---|
| Base Model | `bert-base-uncased` |
| Epochs | 10 |
| Train Batch Size | 8 |
| Eval Batch Size | 16 |
| Learning Rate | 2e-5 |
| Weight Decay | 0.01 |
| Max Token Length | 512 |
| Best Model Metric | F1-Score |
| Evaluation Strategy | Per epoch |
| Train / Test Split | 80% / 20% |
| Device | CUDA (GPU) / CPU auto-detect |

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | [Ateeqq/AI-and-Human-Generated-Text](https://huggingface.co/datasets/Ateeqq/AI-and-Human-Generated-Text) |
| Platform | Hugging Face Datasets |
| Labels | 0 = Human, 1 = AI-generated |
| Split | 80% train / 20% test (seed=42) |

---

## 📁 Repository Structure

```
BERT-AI-Human-Classifier/
│
├── bert.ipynb           # Main notebook: training + evaluation
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── LICENSE              # MIT License
│
└── results/
    └── (confusion matrix, training logs saved here)
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/israfilniloy/BERT-AI-Human-Text-Classifier.git
cd BERT-AI-Human-Text-Classifier
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Notebook

```bash
jupyter notebook bert.ipynb
```

**Run cells in order:**
1. **Install packages** — installs transformers, datasets, accelerate
2. **Import libraries** — loads all dependencies
3. **Load dataset** — pulls from Hugging Face Hub automatically
4. **Clean text** — lowercase, remove URLs and special characters
5. **Prepare dataset** — formats for HuggingFace Dataset API
6. **Split dataset** — 80/20 train/test split
7. **Load tokenizer** — BERT tokenizer with max length 512
8. **Tokenize** — encodes all text for model input
9. **Load model** — BERT-base-uncased with classification head
10. **Define metrics** — accuracy, precision, recall, F1
11. **Configure training** — TrainingArguments setup
12. **Train** — 10 epochs with HuggingFace Trainer
13. **Evaluate** — final metrics on test set
14. **Confusion matrix** — visual evaluation plot
15. **Save model** — saves to `./bert_final_model/`

> 💡 **GPU recommended** — The notebook auto-detects CUDA. Training on CPU will be significantly slower for 10 epochs with BERT.

---

## 🔮 Run Inference on New Text

After training, load the saved model and classify new text:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Load saved model
model = AutoModelForSequenceClassification.from_pretrained('./bert_final_model')
tokenizer = AutoTokenizer.from_pretrained('./bert_final_model')

model.eval()

def predict(text):
    inputs = tokenizer(text, return_tensors='pt', truncation=True,
                       padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    pred = torch.argmax(outputs.logits, dim=1).item()
    label = "🤖 AI-Generated" if pred == 1 else "👤 Human-Written"
    return label

# Example
text = "The rapid advancement of large language models has transformed..."
print(predict(text))
```

---

## 🆚 BERT vs RoBERTa Comparison

This project is part of a **two-model experiment** comparing BERT and RoBERTa on the same AI vs Human text detection task:

| Property | BERT-base-uncased | RoBERTa-base |
|---|---|---|
| Parameters | ~110M | ~125M |
| Vocab Size | 30,522 | 50,265 |
| Pretraining | MLM + NSP | MLM only (more data) |
| Tokenizer | WordPiece | BPE |
| Case | Uncased | Cased |
| Max Length | 512 | 512 |

> 📌 See [RoBERTa-AI-Human-Text-Classifier](https://github.com/israfilniloy/RoBERTa-AI-Human-Text-Classifier) for the companion experiment.

---

## ⚙️ Requirements

| Package | Purpose |
|---|---|
| `transformers` | BERT model & tokenizer |
| `datasets` | HuggingFace dataset loading |
| `torch` | PyTorch backend |
| `accelerate` | Training acceleration |
| `scikit-learn` | Evaluation metrics |
| `pandas` | Data handling |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting |
| `seaborn` | Confusion matrix visualization |

---

## 📬 Citation

If you use this work, please cite:

```bibtex
@misc{niloy2026bert,
  title   = {BERT-based AI vs Human Text Classifier},
  author  = {Niloy, Al Israfil},
  year    = {2026},
  url     = {https://github.com/israfilniloy/BERT-AI-Human-Text-Classifier}
}
```

---

## 🙏 Acknowledgements

- [HuggingFace Transformers](https://huggingface.co/transformers/) for the BERT model and Trainer API
- [Ateeqq](https://huggingface.co/datasets/Ateeqq/AI-and-Human-Generated-Text) for the AI & Human Generated Text dataset
- American International University-Bangladesh (AIUB) for research support

---

## 📜 License

This project is licensed under the MIT License. See [LICENSE](./LICENSE) for details.
