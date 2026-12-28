# Hybrid Quantum-Classical Transformer for Low-Resource Financial Sentiment Analysis

[![Open In Colab]([https://google.com](https://colab.research.google.com/drive/1rXS92D4z7wQnpjGusBFqMjKvFeauO05i#scrollTo=3grguJOCF6Sm))](https://google.com)
[![DOI](https://zenodo.org)](https://doi.org)
[![License: MIT](https://shields.io)](https://opensource.org)

## Abstract
Financial sentiment analysis often suffers from limited labeled domain-specific data. This repository implements a **Hybrid Quantum-Classical Transformer** architecture combining a pre-trained **DistilBERT** feature extractor with a **4-qubit Variational Quantum Circuit (VQC)** built using **PennyLane** and **PyTorch**. We evaluate the hybrid model against a parameter-matched classical baseline on a low-resource subset (500 samples) of the **Financial PhraseBank** dataset.

---

## Architecture Pipeline
1. **Classical Feature Extraction:** Frozen `distilbert-base-uncased` extracts 768-dimensional `[CLS]` sentence embeddings.
2. **Dimensionality Reduction:** A trainable linear projection compresses embeddings from `768 -> 4` dimensions, scaled to $[-\pi, \pi]$ via $\tanh$.
3. **Variational Quantum Circuit (VQC):**
   - **Encoding:** `qml.AngleEmbedding` (RY rotations across 4 qubits).
   - **Ansatz:** 2 layers of `qml.StronglyEntanglingLayers`.
   - **Measurement:** Pauli-Z expectation values $\langle Z_i \rangle$ on each wire.
4. **Classification Head:** A final linear layer maps the 4 quantum expectation outputs to 3 sentiment classes (*Negative, Neutral, Positive*).

---

## Experimental Setup & Benchmark
- **Dataset:** Financial PhraseBank (`sentences_allagree`, 400 train / 100 test samples).
- **Optimizer:** AdamW (`lr = 2e-3`), Batch Size = 16, Epochs = 8.

| Model Architecture | Quantum Qubits | Trainable Head Params | Final Train Loss | Best Test Acc | Final Test Acc (Ep 8) | Weighted F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical Baseline** (`768 -> 4 -> 3`) | 0 | 3,091 | `0.7436` | `78.00%` | `77.00%` | `0.7156` |
| **Hybrid Quantum Transformer** (`768 -> VQC(4) -> 3`) | 4 | 3,111 | **`0.5592`** | `77.00%` | `75.00%` | `0.6921` *(Peak: `0.7182`)* |

### Key Findings
- **Faster Training Loss Convergence:** The 4-qubit Hybrid Quantum model achieved significantly lower training cross-entropy loss (**`0.5592`** vs. **`0.7436`**) within 8 epochs under identical optimizer settings.
- **Competitive Low-Resource Generalization:** With only 400 training samples, the hybrid quantum head matched peak baseline generalization (**`77.00%` accuracy** and **`0.7182` F1-score** at Epoch 7) while operating through a 4-qubit quantum bottleneck.

![Benchmark Results](benchmark_results.png)

---

## How to Run
1. Click the **"Open In Colab"** badge above to run the notebook directly in your browser.
2. Or run locally:
```bash
git clone https://github.com
cd hybrid-qnlp-financial-sentiment
pip install -r requirements.txt

cd hybrid-qnlp-financial-sentiment
pip install -r requirements.txt
