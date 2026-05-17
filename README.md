# Part 3: NLP and Sequence Modeling Mini Project

## Project Overview

This project builds an NLP pipeline for customer support message sentiment classification. It demonstrates the progression from traditional text vectorization (TF-IDF) to sequence-based deep learning (LSTM), comparing their effectiveness on the same classification task.

## Dataset

**Source**: [AI Project Synthetic Datasets (Google Drive)](https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing)

- **File**: `customer_support_text_classification.csv`
- **Records**: 1,500 customer support messages
- **Target**: `sentiment_label` — `positive`, `neutral`, or `negative`
- **Key Columns**: `customer_message` (input text), `channel`, `word_count`, `urgent_flag`

> **Note**: Dataset is not included in this repository per assignment instructions. Download from the Google Drive link above.

## Approach

### 1. Dataset Understanding
Analyzed 1500 records across 3 sentiment classes, examined text length distribution, and class balance.

### 2. Text Preprocessing
- Lowercasing
- Removing special characters and numbers
- Tokenization using NLTK
- Stopword removal

### 3. Text Vectorization
Two approaches used:
- **TF-IDF**: Converts text to sparse numerical vectors based on term frequency-inverse document frequency. Used for baseline ML models.
- **Tokenizer Sequences**: Converts words to integer indices and pads to fixed length. Used for LSTM model.

Text must be vectorized because ML models only operate on numerical data — they cannot process raw text strings.

### 4. Baseline Models
- **Logistic Regression** with TF-IDF features
- **Multinomial Naive Bayes** with TF-IDF features
- Evaluated using accuracy, precision, recall, F1-score, and confusion matrix

### 5. Sequence Model (LSTM)
Built an LSTM model that processes word sequences:

| Layer | Details |
|---|---|
| Embedding | Maps word indices to 64-dim vectors |
| SpatialDropout1D | Regularization on embeddings |
| LSTM | 64 units with dropout |
| Dense | 32 neurons, ReLU |
| Output | 3 neurons, Softmax |

### 6. Reflections on RNNs, Attention, and Transformers
- RNNs struggle with long sequences due to vanishing gradients
- LSTMs use gated memory (forget/input/output gates) to maintain long-term context
- Attention mechanisms let models focus on relevant parts of input, solving the bottleneck problem
- Transformers use self-attention for parallel processing, enabling models like GPT and BERT

## Repository Structure

```text
part-3-nlp-sequence-modeling/
│
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── model_evaluation.png or .csv
    └── sample_predictions.txt
```

## How to Run

1. **Clone the repository**:
   ```bash
   git clone https://github.com/<YOUR_USERNAME>/part-3-nlp-sequence-modeling.git
   cd part-3-nlp-sequence-modeling
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset** from the [Google Drive link](https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing) and place `customer_support_text_classification.csv` in the project root.

4. **Run the notebook**:
   ```bash
   jupyter notebook notebook.ipynb
   ```

## Technologies Used

- Python 3.10+
- TensorFlow / Keras (LSTM)
- Scikit-learn (Logistic Regression, Naive Bayes, TF-IDF)
- NLTK (text preprocessing)
- NumPy, Pandas, Matplotlib, Seaborn
