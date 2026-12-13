# Arabic News Topic Classification: a Plain Neural Network against an LSTM

Course project for the Deep Learning course, Faculty of Computers and Artificial Intelligence,
Minia National University, December 2026.

Two models sort Arabic news articles into seven topics, **Culture, Finance, Medical, Politics, Religion,
Sports and Tech**, on the SANAD dataset. Both get the same split, the same vocabulary and the same
training budget, so the only thing that changes between them is the architecture.

**Live demo:** [huggingface.co/spaces/Essacs50/sanad-arabic-news-classifier](https://huggingface.co/spaces/Essacs50/sanad-arabic-news-classifier) - paste Arabic text, get the predicted topic.

## Results

On the 1,400 test articles, which neither model saw during training or model selection:

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Parameters | Train time |
|---|---|---|---|---|---|---|
| Plain NN (embedding + dense) | **94.00%** | 94.18% | 94.00% | 94.02% | 1,289,351 | 0.14 min |
| LSTM | 91.71% | 91.92% | 91.71% | 91.74% | 1,380,359 | 2.25 min |

![Accuracy, precision, recall and F1 for both models](comparison_metrics.png)

The plain network is ahead on every metric, and on six of the seven classes. The gap is 2.29 points.
The report explains why: topic is carried by vocabulary, not by word order, so averaging word vectors
captures most of the signal, while the LSTM pays for order in parameters and in optimisation difficulty
and gets nothing back on a task that does not need it.

![Confusion matrices for both models](confusion_matrices.png)

Both models fail in the same places: Finance read as Tech (a technology company's earnings report reads
like both), and Culture confused with Religion in both directions.

## Dataset

[SANAD](https://www.kaggle.com/datasets/haithemhermessi/sanad-dataset) (Single-label Arabic News
Articles Dataset), the balanced AlKhaleej subset: 45,500 articles, 6,500 in each of the seven topics.
Original paper: Einea, Elnagar and Al-Debsi, *Data in Brief* 25 (2019) 104076.

The notebooks use 14,000 articles (2,000 per class) so the whole experiment runs inside free Google Colab
limits. Setting `MAX_PER_CLASS = None` in the config cell uses all 45,500 with no other change.

## What is in this repository

| File | What it is |
|---|---|
| `01_SANAD_NN_Embedding_Dense.ipynb` | Model A: plain neural network. Downloads the data, cleans it, splits, trains, evaluates, saves metrics and weights. |
| `02_SANAD_LSTM.ipynb` | Model B: LSTM. Same pipeline, same split, same vocabulary, different architecture. |
| `03_Comparison.ipynb` | Reads both result files and builds the comparison table, the metric chart, the two confusion matrices and the per-class table. |
| `DL_Project_Report.pdf` | The written report: dataset, preprocessing, both architectures, results, per-class analysis, discussion, limitations. |
| `DL_Project_Slides.pdf` | The presentation. |
| `comparison_metrics.png`, `confusion_matrices.png` | The comparison chart and the two confusion matrices, as they appear in the report. |

## Run it in Colab

1. Open `01_SANAD_NN_Embedding_Dense.ipynb` in [Google Colab](https://colab.research.google.com/).
2. `Runtime > Change runtime type > T4 GPU` (a CPU works too, just slower).
3. `Runtime > Run all`. The first cell installs `kagglehub`; the data cell downloads SANAD from Kaggle.
4. Repeat with `02_SANAD_LSTM.ipynb`, then run `03_Comparison.ipynb` to build the comparison.
5. Metrics, figures and model weights land in `MyDrive/DL_Project/results/`.

Kaggle needs a free account to download. The data cell tries the Kaggle API first; if it cannot, it
prints the manual route (download the zip from the Kaggle page and put it at
`MyDrive/DL_Project/data/sanad.zip`) and the notebook continues from there.

## How it works, in short

- **Cleaning.** Arabic spelling is not stable, so diacritics and tatweel are removed, alef forms are
  unified to `ا`, `ى` to `ي`, `ة` to `ه`, hamza carriers are folded, and punctuation, digits and Latin
  characters are dropped. One word gets one spelling.
- **Split before vocabulary.** 80/10/10, stratified, seed 42. The 20,000-word vocabulary is built from
  the training split only, so no test word leaks in.
- **Encoding.** Each article becomes 150 integers: the first 150 words, padded with zeros.
- **Model A.** Embedding 20,002 x 64, average the word vectors of the article (padding excluded), dense
  128 with ReLU, dropout 0.3, dense 7. Word order is thrown away on purpose.
- **Model B.** The same embedding table, but an LSTM reads the 150 vectors in order, keeps the strongest
  activation over the sequence (padding masked), and a dense layer maps that to the 7 classes.
- **Training.** Adam, learning rate 0.001, cross entropy, batch 128, 10 epochs, best epoch on the
  validation set kept.

## Reproducing these numbers

The table above is the reference run described in the report. Both notebooks draw their 2,000 articles
per class with seed 42 from the class folders, so which 2,000 a class contributes depends on the order
the dataset unzips in. A fresh run therefore lands within about a point of these numbers rather than
exactly on them: a re-run of the plain network with a different draw scored 95.6% on the same
1,400-article test split, with the identical parameter count, vocabulary size and split sizes. The demo
Space serves that checkpoint.

## Author

Essa Ali - [github.com/Essacs50](https://github.com/Essacs50)
