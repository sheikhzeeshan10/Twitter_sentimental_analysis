# Twitter Sentiment & Text Analysis

A Jupyter-based natural-language-processing project for cleaning Twitter text, exploring sentiment, and training supervised text classifiers.

## Project overview

The repository explores two separate approaches:

1. **Lexical sentiment analysis** using TextBlob to calculate polarity and subjectivity.
2. **Supervised text classification** using bag-of-words features and machine-learning classifiers.

The supervised notebook currently reports approximately **93% test accuracy**, but its final metrics and implementation should be interpreted alongside class balance and the notebook's exact classifier configuration.

> **Important:** The project contains multiple CSV datasets. Verify the label definitions and original redistribution terms before using or publishing derived findings.

## Dataset

The repository contains the following data files:

| File | Intended use |
|---|---|
| `train.csv` | Labeled training data |
| `sample_data_twitter.csv` | Sample tweet classification data |
| `tweets.csv` | Tweet text and sentiment exploration |
| `sample_data_twitter.csv` | Potential duplicate or source copy of `tweets.csv` |

The notebooks contain inconsistent filenames and column names. A clean, reproducible setup should use one documented dataset and one explicit preprocessing script.

Typical supervised columns are:

- `tweet` — raw tweet text
- `label` — numerical target class

Do not assume that label `1` means negative sentiment. Confirm the meaning with the original dataset documentation before describing it as sentiment or hate-speech classification.

## Repository structure

```text
.
├── notebooks/
│   ├── 01_text_cleaning_and_sentiment.ipynb
│   └── 02_supervised_text_classification.ipynb
├── data/
│   ├── train.csv
│   ├── sample_data_twitter.csv
│   └── tweets.csv
├── requirements.txt
└── README.md
```

The original notebook names are preserved at repository root for reference:

- `Twitter_data_sen.ipynb`
- `multinomial naive Bayes_twi.ipynb`

## NLP pipeline

```text
Raw tweet
   |
   +-- Remove mentions and URLs
   +-- Remove retweet markers
   +-- Expand contractions/slang
   +-- Normalize Unicode and emoji
   |
   +-- TextBlob polarity/subjectivity
   |      or
   +-- CountVectorizer / TF-IDF
   |
   +-- Supervised classifier
   |
   +-- Evaluation metrics
```

## Text cleaning

The current approach removes:

- `@mentions`
- URLs
- Retweet markers
- Selected punctuation
- Common hashtags or symbols
- Frequently expanded contractions

Before training a model, also remove or normalize encoding artifacts and confirm that emoji or language-specific characters are not corrupting important features.

## Sentiment analysis

TextBlob produces:

- **Polarity:** ranges approximately from `-1` to `1`
  - Negative: polarity `< 0`
  - Neutral: polarity `= 0`
  - Positive: polarity `> 0`
- **Subjectivity:** ranges approximately from `0` to `1`

These rules are a lexical baseline, not a gold-standard annotation. TextBlob may not capture sarcasm, context, slang, or domain-specific language reliably.

## Supervised classification

The repository contains a bag-of-words experiment using:

- `CountVectorizer`
- English stop-word removal
- Minimum and maximum document-frequency filters
- A `70/30` stratified train-test split
- A fixed random seed

The notebook named `multinomial naive Bayes_twi.ipynb` should not currently be described as a true Naive Bayes experiment. Its code instantiates `MLPClassifier`, an MLP neural-network classifier, rather than `MultinomialNB`.

Recommended notebook correction:

```python
from sklearn.naive_bayes import MultinomialNB

classifier = MultinomialNB(alpha=1.0)
classifier.fit(X_train, y_train)
```

Alternatively, rename the notebook if an MLP experiment is intentional and compare both models in a clean experiment table.

## Evaluation

Accuracy alone is not sufficient for this project. For a class-imbalanced dataset, also report:

- Precision
- Recall
- Macro-F1
- Weighted-F1
- Confusion matrix
- Per-class support
- Baseline accuracy
- Cross-validation results

Example evaluation table:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Majority baseline | TBD | TBD | TBD | TBD |
| Multinomial Naive Bayes | TBD | TBD | TBD | TBD |
| MLP classifier | ~93% reported | TBD | TBD | TBD |

The implementation should first confirm whether the reported 93% values reflect test or train accuracy and whether the dataset is balanced.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter notebook
```

## Reproducing the notebooks

1. Open the notebooks from a clean Python kernel.
2. Place the selected dataset in `data/`.
3. Update the notebook's CSV filename and column names.
4. Restart and run all cells in order.
5. Save the confusion matrix and metric table in the notebook.

The repository currently contains inconsistent filenames:

- `Twitter_data_sen.ipynb` reads `twitter_data.csv`, which is not present
- `multinomial naive Bayes_twi.ipynb` reads `sample_data_twitter.csv`

Using a documented file path will make the project reproducible.

## Encoding and cleanup

Use UTF-8 when possible:

```python
pd.read_csv("data/train.csv", encoding="utf-8")
```

Check for mojibake sequences such as `Ã`, `Â`, `°`, or ``. These may indicate Latin-1 or mixed encodings and should be corrected before final output.

A Unicode-aware cleanup should:

- Remove URLs and mentions
- Replace HTML entities
- Normalize Unicode
- Preserve emoji if useful
- Remove control characters
- Optionally expand contractions
- Remove exact duplicate tweets

## Limitations

- Lexical polarity does not always match human context or sarcasm
- Bag-of-words ignores word order and broader semantics
- Duplicate tweets can leak information between train and test sets
- Character encoding may distort the text
- Dataset class balance may make accuracy misleading
- Label definitions must be verified before external claims
- The notebooks should not be considered an API or production sentiment service

## Responsible use

Twitter text may contain offensive language, personal information, and sensitive attributes. Results should not be used for automated decisions about individuals. Document the data source, consent and redistribution conditions, and possible sampling bias.

## Suggested resume description

> Built an NLP text-analysis pipeline for tweet preprocessing and supervised classification, comparing sentiment lexicon features with bag-of-words models and evaluating results using stratified train/test splits and class-aware metrics.

## Technologies

- Python
- pandas
- NumPy
- scikit-learn
- TextBlob
- WordCloud
- Matplotlib
- Jupyter Notebook
