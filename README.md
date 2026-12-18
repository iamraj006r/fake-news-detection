# 📰 Fake News Detection on Social Media Using AI/ML

Advanced Data Science Lab Project - classifies news text as **real** or **fake** using NLP + machine learning.

| | |
|---|---|
| **Live demo** | `<paste your Streamlit URL here>` |
| **Colab notebook** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/FakeNewsDetection.ipynb) |
| **Team** | `MOHAK RAJ MONDAL`, `KASH BANERJEE` |

## Pipeline
1. **Data** - Kaggle *Fake and Real News Dataset* (ISOT): ~44k articles (`Fake.csv`, `True.csv`).
2. **Preprocessing** - lowercase, remove URLs/punctuation/stopwords, lemmatize (NLTK); remove the "Reuters" tag to avoid label leakage.
3. **Features** - TF-IDF, 50k features, unigrams + bigrams.
4. **Models** - Logistic Regression, Multinomial Naive Bayes, Random Forest.
5. **Evaluation** - accuracy, precision, recall, F1, confusion matrix, 5-fold cross-validation.
6. **Interface** - Streamlit web app (`app.py`) with word-level explanation of each prediction.

## Results
Fill in from `results.csv` after training.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | | | | |
| Naive Bayes | | | | |
| Random Forest | | | | |

## Run it
```bash
pip install -r requirements.txt
# put Fake.csv and True.csv in ./data/
python train.py            # trains, evaluates, writes model.joblib
streamlit run app.py       # opens the web interface
```
Or open the Colab notebook, run all cells, and download `model.joblib` into this repo.

## Repo structure
```
FakeNewsDetection.ipynb   Colab notebook (full experiment)
train.py                  local training script
utils.py                  shared text-cleaning function
app.py                    Streamlit web app
model.joblib              trained model + TF-IDF vectorizer
requirements.txt
```

## Limitations
- The model detects **writing style**, not factual truth.
- Training data is mostly US political news from 2016-2017, so performance drops on other topics/years.
- Very short headlines carry little signal.

## Future work
Test on LIAR / WELFake for generalisation; try BERT; add user-behaviour/propagation features from social media.
