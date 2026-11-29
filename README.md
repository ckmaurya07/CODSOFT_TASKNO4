# SMS Spam Classifier

A command-line SMS classifier built with a scikit-learn pipeline: word-level
TF-IDF features (unigrams and bigrams) followed by Logistic Regression.

## Setup

Use Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
```

## Dataset format

Training data can be a CSV with `label` and `message` columns (also accepts
`v1`/`v2`, `class`/`text`, and similar names), or a headerless, tab-separated
file with the label in the first column and message in the second. Labels may
be `ham`/`legitimate` and `spam` (or `0` and `1`).

The [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
is one compatible dataset; its `SMSSpamCollection` file uses the tab-separated
format. Keep the dataset file locally and pass its path to the training command.

## Train and evaluate

```bash
python spam_classifier.py train --data SMSSpamCollection --model spam_model.joblib
```

Training prints a stratified 20% holdout classification report, then fits the
saved model on the full dataset.

## Classify messages

```bash
python spam_classifier.py predict \
  --model spam_model.joblib \
  --text "Congratulations, claim your free prize now" \
  --text "Are we still meeting for lunch?"
```

Each result includes the predicted class and the model's probability for that
class. This is a text classifier, not a perfect spam filter; review errors
before using it to automatically block messages. Only load model files you
created or otherwise trust, since model files use Python object serialization.

## Web UI

Start the browser interface:

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).
The UI loads the Kaggle-trained `spam_model.joblib` automatically. Enter an SMS
message and select **Check Message** to see whether it is spam or not spam.

## Tests

```bash
python -m unittest discover -s tests -v
```
# CODSOFT_TASKNO4
