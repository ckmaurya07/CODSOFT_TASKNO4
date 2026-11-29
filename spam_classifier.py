"""Train and use a TF-IDF SMS spam classifier."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Sequence

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

LABELS = ("legitimate", "spam")


def normalize_label(label: str) -> str:
    normalized = label.strip().lower()
    if normalized in {"ham", "legitimate", "legit", "0"}:
        return "legitimate"
    if normalized in {"spam", "1"}:
        return "spam"
    raise ValueError(f"Unsupported label: {label!r}. Expected ham/legitimate or spam.")


def read_dataset(path: Path) -> tuple[list[str], list[str]]:
    """Read label/message data from CSV or tab-separated files."""
    dataset_file = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            dataset_file = path.open(encoding=encoding, newline="")
            sample = dataset_file.read(8192)
            break
        except UnicodeDecodeError:
            if dataset_file is not None:
                dataset_file.close()
            dataset_file = None

    if dataset_file is None:
        raise ValueError(f"Could not decode dataset file: {path}")

    with dataset_file:
        dataset_file.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        except csv.Error:
            first_line = sample.splitlines()[0] if sample else ""
            dialect = csv.excel_tab if "\t" in first_line else csv.excel

        rows = [row for row in csv.reader(dataset_file, dialect) if row]

    if not rows:
        raise ValueError(f"No records found in {path}.")

    header = [column.strip().lower() for column in rows[0]]
    label_names = {"label", "v1", "class", "category"}
    message_names = {"message", "text", "v2", "sms"}
    label_index = next((i for i, name in enumerate(header) if name in label_names), None)
    message_index = next((i for i, name in enumerate(header) if name in message_names), None)
    has_header = label_index is not None and message_index is not None
    data_rows = rows[1:] if has_header else rows
    if not has_header:
        label_index, message_index = 0, 1

    messages: list[str] = []
    labels: list[str] = []
    for row_number, row in enumerate(data_rows, start=2 if has_header else 1):
        assert label_index is not None and message_index is not None
        if max(label_index, message_index) >= len(row):
            raise ValueError(f"Record {row_number} in {path} is missing a label or message.")
        message = row[message_index].strip()
        if not message:
            raise ValueError(f"Record {row_number} in {path} has an empty message.")
        labels.append(normalize_label(row[label_index]))
        messages.append(message)

    if not messages:
        raise ValueError(f"No message records found in {path}.")
    return messages, labels


def build_model() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def train_model(messages: Sequence[str], labels: Sequence[str]) -> tuple[Pipeline, str]:
    if len(messages) != len(labels):
        raise ValueError("The number of messages and labels must match.")
    if len(set(labels)) != len(LABELS) or any(label not in LABELS for label in labels):
        raise ValueError("Training data must include both legitimate and spam labels.")
    if min(labels.count(label) for label in LABELS) < 2:
        raise ValueError("At least two examples of each label are needed for evaluation.")

    train_messages, test_messages, train_labels, test_labels = train_test_split(
        list(messages),
        list(labels),
        test_size=0.2,
        random_state=42,
        stratify=list(labels),
    )
    evaluation_model = build_model()
    evaluation_model.fit(train_messages, train_labels)
    predictions = evaluation_model.predict(test_messages)
    report = classification_report(
        test_labels,
        predictions,
        labels=list(LABELS),
        zero_division=0,
    )

    final_model = build_model()
    final_model.fit(messages, labels)
    return final_model, report


def predict_messages(model: Pipeline, messages: Sequence[str]) -> list[tuple[str, float]]:
    predictions = model.predict(messages)
    probabilities = model.predict_proba(messages)
    class_indices = {label: index for index, label in enumerate(model.classes_)}
    return [
        (str(label), float(probabilities[index, class_indices[str(label)]]))
        for index, label in enumerate(predictions)
    ]


def spam_probability(model: Pipeline, message: str) -> float:
    probabilities = model.predict_proba([message])[0]
    return float(probabilities[list(model.classes_).index("spam")])


def strong_spam_signals(message: str) -> list[str]:
    text = re.sub(r"\s+", " ", message.lower())
    signals: list[str] = []

    if re.search(r"\bfreemsg\b|free\s*msg", text):
        signals.append("free message offer")
    if re.search(r"\b(claim|winner|won|prize|reward|cash)\b", text):
        signals.append("prize or reward language")
    if re.search(r"\b(otp|verify|verification|password|pin)\b", text):
        signals.append("credential or verification request")
    if re.search(r"\b(reply|text)\b.{0,25}\b(to|at)\b|text\s+\w+\s+to\s+\d+", text):
        signals.append("reply or premium text instruction")
    if re.search(r"\b\d{4,6}\b|\b\d{2,4}p\b|[£$]\s*\d+(?:\.\d+)?", text):
        signals.append("phone number or payment amount")
    if re.search(r"\b(click|subscribe|unsubscribe|chat|xxx|sex|dating)\b", text):
        signals.append("promotion or subscription language")

    return signals


def classify_message(model: Pipeline, message: str) -> tuple[str, float, list[str]]:
    probability = spam_probability(model, message)
    signals = strong_spam_signals(message)
    is_spam = probability >= 0.35 or len(signals) >= 2
    return ("spam" if is_spam else "legitimate", probability, signals)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classify SMS messages as spam or legitimate.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train and evaluate a classifier.")
    train_parser.add_argument("--data", type=Path, required=True, help="Labeled CSV or TSV dataset.")
    train_parser.add_argument(
        "--model", type=Path, default=Path("spam_model.joblib"), help="Output model file."
    )

    predict_parser = subparsers.add_parser("predict", help="Classify one or more SMS messages.")
    predict_parser.add_argument("--model", type=Path, required=True, help="Trained model file.")
    predict_parser.add_argument(
        "--text", action="append", required=True, help="Message to classify; repeat to classify more."
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            messages, labels = read_dataset(args.data)
            model, report = train_model(messages, labels)
            args.model.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, args.model)
            print(f"Trained on {len(messages)} messages. Held-out evaluation:\n{report}")
            print(f"Saved model to {args.model}")
        else:
            model = joblib.load(args.model)
            for message, (label, confidence) in zip(args.text, predict_messages(model, args.text)):
                print(f"{label} ({confidence:.1%}): {message}")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
