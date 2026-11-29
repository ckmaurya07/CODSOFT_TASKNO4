import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from spam_classifier import (
    classify_message,
    main,
    normalize_label,
    predict_messages,
    read_dataset,
    train_model,
)


class SpamClassifierTests(unittest.TestCase):
    def test_reads_headered_csv_with_common_label_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "messages.csv"
            with dataset.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["v1", "v2"])
                writer.writerow(["ham", "See you soon"])
                writer.writerow(["spam", "Claim your prize now"])

            messages, labels = read_dataset(dataset)

        self.assertEqual(messages, ["See you soon", "Claim your prize now"])
        self.assertEqual(labels, ["legitimate", "spam"])

    def test_reads_headerless_tab_separated_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "messages.tsv"
            dataset.write_text("ham\tMeet me at noon\nspam\tFree entry today\n", encoding="utf-8")

            messages, labels = read_dataset(dataset)

        self.assertEqual(messages, ["Meet me at noon", "Free entry today"])
        self.assertEqual(labels, ["legitimate", "spam"])

    def test_rejects_unknown_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported label"):
            normalize_label("junk")

    def test_rejects_free_message_premium_spam(self) -> None:
        messages = [
            "meeting at the office tomorrow",
            "please bring the project notes",
            "are we still meeting for lunch",
            "call me when you arrive",
            "free prize claim your cash now",
            "winner claim your free reward",
            "urgent win cash prize today",
            "click now to claim your reward",
            "let us discuss the project",
            "free cash winner click now",
        ]
        labels = ["legitimate"] * 5 + ["spam"] * 5
        model, _ = train_model(messages, labels)
        spam_message = (
            "FreeMsg Hey there darling. Text me for some fun. "
            "Standard charges apply, £1.50 to receive."
        )

        label, _, signals = classify_message(model, spam_message)

        self.assertEqual(label, "spam")
        self.assertIn("free message offer", signals)

    def test_reads_windows_encoded_kaggle_csv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "kaggle.csv"
            dataset.write_bytes(
                b'v1,v2,,,\r\nspam,"Win \xa31,000 cash now",,,\r\n'
                b'ham,Are we meeting today,,,\r\n'
            )

            messages, labels = read_dataset(dataset)

        self.assertEqual(messages, ["Win \xa31,000 cash now", "Are we meeting today"])
        self.assertEqual(labels, ["spam", "legitimate"])

    def test_trains_and_classifies_both_message_types(self) -> None:
        messages = [
            "meeting at the office tomorrow",
            "please bring the project notes",
            "are we still meeting for lunch",
            "call me when you arrive",
            "free prize claim your cash now",
            "winner claim your free reward",
            "urgent win cash prize today",
            "click now to claim your reward",
            "let us discuss the project",
            "free cash winner click now",
        ]
        labels = ["legitimate"] * 5 + ["spam"] * 5

        model, report = train_model(messages, labels)
        predictions = predict_messages(
            model,
            ["Let's meet at the office", "claim your free cash prize"],
        )

        self.assertIn("accuracy", report)
        self.assertEqual([label for label, _ in predictions], ["legitimate", "spam"])
        self.assertTrue(all(0 <= confidence <= 1 for _, confidence in predictions))

    def test_cli_trains_saves_and_loads_a_model(self) -> None:
        messages = [
            "meeting at the office tomorrow",
            "please bring the project notes",
            "are we still meeting for lunch",
            "call me when you arrive",
            "let us discuss the project",
            "free prize claim your cash now",
            "winner claim your free reward",
            "urgent win cash prize today",
            "click now to claim your reward",
            "free cash winner click now",
        ]
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "messages.tsv"
            model_path = Path(directory) / "model.joblib"
            with dataset.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output, delimiter="\t")
                writer.writerows(
                    [("ham", message) for message in messages[:5]]
                    + [("spam", message) for message in messages[5:]]
                )

            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main(["train", "--data", str(dataset), "--model", str(model_path)]),
                    0,
                )
            prediction_output = io.StringIO()
            with redirect_stdout(prediction_output):
                self.assertEqual(
                    main(
                        [
                            "predict",
                            "--model",
                            str(model_path),
                            "--text",
                            "claim your free cash prize",
                        ]
                    ),
                    0,
                )

        self.assertIn("spam (", prediction_output.getvalue())


if __name__ == "__main__":
    unittest.main()
