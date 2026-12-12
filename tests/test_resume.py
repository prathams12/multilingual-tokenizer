
import json
import tempfile
import unittest
from pathlib import Path

from checkpoint import load_checkpoint
from resumable_split import fill_split


class TestResume(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()

        self.output_path = (
            Path(self.temp_dir.name) / "train.jsonl"
        )

        self.checkpoint_path = (
            self.output_path.with_suffix(
                ".checkpoint.json"
            )
        )

        self.rows = [
            {"text": "Hello"},
            {"text": ""},
            {"text": "日本語"},
            {"text": "World"},
        ]

    def tearDown(self):
        self.temp_dir.cleanup()

    def read_records(self):

        with self.output_path.open(
            "r", encoding="utf-8"
        ) as file:

            return [
                json.loads(line)
                for line in file
            ]

    def test_normal_collection(self):

        result = fill_split(
            iter(self.rows),
            self.output_path,
            target_chars=13,
            checkpoint_interval=2,
        )

        self.assertEqual(result["characters"], 13)
        self.assertEqual(result["documents"], 3)

    def test_interruption_and_resume(self):

        def interrupted_stream():

            for row in self.rows[:3]:
                yield row

            raise ConnectionError(
                "Simulated network failure"
            )

        with self.assertRaises(ConnectionError):

            fill_split(
                interrupted_stream(),
                self.output_path,
                target_chars=13,
                checkpoint_interval=2,
            )

        checkpoint = load_checkpoint(
            self.checkpoint_path
        )

        self.assertEqual(
            checkpoint["characters"], 5
        )

        self.assertEqual(
            checkpoint["rows_consumed"], 2
        )

        result = fill_split(
            iter(self.rows),
            self.output_path,
            target_chars=13,
            checkpoint_interval=2,
        )

        self.assertEqual(result["characters"], 13)

        self.assertEqual(
            self.read_records(),
            [
                {"text": "Hello"},
                {"text": "日本語"},
                {"text": "World"},
            ],
        )

    def test_completed_collection(self):

        for _ in range(2):

            fill_split(
                iter(self.rows),
                self.output_path,
                target_chars=13,
                checkpoint_interval=2,
            )

        self.assertEqual(
            len(self.read_records()), 3
        )

    def test_exact_character_target(self):

        result = fill_split(
            iter(self.rows),
            self.output_path,
            target_chars=3,
        )

        self.assertEqual(result["characters"], 3)

        self.assertEqual(
            self.read_records(),
            [{"text": "Hel"}],
        )

    def test_existing_file_without_checkpoint(self):

        self.output_path.write_text(
            "existing data",
            encoding="utf-8",
        )

        with self.assertRaises(RuntimeError):

            fill_split(
                iter(self.rows),
                self.output_path,
                target_chars=13,
            )


if __name__ == "__main__":
    unittest.main()
