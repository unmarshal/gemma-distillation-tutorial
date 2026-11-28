import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from foodextract import checked_rows, extraction_prompt, reviewed_rows
from label_teacher import main
from train import prepare_data


class TeacherDataTests(unittest.TestCase):
    def test_training_mixes_reviewed_completions_with_only_the_training_split(self):
        label = "{'food_items': ['fig'], 'drink_items': []}"
        splits = {
            "train": [{"sequence": "A fresh fig.", "gpt-oss-120b-label": label}],
            "test": [{"sequence": "The last fig.", "gpt-oss-120b-label": label}],
        }
        reply = "food_items: []\ndrink_items: ['tea']"
        rows = [
            {"sequence": "She pours tea.", "reply": reply, "review": "accept"},
            {"sequence": "An empty tea tin.", "reply": reply, "review": "reject"},
        ]
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = {"input_ids": [1, 2, 3]}
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp, "reviewed.jsonl")
            batch.write_text("\n".join(json.dumps(row) for row in rows))
            train, validation = prepare_data(splits, batch, tokenizer)
        self.assertEqual(
            list(train["prompt"]),
            [extraction_prompt("A fresh fig.")] + [extraction_prompt("She pours tea.")] * 4,
        )
        self.assertEqual(train[1]["completion"], [{"role": "assistant", "content": reply}])
        self.assertEqual(list(validation["prompt"]), [extraction_prompt("The last fig.")])

    def test_duplicate_and_held_out_captions_are_rejected(self):
        rows = [{"sequence": "A fig."}, {"sequence": "a  FIG."}]
        with self.assertRaises(ValueError):
            list(checked_rows(rows, set()))
        with self.assertRaises(ValueError):
            list(checked_rows(rows[:1], {"a fig."}))

    def test_only_reviewed_well_formed_answers_are_used(self):
        accepted = {
            "sequence": "Chai",
            "reply": "food_items: []\ndrink_items: ['chai']",
            "review": "accept",
        }
        other = {"sequence": "An empty teacup", "reply": "Tea", "review": "reject"}
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp, "answers.jsonl")
            for decision in ("reject", "pending", "accept"):
                batch.write_text(
                    json.dumps(accepted) + "\n" + json.dumps({**other, "review": decision})
                )
                if decision == "reject":
                    self.assertEqual(reviewed_rows(batch, []), [accepted])
                else:
                    with self.assertRaises(ValueError):
                        reviewed_rows(batch, [])

    def test_labeling_failure_leaves_no_partial_review_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            captions, output = Path(tmp, "captions.jsonl"), Path(tmp, "out.jsonl")
            captions.write_text('{"sequence":"Dosa"}\n{"sequence":"Latte"}\n')
            with (
                patch("sys.argv", ["label_teacher.py", str(captions), str(output)]),
                patch("label_teacher.load_splits", return_value={"test": []}),
                patch("label_teacher.teacher_reply", side_effect=["first", TimeoutError]),
                self.assertRaises(TimeoutError),
            ):
                main()
            self.assertFalse(output.exists())
            with (
                patch("sys.argv", ["label_teacher.py", str(captions), str(output)]),
                patch("label_teacher.load_splits", return_value={"test": []}),
                patch("label_teacher.teacher_reply", side_effect=["first", "second"]),
            ):
                main()
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(
                rows,
                [
                    {"sequence": "Dosa", "reply": "first", "review": "pending"},
                    {"sequence": "Latte", "reply": "second", "review": "pending"},
                ],
            )


if __name__ == "__main__":
    unittest.main()
