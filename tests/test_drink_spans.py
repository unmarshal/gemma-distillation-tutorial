import unittest
from unittest.mock import Mock

import torch

from experiments.drink_spans import DrinkExtractor, drink_offsets, token_labels
from inference import generate_extraction
from experiments.train_drinks import choose_cutoff


class DrinkSpanTests(unittest.TestCase):
    def test_longest_label_wins_and_repeated_mentions_are_found(self):
        caption = "Iced  tea, tea, steak."
        self.assertEqual(drink_offsets(caption, ["tea", "iced tea"]), [(0, 9), (11, 14)])

    def test_labels_skip_special_tokens_and_mark_phrase_boundaries(self):
        offsets = [(0, 0), (0, 4), (5, 8), (9, 12), (0, 0)]
        self.assertEqual(token_labels(offsets, [(0, 8)]), [-100, 1, 2, 0, -100])

    def test_only_the_final_assistant_content_is_scored(self):
        messages = [
            {"role": "user", "content": "A coffee table."},
            {"role": "assistant", "thinking": "A piece of furniture."},
        ]
        pipe = Mock(return_value=[{"generated_text": messages}])
        self.assertEqual(generate_extraction(pipe, "A coffee table."), "")
        self.assertTrue(pipe.call_args.kwargs["return_full_text"])
        self.assertEqual(
            pipe.call_args.kwargs["tokenizer_encode_kwargs"], {"enable_thinking": False}
        )

    def test_agreement_accepts_lower_confidence_spans_and_requires_source_evidence(self):
        model = Mock()
        model.config.drink_threshold = 0.9
        extractor = DrinkExtractor(model, None)
        extractor.candidates = Mock(
            return_value={"tea": ("Tea", 0.6), "water": ("water", 0.95), "wine": ("wine", 0.7)}
        )
        self.assertEqual(extractor.extract("caption", {"tea", "coffee"}), ["Tea", "water"])

    def test_predictions_cutting_a_word_in_half_are_rejected(self):
        tokenizer = Mock(
            return_value={"input_ids": [[1, 2, 3]], "offset_mapping": [[(0, 3), (3, 7), (8, 11)]]}
        )
        model = Mock(device="cpu")
        model.return_value.logits = torch.tensor([[[9, 0, 0], [0, 9, 0], [0, 9, 0]]]).float()
        candidates = DrinkExtractor(model, tokenizer).candidates("coconut tea")
        self.assertEqual(set(candidates), {"tea"})

    def test_calibration_selects_a_supported_cutoff_and_groups_ties(self):
        calibration = [(str(i), {"tea"}) for i in range(10)]
        extractor = Mock()
        extractor.candidates.side_effect = [
            {"tea": ("tea", 0.987), "soda": ("soda", 0.98)} for _ in calibration
        ]
        _, result = choose_cutoff(extractor, calibration)
        self.assertEqual(result, dict(cutoff=0.987, correct=10, predicted=10, reference=10))
