import unittest

from foodextract import paired_training_captions
from score import parse_items, validation_scores


class ValidationTests(unittest.TestCase):
    def test_paired_training_labels_follow_source_captions(self):
        rows = [
            {
                "sequence": "Rice with tea.",
                "gpt-oss-120b-label": "{'food_items':['rice'],'drink_items':['tea']}",
            },
            {
                "sequence": "A plate of rice.",
                "gpt-oss-120b-label": "{'food_items':['Rice'],'drink_items':[]}",
            },
            {
                "sequence": "A bowl of rice.",
                "gpt-oss-120b-label": "{'food_items':['rice'],'drink_items':[]}",
            },
        ]
        pairs = list(paired_training_captions(rows))
        self.assertEqual(pairs, list(paired_training_captions(rows)))
        self.assertEqual(sum(bool(row["drink_items"]) for row in pairs), 2)
        for row in pairs:
            self.assertEqual([item.casefold() for item in row["food_items"]], ["rice"])
            self.assertEqual(row["drink_items"], ["tea"] if "tea" in row["sequence"] else [])

    def test_malformed_reply_cannot_match_empty_reference(self):
        empty = {"food_items": [], "drink_items": []}
        exact, malformed, scores, _ = validation_scores(
            [empty, empty], ["food_items: []\ndrink_items: []", "food_items: []"]
        )
        self.assertEqual((exact, malformed), (1, 1))
        self.assertEqual(scores["drink_items"].sum_f1, 1.0)

    def test_parser_preserves_item_text_and_rejects_invalid_structure(self):
        self.assertEqual(
            parse_items('food_items: ["Basil [fresh]"]\ndrink_items: []'),
            {"food_items": {"basil [fresh]"}, "drink_items": set()},
        )
        for reply in (
            "food_items: []\nfood_items: []",
            "food_items: [23]\ndrink_items: []",
            "food_items: []\ndrink_items: []\nEnjoy!",
        ):
            with self.subTest(reply=reply):
                self.assertIsNone(parse_items(reply))

    def test_item_counts_include_misses_from_malformed_replies(self):
        examples = [
            {"food_items": ["Bean dip", "chips"], "drink_items": []},
            {"food_items": ["pear"], "drink_items": ["tea"]},
        ]
        _, malformed, scores, _ = validation_scores(
            examples, ["food_items: ['BEAN  DIP', 'bean dip', 'rice']\ndrink_items: []", "oops"]
        )
        food, drink = scores["food_items"], scores["drink_items"]
        self.assertEqual(malformed, 1)
        self.assertEqual((food.matched, food.predicted, food.expected), (1, 2, 3))
        self.assertEqual((drink.matched, drink.predicted, drink.expected), (0, 0, 1))
