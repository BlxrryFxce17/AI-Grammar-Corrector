"""Runs without the model: python -m unittest discover -s tests."""
import unittest

from grammar_core import Correction, protect_correction, protected_values, validate_input


class GuardTests(unittest.TestCase):
    def test_keeps_literals_and_their_order(self):
        text = "Send RX-209 to test@example.org or https://example.com/help by 09:30. Total ₹2,450.75."
        self.assertEqual(
            protected_values(text),
            ("RX-209", "test@example.org", "https://example.com/help", "09:30", "₹2,450.75"),
        )
        suggestion = text.replace("Send", "Forward")
        self.assertEqual(protect_correction(text, suggestion), Correction(suggestion))

    def test_rejects_changed_dropped_reordered_and_added_facts(self):
        text = "A-10 and B-20 cost $2.50."
        for unsafe in ("A-10 and B-20 cost $2.", "A-10 costs $2.50.",
                       "B-20 and A-10 cost $2.50.", "A-10 and B-20 cost $2.50 in 2027."):
            with self.subTest(unsafe=unsafe):
                result = protect_correction(text, unsafe)
                self.assertEqual(result.text, text)
                self.assertTrue(result.notice)

    def test_does_not_reject_surrounding_punctuation(self):
        self.assertEqual(
            protect_correction("See https://example.com/help!", "See https://example.com/help."),
            Correction("See https://example.com/help."),
        )

    def test_restores_currency_only_for_same_amount(self):
        source = "The balance are $10 and ₹23.00."
        restored = protect_correction(source, "The balance is $10 and 23.00.")
        self.assertEqual(restored.text, "The balance is $10 and ₹23.00.")
        self.assertTrue(restored.notice)
        self.assertEqual(protect_correction(source, "The balance is $10 and 23.02.").text, source)

    def test_keeps_source_if_model_returns_empty(self):
        result = protect_correction("Keep this.", "")
        self.assertEqual(result.text, "Keep this.")
        self.assertTrue(result.notice)

    def test_input_limits(self):
        self.assertEqual(validate_input("  A sentence.  "), "A sentence.")
        for value in ("", " \t\n ", "x" * 1001):
            with self.subTest(length=len(value)), self.assertRaises(ValueError):
                validate_input(value)


if __name__ == "__main__":
    unittest.main()
