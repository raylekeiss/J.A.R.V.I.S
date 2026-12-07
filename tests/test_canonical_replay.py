import unittest
from scripts.train_candidate import canonical_rehearsal


class CanonicalReplayTests(unittest.TestCase):
    def test_selects_training_definitions_without_creating_questions(self):
        rows = [{'user': '世界史とは', 'assistant': '既存の説明です。'},
                {'user': '世界史について教えて', 'assistant': '既存の説明です。'},
                {'user': 'こんにちは', 'assistant': 'こんにちは。'}]
        self.assertEqual(canonical_rehearsal(rows), rows[:1])
        self.assertEqual(len(rows), 3)

    def test_corrected_question_is_not_replayed_with_old_answer(self):
        rows = [{'user': '旧・項目とは', 'assistant': '古い説明です。'},
                {'user': '別の項目とは', 'assistant': '保持する説明です。'}]
        incoming = [{'user': '旧項目とは', 'assistant': '訂正した説明です。'}]
        self.assertEqual(canonical_rehearsal(rows, incoming), rows[1:])

    def test_normalized_incoming_question_is_not_counted_as_old_rehearsal(self):
        incoming = [{'user': '新しい項目とは', 'assistant': '新しい説明です。'}]
        self.assertEqual(canonical_rehearsal(incoming, incoming), [])
