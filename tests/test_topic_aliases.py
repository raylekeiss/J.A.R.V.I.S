import json
from pathlib import Path
import tempfile
import unittest

from scripts.prepare_batch import prepare
from scripts.quality import write_json, write_rows


class TopicAliasTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)
        for folder in ('data/sources', 'data/provenance', 'inbox', 'added', 'evaluation'):
            (root / folder).mkdir(parents=True, exist_ok=True)
        write_json(root / 'data/sources/used_topics.json', [])
        write_rows(root / 'dialogues.jsonl', [])
        (root / 'evaluation/cases.jsonl').write_text('')
        source = root / 'source.txt'
        source.write_text('原資料の引用として存在する説明です。')
        facts = [{'topic': f'新項目{i}', 'answer': '原資料にある説明です。',
                  'source_excerpt': source.read_text()} for i in range(29)]
        return root, source, facts

    def reject(self, root, source, facts):
        path = root / 'facts.jsonl'
        path.write_text(''.join(json.dumps(f, ensure_ascii=False) + '\n' for f in facts))
        with self.assertRaises(ValueError):
            prepare(root, path, source, 'candidate')
        self.assertFalse(list((root / 'inbox').glob('*.jsonl')))
        self.assertFalse((root / 'data/provenance/candidate.json').exists())

    def test_incoming_alias_matches_normalized_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source, facts = self.fixture(directory)
            write_json(root / 'data/sources/used_topics.json', ['旧＝名称'])
            facts[0]['aliases'] = ['旧名称']
            self.reject(root, source, facts)

    def test_saved_alias_blocks_later_canonical_topic(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source, facts = self.fixture(directory)
            write_json(root / 'data/provenance/old.json', {
                'facts': [{'topic': '以前の正式名称', 'aliases': ['以前の略称']}]})
            facts[0]['topic'] = '以前の略称'
            self.reject(root, source, facts)

    def test_archive_blocks_duplicate_when_ledger_is_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source, facts = self.fixture(directory)
            facts[0]['topic'] = '過去の項目'
            write_rows(root / 'added/old.jsonl', [{'user': '過去の項目とは', 'assistant': '過去の回答です。'}])
            self.reject(root, source, facts)

    def test_shared_alias_in_one_batch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source, facts = self.fixture(directory)
            facts[0]['aliases'] = ['共通の旧称']
            facts[1]['aliases'] = ['共通の旧称']
            self.reject(root, source, facts)

    def test_alias_string_is_not_interpreted_as_individual_characters(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source, facts = self.fixture(directory)
            facts[0]['aliases'] = '旧名称'
            self.reject(root, source, facts)

    def test_new_alias_is_preserved_without_generating_extra_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source, facts = self.fixture(directory)
            facts[0]['aliases'] = ['別の呼び名']
            path = root / 'facts.jsonl'
            path.write_text(''.join(json.dumps(f, ensure_ascii=False) + '\n' for f in facts))
            outputs = prepare(root, path, source, 'candidate')
            self.assertEqual(len(outputs), 1)
            self.assertEqual(len(outputs[0].read_text().splitlines()), 290)
            manifest = json.loads((root / 'data/provenance/candidate.json').read_text())
            self.assertEqual(manifest['facts'][0]['aliases'], ['別の呼び名'])
