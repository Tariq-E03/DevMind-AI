import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import app

class SmokeTests(unittest.TestCase):
    def test_json(self):
        self.assertTrue(app.validate_json('{"ok":true}')['valid'])
        self.assertFalse(app.validate_json('{"ok":true,}')['valid'])
        with patch.object(app.ollama, 'chat', side_effect=AssertionError('Unexpected LLM call')):
            report = list(app.ui_developer_module('JSON & API Analysis', '{"ok":true}', 'JSON', 'JSON Validation', ''))[-1]
        self.assertIn('"valid": true', report)

    def test_rules(self):
        code = (app.BASE_DIR / 'sample_files' / 'UserRepository.cs').read_text(encoding='utf-8')
        findings = app.static_code_analysis(code, 'C#')
        self.assertEqual({x['Rule ID'] for x in findings}, {'DM002','DM003','DM006'})

    def test_files(self):
        info = app.process_uploaded_file(app.BASE_DIR / 'sample_files' / 'OrderService.cs')
        self.assertEqual(info['language'], 'C#')
        self.assertEqual(app.ui_file_preview(app.BASE_DIR / 'sample_files' / 'OrderService.cs')[2], 'C#')
        with self.assertRaises(ValueError):
            app.process_uploaded_file(self._unsupported())

    def _unsupported(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = Path(d.name) / 'sample.exe'
        p.write_text('demo')
        return p

    def test_knowledge(self):
        self.assertEqual(len(list(app.KNOWLEDGE_PATH.glob('*.txt'))), 7)
        self.assertGreaterEqual(len(app.load_knowledge_base()), 7)
        self.assertEqual(app.chunk_text('abcdef',4,1), ['abcd','def'])

    def test_storage(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            with patch.object(app, 'ANALYTICS_PATH', p), patch.object(app, 'ANALYTICS_FILE', p/'history.json'), patch.object(app, 'REPORTS_PATH', p):
                self.assertEqual(app.load_analysis_history(), [])
                app.record_analysis_activity('Code Review','C#',1.25)
                self.assertEqual(app.get_analytics_summary()['total_analyses'],1)
                output = Path(app.export_analysis_report('Demo report','JSON'))
                self.assertIn('Demo report',output.read_text(encoding='utf-8'))

if __name__ == '__main__':
    unittest.main()
