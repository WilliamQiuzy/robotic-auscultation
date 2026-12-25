"""Public pages stay in English and retain the archived experiment evidence."""
import hashlib
from pathlib import Path
import re
import unittest

from demo_tests.article_history import before_translation

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'


class EnglishSite(unittest.TestCase):
    def test_demo_has_one_language_and_a_real_capture(self):
        for file in [ROOT / 'README.md', DOCS / 'ASTRA.md', *DOCS.glob('*.js'), *DOCS.rglob('*.html')]:
            with self.subTest(file=file):
                self.assertNotRegex(file.read_text(), r'[\u4e00-\u9fff]|zh-CN|local-run-zh|data-zh')
        recording = DOCS / 'assets/agent/local-run.mp4'
        self.assertEqual(recording.read_bytes()[4:8], b'ftyp')
        for file in (ROOT / 'README.md', DOCS / 'index.html', DOCS / 'ASTRA.md'):
            self.assertIn('assets/agent/local-run.mp4', file.read_text())

    def test_translation_retains_all_original_evidence_links_and_anchors(self):
        current = (DOCS / 'drafts/act-recovery-20261106.html').read_bytes()
        original = before_translation(current)
        self.assertEqual(hashlib.sha256(original).hexdigest(),
                         '91772c0bcfbe105b9a55eca95bf00ad969d49974b23671ddb5afa5fef5c61002')
        for key in (b'href', b'src', b'poster', b'id'):
            pattern = rb' ' + key + rb'="([^"]+)"'
            self.assertCountEqual(re.findall(pattern, current), re.findall(pattern, original))
        for tag in (b'tr', b'td', b'th', b'video', b'img', b'figure'):
            pattern = rb'<' + tag + rb'\b'
            self.assertEqual(len(re.findall(pattern, current)), len(re.findall(pattern, original)))
