"""Verify English sections before reconstructing the original publication for its signed-off hashes."""
import gzip
import hashlib
import json
from pathlib import Path
import re

FIXTURES = Path(__file__).parent / 'fixtures'


def before_translation(article):
    """Restore only the nine translated sections from b5c52f5, preserving every other byte."""
    pins = json.loads((FIXTURES / 'act-recovery-english.sha256.json').read_bytes())
    with gzip.open(FIXTURES / 'act-recovery-before-translation.json.gz') as stream:
        original = json.load(stream)

    def restore(match):
        current = match[0]
        key = match[1].decode()
        if key not in pins:
            return current
        if hashlib.sha256(current).hexdigest() != pins[key]:
            raise AssertionError(f'Changed English section {key}')
        return original[key].encode()

    return re.sub(rb'<section\b[^>]*\bid="([^"]+)"[^>]*>.*?</section>', restore, article, flags=re.S)
