import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class LabTest(unittest.TestCase):
    def test_dry_run(self):
        """Every check of the Lab's dry run passes. Its sessions and stems run in processes of their own, which find
        sensarium on PYTHONPATH as a production's do."""
        r = subprocess.run([sys.executable, '-B', os.path.join(ROOT, 'tests', 'lab', 'dryrun.py'), '--no-timing'],
                           capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': ROOT})
        self.assertEqual(r.returncode, 0, '\n'.join(line for line in r.stdout.splitlines() if not line.startswith('PASS'))
                         + r.stderr[-3000:])
