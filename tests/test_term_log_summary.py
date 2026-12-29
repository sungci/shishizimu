"""Term diagnostics are portable across log rotation, with no journal access."""
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest

from core.term_diagnostics import identifier


class TermLogSummary(unittest.TestCase):
    def test_rotated_and_live_records_and_filters(self):
        script = Path(__file__).resolve().parents[1] / "tools" / "term_log_summary.py"
        self.assertTrue(script.is_file(), "need a local reader for dictionary IDs")
        spec = importlib.util.spec_from_file_location("summary_cli", script)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = identifier("术语")
            event = dict(session=12, row=5, revision=6, track="system", phase="final", requests=1,
                         events=[["context","inherited",code], ["prompt","injected",code]],
                         extra="CONFIDENTIAL")
            (root/"terms.previous.jsonl").write_text(json.dumps(event)+"\n", encoding="ascii")
            lines = [dict(event, track="mic"), dict(event, session=3), dict(event, row=11), dict(event, revision=7),
                     dict(session=12, row=5, revision=6, track="system", phase="display", first_mt_ms=498)]
            (root/"terms.jsonl").write_text("".join(json.dumps(r)+"\n" for r in lines)+'{"sess', encoding="ascii")
            stats = m.read_summary(root, session=12, row=5, track="system", revision=6, lookup={code:"术语"})
            self.assertEqual(m.read_summary(root, session=12, row=5, track="system")["final"], 2)
            self.assertEqual(stats["final"], 1)
            self.assertEqual(stats["first_mt_ms"]["p50"], 498)
            self.assertEqual(stats["events"]["context.inherited"], 1)
            self.assertEqual(stats["terms"]["术语"]["prompt.injected"], 1)
            self.assertEqual(stats["incomplete"], 1)
            self.assertNotIn("CONFIDENTIAL", json.dumps(stats))
