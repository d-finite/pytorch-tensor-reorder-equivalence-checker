import io
import json
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from torch_reorder.cli import main
from torch_reorder.replay import ReplayError

SOURCE = str(Path(__file__).resolve().parents[1] / "examples" / "attention.py")


def invoke(*args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(args))
    return code, out.getvalue(), err.getvalue()


class CommandLine(TestCase):
    def test_success_and_separate_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "new.py"
            other.write_text("def split(x): return x.reshape(1,3,2,2).transpose(2,1)")
            code, text, err = invoke(
                SOURCE, "split", "split", "--other", str(other), "--shape", "1,3,4"
            )
            self.assertEqual((code, err), (0, ""))
            self.assertIn("EQUIVALENT", text)

    def test_structured_result(self):
        code, out, err = invoke(SOURCE, "split", "direct", "--shape", "1,1:8,4", "--json")
        result = json.loads(out)
        self.assertEqual((code, err), (1, ""))
        self.assertEqual(result["shape"], [1, 2, 4])
        self.assertEqual(result["witness"]["output"], [0, 0, 1, 0])
        self.assertIsNone(result["replay"])

    def test_user_code_is_not_run_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "side_effect.py"
            marker = Path(tmp) / "marker"
            source.write_text(f"open({str(marker)!r}, 'w').close()\ndef f(x): return x")
            code, out, _ = invoke(str(source), "f", "f", "--shape", "4")
            self.assertEqual(code, 2)
            self.assertIn("UNKNOWN", out)
            self.assertFalse(marker.exists())

    def test_errors_go_to_stderr(self):
        for function, spec in [("missing", "2"), ("direct", "0")]:
            code, out, err = invoke(SOURCE, "split", function, "--shape", spec)
            self.assertEqual((code, out), (2, ""))
            self.assertIn("error", err)

    def test_replay_error_not_reported_as_success(self):
        with patch("torch_reorder.cli.confirm", side_effect=ReplayError("disagreement")):
            code, out, _ = invoke(SOURCE, "split", "direct", "--shape", "1,3,4", "--replay")
        self.assertEqual(code, 2)
        self.assertIn("disagreement", out)
        self.assertIn("at output[0, 0, 1, 0]", out)

    def test_replay_limit_before_allocation(self):
        code, out, _ = invoke(SOURCE, "split", "direct", "--shape", "1,1024,1024", "--replay")
        self.assertEqual(code, 2)
        self.assertIn("limited", out)
