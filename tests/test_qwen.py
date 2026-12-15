"""The 4B offer must stay lazy and its reply must reach the local server."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kilix_chat import cli, models, qwen


def response(body):
    stream = BytesIO(body)
    stream.status = 200
    return stream


class QwenTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="kilix chat ")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.file = self.root / "assets" / qwen.ID / qwen.FILE
        self.file.parent.mkdir(parents=True)
        with self.file.open("wb") as f:
            f.truncate(2_740_937_888)
        self.record = dict(verified=qwen.ID, root=str(self.root), manifest_digest=qwen.MANIFEST,
                           declared_files_verified=2)

    def test_selection_and_budget_do_not_install(self):
        with patch("subprocess.Popen") as launch:
            model = models.load(qwen.ID)
            self.assertEqual(model.kind, "llama.cpp")
            self.assertEqual(model.budget([{"role": "user", "content": "Hi"}]).context, 32768)
            launch.assert_not_called()

    def test_setup_propagates_decline(self):
        with patch("subprocess.call", return_value=3) as install:
            self.assertEqual(cli.main(["setup-qwen"]), 3)
            install.assert_called_once_with(["kilix", "models", "ensure", qwen.ID])

    def test_no_server_for_missing_receipt_wrong_binding_or_short_file(self):
        with patch("subprocess.Popen") as launch, patch("subprocess.run") as verify:
            verify.side_effect = subprocess.CalledProcessError(1, "kilix")
            with self.assertRaisesRegex(RuntimeError, "kilix models install"):
                models.load(qwen.ID).reply([])
            verify.side_effect = None
            for field in ("verified", "manifest_digest", "declared_files_verified"):
                verify.return_value.stdout = json.dumps({**self.record, field: "wrong"})
                with self.assertRaisesRegex(RuntimeError, "kilix models install"):
                    models.load(qwen.ID).reply([])
            self.file.write_bytes(b"broken")
            verify.return_value.stdout = json.dumps(self.record)
            with self.assertRaisesRegex(RuntimeError, "kilix models install"):
                models.load(qwen.ID).reply([])
            launch.assert_not_called()

    def test_stream_and_teardown(self):
        ready = response(json.dumps({"data": [{"id": qwen.FILE}]}).encode())
        chunks = response(b'data: {"choices":[{"delta":{"content":"OK"}}]}\n'
                          b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n'
                          b'data: [DONE]\n')
        process = Mock()
        process.poll.return_value = None
        shown = []
        with patch("subprocess.run", return_value=Mock(stdout=json.dumps(self.record))) as verify, \
                patch("subprocess.Popen", return_value=process) as launch, \
                patch("http.client.HTTPConnection") as connect:
            connect.return_value.getresponse.side_effect = [ready, chunks]
            result, tools = models.load(qwen.ID).reply(
                [{"role": "user", "content": "hello"}], max_tokens=12,
                on_partial=lambda text, *_: shown.append(text))
            self.assertEqual(verify.call_args.args[0], ["kilix", "models", "verify", qwen.ID])
            args = launch.call_args.args[0]
            self.assertEqual(args[:3], ["kilix", "llama", "serve"])
            for name, value in (("--model", str(self.file)), ("--model-id", qwen.ID),
                                ("--ctx", "32768"), ("--host", "127.0.0.1")):
                self.assertEqual(args[args.index(name) + 1], value)
            self.assertEqual(connect.call_args.args[1], int(args[args.index("--port") + 1]))
            body = json.loads(connect.return_value.request.call_args.args[2])
            self.assertEqual(body["max_tokens"], 12)
            self.assertEqual(body["messages"], [{"role": "user", "content": "hello"}])
            self.assertEqual((result.text, result.prompt_tokens, result.completion_tokens, tools, shown),
                             ("OK", 5, 2, [], ["OK"]))
            process.terminate.assert_called_once()
            process.wait.assert_called_once()

    def test_cancel_or_wrong_server(self):
        cancel = threading.Event()
        cancel.set()
        with patch("subprocess.Popen") as launch:
            with self.assertRaises(qwen.Cancelled):
                models.load(qwen.ID).reply([], cancel=cancel)
            launch.assert_not_called()
        with patch("subprocess.run", return_value=Mock(stdout=json.dumps(self.record))), \
                patch("subprocess.Popen") as launch, patch("http.client.HTTPConnection") as connect:
            launch.return_value.poll.return_value = None
            connect.return_value.getresponse.return_value = response(b'{"data":[{"id":"other"}]}')
            with self.assertRaisesRegex(RuntimeError, "different model"):
                models.load(qwen.ID).reply([])
            launch.return_value.terminate.assert_called_once()
            connect.return_value.request.assert_called_once_with("GET", "/v1/models")
