"""Exercise the CPU director with an in-process stand-in for llama_cpp."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from collections.abc import Iterable
from contextlib import redirect_stderr
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from audiobook_factory.narration_director import direct_rows, main


class FakeModel:
    """Capture prompts and return scripted completion content."""

    def __init__(self, responses: Iterable[str | BaseException]) -> None:
        self.responses = iter(responses)
        self.prompts: list[dict[str, object]] = []
        self.closed = False

    def create_chat_completion(
        self, *, messages: list[dict[str, str]], **options: object,
    ) -> dict[str, object]:
        """Record a prompt and return the next fake completion."""
        self.prompts.append(json.loads(messages[-1]["content"]))
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return {"choices": [{"message": {"content": response}}]}

    def close(self) -> None:
        """Record model release."""
        self.closed = True


def _row(text: str, role: str = "dialogue") -> dict[str, object]:
    return {
        "id": "repeatable-chapter-id", "text": text, "role": role,
        "style": "neutral", "pause_after_ms": 245, "emphasis": [[0, 1]],
    }


class NarrationDirectorTests(unittest.TestCase):
    """Check annotation validation, chapter memory and model lifetime."""

    def test_preserves_source_and_updates_memory_without_future_text(self) -> None:
        """Only the present row and previously learned preferences go to the model."""
        rows = [_row("“Go,” Rosa whispered."), _row("“Wait,” said Rosa.")]
        model = FakeModel([
            '{"annotations":[{"index":0,"style":"soft","speaker":"Rosa"}]}',
            '{"annotations":[{"index":0,"style":"tense","speaker":"rosa"}]}',
        ])
        memory: dict[str, str] = {}
        directed = list(direct_rows(rows, model, memory))
        self.assertEqual(directed, [
            dict(rows[0], style="soft", speaker="Rosa"),
            dict(rows[1], style="tense", speaker="Rosa"),
        ])
        self.assertEqual(memory, {"Rosa": "tense"})
        self.assertNotIn("Wait", json.dumps(model.prompts[0]))
        self.assertEqual(model.prompts[1]["speaker_preferences"], {"Rosa": "soft"})
        self.assertEqual(rows[0]["style"], "neutral")

    def test_rejects_invalid_annotations_in_each_batch(self) -> None:
        """Malformed responses preserve existing rows while valid peers may apply."""
        rows = [_row(str(index)) for index in range(9)]
        model = FakeModel([
            '{"annotations":[{"index":0,"style":"soft","text":"rewrite"},'
            '{"index":1,"style":"projected"},{"index":1,"style":"soft"},'
            '{"index":2,"style":"sleepy"},{"index":3,"style":"soft","speaker":""},'
            '{"index":4,"style":"tense","speaker":"Rosa"}]}',
            "malformed",
            RuntimeError("unavailable"),
        ])
        directed = list(direct_rows(rows, model, batch_size=4))
        self.assertEqual(directed, rows)
        self.assertEqual([len(prompt["rows"]) for prompt in model.prompts], [4, 4, 1])

    def test_invalid_entries_leave_valid_sibling_annotation(self) -> None:
        """A valid separate index in a batch still receives a cue."""
        rows = [_row("Night."), _row("Day.", "narration"), _row("Chapter II", "title")]
        model = FakeModel([
            '{"annotations":[{"index":0,"style":null},'
            '{"index":1,"style":"soft","speaker":"Rosa"},{"index":2,"style":"tense"}]}',
        ])
        self.assertEqual(list(direct_rows(rows, model, batch_size=3)), [
            rows[0], dict(rows[1], style="soft"), rows[2],
        ])

    def test_cli_persists_preferences_and_closes_models(self) -> None:
        """A fresh CLI instance gets speaker preferences from the previous chapter."""
        first = FakeModel(['{"annotations":[{"index":0,"style":"soft","speaker":"Rosa"}]}'])
        second = FakeModel(['{"annotations":[]}'])
        module = ModuleType("llama_cpp")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            source, output, memory = (path / name for name in ("source", "out", "memory"))
            (path / "local.gguf").write_bytes(b"model")
            with patch.dict(sys.modules, {"llama_cpp": module}):
                for model, row in [(first, _row("“Go,” said Rosa.")), (second, _row("Chapter II", "title"))]:
                    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
                    args = ["director", str(source), str(output), "--model", str(path / "local.gguf"),
                            "--memory", str(memory)]
                    with patch.object(module, "Llama", create=True, return_value=model) as factory:
                        with patch.object(sys, "argv", args):
                            main()
                    self.assertEqual(factory.call_args.kwargs["n_gpu_layers"], 0)
                    self.assertTrue(model.closed)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), row)
            self.assertEqual(json.loads(memory.read_text(encoding="utf-8")), {"Rosa": "soft"})
        self.assertEqual(second.prompts[0]["speaker_preferences"], {"Rosa": "soft"})

    def _direct(self, path: Path, model: FakeModel) -> str:
        """Run the command on *path* and return what it printed to stderr."""
        module = ModuleType("llama_cpp")
        args = ["director", str(path / "source"), str(path / "out"), "--model", str(path / "local.gguf")]
        with patch.dict(sys.modules, {"llama_cpp": module}), patch.object(sys, "argv", args), \
                patch.object(module, "Llama", create=True, return_value=model), \
                redirect_stderr(io.StringIO()) as errors:
            main()
        return errors.getvalue()

    def test_interrupted_run_keeps_finished_replies(self) -> None:
        """A rerun asks only for the rows that were not directed yet."""
        soft, tense = ('{"annotations":[{"index":0,"style":"%s"}]}' % style for style in ("soft", "tense"))
        rows = [_row("“One,” she said."), _row("“Two,” she said."), _row("“Three,” she said.")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "source").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            (path / "local.gguf").write_bytes(b"model")
            with self.assertRaises(KeyboardInterrupt):
                self._direct(path, FakeModel([soft, KeyboardInterrupt()]))
            self.assertFalse((path / "out").exists())
            with (path / "out.partial").open("a", encoding="utf-8") as journal:
                journal.write('\n["torn')
            with self.assertRaises(KeyboardInterrupt):
                self._direct(path, FakeModel([tense, KeyboardInterrupt()]))
            last = FakeModel([soft])
            self._direct(path, last)
            self.assertEqual(len(last.prompts), 1)
            directed = [json.loads(line) for line in (path / "out").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["style"] for row in directed], ["soft", "tense", "soft"])
            self.assertFalse((path / "out.partial").exists())

    def test_another_model_does_not_reuse_replies_and_failures_are_reported(self) -> None:
        """Saved replies belong to one model, and failed replies are not silent."""
        reply = '{"annotations":[{"index":0,"style":"soft"}]}'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            rows = [_row("“One,” she said."), _row("“Two,” she said.")]
            (path / "source").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            (path / "local.gguf").write_bytes(b"model")
            with self.assertRaises(KeyboardInterrupt):
                self._direct(path, FakeModel([reply, KeyboardInterrupt()]))
            (path / "local.gguf").write_bytes(b"another model")
            other = FakeModel([reply, ValueError("context too long")])
            errors = self._direct(path, other)
            self.assertEqual(len(other.prompts), 2)
            self.assertIn("1 of 2", errors)


if __name__ == "__main__":
    unittest.main()
