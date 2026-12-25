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
from audiobook_factory.narration_memory import ChapterMemory
from audiobook_factory.narration_plan import plan_file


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


def _book(*texts: str, chapter: int = 1) -> list[dict[str, object]]:
    return [dict(_row(text), chapter=chapter, id=f"{chapter}:{index}") for index, text in enumerate(texts)]


def _reply(*styles: str | None, **extra: object) -> str:
    """Annotate the window's rows in order; None leaves a row out."""
    annotations = [{"index": index, "style": style} for index, style in enumerate(styles) if style]
    return json.dumps({"annotations": annotations, **extra})


def _sizes(model: FakeModel) -> list[int]:
    return [len(prompt["rows"]) for prompt in model.prompts]


class SceneWindowTests(unittest.TestCase):
    """Book rows are directed one scene window at a time."""

    def test_windows_stop_at_the_batch_size_and_at_scene_ends(self) -> None:
        rows = _book("One.", "Two.", "Three.", "Four.", "Five.") + _book("Six.", chapter=2)
        rows[2]["pause_after_ms"] = 2000
        model = FakeModel([_reply("soft", "tense"), _reply("angry"), _reply(None, "soft"), _reply("tense")])
        directed = list(direct_rows(rows, model, batch_size=2))
        self.assertEqual(_sizes(model), [2, 1, 2, 1])
        self.assertEqual([row["style"] for row in directed],
                         ["soft", "tense", "angry", "neutral", "soft", "tense"])
        self.assertEqual([row["text"] for row in model.prompts[1]["previous_rows"]], ["One.", "Two."])
        self.assertEqual(model.prompts[2]["previous_rows"], [])

    def test_locked_titles_breaks_and_cued_rows_are_read_only(self) -> None:
        rows = _book("Locked.", "Chapter II", "***", "Edited.", "Open.")
        rows[0]["locked"] = True
        rows[1]["role"] = "title"
        rows[2]["role"] = "break"
        rows[3]["style"] = "tense"
        model = FakeModel([_reply("angry", "angry", "angry", "angry", "soft")])
        directed = list(direct_rows(rows, model, batch_size=8))
        self.assertEqual([row["style"] for row in directed],
                         ["neutral", "neutral", "neutral", "tense", "soft"])
        self.assertEqual([row.get("read_only", False) for row in model.prompts[0]["rows"]],
                         [True, True, True, True, False])
        silent = FakeModel([])
        self.assertEqual(list(direct_rows(rows[:4], silent, batch_size=8)), rows[:4])
        self.assertEqual(silent.prompts, [])

    def test_an_unusable_reply_is_retried_as_two_halves(self) -> None:
        rows = _book("One.", "Two.", "Three.", "Four.")
        model = FakeModel([
            "not json", _reply("soft", "tense"), '{"summary":"no list"}', _reply("angry"), "broken",
        ])
        directed = list(direct_rows(rows, model, batch_size=4))
        self.assertEqual(_sizes(model), [4, 2, 2, 1, 1])
        self.assertEqual([row["style"] for row in directed], ["soft", "tense", "angry", "neutral"])
        self.assertEqual([row["text"] for row in model.prompts[2]["previous_rows"]], ["One.", "Two."])

    def test_a_model_exception_is_not_retried(self) -> None:
        rows = _book("One.", "Two.")
        model = FakeModel([RuntimeError("out of memory"), _reply("soft"), _reply("soft")])
        self.assertEqual(list(direct_rows(rows, model, batch_size=2)), rows)
        self.assertEqual(_sizes(model), [2])

    def test_scene_summaries_pass_forward_and_reset_each_chapter(self) -> None:
        rows = _book("One.", "Two.", "Three.", "***", "Four.") + _book("Five.", chapter=2)
        rows[2]["pause_after_ms"] = 2000
        rows[3]["role"] = "scene_break"
        model = FakeModel([
            _reply(summary="  Rosa\n\n waits.  "), _reply(summary=7), _reply(summary="x" * 300),
            _reply(),
        ])
        memory = ChapterMemory()
        list(direct_rows(rows, model, memory, batch_size=2))
        self.assertEqual(
            [(p.get("previous_scene"), p.get("scene_so_far")) for p in model.prompts],
            [(None, None), (None, "Rosa waits."), ("Rosa waits.", None), (None, None)],
        )
        self.assertNotIn("waits", json.dumps(memory.to_dict()))
        longer = FakeModel([_reply(summary="x" * 300), _reply()])
        list(direct_rows(_book("One.", "Two."), longer))
        self.assertEqual(longer.prompts[1]["scene_so_far"], "x" * 240)

    def test_rows_with_an_explicit_cue_are_read_only(self) -> None:
        rows = _book("“Get back!” she shouted.", "“Stay,” she whispered.", "Open.")
        rows[0]["style"], rows[1]["style"] = "projected", "soft"
        model = FakeModel([_reply("neutral", "neutral", "soft")])
        directed = list(direct_rows(rows, model, batch_size=8))
        self.assertEqual([row["style"] for row in directed], ["projected", "soft", "soft"])
        self.assertEqual([row.get("read_only", False) for row in model.prompts[0]["rows"]],
                         [True, True, False])

    def test_legacy_requests_never_ask_for_a_summary(self) -> None:
        requests = []

        class Recorder(FakeModel):
            def create_chat_completion(self, **request: object) -> dict[str, object]:
                requests.append(request)
                return super().create_chat_completion(**request)

        list(direct_rows([_row("One.")], Recorder([_reply()])))
        list(direct_rows(_book("One."), Recorder([_reply()])))
        legacy, book = (request["messages"][0]["content"] for request in requests)
        self.assertNotIn("summary", legacy)
        self.assertIn('"summary"', book)
        self.assertEqual(requests[0]["max_tokens"], 96)

    def test_a_lone_surrogate_never_reaches_a_later_prompt(self) -> None:
        model = FakeModel([_reply(summary="Rosa \ud800 waits."), _reply()])
        list(direct_rows(_book("One.", "Two."), model))
        self.assertEqual(model.prompts[1]["scene_so_far"], "Rosa waits.")

    def test_a_deeply_nested_reply_is_unusable_not_fatal(self) -> None:
        deep = "[" * 100_000
        for rows in (_book("One.", "Two."), [_row("One.")]):
            self.assertEqual(list(direct_rows(rows, FakeModel([deep] * 3), batch_size=2)), rows)

    def test_an_empty_reply_model_matches_the_rules_alone(self) -> None:
        scene = plan_file(Path(__file__).parents[1] / "examples" / "narration" / "scene.html")
        book = [dict(row, chapter=chapter) for chapter in (1, 2, 3) for row in scene]
        for rows in ([dict(row, chapter=1) for row in scene], book):
            rules_memory, model_memory = ChapterMemory(), ChapterMemory()
            rules = list(direct_rows(rows, None, rules_memory))
            self.assertEqual(list(direct_rows(rows, None, ChapterMemory(), batch_size=8)), rules)
            model = FakeModel([_reply()] * len(rows))
            self.assertEqual(list(direct_rows(rows, model, model_memory, batch_size=8)), rules)
            self.assertEqual(model_memory, rules_memory)
            self.assertLess(len(model.prompts), len(rows))

    def test_cli_uses_windows_resumes_and_prints_a_summary(self) -> None:
        rows = _book("One.", "Two.", "Three.", "Four.", "Five.")
        rows[2]["pause_after_ms"] = 2000
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            source = path / "source"
            source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            (path / "local.gguf").write_bytes(b"model")
            args = ["director", str(source), str(path / "out"), "--model", str(path / "local.gguf")]
            module = ModuleType("llama_cpp")

            def run(model: FakeModel, *extra: str) -> str:
                with patch.dict(sys.modules, {"llama_cpp": module}), \
                        patch.object(sys, "argv", [*args, *extra]), \
                        patch.object(module, "Llama", create=True, return_value=model), \
                        redirect_stderr(io.StringIO()) as errors:
                    main()
                return errors.getvalue()

            first = FakeModel(["bad", _reply("soft", summary="They meet."), KeyboardInterrupt()])
            with self.assertRaises(KeyboardInterrupt):
                run(first)
            self.assertEqual(_sizes(first), [3, 1, 2])
            rest = FakeModel([_reply("tense", "angry"), _reply("soft", "soft")])
            errors = run(rest)
            self.assertEqual(_sizes(rest), [2, 2])
            self.assertEqual(rest.prompts[0]["scene_so_far"], "They meet.")
            self.assertEqual(errors.count("\n"), 1)
            self.assertIn("1 of 4 requests", errors)
            directed = [json.loads(line) for line in (path / "out").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["style"] for row in directed], ["soft", "tense", "angry", "soft", "soft"])
            narrow = FakeModel([_reply()] * 5)
            run(narrow, "--window", "1")
            self.assertEqual(_sizes(narrow), [1] * 5)
            with self.assertRaises(SystemExit):
                run(FakeModel([]), "--window", "9")

    def test_resume_keeps_finished_replies_after_a_failed_window(self) -> None:
        rows = _book("One.", "Two.", "Three.", "Four.", "Five.", "Six.")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "source").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            (path / "local.gguf").write_bytes(b"model")
            module = ModuleType("llama_cpp")
            args = ["director", str(path / "source"), str(path / "out"), "--window", "2",
                    "--model", str(path / "local.gguf")]

            def run(model: FakeModel) -> None:
                with patch.dict(sys.modules, {"llama_cpp": module}), patch.object(sys, "argv", args), \
                        patch.object(module, "Llama", create=True, return_value=model), \
                        redirect_stderr(io.StringIO()):
                    main()

            with self.assertRaises(KeyboardInterrupt):
                run(FakeModel([RuntimeError("busy"), _reply("soft"), KeyboardInterrupt()]))
            rest = FakeModel([_reply(summary="They meet."), _reply()])
            run(rest)
            self.assertEqual([p["rows"][0]["text"] for p in rest.prompts], ["One.", "Five."])


class ExtraNotesTests(unittest.TestCase):
    """The optional notes are validated one field at a time."""

    def _direct(self, rows: list, *entries: dict, **options: object) -> tuple[list, FakeModel]:
        model = FakeModel([json.dumps({"annotations": list(entries)})])
        return list(direct_rows(rows, model, batch_size=8, extra_notes=True, **options)), model

    def test_bad_fields_are_dropped_one_by_one(self) -> None:
        rows = _book("Run to the red door.", "Oh no no, never.", "He kept it.", "Keep still.")
        for row in rows:
            del row["emphasis"]
        rows[2]["region"] = "letter"
        directed, _ = self._direct(
            rows,
            {"index": 0, "style": "loud", "stress": ["red", "Run to the"], "region": "poem", "x": 1},
            {"index": 1, "style": "tense", "stress": ["no", "never"], "region": "song", "takes": 3},
            {"index": 2, "stress": "kept it", "region": "poem"},
            {"index": 3, "style": "angry", "confidence": 0.2},
        )
        self.assertEqual([r["style"] for r in directed], ["neutral", "tense", "neutral", "neutral"])
        self.assertEqual(directed[0]["emphasis"], [[11, 14]])
        self.assertEqual(directed[1]["emphasis"], [[10, 15]])
        self.assertEqual([r.get("region") for r in directed], ["poem", None, "letter", None])
        self.assertEqual(directed[2]["emphasis"], [[3, 10]])
        self.assertFalse(any("takes" in r for r in directed))

    def test_takes_are_rare_and_can_be_switched_off(self) -> None:
        def run(**options: object) -> int:
            rows = _book(*(f"Line {number}." for number in range(100)))
            replies = json.dumps({"annotations": [{"index": i, "takes": 2} for i in range(8)]})
            model = FakeModel([replies] * 13)
            directed = direct_rows(rows, model, batch_size=8, extra_notes=True, **options)
            return sum(row.get("takes") == 2 for row in directed)

        self.assertEqual(run(), 2)
        self.assertEqual(run(takes=False), 0)

    def test_previous_styles_and_genre_reach_only_the_richer_prompt(self) -> None:
        rows = _book("\u201cGo,\u201d said Rosa.", "\u201cStay,\u201d said Rosa.")
        model = FakeModel([_reply("soft"), _reply()])
        list(direct_rows(rows, model, batch_size=1, extra_notes=True, genre="thriller"))
        self.assertEqual(model.prompts[1]["last_styles"], {"Rosa": "soft"})
        self.assertEqual(model.prompts[1]["genre"], "thriller")
        plain = FakeModel([_reply("soft"), _reply()])
        list(direct_rows(rows, plain, batch_size=1))
        self.assertFalse({"last_styles", "genre"} & plain.prompts[1].keys())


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
