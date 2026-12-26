"""The command-line flags and their help."""
from __future__ import annotations

import argparse
import re

from audiobook_factory.config import NARRATION_MODES, OUTPUT_PRESETS, QUALITY_PRESETS


_PREVIEW_DEFAULT_MINUTES: float = 4.0
_PREVIEW_MINUTES: tuple[float, float] = (1.0, 15.0)


def _parse_number_list(text: str) -> list[int]:
    """Parses ``"1-3,7,10-12"`` into ``[1, 2, 3, 7, 10, 11, 12]``."""
    numbers: list[int] = []
    for part in str(text).replace(" ", "").split(","):
        if not part:
            continue
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not match:
            raise argparse.ArgumentTypeError(
                f"invalid chapter list {text!r}: use numbers and ranges such as 3 or 1-5,8,12-14"
            )
        first = int(match.group(1))
        last = int(match.group(2) or first)
        if first < 1 or last < first:
            raise argparse.ArgumentTypeError(f"invalid chapter range {part!r}")
        numbers.extend(range(first, last + 1))
    if not numbers:
        raise argparse.ArgumentTypeError("the chapter list is empty")
    return sorted(set(numbers))


def _parse_preview_minutes(text: str) -> float:
    """The length of ``--preview-passages``."""
    low, high = _PREVIEW_MINUTES
    try:
        minutes = float(text)
    except ValueError:
        minutes = 0.0
    if not low <= minutes <= high:
        raise argparse.ArgumentTypeError(f"give a number of minutes between {low:g} and {high:g}, not {text!r}")
    return minutes


def _output_format_choices() -> list[str]:
    """Output formats the pipeline accepts."""
    from audiobook_factory.config import _VALID_OUTPUT_FORMATS
    return list(_VALID_OUTPUT_FORMATS)


def _build_parser(epilog: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cli.py",
        description="AudiobookMaker — headless audiobook generation from a progress JSON or a book file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilog,
    )

    src = p.add_argument_group("input")
    src.add_argument(
        "config_json",
        nargs="?",
        default=None,
        help="Path to generation_progress.json (exported by the Gradio UI or written by an "
             "earlier run). Omit it when using --book.",
    )
    src.add_argument(
        "--book",
        metavar="PATH",
        default=None,
        help="Generate straight from a book file (EPUB, PDF, TXT, DOCX, ODT) with no JSON: "
             "chapters are extracted, settings are the defaults plus the flags given here, and "
             "output goes to audiobook_output/<title> unless --output-dir is set. "
             "Given together with a JSON it means --book-path.",
    )
    src.add_argument(
        "--book-path",
        metavar="PATH",
        default=None,
        help="Book file to use with a JSON: needed when the JSON has no cached chapter text, "
             "and used to extract the cover image.",
    )
    src.add_argument(
        "--chapters",
        metavar="N-M[,…]",
        type=_parse_number_list,
        default=None,
        help="Only run these chapter numbers, e.g. 1-12 or 3,7,20-25. "
             "Replaces any chapter selection saved in the JSON.",
    )

    out = p.add_argument_group("output")
    out.add_argument(
        "--output-dir",
        metavar="DIR",
        default=None,
        help="Directory for the generated audio files and the progress file.",
    )
    out.add_argument(
        "--abs-library-dir",
        metavar="DIR",
        default=None,
        help="Also place the finished book in this Audiobookshelf library as Author/Series/Title "
             "(never taken from the JSON).",
    )
    out.add_argument(
        "--output-format",
        choices=_output_format_choices(),
        default=None,
        help="Output audio format.",
    )
    out.add_argument(
        "--single-file",
        action="store_true",
        default=False,
        help="Combine all chapters into one file with chapter markers.",
    )
    out.add_argument("--book-credits", action="store_true", default=False,
                     help="Speak opening and closing credits (title, author, narrator) as extra chapters.")
    out.add_argument("--retail-check", action="store_true", default=False,
                     help="Write an ACX-style retail check report next to the book (never blocks).")
    out.add_argument("--review-report", action="store_true", default=False,
                     help="Write '<Book> - review.html': failures, places to listen to and final file levels.")
    out.add_argument("--bitrate", type=int, default=None, metavar="KBPS",
                     help="Encoder bitrate in kbps (lossy formats).")
    out.add_argument("--sample-rate", type=int, default=None, metavar="HZ",
                     help="Output sample rate in Hz.")
    out.add_argument("--channels", type=int, choices=[1, 2], default=None,
                     help="1 = mono, 2 = stereo.")
    out.add_argument(
        "--cover-image",
        metavar="PATH",
        default=None,
        help="Cover image file (PNG, JPG, WEBP). Without it the cover saved in the JSON, a "
             "cover.* file next to the output / JSON / book, or the book's own cover is used.",
    )

    eng = p.add_argument_group("engine")
    eng.add_argument(
        "--provider",
        metavar="NAME",
        default=None,
        help="TTS engine (see --list-providers). Switching engine drops the model name and "
             "engine options saved in the JSON.",
    )
    eng.add_argument(
        "--tts-model-name",
        metavar="MODEL",
        default=None,
        help="Model variant of the engine (e.g. Qwen/Qwen3-TTS-12Hz-1.7B-Base).",
    )
    eng.add_argument(
        "--tts-option",
        metavar="KEY=VALUE",
        action="append",
        default=None,
        help="Engine-specific option; repeatable. Keys, types and defaults are listed by "
             "--list-providers. The value is converted to the option's declared type.",
    )
    eng.add_argument("--language", metavar="NAME", default=None,
                     help="Language of the text, e.g. English.")
    eng.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    eng.add_argument("--top-p", type=float, default=None, help="Nucleus sampling threshold.")
    eng.add_argument("--seed", type=int, default=None, help="Random seed (-1 = random).")
    eng.add_argument(
        "--device",
        default=None,
        choices=["cuda", "cpu"],
        help="Compute device.",
    )
    eng.add_argument("--gpu-count", type=int, default=None, metavar="N",
                     help="Number of GPUs to use (0 = all detected).")
    eng.add_argument("--batch-size", type=int, default=None, metavar="N",
                     help="Text chunks per forward pass (0 = size from free VRAM).")
    eng.add_argument("--parallel-mode", choices=["chunks", "chapters", "auto"], default=None,
                     help="How several GPUs are used: chunks = all GPUs share one chapter, "
                          "chapters = one chapter per GPU, auto = short chapters one per GPU, long ones shared. Default: the pipeline's own (AudiobookConfig.parallel_mode).")
    eng.add_argument(
        "--quantization",
        choices=["none", "int8"],
        default=None,
        help="Model quantization mode. int8 reduces VRAM by ~50%% via bitsandbytes (disables torch.compile).",
    )

    voice = p.add_argument_group("voice")
    voice.add_argument(
        "--voice-file",
        metavar="PATH",
        default=None,
        help="Narrator reference clip to clone.",
    )
    transcript = voice.add_mutually_exclusive_group()
    transcript.add_argument("--voice-transcript", metavar="TEXT", default=None,
                            help="What is said in the reference clip (the words themselves; "
                                 "a path to a text file is read as --voice-transcript-file).")
    transcript.add_argument("--voice-transcript-file", metavar="PATH", default=None,
                            help="Text file holding the reference clip's transcript.")
    voice.add_argument("--voice-preset", metavar="PATH", default=None,
                       help="Saved voice preset file of the engine; used instead of --voice-file.")
    voice.add_argument("--voice-palette", metavar="DIR", default=None,
                       help="Folder of one narrator's recordings (neutral.wav, optional soft/tense/angry/projected) "
                            "with transcripts; an empty value clears a saved one.")

    nar = p.add_argument_group("narration")
    script = nar.add_mutually_exclusive_group()
    script.add_argument("--export-narration-script", metavar="PATH",
                        help="Export a new editable JSONL script for the selected chapters and exit.")
    script.add_argument("--narration-script", metavar="PATH",
                        help="Use a reviewed JSONL script for generation or --dry-run validation.")
    script.add_argument("--no-narration-script", action="store_true",
                        help="Clear the script saved in the progress JSON.")
    nar.add_argument("--director-model", metavar="PATH.gguf",
                     help="A small local AI model reads the chosen chapters first and notes how each line "
                          "should sound. Its notes are saved as director_script.jsonl in the output folder, "
                          "which you can edit. Needs llama-cpp-python; slow on a CPU. English books only.")
    nar.add_argument("--genre", metavar="TEXT", default="",
                     help="Kind of book for the director, such as thriller, romance or nonfiction.")
    nar.add_argument("--contextual-pronunciation", action=argparse.BooleanOptionalAction,
                     help="Apply conservative English pronunciation rules to speech only.")
    nar.add_argument("--extended-pronunciation", action=argparse.BooleanOptionalAction,
                     help="With --contextual-pronunciation: also say clear cases of tear, bow, live, close, "
                          "minute, wound, row, sow, dove, bass, desert and refuse the right way.")
    nar.add_argument("--no-series-dictionary", action="store_true", default=False,
                     help="Do not use the '<series name>.dictionary.json' file found next to the book or in "
                          "the folder that holds your book folders (normally audiobook_output).")
    nar.add_argument("--narration-dictionary", metavar="PATH", action="append",
                     help="JSON list of approved pronunciations, replacing the saved one. Repeat it to "
                          "combine a series dictionary with a book's own.")
    nar.add_argument("--speed", type=float, default=None, help="Speaking speed (1.0 = normal).")
    nar.add_argument("--pause", type=float, default=None, metavar="SEC",
                     help="Pause between sentences, in seconds.")
    nar.add_argument("--para-pause", type=float, default=None, metavar="SEC",
                     help="Pause between paragraphs, in seconds.")
    nar.add_argument("--max-len", type=int, default=None, metavar="CHARS",
                     help="Maximum characters per TTS chunk.")
    nar.add_argument("--no-pack-sentences", action="store_true", default=False,
                     help="Synthesize sentence by sentence instead of packing a paragraph's "
                          "sentences into one call.")
    nar.add_argument("--no-normalize-text", action="store_true", default=False,
                     help="Do not rewrite numerals, currency, dates and abbreviations into speakable form.")
    nar.add_argument("--verify", choices=["off", "duration", "asr", "difficult"], default=None,
                     help="Check every chunk and re-synthesize failures: by duration/silence "
                          "(free), by transcribing it with Whisper (asr), or with Whisper only for "
                          "risky chunks (difficult: much cheaper than asr).")
    nar.add_argument("--verify-voice", action="store_true", default=False,
                     help="Also re-synthesize chunks whose voice drifts from the narrator clip "
                          "(speaker-embedding similarity; off by default).")
    nar.add_argument("--min-voice-similarity", type=float, default=None,
                     help="Cosine floor for --verify-voice (default 0.5, provisional).")

    nar.add_argument("--footnotes", choices=["skip", "inline", "end"], default=None,
                     help="EPUB footnotes: skip them (default), read each after its sentence, "
                          "or read them under 'Notes.' at the end of the chapter.")
    nar.add_argument("--no-pdf-cleanup", action="store_true", default=False,
                     help="Keep PDF page numbers, running headers and line-end hyphenation as extracted.")
    nar.add_argument("--ocr", action="store_true", default=False,
                     help="Also read text inside pictures and scanned pages of a book (EPUB, PDF). "
                          "Needs EasyOCR; slow, so off by default.")

    nar.add_argument("--preset", choices=list(QUALITY_PRESETS), default=None,
                     help="Quality preset; your own flags win over it. "
                          + "; ".join(f"{n}: {d['description']}" for n, d in QUALITY_PRESETS.items()))
    nar.add_argument("--narration-mode", choices=list(NARRATION_MODES), default=None,
                     help="Reading style; your own flags win over it. "
                          + "; ".join(f"{n}: {d['description']}" for n, d in NARRATION_MODES.items()))
    nar.add_argument("--narration-pacing", action=argparse.BooleanOptionalAction,
                     help="Pauses that follow the text: paragraphs, scene breaks and dialogue.")
    nar.add_argument("--emotional-continuity", action=argparse.BooleanOptionalAction,
                     help="Carry a speaker's mood over their next lines.")
    nar.add_argument("--audio-repair", action=argparse.BooleanOptionalAction,
                     help="Fix clicks, shorten overlong silences and even out sudden loudness changes.")
    nar.add_argument("--room-tone", choices=["off", "auto"], default=None,
                     help="auto: fill pauses with the recording's own quiet background instead of dead silence.")
    nar.add_argument("--voice-polish", choices=["off", "light"], default=None,
                     help="light: remove low rumble, soften harsh s-sounds and gently even out the voice.")
    nar.add_argument("--output-preset", choices=list(OUTPUT_PRESETS), default=None,
                     help="Output format preset; your own flags win over it. "
                          + "; ".join(f"{n}: {d['description']}" for n, d in OUTPUT_PRESETS.items()))

    run = p.add_argument_group("run control")
    run.add_argument(
        "--redo",
        metavar="N[,N…]",
        type=_parse_number_list,
        default=None,
        help="Regenerate these chapter numbers even if they are complete, e.g. 3 or 3,7-9.",
    )
    run.add_argument(
        "--redo-flagged",
        action="store_true",
        default=False,
        help="Re-synthesize only the chunks that failed verification (see --dry-run) and rebuild "
             "their chapters from the cached chunks.",
    )
    run.add_argument(
        "--force-reprocess",
        action="store_true",
        default=False,
        help="Re-generate all chapters, ignoring any saved progress.",
    )
    run.add_argument(
        "--no-resume-chunks",
        action="store_true",
        default=False,
        help="Disable chunk-level resume. Re-synthesize all chunks from scratch even if partial progress exists.",
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print the resolved configuration, the engine and its licence, the chapter list "
             "with character counts and an estimate of the audio length, then exit. Loads no model.",
    )
    run.add_argument(
        "--local",
        action="store_true",
        default=False,
        help="Run in this process even when the API server is up.",
    )

    run.add_argument(
        "--preview-passages",
        metavar="MINUTES",
        nargs="?",
        type=_parse_preview_minutes,
        const=_PREVIEW_DEFAULT_MINUTES,
        default=None,
        help="Speak only a short, varied sample of the book (1-15 minutes, default 4) with your settings, "
             "into <output>/preview/. The book's own files are not touched.",
    )

    util = p.add_argument_group("utilities")
    util.add_argument(
        "--list-providers",
        action="store_true",
        default=False,
        help="List the TTS engines with licence, default model, VRAM, options and install command, then exit.",
    )
    util.add_argument(
        "--embed-cover-only",
        action="store_true",
        default=False,
        help="Embed the cover image into the audio files already in the output directory, without running TTS.",
    )
    util.add_argument(
        "--update-tags-only",
        action="store_true",
        default=False,
        help="Rewrite the tags and cover of this book's finished audio files, without TTS or re-encoding.",
    )
    util.add_argument(
        "--clear-voice-cache",
        action="store_true",
        default=False,
        help="Clear all cached voice preprocessing files and exit.",
    )
    return p
