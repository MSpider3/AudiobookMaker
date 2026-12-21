"""Prepare a neutral comparison, optionally render both versions and blind them."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .narration_quality import make_blind_pair
from .narration_render import read_script


def prepare(source: Path, folder: Path, script: Path | None = None) -> None:
    """Freeze matching scripts with identical pauses, pronunciation and source text."""
    rows = read_script(source, script)
    folder.mkdir(parents=True, exist_ok=False)
    for name in ("directed", "neutral"):
        with (folder / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                if name == "neutral":
                    row = dict(row, style="neutral")
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    """Use a new directory for every trial and isolate provider state per render."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--script", type=Path)
    parser.add_argument("--palette", type=Path)
    parser.add_argument("--speak", action="store_true", help="load TTS and produce the blind test")
    args = parser.parse_args()
    prepare(args.source, args.folder, args.script)
    timings = {}
    for name in ("neutral", "directed"):
        wav = args.folder / f"{name}.wav"
        command = [sys.executable, "-m", "audiobook_factory.narration_render",
                   str(args.source), str(args.settings), str(wav),
                   "--script", str(args.folder / f"{name}.jsonl")]
        if args.palette:
            command.extend(["--palette", str(args.palette)])
        if not args.speak:
            command.append("--check")
        start = time.perf_counter()
        subprocess.run(command, check=True)
        if args.speak:
            import soundfile
            elapsed = time.perf_counter() - start
            duration = soundfile.info(str(wav)).duration
            timings[name] = {"seconds": elapsed, "audio_seconds": duration,
                             "real_time_factor": elapsed / duration}
    if args.speak:
        (args.folder / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
        make_blind_pair(args.folder / "neutral.wav", args.folder / "directed.wav",
                        args.folder / "listen", args.folder / "key.json")


if __name__ == "__main__":
    main()
