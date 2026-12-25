"""The API accepts extracted cues with and without a region, and refuses unknown ones."""
import pytest

from api.worker import ConfigError, prepare_chapters


@pytest.mark.parametrize("cue", [["", [[0, 5]]], ["", [], "poem"]])
def test_valid_cues_are_kept(cue):
    chapter, = prepare_chapters([{"text": "After.", "narration_cues": {"After.": cue}}])
    assert chapter.narration_cues == {"After.": cue}


@pytest.mark.parametrize("cue", [["", [], "song"], ["", [], "poem", 1], ["", [[0, 99]]], [""]])
def test_invalid_cues_are_refused(cue):
    with pytest.raises(ConfigError):
        prepare_chapters([{"text": "After.", "narration_cues": {"After.": cue}}])
