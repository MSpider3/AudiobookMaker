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


def test_cue_of_a_paragraph_that_opens_with_a_dash():
    cue = ["", [], "", ["— And so it goes.", [[0, 15]]]]
    chapter, = prepare_chapters([{"text": "And so it goes.", "narration_cues": {"And so it goes.": cue}}])
    assert chapter.narration_cues == {"And so it goes.": cue}
    for bad in (["", [], "song", cue[3]], ["", [], "", "x"], ["", [], "", ["x", [[0, 99]]]], [*cue, 1]):
        with pytest.raises(ConfigError):
            prepare_chapters([{"text": "And so it goes.", "narration_cues": {"And so it goes.": bad}}])
