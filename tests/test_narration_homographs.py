"""The extra two-way words: when the context is clear, and when the text is left alone."""
from __future__ import annotations

import re
import unittest

from audiobook_factory.narration_pronunciation import RESPELLINGS, resolve_pronunciation

# word: (expected respellings, sentences that change, sentences that stay)
_TABLE = {
    "tear": ("tier|tare", """\
A tear rolled down her cheek.
A single tear ran along his nose.
One tear slid to her chin.
She shed a tear for the old house.
He wiped away a tear.
Mira brushed away a single tear.
There was a tear in her eye.
Do not tear the paper.
I will tear it apart.
He tried to tear the letter.
The wind will tear down the fence.
The coat showed wear and tear.""", """\
The guards fired tear gas.
A tear in his shirt let the cold in.
She saw the tear on the map.
Tears filled the room with silence.
They shed a tear gas canister.
The tear was long and ragged.
He mended the tear with blue thread.
Her tear ducts were dry.
Tear-stained letters lay there.
Look at this tear.
She would tear up at weddings.
Don't tear up on me now.
The tearing sound stopped."""),
    "bow": ("bough", """\
Go on, take a bow!
The singer took a bow.
He refused to bow to the king.
You must bow before the throne.
She would bow low.
They will bow deeply.
We should bow politely.
I will not bow down.
Please ask him to bow his head.
He stood at the bow of the ship.
Spray broke over the bow of the boat.""", """\
He drew his bow and waited.
She tied a red bow in her hair.
He took a bow and arrows from the wall.
Robin took a bow from the rack.
He took a bow tie from the drawer.
He took a bow, nocked an arrow and let fly.
He took a bow window seat.
The violin bow snapped.
A bow tie would look fine.
Her bow to the king was stiff.
The bow was made of yew.
They sat in the bow.
The bow of his legs was odd.
He carried the bow before the lord."""),
    "live": ("lyve", """\
They played a live music set.
It was a live broadcast.
Never touch a live wire.
The soldiers used live ammunition.
He spoke to a live audience.
It happened on live television.
The man held a live grenade.
We want some live coverage.
It was a night of live performance.
He fished with live bait.""", """\
I live near the river.
They live in the city.
We live for music.
Long live the queen.
You only live once.
He wanted to live quietly.
Where do you live now?
Live and let live.
Music is what they live on.
She could not live with the noise.
Some live where wire fences end."""),
    "close": ("cloze", """\
Please close the door.
Remember to close the window.
I will close my book now.
You should close your eyes.
He could close the gate.
Let me close the curtains.
We must close the shop early.
Don't close that drawer.
Did not close his mouth.
She would close the lid.""", """\
We were close to the door.
They are close friends.
It was a close call.
Come close and listen.
The storm was close.
He sat close by the window.
At the close of the day he left.
That was too close for comfort.
She kept the letter close to her heart.
The house stood close to the gate."""),
    "minute": ("mynewt", """\
He noted every minute detail.
They argued in minute detail.
The minute details mattered.
A minute trace of poison remained.
It was such minute quantities.
The minute particles drifted.
Every minute crack was filled.
The minute fragments glittered.
A minute amount was enough.
She studied the minute traces.""", """\
Wait a minute.
It took one minute.
Every minute counts.
In a minute we leave.
The minute hand moved.
She paused for a minute.
The last minute rush began.
Give me a minute to think.
The minute he arrived, it rained.
He was a minute late."""),
    "wound": ("wownd", """\
He had wound the clock.
She has wound the rope tight.
They had wound around the tower.
He wound around the chair.
She wound up the toy.
I wound the watch before bed.
The path wound through the hills.
The road wound upward.
The river wound past the mill.
We have wound up the meeting.""", """\
The wound was deep.
He cleaned the wound.
A knife can wound badly.
She did not mean to wound him.
His old wound ached.
They tried to wound the beast.
The wound on the road rider bled.
It was a flesh wound.
Words wound more than blades.
He had a wound around his wrist."""),
    "row": ("raow", """\
It was a terrible row.
They had a blazing row.
A furious row broke out.
That was a flaming row.
There was an almighty row.
It became an awful row.
A bitter row followed.
I had a row with my brother.
We were having a row with Dad.
You have a row with everyone.""", """\
They sat in the front row.
Plant them in a row.
He began to row the boat.
We row at dawn.
The third row was empty.
A row of houses stood there.
She won four games in a row.
Count every row of stitches.
They had a row of pegs.
They passed an awful row of tombstones.
There was a terrible row of rotten teeth.
We have a row about halfway back.
Row harder, he shouted."""),
    "sow": ("saow", """\
The sow and her piglets slept.
A sow and its litter lay there.
The sow and the piglets ran.
He fed the old sow.
A fat sow blocked the gate.
The pregnant sow grunted.
They sold a nursing sow.
You cannot make silk from a sow's ear.
An old sow wandered in.
The fat sow rolled over.""", """\
We sow in spring.
They sow and reap.
He will sow the field.
Sow the seeds thinly.
As you sow, so shall you reap.
The old farmers sow barley.
To grow old, sow wisely.
Do not sow discord.
The old sow seeds every year.
She began to sow wheat."""),
    "dove": ("dohve", """\
He dove into the lake.
She dove under the table.
They dove behind the wall.
I dove for cover.
We dove off the pier.
It dove through the hoop.
He dove headfirst.
He dove for the ball.
The men dove for cover.
She dove headfirst down the slope.""", """\
A white dove sat on the roof.
The dove flew into the barn.
She held the dove in her hands.
The dove cooed softly.
He drew a dove behind the altar.
A dove is a sign of peace.
The hawk chased the dove through the trees.
They released one dove.
My dove, he called her.
The grey dove nested under the eaves."""),
    "bass": ("bas", """\
We ate sea bass.
A striped bass leapt.
He hooked a largemouth bass.
The smallmouth bass hid.
They love freshwater bass.
She caught a bass.
You can catch bass here.
We went fishing for bass.
He served grilled bass.
They had fried bass for supper.""", """\
He plays the bass.
The bass guitar thumped.
She caught the bass line.
His bass voice carried.
Turn up the bass.
A bass drum boomed.
The bass player left.
I like bass in a song.
He sang bass in the choir.
The sea, bass notes and all, roared."""),
    "desert": ("dessert|desserts", """\
I will not desert you.
He swore never to desert them.
She would not desert her post.
They could not desert the army.
Do not desert us.
He might desert his post.
I won't desert her.
You don't desert me now.
He planned to desert the army.
They got their just deserts.""", """\
The desert was hot.
They crossed the desert at night.
A desert wind rose.
He chose to desert.
The desert island was small.
We will desert at dawn.
She loved the desert.
They rode into the desert with him.
It was a cultural desert.
The soldiers who desert are shot."""),
    "refuse": ("reffuse", """\
The refuse collection was late.
We called the refuse collectors.
The kitchen refuse bin was full.
A garden refuse heap smoked.
He went to the refuse dump.
The household refuse sacks split.
She sorted the refuse bags.
They drove to the refuse tip.
A pile of refuse blocked the lane.
There were heaps of refuse.""", """\
I refuse to go.
They refuse the offer.
Do you refuse?
She will refuse him.
We refuse to pay the collectors.
He could not refuse such a gift.
The refuse of others never stopped her.
Few refuse a warm meal.
If you refuse, we leave.
The kitchen staff refuse to work."""),
}
_STRESS_ONLY = {
    "object": """\
I object to that.
They will object.
The object was small.
A strange object fell.
Do you object?
He did not object.
The object of the game is simple.
We must object.
She found an object.
Nobody could object.""",
    "present": """\
I will present the prize.
He gave her a present.
All were present.
At present we wait.
They present a problem.
To present a case takes skill.
The present moment matters.
She wrapped the present.
Let me present my friend.
The king was present.""",
    "record": """\
Please record the song.
He broke the record.
They record every word.
An old record played.
We will record it.
Keep a record.
To record a voice is easy.
The record shows nothing.
She can record tonight.
It was a record year.""",
    "content": """\
He was content to wait.
The content was dull.
She felt content.
Check the content.
They are content with little.
A content child slept.
The content of the box spilled.
I am quite content.
It did not content him.
Water content was high.""",
}


def _say(text: str) -> str:
    return resolve_pronunciation(text, "English", [], extended=True)


class HomographTests(unittest.TestCase):
    def test_clear_context_is_respelled_and_reversible(self):
        for word, (renderings, positive, _) in _TABLE.items():
            lines = positive.splitlines()
            self.assertGreaterEqual(len(lines), 10, word)
            for line in lines:
                spoken = _say(line)
                self.assertTrue(re.search(rf"\b(?:{renderings})\b", spoken, re.IGNORECASE), (line, spoken))
                back = re.sub(r"[A-Za-z]+", lambda m: RESPELLINGS.get(m[0].lower(), m[0]), spoken)
                self.assertEqual(back.lower(), line.lower())

    def test_anything_else_is_left_alone(self):
        for word, (_, _, negative) in _TABLE.items():
            self.assertGreaterEqual(len(negative.splitlines()), 10, word)
            for line in negative.splitlines():
                self.assertEqual(_say(line), line)
        for lines in _STRESS_ONLY.values():
            for line in lines.splitlines():
                self.assertEqual(_say(line), line)

    def test_off_by_default(self):
        for _, positive, _ in _TABLE.values():
            for line in positive.splitlines():
                self.assertEqual(resolve_pronunciation(line, "English", []), line)


if __name__ == "__main__":
    unittest.main()
