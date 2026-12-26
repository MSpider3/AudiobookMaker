import unittest

from audiobook_factory.narration_continuity import dialogue_styles


class DialogueStylesTests(unittest.TestCase):
    def test_separate_attribution_remains_neutral(self):
        texts = ["He whispered,", "“Stay", "here.”"]
        self.assertEqual(dialogue_styles(texts, [False, False, True]), [None, "soft", "soft"])

    def test_split_tag_directs_only_the_quote(self):
        self.assertEqual(dialogue_styles(["“Run!”", "he yelled."], [False, True]), ["projected", None])

    def test_curly_quote_style_continues_across_chunks(self):
        texts = ["“Stay still.", "Be quiet,” she whispered."]
        paragraph_ends = [False, True]

        self.assertEqual(dialogue_styles(texts, paragraph_ends), ["soft", "soft"])

    def test_straight_quote_style_from_prefix_projects_across_chunks(self):
        texts = ['He shouted: "Run.', 'Get out!"']
        paragraph_ends = [False, True]

        self.assertEqual(dialogue_styles(texts, paragraph_ends), ["projected", "projected"])

    def test_attribution_does_not_project_across_paragraphs(self):
        texts = ["“Stay still,” she whispered.", '“Who is there?”']
        paragraph_ends = [True, True]

        self.assertEqual(dialogue_styles(texts, paragraph_ends), [None, None])

    def test_conflicting_quotes_in_one_chunk_have_no_single_style(self):
        texts = ['“Go!” he shouted. “Please,” she whispered.']
        paragraph_ends = [True]

        self.assertEqual(dialogue_styles(texts, paragraph_ends), [None])

    def test_unrelated_narration_has_no_dialogue_style(self):
        texts = ["The wind moved through the trees.", "She looked toward the door."]
        paragraph_ends = [False, True]

        self.assertEqual(dialogue_styles(texts, paragraph_ends), [None, None])

    def test_single_chunks_do_not_receive_projected_styles(self):
        texts = ["“Stay still,” she whispered.", 'He shouted: "Run!"']
        paragraph_ends = [True, True]

        self.assertEqual(dialogue_styles(texts, paragraph_ends), [None, None])


if __name__ == "__main__":
    unittest.main()
