"""Exercise IndexTTS request construction without loading models or audio."""
from unittest import TestCase
from unittest.mock import Mock

from audiobook_factory.config import AudiobookConfig
from audiobook_factory.tts_providers.indextts_provider import IndexTTSProvider


class IndexDirectionTests(TestCase):
    def provider(self, **options):
        return IndexTTSProvider(AudiobookConfig(tts_options=options), device="cpu")

    def test_directed_keeps_voice_and_text_and_resets_between_calls(self):
        provider = self.provider(emotion_mode="directed", emo_alpha=0.42)
        text = '“Keep still,” she whispered.'
        request = provider._build_infer_kwargs(text, "voice.wav")
        self.assertEqual(request["spk_audio_prompt"], "voice.wav")
        self.assertEqual(request["text"], text)
        self.assertEqual(request["emo_vector"][-1], 0.35)
        self.assertEqual(request["emo_alpha"], 0.42)
        self.assertNotIn("use_emo_text", request)
        neutral = "The house was silent."
        self.assertEqual(provider._build_infer_kwargs(neutral, "voice.wav"),
                         self.provider(emotion_mode="speaker")._build_infer_kwargs(neutral, "voice.wav"))

    def test_native_normalizer_and_non_english_fallback(self):
        provider = self.provider(emotion_mode="directed")
        provider._model = Mock(spec=["normalize_emo_vec"])
        provider._model.normalize_emo_vec.return_value = [0.1] * 8
        text = '“Stop!” he shouted.'
        request = provider._build_infer_kwargs(text, "voice.wav")
        self.assertEqual(request["emo_vector"], [0.1] * 8)
        self.assertTrue(provider._model.normalize_emo_vec.call_args.kwargs["apply_bias"])
        provider.config.language = "Chinese"
        self.assertNotIn("emo_vector", provider._build_infer_kwargs(text, "voice.wav"))

    def test_existing_modes_unchanged(self):
        text = '“Stop!” he shouted.'
        self.assertNotIn("emo_vector", self.provider()._build_infer_kwargs(text, "a.wav"))
        script = self.provider(emotion_mode="script")._build_infer_kwargs(text, "a.wav")
        self.assertTrue(script["use_emo_text"])
        vector = [0.1] * 8
        explicit = self.provider(emotion_mode="vector", emo_vector=",".join(map(str, vector)))
        self.assertEqual(explicit._build_infer_kwargs(text, "a.wav")["emo_vector"], vector)
