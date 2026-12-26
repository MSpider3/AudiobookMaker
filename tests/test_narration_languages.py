"""Dialogue and delivery cues in Spanish, French, German, Italian and Portuguese books.

Each table row is ``(paragraph, style)``. ``D`` rows are speech without a style of its own
and ``N`` rows are not speech at all.
"""
import unicodedata
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from audiobook_factory.chapter_text import _directed_styles, _plan_chapter_chunks
from audiobook_factory.config import AudiobookConfig
from audiobook_factory.narration_book import book_rows, validate_book
from audiobook_factory.narration_continuity import chunk_styles
from audiobook_factory.narration_delivery import (
    _can_direct, delivery_scope, direction, line_control, mode_tts_options, takes_style, uses_tags,
)
from audiobook_factory.narration_plan import plan
from audiobook_factory.narration_rules import classify
from audiobook_factory.text_extractor import ExtractedChapter
from audiobook_factory.tts_providers.indextts_provider import IndexTTSProvider

D = ("dialogue", "neutral")
N = ("narration", "neutral")

ES_STYLED = [
    ("—¡Fuera! —gritó Ana.", "projected"), ("—Ven —susurró—, no hagas ruido.", "soft"),
    ("—No puedo más —murmuró él.", "soft"), ("—Ya lo sé —musitó la anciana.", "soft"),
    ("—Por favor, no me dejes —suplicó el niño.", "tense"), ("—Yo… yo no fui —balbuceó.", "tense"),
    ("—Es que… —tartamudeó Luis.", "tense"), ("—Quítate de en medio —gruñó el guardia.", "angry"),
    ("—¿Y a ti qué te importa? —espetó Marta.", "angry"), ("—¡Basta! —bramó el capitán.", "angry"),
    ("—¡Socorro! —chilló la niña.", "projected"), ("—¡Traidores! —vociferó el rey.", "projected"),
    ("—Vete —le susurró al oído.", "soft"), ("—No te muevas —dijo Ana en voz baja.", "soft"),
    ("—Ten cuidado —dijo nerviosa.", "tense"), ("—Largo de aquí —dijo él con rabia.", "angry"),
    ("—Estoy harto —respondió furioso.", "angry"), ("—¡Aquí estamos! —dijeron a gritos.", "projected"),
    ("—Duerme —dice suavemente.", "soft"), ("—¡Corre! —grita Pedro.", "projected"),
    ("—Lo siento —susurraba ella.", "soft"), ("– ¡Alto! – gritaron los soldados.", "projected"),
    ("―Calla ―gruñe el viejo.", "angry"), ("«No mires», susurró Clara.", "soft"),
    ("«¡Al suelo!», gritó el sargento.", "projected"), ("“Déjame en paz”, espetó.", "angry"),
    ("Ana murmuró: «No volverá».", "soft"), ("En voz baja, dijo: «Sígueme».", "soft"),
    ("«Ven —susurró Ana—, rápido».", "soft"), ("—Basta —dijo, en voz baja, mirando al suelo.", "soft"),
]
ES_PLAIN = [
    ("—Buenos días —dijo Ana.", D), ("—¿Quién es? —preguntó.", D), ("—Soy yo.", D),
    ("—Nada —respondió, y gritó el pregonero en la plaza.", D), ("—Vale —dijo, y se fue gritando.", D),
    ("—No grites —dijo.", D), ("—Grita si quieres.", D), ("—Vale —dijo sin gritar.", D),
    ("—Vale —contestó; nunca susurraba.", D), ("—Ven —dijo—. El perro gruñó.", D),
    ("—Escucha —susurró el viento.", D), ("—Mira —gruñó el perro.", D),
    ("—Ya voy —dijo mientras el motor rugía.", D), ("—Hola —llamó desde la puerta.", D),
    ("—Ahí está. Todos gritaron.", D), ("—Fue un susurro —explicó.", D),
    ("—Bien —dijo Ana. Luego susurró algo a Luis.", D), ("—Toma —dijo, dejando la taza bajo la mesa.", D),
    ("«¡Fuera!», decía el cartel que nadie había gritado.", D), ("«Ven», dijo él.", D),
    ("«Susurró toda la noche», contó ella.", D), ("—¿Gritaste tú?", D),
    ("—Ven —dijo mientras ella gritaba.", D), ("—Ven —dijo el hombre que gritaba en la plaza.", D),
    ("«Ven», dijo, recordando cómo su padre gruñía.", D), ("El hombre que gritaba dijo: «Ven».", D),
    ("El viento susurró entre los árboles.", N), ("Ana gritó al verlo.", N),
    ("Llamó a su madre por teléfono.", N), ("El cartel decía «Prohibido gritar».", N),
    ("Había leído «El grito» dos veces.", N), ("Me habló en voz baja de su padre.", N),
]
FR_STYLED = [
    ("— Sortez ! cria-t-il.", "projected"), ("— Viens, chuchota Marie.", "soft"),
    ("— Je ne sais pas, murmura-t-elle.", "soft"), ("— Au secours ! hurla l'enfant.", "projected"),
    ("— Jamais ! s'écria-t-il.", "projected"), ("— Jamais ! s’écria la reine.", "projected"),
    ("— Tais-toi, gronda son père.", "angry"), ("— Lâche, siffla-t-elle.", "angry"),
    ("— Encore toi, grogna le vieux.", "angry"), ("— Pitié, supplia le prisonnier.", "tense"),
    ("— Je… je jure, balbutia-t-il.", "tense"), ("— Restez, implora-t-elle.", "tense"),
    ("— Ce n'est rien, souffla-t-il.", "soft"), ("— Approche, dit-il à voix basse.", "soft"),
    ("— Dépêche-toi, dit-elle nerveusement.", "tense"), ("— Dehors, répondit-il avec colère.", "angry"),
    ("— Holà ! — cria le cocher.", "projected"), ("— Chut — murmura-t-il —, écoute.", "soft"),
    ("« Viens », murmura-t-il.", "soft"), ("« À l’aide ! » hurla-t-elle.", "projected"),
    ("« Sortez ! » cria le maire.", "projected"), ("Elle chuchota : « Il est là. »", "soft"),
    ("Il cria : « Arrêtez ! »", "projected"), ("« Non, cria-t-il, jamais ! »", "projected"),
    ("« Approche, murmura-t-elle, plus près. »", "soft"), ("— Va-t'en, lui cria-t-elle.", "projected"),
    ("— Doucement, murmure-t-il.", "soft"), ("« Silence », gronde le professeur.", "angry"),
    ("Tout bas, il dit : « Viens. »", "soft"), ("— Debout ! criaient les gardes. — Ils criaient.", "neutral"),
]
FR_PLAIN = [
    ("— Bonjour, dit Marie.", D), ("— Qui est là ? demanda-t-il.", D), ("— C'est moi.", D),
    ("— Ne criez pas, dit-il.", D), ("— Il ne murmura rien.", D), ("— Oui, répondit-il sans crier.", D),
    ("— Non, dit-elle, il n'a jamais crié.", D), ("— Écoute, murmurait le vent.", D),
    ("— Regarde, grogna le chien.", D), ("— On entendit un cri.", D), ("— La criée ouvre à six heures.", D),
    ("— Un murmure courut dans la salle.", D), ("— Il cria sans doute.", D), ("— Je crie si je veux.", D),
    ("— Viens, dit-il. Elle hurla de rire.", D), ("— Bien, fit-il en riant.", D),
    ("« Viens », dit-il.", D), ("« Il a crié toute la nuit », raconta-t-elle.", D),
    ("« Oui. » Le vent sifflait dehors.", D), ("— Le train siffla.", D),
    ("— Tu m'as appelé ? dit-il.", D), ("— Cria-t-il vraiment ?", D),
    ("— Il dort, dit la femme qui criait tout à l'heure.", D), ("— Viens, dit-il pendant qu’elle hurlait.", D),
    ("Le vent murmura dans les feuilles.", N), ("Marie cria en le voyant.", N),
    ("Il avait lu « Le Cri » deux fois.", N), ("La pancarte disait « Défense de crier ».", N),
    ("Elle parlait à voix basse de son père.", N), ("Il crie.", N),
]
DE_STYLED = [
    ("„Komm“, flüsterte Anna.", "soft"), ("„Ich weiß“, murmelte er.", "soft"),
    ("„Still“, hauchte sie.", "soft"), ("„Hier entlang“, wisperte der Junge.", "soft"),
    ("„Nein“, raunte der Alte.", "soft"), ("„Bitte nicht!“, flehte sie.", "tense"),
    ("„Ich … ich war es nicht“, stammelte er.", "tense"), ("„W-was?“, stotterte Paul.", "tense"),
    ("„Verschwinde“, knurrte der Wirt.", "angry"), ("„Du Narr“, zischte sie.", "angry"),
    ("„Lass das!“, fauchte Lena.", "angry"), ("„Raus“, fuhr er sie an.", "angry"),
    ("„Was fällt dir ein?“, herrschte der Offizier ihn an.", "angry"), ("„Hilfe!“, schrie das Kind.", "projected"),
    ("„Halt!“, rief der Wächter.", "projected"), ("„Alle Mann an Deck!“, brüllte der Maat.", "projected"),
    ("„Eine Maus!“, kreischte sie.", "projected"), ("»Geh«, sagte er leise.", "soft"),
    ("»Weg hier!«, sagte sie wütend.", "angry"), ("„Ist er da?“, fragte sie ängstlich.", "tense"),
    ("„Hier!“, antwortete er laut.", "projected"), ("Er flüsterte: „Sie kommen.“", "soft"),
    ("Sie schrie: „Feuer!“", "projected"), ("Leise sagte er: „Ich gehe.“", "soft"),
    ("«Komm», flüsterte er.", "soft"), ("‚Geh‘, murmelte sie.", "soft"),
    ('„Halt!", rief er.', "projected"), ("“Schnell”, rief sie.", "projected"),
    ("„Gut“, sagte er mit gedämpfter Stimme.", "soft"), ("„Los“, rief er, und alle liefen an ihm vorbei.", "projected"),
]
DE_PLAIN = [
    ("„Guten Tag“, sagte Anna.", D), ("„Wer ist da?“, fragte er.", D), ("„Ich bin es.“", D),
    ("„Gut.“ Er rief sie an.", D), ("„Morgen“, rief er sie gestern an.", D), ("„Ja“, fuhr er fort.", D),
    ("„Ja“, fuhr er nach einer Pause fort.", D), ("„Nein“, sagte er, ohne zu schreien.", D),
    ("„Schrei nicht“, sagte er.", D), ("„Nein“, schrie er nicht.", D),
    ("„Hör nur“, flüsterte der Wind.", D), ("„Sieh“, knurrte der Hund.", D),
    ("„Er ist da“, sagte er laut dem Bericht.", D), ("„Komm“, sagte er. Sie schrie vor Lachen.", D),
    ("„Er schrie die ganze Nacht“, erzählte sie.", D), ("„Flüstern hilft nicht“, meinte er.", D),
    ("„Wirklich?“ Draußen rauschte das Meer.", D), ("„Ja“, sagte er und stand leise auf.", D),
    ("„So“, rief er sich die Regel in Erinnerung, an die er dachte.", D), ("„Und?“", D),
    ("„Komm“, sagte er, während sie schrie.", D), ("„Komm“, sagte der Mann, der schrie.", D),
    ("„Also“, fuhr er fort, an mich gewandt, „wir gehen.“", D), ("„Gut“, fuhr er an diesem Punkt fort.", D),
    ("„Und dann“, fuhr sie an ihn gelehnt fort.", D),
    ("„Heute“, sagte sie leise oder gar nicht.", D), ("„Weg“, befahl er.", D),
    ("Der Wind flüsterte in den Blättern.", N), ("Anna schrie, als sie ihn sah.", N),
    ("Er rief seine Mutter an.", N), ("Auf dem Schild stand „Nicht schreien“.", N),
    ("Er sprach leise von seinem Vater.", N), ("– Er flüsterte etwas.", N),
]
IT_STYLED = [
    ("—Fuori! —gridò Anna.", "projected"), ("– Vieni – sussurrò –, piano.", "soft"),
    ("— Non lo so — mormorò lui.", "soft"), ("– È qui – bisbigliò la bambina.", "soft"),
    ("— Ti prego — supplicò il prigioniero.", "tense"), ("— Resta — implorò.", "tense"),
    ("— Io… io — balbettò Marco.", "tense"), ("— Sparisci — ringhiò la guardia.", "angry"),
    ("— Vigliacco — sibilò lei.", "angry"), ("— Basta! — sbottò il padre.", "angry"),
    ("— Aiuto! — urlò il ragazzo.", "projected"), ("— Al ladro! — strillò la donna.", "projected"),
    ("— Ladri! — sbraitò l'oste.", "projected"), ("— Vai — le sussurrò.", "soft"),
    ("— Zitto — disse Anna a bassa voce.", "soft"), ("— Arriva — disse sottovoce.", "soft"),
    ("— Sbrigati — disse nervosamente.", "tense"), ("— Via di qui — rispose con rabbia.", "angry"),
    ("— Ancora tu — disse furioso.", "angry"), ("«Vieni», sussurrò Chiara.", "soft"),
    ("«A terra!», gridò il sergente.", "projected"), ("«Lasciami», ringhiò.", "angry"),
    ("Anna mormorò: «Non tornerà».", "soft"), ("Lui gridò: «Fermi!»", "projected"),
    ("«Vieni – sussurrò Anna – presto».", "soft"), ("– Dormi – dice dolcemente.", "soft"),
    ("— Piano — disse piano.", "soft"), ("«Vieni», disse Marco piano.", "soft"),
    ("Mentre lei gridava, lui sussurrò: «Vieni».", "soft"), ("“Corri!”, urlava Pietro.", "projected"),
]
IT_PLAIN = [
    ("— Buongiorno — disse Anna.", D), ("— Chi è? — chiese.", D), ("— Sono io.", D),
    ("— Non gridare — disse.", D), ("— Va bene — disse senza gridare.", D), ("— Sì — rispose; non urlava mai.", D),
    ("— Ascolta — sussurrò il vento.", D), ("— Guarda — ringhiò il cane.", D),
    ("— Aiuto! — Le grida si spensero.", D), ("— Basta — le urla coprirono tutto.", D),
    ("— Grida pure se vuoi.", D), ("— Si sentì un grido.", D), ("— Ecco — disse il motore urlò.", D),
    ("— Vieni — disse. Poi gridò qualcosa a Luca.", D), ("— Prendi — disse posando il piano sul tavolo.", D),
    ("«Vieni», disse lui.", D), ("«Ha gridato tutta la notte», raccontò lei.", D), ("— Gridasti tu?", D),
    ("— Mormorii ovunque.", D), ("— Il piano è pronto — spiegò.", D),
    ("— Va' — disse, e sussurrò una preghiera.", D), ("— No — mai urlò tanto.", D), ("«Vieni», disse mentre lei gridava.", D),
    ("«Domani», disse illustrando il piano.", D), ("«Ecco», disse Marco, indicando il piano.", D),
    ("«Vieni», disse al secondo piano.", D),
    ("Il vento sussurrò tra gli alberi.", N), ("Anna gridò vedendolo.", N),
    ("Aveva letto «L'urlo» due volte.", N), ("Il cartello diceva «Vietato gridare».", N),
    ("Parlava a bassa voce di suo padre.", N), ("Il mare mormorava lontano.", N),
]
PT_STYLED = [
    ("— Fora! — gritou Ana.", "projected"), ("— Vem — sussurrou —, devagar.", "soft"),
    ("— Não sei — murmurou ele.", "soft"), ("— Ele está aqui — cochichou a menina.", "soft"),
    ("— Por favor — implorou o preso.", "tense"), ("— Fica — suplicou ela.", "tense"),
    ("— Eu… eu — gaguejou Pedro.", "tense"), ("— Sai daqui — rosnou o guarda.", "angry"),
    ("— Covarde — sibilou Marta.", "angry"), ("— Já chega! — ralhou a mãe.", "angry"),
    ("— Socorro! — berrou o rapaz.", "projected"), ("— Traidores! — bradou o rei.", "projected"),
    ("— Vai — sussurrou-lhe.", "soft"), ("— Calado — disse Ana em voz baixa.", "soft"),
    ("— Dorme — disse baixinho.", "soft"), ("— Depressa — disse nervosamente.", "tense"),
    ("— Fora daqui — respondeu com raiva.", "angry"), ("— Tu outra vez — disse furioso.", "angry"),
    ("— Aqui! — disseram aos gritos.", "projected"), ("– Corre! – grita o Pedro.", "projected"),
    ("«Não olhes», sussurrou Clara.", "soft"), ("«Para o chão!», gritou o sargento.", "projected"),
    ("“Deixa-me”, rosnou.", "angry"), ("Ana murmurou: «Ele não volta».", "soft"),
    ("Ele gritou: «Parem!»", "projected"), ("«Vem – sussurrou Ana – depressa».", "soft"),
    ("— Anda — lhe murmurou.", "soft"), ("— Basta — disse, num sussurro, olhando o chão.", "soft"),
]
PT_PLAIN = [
    ("— Bom dia — disse Ana.", D), ("— Quem é? — perguntou.", D), ("— Sou eu.", D),
    ("— Não grites — disse.", D), ("— Está bem — disse sem gritar.", D), ("— Sim — respondeu; nunca gritava.", D),
    ("— Escuta — sussurrou o vento.", D), ("— Olha — rosnou o cão.", D), ("— Ouviu-se um grito.", D),
    ("— Grita se quiseres.", D), ("— Vem — disse. Depois gritou algo ao Luís.", D),
    ("— Isso cria problemas — explicou.", D), ("— Ali — disse no carro, e o motor rugiu.", D),
    ("— Um murmúrio correu a sala.", D), ("«Vem», disse ele.", D),
    ("«Gritou a noite toda», contou ela.", D), ("— Gritaste tu?", D), ("— Toma — disse no baixo da escada.", D),
    ("— Eu grito se quiser.", D), ("— Que berro! — comentou.", D), ("— Chamou-me? — disse.", D),
    ("— Vai — disse, e sussurrou uma prece.", D), ("— Vem — disse o homem que gritava.", D),
    ("O vento sussurrou entre as árvores.", N), ("Ana gritou ao vê-lo.", N),
    ("Tinha lido «O Grito» duas vezes.", N), ("A placa dizia «Proibido gritar».", N),
    ("Falava em voz baixa do pai.", N), ("Ligou à mãe.", N),
]
TABLES = {
    "Spanish": (ES_STYLED, ES_PLAIN), "French": (FR_STYLED, FR_PLAIN), "German": (DE_STYLED, DE_PLAIN),
    "Italian": (IT_STYLED, IT_PLAIN), "Portuguese": (PT_STYLED, PT_PLAIN),
}


class CueTableTests(TestCase):
    def test_every_language_has_enough_rows(self):
        for language, (styled, plain) in TABLES.items():
            self.assertGreaterEqual(len(styled), 25, language)
            self.assertGreaterEqual(len(plain), 25, language)

    def test_explicit_cues_give_their_style(self):
        for language, (styled, _) in TABLES.items():
            for text, style in styled:
                with self.subTest(language=language, text=text):
                    self.assertEqual(classify(text, language), ("dialogue", style))

    def test_tricky_lines_stay_neutral(self):
        for language, (_, plain) in TABLES.items():
            for text, expected in plain:
                with self.subTest(language=language, text=text):
                    self.assertEqual(classify(text, language), expected)

    def test_decomposed_accents_read_the_same(self):
        for language, (styled, _) in TABLES.items():
            for text, style in styled:
                with self.subTest(language=language, text=text):
                    self.assertEqual(classify(unicodedata.normalize("NFD", text), language), ("dialogue", style))

    def test_language_names_and_codes(self):
        for language in ("es", "es-MX", "spa", " Spanish "):
            self.assertEqual(classify("—¡Fuera! —gritó Ana.", language), ("dialogue", "projected"))
        for language in ("English", None, "Japanese", "Auto"):
            self.assertEqual(classify("—¡Fuera! —gritó Ana.", language), N)

    def test_english_is_the_default(self):
        self.assertEqual(classify("“Go,” she whispered."), ("dialogue", "soft"))
        self.assertEqual(classify("—Go! she shouted."), N)


def _chapter(text):
    return ExtractedChapter(num=1, title="One", text=text, sentences=[])


BOOK = "Ana entró.\n\n—Ven —susurró Luis.\n\n—No."


class PlumbingTests(TestCase):
    def test_plan_marks_dash_speech_and_shortens_the_gap(self):
        self.assertEqual([r["role"] for r in plan(BOOK, "Spanish")], ["narration", "dialogue", "dialogue"])
        self.assertEqual([r["role"] for r in plan(BOOK)], ["narration"] * 3)
        self.assertEqual([r["pause_after_ms"] for r in plan(BOOK, "Spanish")], [700, 300, 0])
        self.assertEqual([r["pause_after_ms"] for r in plan(BOOK)], [700, 700, 0])

    def test_pacing_alone_uses_the_book_language(self):
        from audiobook_factory.chunk_planner import plan_chunks

        text = "—¡Fuera! —gritó Ana.\n\n—No me iré —dijo Luis."
        gaps = [plan_chunks(text, None, 300, 0.5, 1.2, narration_pacing=True, language=lang)[0].pause_after
                for lang in ("Spanish", "English")]
        self.assertEqual(gaps, [0.3, 0.7])

    def test_book_rows_keep_styles_only_where_there_are_rules(self):
        tasks = [(1, _chapter(BOOK))]
        self.assertEqual([r["style"] for r in book_rows(tasks, "Spanish")], ["neutral", "soft", "neutral"])
        english_cue = [(1, _chapter("“Go,” she whispered."))]
        self.assertEqual(book_rows(english_cue, "Japanese")[0]["style"], "neutral")

    def test_scripts_exported_before_the_language_rules_still_load(self):
        tasks = [(1, _chapter(BOOK + "\n\nElla dijo: “Ya.”"))]
        old = [dict(row, role=classify(row["text"])[0], style="neutral") for row in book_rows(tasks, "Spanish")]
        rows = validate_book(tasks, old, "Spanish")[1]
        self.assertEqual([r["role"] for r in rows], [r["role"] for r in old])

    def test_old_scripts_keep_speech_only_the_english_rules_found(self):
        tasks = [(1, _chapter("He said: “x”"))]
        old = [dict(row, role="dialogue") for row in book_rows(tasks, "Spanish")]
        self.assertEqual(book_rows(tasks, "Spanish")[0]["role"], "narration")
        self.assertEqual(validate_book(tasks, old, "Spanish")[1][0]["role"], "dialogue")

    def test_thoughts_and_letters_are_soft(self):
        chunk = SimpleNamespace(text="Ana escribió.", paragraph_end=True, scene_end=False, region="letter")
        self.assertEqual(chunk_styles([chunk], language="Spanish"), ["soft"])

    def test_a_shout_in_anger_is_angry(self):
        self.assertEqual(classify("—¡Fuera! —gritó furioso.", "es"), ("dialogue", "angry"))

    def test_an_angry_spanish_line_has_its_gaps_closed_by_indextts(self):
        import numpy as np

        word = (np.sin(np.arange(12000) * .06) * 16000).astype(np.int16)
        samples = np.concatenate([word, np.zeros(14400, np.int16), word])[:, None]
        config = AudiobookConfig(language="Spanish", tts_options={"emotion_mode": "directed"})
        provider = IndexTTSProvider(config, device="cpu")
        with patch.object(provider, "_ensure_initialised"), patch.object(provider, "_voice_path"), \
                patch.object(provider, "_apply_glossary"), \
                patch.object(provider, "_run_infer", return_value=(24000, samples)):
            seconds = provider.synthesize("—¡Basta! —gruñó el guardia.", b"", return_bytes=True)[1]
        self.assertLess(seconds, 1.5)  # 1.6 s with the gap left open

    def test_split_chunks_take_the_paragraph_cue(self):
        class Chunk:
            def __init__(self, text, end):
                self.text, self.paragraph_end, self.scene_end = text, end, False

        chunks = [Chunk("—Sal de mi casa,", False), Chunk("y no vuelvas —gritó ella.", True),
                  Chunk("Luis se fue.", True)]
        self.assertEqual(chunk_styles(chunks, True, "Spanish"), ["projected", "projected", None])
        self.assertEqual(chunk_styles(chunks), [None, None, None])

    def test_the_pipeline_hands_spanish_styles_to_engines_that_can_use_them(self):
        directed = {"dialogue_delivery": "directed"}
        config = AudiobookConfig(tts_provider_name="chatterbox", language="Spanish", tts_options=directed)
        chunks = _plan_chapter_chunks(config, _chapter(BOOK))[2]
        self.assertIn("soft", _directed_styles(config, chunks))
        self.assertIsNone(_directed_styles(replace(config, tts_options={}), chunks))
        for engine in ("fish", "higgs", "voxcpm", "breeze", "f5tts"):
            self.assertIsNone(_directed_styles(replace(config, tts_provider_name=engine), chunks), engine)


class EngineGateTests(TestCase):
    def test_numeric_controls_follow_the_engine_languages(self):
        for engine, language, expected in [
            ("chatterbox", "German", True), ("kokoro", "French", True), ("kokoro", "German", False),
            ("indextts", "Spanish", True), ("indextts", "French", False), ("f5tts", "Spanish", False),
            ("chatterbox", "Japanese", False), ("fish", "French", False), ("higgs", "Spanish", False),
            ("breeze", "Spanish", False), ("voxcpm", "Italian", False), ("kitten", "German", False),
            ("pocket", "English", False), ("fish", "en", True),
        ]:
            with self.subTest(engine=engine, language=language):
                self.assertEqual(takes_style(engine, language), expected)
                self.assertEqual(_can_direct(engine, None, language), expected)
        self.assertFalse(uses_tags("fish", "Spanish"))

    def test_the_reading_style_note_matches_the_gate(self):
        options, note = mode_tts_options({"tts_provider_name": "chatterbox", "language": "Italian"}, True)
        self.assertEqual((options, note), ({"dialogue_delivery": "directed"}, None))
        self.assertIsNotNone(mode_tts_options({"tts_provider_name": "qwen", "language": "Italian"}, True)[1])

    def test_an_engine_reading_the_text_itself_uses_the_book_language(self):
        line = "—¡Fuera! —gritó Ana."
        self.assertEqual(line_control("kokoro", "Spanish", "—Ven —susurró."), 0.95)
        self.assertEqual(direction(line, "Spanish")[0], "projected")
        self.assertEqual(direction(line)[0], "neutral")
        with delivery_scope("angry"):
            self.assertEqual(line_control("kokoro", "Spanish", line), 1.04)
