"""MT-only repairs on English ASR hypotheses, with literal and out-of-domain controls."""
from pathlib import Path
from functools import lru_cache
import unittest

from core import glossary as g
from core.term_context import ClauseContexts, scope

ROOT = Path(__file__).resolve().parents[1]
RAIL = "铁道工程"
ICT = "ICT技术"
CIVIL = "工民建筑工程"
TRAFFIC = "交通工程-通用"
BIZ = "商务洽谈"


@lru_cache(None)
def terms(scene):
    return g.load_glossary_file(ROOT / "glossaries" / (scene + ".txt"))["entries"]


class EnglishRepairs(unittest.TestCase):
    def test_required_spoken_forms_exist_in_active_index(self):
        for name, pairs in {
            RAIL: {"wagons":"货车", "coaches":"客车", "empty movement":"空车走行",
                   "stock":"机车车辆", "uni gauge policy":"统一轨距政策",
                   "maintenance activities":"维修作业", "unigauge":"统一轨距"},
            ICT: {"switch":"网络交换机", "packets":"数据包"},
            CIVIL: {"cover":"钢筋保护层", "settlement":"地面沉降"},
            TRAFFIC: {"volume":"交通流量", "signals":"交通信号灯"},
            BIZ: {"bond":"投标保证金"},
            "AI": {"agent":"智能体", "weights":"神经网络权重"},
        }.items():
            table = terms(name)
            for word, target in pairs.items():
                with self.subTest(scene=name, word=word):
                    self.assertIn(target, {table[i]["src"] for k, i, key
                                           in table.lookup.forms.get(word, ()) if k >= 2})

    def test_corroborated_near_sounds_and_boundaries(self):
        cases = [
            (RAIL, "The railway depot repairs our rolling stalk.", "rolling stalk", "rolling stock"),
            (RAIL, "The freight train requires a local motive.", "local motive", "locomotive"),
            (RAIL, "The railway uses a standing age of 1435 mm.", "standing age", "standard gauge"),
            (RAIL, "The train runs on a broad gage.", "broad gage", "broad gauge"),
            (RAIL, "Our railway has a metal gauge and abroad gauge.", "metal gauge and abroad gauge", "metre gauge and a broad gauge"),
            (RAIL, "The broadgage strain stops at this station.", "broadgage strain", "broad gauge train"),
            (RAIL, "The country needs to expand its rail way network.", "rail way network", "railway network"),
            (ICT, "The router dropped a data pocket.", "data pocket", "data packet"),
            (ICT, "The Ethernet net work switch needs a new port.", "net work switch", "network switch"),
            (CIVIL, "Inspect the concrete sheer wall for cracks.", "sheer wall", "shear wall"),
            (BIZ, "The supplier issued a purchase odor today.", "purchase odor", "purchase order"),
            (TRAFFIC, "The road junction has a faulty traffic lite.", "traffic lite", "traffic light"),
            ("AI", "Our model uses a neural net work.", "neural net work", "neural network"),
            ("AI", "Reduce the learning grate during training.", "learning grate", "learning rate"),
        ]
        for name, raw, old, expected in cases:
            with self.subTest(scene=name, src=raw):
                corrected = g.corrected_input(raw, terms(name))
                self.assertEqual(corrected, raw.replace(old, expected))
                self.assertEqual(corrected, g.corrected_input(corrected, terms(name)))

    def test_unrelated_or_intentional_phrase_is_preserved(self):
        for name, sentence in [
            (RAIL, "We saw a rolling stalk of wheat beside the railway."),
            (RAIL, "The local motive for a train robbery was revenge."),
            (RAIL, "The store near the railway sells metal gauges for sheet thickness."),
            (RAIL, "The train passes through the town where my coach lives."),
            (RAIL, "We export goods abroad. Gauge interest on that railway line."),
            (RAIL, 'The train is called "rolling stalk".'),
            (RAIL, "Do not replace rolling stalk with rolling stock on this train."),
            (RAIL, "The station serves an area with a broad age range."),
            (RAIL, "My child is at standing age and enjoys trains."),
            (RAIL, "Use the loading gauge, not the standard gauge."),
            (ICT, "The router product is named Data Pocket."),
            (ICT, "Send a data pocket to me."),
            (CIVIL, "There was a sheer wall of rock above the construction site."),
            (BIZ, "The supplier wants you to purchase odor control equipment."),
            (TRAFFIC, "Traffic Lite is a new mobile game."),
            ("AI", "We train a new model for detecting lost functions."),
            ("AI", "The address is neural.net/work. Version 1.4."),
        ]:
            with self.subTest(scene=name, src=sentence):
                self.assertEqual(g.corrected_input(sentence, terms(name)), sentence)

    def test_only_the_selected_dictionary_can_authorize_repairs(self):
        text = "Check the concrete sheer wall."
        self.assertEqual(g.corrected_input(text, terms(RAIL)), text)
        for scene in ("", CIVIL):
            entries = g.IndexedTerms([dict(src="钢筋", dst="rebar", note="")], scene=scene)
            self.assertEqual(g.corrected_input(text, entries), text)

    def test_recent_evidence_decays_and_is_track_specific(self):
        src = "The rolling store is under maintenance."
        table = terms(RAIL)
        for same, confirmed, elapsed, repair in [(True, True, 5, True), (False, True, 5, False),
                                                 (True, False, 5, False), (True, True, 92, False)]:
            with self.subTest(same=same, confirmed=confirmed, elapsed=elapsed):
                past = dict(text="The railway depot maintains our rolling stock.",
                            track="system", start=0, end=4, confirmed=confirmed)
                cur = dict(text=src, track="system" if same else "mic", start=elapsed, confirmed=False)
                c = ClauseContexts()
                c.prepare([past, cur], 0, 1, table)
                scoped = scope(table, recent=c.lookup(1))
                result = g.corrected_input(src, scoped)
                self.assertEqual(result, src.replace("store", "stock") if repair else src)
                self.assertEqual(cur["text"], src)

    def test_dictionary_driven_candidates_and_collision_abstention(self):
        # This term is intentionally absent from the built-in test set.
        items = [dict(src="声学面板", dst="acoustic panel", note="声学")]
        sentence = "Use an acoustic pannell in this building."
        active = g.IndexedTerms(items, scene=CIVIL)
        self.assertEqual(g.corrected_input(sentence, active), sentence.replace("pannell", "panel"))
        collision = g.IndexedTerms(items + [dict(src="另一种面板", dst="acoustic panel", note="")],
                                   scene=CIVIL)
        self.assertEqual(g.corrected_input(sentence, collision), sentence)
        literal = g.IndexedTerms(items + [dict(src="注册名", dst="acoustic pannell", note="")],
                                 scene=CIVIL)
        self.assertEqual(g.corrected_input(sentence, literal), sentence)

    def test_numbers_negations_and_explicit_corrections_survive(self):
        for text in ("The railway uses a steel wire gauge and a metal gauge.",
                     "The railway uses no 3.5 inch sheet metal gauge.",
                     "The train runs on a BROAD GAGE connector.",
                     "Spell rolling stalk on the railway poster.",
                     "The railway trained a model at a standing age.",
                     "The train uses a broad.gage interface.",
                     "Use the literal name rolling store on the train.",
                     "The train needs the spare data pocket."):
            self.assertEqual(g.corrected_input(text, terms(RAIL)), text)
        src = "Train 212 does not use the broad gage."
        self.assertEqual(g.corrected_input(src, terms(RAIL)), src.replace("gage", "gauge"))

    def test_inherited_cue_alone_is_not_a_reason_to_rewrite(self):
        current = scope(terms(RAIL), recent=(("机务车辆", 4), ("@机车车辆", 4)))
        for src in ["A rolling store serves coffee every day.", "The rolling store has fresh food.",
                    "Switching topics, the rolling store is under maintenance.",
                    "The rolling stalk grows in this field.", "They bought a rolling store."]:
            self.assertEqual(g.corrected_input(src, current), src)

    def test_regional_variants_and_financial_use(self):
        for text in ["The station has been upgraded with modern railway signaling.",
                     "The train uses modern railway signalling.",
                     "We discuss the railway's labor costs.",
                     "The train passes through an old industrial center."]:
            self.assertEqual(g.corrected_input(text, terms(RAIL)), text)
        ctx = scope(terms(RAIL), recent=(("@机车车辆", 3),))
        hints = lambda text: {e["src"] for e in g.match_terms_for_text(text, ctx, "中文")}
        self.assertIn("机车车辆", hints("The stock is continuously in use and generates revenue."))
        self.assertNotIn("机车车辆", hints("The stock price may rise on higher revenue."))
        self.assertNotIn("机车车辆", hints("The stock in use by the warehouse generates revenue."))
        self.assertNotIn("机车车辆", hints("Switching topics, the stock is in use and generates revenue."))

    def test_recover_long_technical_word_only_with_strong_context(self):
        for scene, noisy, expected, cue in [
            (RAIL, "locumatives", "locomotives", "The railway uses diesel"),
            (RAIL, "locumatives", "locomotives", "The depot services"),
        ]:
            raw = f"{cue} {noisy}."
            active = scope(terms(scene), recent=(("@机车车辆", 4),))
            self.assertEqual(g.corrected_input(raw, active), raw.replace(noisy, expected))
            self.assertEqual(g.corrected_input(noisy, terms(scene)), noisy)
        self.assertEqual(g.corrected_input("The locumatives are different.", active),
                         "The locomotives are different.")

    def test_ambiguous_word_boundaries_need_independent_anchors(self):
        active = scope(terms(RAIL), recent=(("@机车车辆", 4),))
        phrase = "a combination of a metal gauge and abroad gauge"
        self.assertEqual(g.corrected_input(phrase, active),
                         "a combination of a metre gauge and a broad gauge")
        self.assertEqual(g.corrected_input(phrase, terms(RAIL)), phrase)
        for text in ["The metal gauge is useful.", "Our workshops abroad gauge customer opinion.",
                     "The metal gauge checks sheet thickness on this train."]:
            self.assertEqual(g.corrected_input(text, active), text)

    def test_bounded_phonetic_scope_and_punctuation(self):
        for text in ["The railway depot repairs our rolling stalk.",
                     "The railway depot repairs our rolling stalk, don’t delay.",
                     "The railway depot repairs our rolling stalk — today."]:
            self.assertEqual(g.corrected_input(text, terms(RAIL)), text.replace("stalk", "stock"))
        for text in ["The rolling stalk is the name of a train.",
                     "The railway depot sells the rolling stalk of a plant.",
                     "The railway depot inspects the rolling stalk from the garden.",
                     "The railway network covers a broad age group.",
                     "The railway depot services rolling-stalk.example.org today."]:
            self.assertEqual(g.corrected_input(text, terms(RAIL)), text)

    def test_precise_exclusions_in_professional_speech(self):
        for src in [
            "We train our model on real network traffic.",
            "The train has no real network connection in this tunnel.",
            "At the station we used a metal gauge to measure the clearance.",
            "How does adopting a broad gauge strain the railway budget?",
            "Please update your tracks. The rolling store opens at noon.",
            "The railway tracks are flooded. I found my metal gauge.",
            "On my way to the train station, I saw a sign for Rolling Store.",
            "A rolling store brings groceries to the railway village.",
            "The railway tests the metal gauge after calibration.",
            "The station sells tickets abroad. Gauge public support.",
            "The train left. The local motive is unclear.",
            "Students train with a rolling stalk for their magic trick.",
            "The train has a real network of friends.",
            "I left the train and entered a rolling store.",
            "The railway connects to my real network over WiFi.",
        ]:
            with self.subTest(src=src):
                self.assertEqual(g.corrected_input(src, terms(RAIL)), src)

    def test_registered_homophone_pairs_need_independent_context(self):
        for name, raw, old, new in [
            ("AI", "The optimizer uses gradient decent for training.", "decent", "descent"),
            ("AI", "Our neural model uses deep earning.", "earning", "learning"),
            (CIVIL, "Use a steal structure for this building.", "steal", "steel"),
            (CIVIL, "Inspect the construction of the load baring wall.", "baring", "bearing"),
            (TRAFFIC, "The highway has a new speed limmit.", "limmit", "limit"),
            (TRAFFIC, "The intersection has a low traffic flour rate.", "flour", "flow"),
            (BIZ, "The supplier agreed to a price sealing.", "sealing", "ceiling"),
            (BIZ, "Review the contact terms before signing the contract.", "contact", "contract"),
            (ICT, "Update the rooting table on the router.", "rooting", "routing"),
            (ICT, "The cloud server has limited network band width.", "band width", "bandwidth"),
        ]:
            with self.subTest(scene=name, raw=raw):
                result = g.corrected_input(raw, terms(name))
                self.assertEqual(result, raw.replace(old, new))

    def test_negatives_for_spelling_and_multiword_repairs(self):
        for name, raw in [
            ("AI", "Our training focuses on earning a deep understanding of this model."),
            ("AI", "The model can recognize a decent gradient."),
            (BIZ, "The supplier will price sealing materials tomorrow."),
            (BIZ, "The supplier signed up for sealing services."),
            (CIVIL, "Do not steal structure drawings at the construction site."),
            (TRAFFIC, "The intersection bakery buys flour at a lower rate."),
            (ICT, "The router uses a network cable to reach the server."),
        ]:
            self.assertEqual(g.corrected_input(raw, terms(name)), raw)

    def test_semantic_collisions_do_not_trigger_repairs(self):
        for scene, raw in [
            (BIZ, "The supplier wants to purchase odor sensors for the warehouse."),
            (CIVIL, "The building has a sheer wall of glass overlooking the river."),
            (ICT, "Data Pocket is an app for my wireless router."),
            (TRAFFIC, "Traffic Lite is our new highway app."),
            (RAIL, "Our employees abroad gauge customer satisfaction after every train ride."),
            (RAIL, "Our local motive for opening a railway is political."),
            (RAIL, "The train will go abroad. Gauge public opinion next week."),
            (RAIL, "The train stops at the shop; our rolling stalk is decorative."),
        ]:
            with self.subTest(scene=scene, raw=raw):
                self.assertEqual(g.corrected_input(raw, terms(scene)), raw)

    def test_protect_existing_multiword_spans_at_a_candidate_boundary(self):
        for raw in ["The engineer inspected the broad gauge strain clamp on the railway.",
                    "We measured real network traffic flow on the train.",
                    "The track crew cleaned the metal gauge tie rod."]:
            with self.subTest(raw=raw):
                self.assertEqual(g.corrected_input(raw, terms(RAIL)), raw)
        # An exact registered phrase can also enclose the whole candidate.
        table = g.IndexedTerms([dict(src="交通信号灯", dst="traffic light", note=""),
                                dict(src="名称", dst="traffic lite for highways", note="")],
                               scene=TRAFFIC)
        text = "A new traffic lite for highways at the intersection."
        self.assertEqual(g.corrected_input(text, table), text)

    def test_phoneme_candidates_have_registered_neighbours_and_context(self):
        for name, heard, expected, cue in [
            ("AI", "gradient dissent", "gradient descent", "The optimizer step uses"),
            ("AI", "neural net work", "neural network", "The classifier uses a"),
            ("AI", "trainingset", "training set", "Our classifier overfits the"),
            ("AI", "lost function", "loss function", "Backpropagation through the"),
            (ICT, "power over ether net", "power over ethernet", "This Ethernet switch supplies"),
            (TRAFFIC, "passingsight distance", "passing sight distance", "On this highway we measure"),
            (CIVIL, "floor slap", "floor slab", "Concrete strength of the"),
            (BIZ, "sails revenue", "sales revenue", "The supplier reports"),
            (RAIL, "axel load", "axle load", "The railway changed the"),
        ]:
            raw = cue + " " + heard + "."
            with self.subTest(name=name, phrase=heard):
                self.assertEqual(g.corrected_input(raw, terms(name)).lower(), raw.replace(heard, expected).lower())

    def test_near_sounds_must_not_change_ordinary_grammar(self):
        for name, text in [
            ("AI", "The classifier lost function after an accidental update."),
            ("AI", "The neural model shows a hidden lair in the mountain."),
            ("AI", "The model has a learning rate of two, not three."),
            (ICT, "Music from the bass station plays through our wireless speaker."),
            (TRAFFIC, "Use the left lane with care at this intersection."),
            (TRAFFIC, "She threw lane markers onto the road at the intersection."),
            (RAIL, "Watch the switch blade and check the axle load."),
            (CIVIL, "The construction industry formed a roof trust for local schools."),
            (BIZ, "The supplier sells sails. Revenue increased by ten percent."),
        ]:
            with self.subTest(scene=name, text=text):
                self.assertEqual(g.corrected_input(text, terms(name)), text)

    def test_protected_real_word_is_not_a_noisy_long_term(self):
        sentence = "The engineers measured a constriction of the tracks near the railway tunnel."
        self.assertEqual(g.corrected_input(sentence, terms(RAIL)), sentence)

    def test_compound_boundary_across_long_glossary_entries(self):
        table = g.IndexedTerms([dict(src="网关信息交换", dst="network gateway data exchange", note="")],
                                scene=ICT)
        for phrase in ("network gateway data ex change", "networkgateway data exchange",
                       "network gateway data exchangge"):
            src = "The router supports " + phrase + "."
            expected = src.replace(phrase, "network gateway data exchange")
            with self.subTest(phrase=phrase):
                self.assertEqual(g.corrected_input(src, table), expected)

    def test_railway_equipment_may_follow_a_related_named_gauge(self):
        active = scope(terms(RAIL), recent=(("@轨距", 1),))
        term = "The additional idle time wastes rolling stalk."
        self.assertEqual(g.corrected_input(term, active), term.replace("stalk", "stock"))
        self.assertEqual(g.corrected_input("We waste time rolling stalks of corn.", active),
                         "We waste time rolling stalks of corn.")
        self.assertEqual(g.corrected_input("Look at the rolling stalk.", active),
                         "Look at the rolling stalk.")

    def test_two_unmodified_neighbours_can_resolve_one_unstable_sound(self):
        entries = [dict(src="网络地址映射", dst="network address mapping", note=""),
                   dict(src="深度学习技术", dst="deep learning technology", note=""),
                   dict(src="日志交换平台", dst="server log exchange platform", note="")]
        table = g.IndexedTerms(entries, scene=ICT)
        for text, target in [
            ("The router performs network adress mapping.", "network address mapping"),
            ("The router performs network address mopping.", "network address mapping"),
            ("The router performs network address map ping.", "network address mapping"),
            ("The router performs network addres mapping.", "network address mapping"),
            ("The router performs network address maping.", "network address mapping"),
            ("We need a serverlog exchange platform.", "server log exchange platform"),
            ("Please explain the deep learn ing technology.", "deep learning technology"),
            ("The router uses a server log exchange plat form.", "server log exchange platform"),
        ]:
            with self.subTest(text=text):
                self.assertIn(target, g.corrected_input(text, table))
        for text in ("The router uses net work dress mopping.",
                     "The router sends network address mail.",
                     "The router uses deep reading technology.",
                     "The router stores network address mappings.",
                     "The router has a server log exchange program."):
            with self.subTest(text=text):
                self.assertEqual(g.corrected_input(text, table), text)

    def test_ambiguity_keeps_original_even_with_exact_neighbours(self):
        table = g.IndexedTerms([dict(src=str(i), dst=k, note="") for i, k in enumerate(
            ("network address rating", "network address routing"))], scene=ICT)
        raw = "The router supports network address roting."
        self.assertEqual(g.corrected_input(raw, table), raw)

    def test_explicit_term_phrases_outrank_an_inherited_short_alias(self):
        table = scope(terms(RAIL), recent=(("轨道", 4), ("@轨距", 4)))
        text = "The loading gauge and the construction gauge are not the distance between the rails."
        chosen = g.match_terms_for_text(text, table, "中文", max_terms=2, correct=False)
        self.assertEqual({e["src"] for e in chosen}, {"建筑限界", "装载限界"})
        # Same rule should hold outside the railway table even at a tight limit.
        t = g.IndexedTerms([dict(src="计算", dst="computation", note="A"),
                            dict(src="机器学习", dst="machine learning", note="B")], scene="AI")
        chosen = g.match_terms_for_text("Computation for machine learning.",
                                        scope(t, recent=(("A", 4),)), "中文", max_terms=1, correct=False)
        self.assertEqual([e["src"] for e in chosen], ["机器学习"])
