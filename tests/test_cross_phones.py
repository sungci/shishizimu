"""Regression cases for evidence-limited English final-input repairs."""
from functools import lru_cache
from pathlib import Path
import unittest

from core import glossary as g
from core.term_context import ClauseContexts, SCENES, scope

RAIL, ROAD, ICT, CIVIL, BUSINESS, AI = SCENES


@lru_cache(None)
def entries(scene):
    path = Path(__file__).resolve().parents[1] / "glossaries" / (scene + ".txt")
    return g.load_glossary_file(path)["entries"]


def scoped_vehicle(track="system", start=6, confirmed=True):
    table = entries(RAIL)
    rows = [
        dict(text="The suspension system of the rolling stock is critical.",
             start=0, end=4, track="system", confirmed=confirmed),
        dict(text="Overhaul the rolling sock.", start=start, end=start + 3, track=track, confirmed=True),
    ]
    context = ClauseContexts()
    context.prepare(rows, 0, 1, table)
    return scope(table, recent=context.lookup(1))


class FinalPhoneTests(unittest.TestCase):
    def test_neighbour_and_consonant_drop_need_local_evidence(self):
        for scene, text, noisy, clean in [
            (RAIL, "Track structure and rolling sock both require maintenance.", "sock", "stock"),
            (RAIL, "The railway crew inspected the brige deck.", "brige", "bridge"),
            (ROAD, "Measure the taffic volume at the highway junction.", "taffic", "traffic"),
            (ICT, "Configure a wire less chanel for the router.", "wire less chanel", "wireless channel"),
            (CIVIL, "Inspect the roof tuss above the steel columns.", "tuss", "truss"),
            (BUSINESS, "The supplier signed a sales conract with the buyer.", "conract", "contract"),
            (AI, "The language model processes input tokens through its con text widow.",
             "con text widow", "context window"),
        ]:
            with self.subTest(scene=scene, phrase=noisy):
                table = entries(scene)
                self.assertEqual(g.corrected_input(text, table), text)
                expected = text.replace(noisy, clean)
                self.assertEqual(g.corrected_final(text, table), expected)
                self.assertEqual(g.corrected_final(expected, table), expected)

    def test_recent_name_can_substitute_for_one_cue_on_same_track(self):
        source = "Overhaul the rolling sock."
        for track, start, confirmed, allow in [
            ("system", 6, True, True), ("mic", 6, True, False),
            ("system", 52, True, False), ("system", 6, False, False),
        ]:
            with self.subTest(track=track, start=start, confirmed=confirmed):
                table = scoped_vehicle(track, start, confirmed)
                expected = source.replace("sock", "stock") if allow else source
                self.assertEqual(g.corrected_final(source, table), expected)
                self.assertEqual(g.corrected_input(source, table), source)
        self.assertEqual(g.corrected_final("I found a rolling sock.", scoped_vehicle()),
                         "I found a rolling sock.")

    def test_collision_and_unregistered_surface_block_dictionary_driven_repair(self):
        base = dict(src="光纤干线", dst="fiber trunk", note="网络架构与协议")
        text = "Configure the fib er truk on this router."
        active = g.IndexedTerms([base], scene=ICT)
        self.assertEqual(g.corrected_final(text, active), text.replace("fib er truk", "fiber trunk"))
        for extra in ("fiber trunk", "fiber truck", "fib er truk", "truk on this router"):
            with self.subTest(conflicting_term=extra):
                dictionary = g.IndexedTerms([base, dict(base, src="另一条目", dst=extra)], scene=ICT)
                self.assertEqual(g.corrected_final(text, dictionary), text)
        self.assertEqual(g.corrected_final(text, entries(AI)), text)

    def test_rivals_mentions_and_conflicts_win_despite_history(self):
        for text in [
            "The rolling sock was lost during railway maintenance.",
            "We inspect laundry and rolling socks in the depot.",
            "The railway workshop repairs a rolling sock puppet.",
            "The child packed the rolling sock before boarding the train.",
            "We need a rolling sock for the maintenance team's costume.",
            "Quote the phrase rolling sock during railway maintenance.",
            'The railway team will overhaul the "rolling sock".',
            "Switching topics, overhaul the rolling sock.",
            "Our depot is under repair. There was a rolling sock.",
            "Overhaul the Rolling Sock brand at the depot.",
            "Our railway crews repaired their rolling stock.",
            "The rolling stop along the railway was a traffic violation.",
        ]:
            with self.subTest(text=text):
                self.assertEqual(g.corrected_final(text, scoped_vehicle()), text)

    def test_acronym_rejoins_letters_only_in_supported_scenes(self):
        for scene, code, current in [
            (RAIL, "C WR", "Inspect the C WR for rail fractures."),
            (ROAD, "B RT", "The B RT bus lane opens to passengers."),
            (ICT, "V PN", "The firewall blocks our V PN tunnel."),
            (CIVIL, "HV AC", "Inspect the HV AC ventilation ducts."),
            (BUSINESS, "R FQ", "The supplier received our R FQ for pricing."),
            (AI, "L LM", "The L LM generates new tokens during inference."),
        ]:
            with self.subTest(acronym=code):
                table = entries(scene)
                self.assertEqual(g.corrected_input(current, table), current)
                self.assertEqual(g.corrected_final(current, table), current.replace(code, code.replace(" ", "")))
                for negative in (f"The letters {code} are written on paper.",
                                 "Please spell " + current, current.replace(code, code.lower()),
                                 current.replace(code, code.replace(" ", ".")), f"The sign reads {code}."):
                    self.assertEqual(g.corrected_final(negative, table), negative)

    def test_vehicle_acronym_requires_registered_phrase_and_non_sports_usage(self):
        phrase = dict(src="特种客车", dst="LHB coach", note="机务车辆")
        table = g.IndexedTerms([phrase], scene=RAIL)
        raw = "Our train uses L HB coaches with upgraded bogies."
        self.assertEqual(g.corrected_final(raw, table), raw.replace("L HB", "LHB"))
        self.assertEqual(g.corrected_final(raw, g.IndexedTerms([dict(phrase, dst="coach")], scene=RAIL)), raw)
        for text in ("The L HB coach will train our football team.",
                     "The L HB coaches took the train to a swimming competition.",
                     "The train is labelled L HB.", "The L HB coaches are training students."):
            self.assertEqual(g.corrected_final(text, table), text)

    def test_conflicting_repairs_abstain(self):
        raw = "Inspect the HV AC ducts and the roof tuss near the steel columns."
        self.assertEqual(g.corrected_final(raw, entries(CIVIL)), raw)
        raw = "Our router forwards the V PN traffic via the wire less chanel."
        self.assertEqual(g.corrected_final(raw, entries(ICT)), raw)

    def test_candidate_diagnostics_use_only_registered_targets(self):
        from types import SimpleNamespace
        from core import term_diagnostics as td

        table = entries(RAIL)
        snapshot = SimpleNamespace(entries=table, cache_version="test")
        for source, call, stage, reason in [
            ("The train needs new rolling stalk.", g.corrected_input, "phonetic", "accepted"),
            ("The railway depot must overhaul the rolling sock.", g.corrected_final, "phonetic_final", "accepted"),
            ("A rolling sock is here.", g.corrected_final, "phonetic_final", "no_evidence"),
            ("The railway repair team found a rolling sock puppet.", g.corrected_final, "phonetic_final", "conflict"),
        ]:
            records = []
            with self.subTest(reason=reason, stage=stage):
                with td.decision(records, "final", 9, "system", snapshot):
                    call(source, table)
                self.assertIn([stage, reason, td.identifier("机车车辆")], records[0]["events"])
                self.assertNotIn("rolling", str(records))
                self.assertNotIn("机车车辆", str(records))

    def test_homophones_need_an_unchanged_registered_compound_and_local_support(self):
        for scene, text, noisy, clean in [
            (RAIL, "The railway crew installed a write hand turnout.", "write", "right"),
            (ROAD, "Count vehicles using the secondary arterial rode at the intersection.", "rode", "road"),
            (ICT, "Connect the fiber patch chord to the router.", "chord", "cord"),
            (CIVIL, "Measure the clear sealing height below the steel beams.", "sealing", "ceiling"),
            (BUSINESS, "The buyer completed dew diligence before signing.", "dew", "due"),
            (AI, "The model reduces batch sighs to save memory during training.", "sighs", "size"),
        ]:
            with self.subTest(scene=scene):
                table = entries(scene)
                self.assertEqual(g.corrected_final(text, table), text.replace(noisy, clean))
                self.assertEqual(g.corrected_final(noisy, table), noisy)

    def test_resegmentation_keeps_spelling_exact_outside_existing_names(self):
        for scene, text, fused, term in [
            (RAIL, "The railway inspected its traction sub station.", "sub station", "substation"),
            (CIVIL, "Install the water proofing layer over the concrete slab.", "water proofing", "waterproofing"),
            (BUSINESS, "Our supplier will sign the frame work agreement.", "frame work", "framework"),
            (BUSINESS, "The buyer will negotiate the pricebreakdown.", "pricebreakdown", "price breakdown"),
        ]:
            with self.subTest(scene=scene, term=term):
                self.assertEqual(g.corrected_final(text, entries(scene)), text.replace(fused, term))

    def test_never_repair_prepositions_in_valid_speech(self):
        for scene, text in [
            (ROAD, "The crew will widen the left lane with a new curb for vehicles."),
            (ROAD, "The highway crew blocked the lane with two trucks."),
            (ICT, "The Ethernet router connects our music studio with its fiber patch chord."),
            (ICT, "Our online music server plays a bass station through the network."),
            (AI, "We train a model on the instrument recording and all the batch sighs are audible."),
            (BUSINESS, "Before signing the supplier contract, check the sails on the boat."),
            (CIVIL, "The carpenter will seal the clear ceiling before installing the light."),
            (RAIL, "The crew inspected a railway track while the freight train waited in rain."),
        ]:
            with self.subTest(text=text):
                self.assertEqual(g.corrected_final(text, entries(scene)), text)

    def test_domain_roles_are_not_limited_to_single_workstream(self):
        for scene, phrase, clean, earlier, later in [
            (RAIL, "traction sub station", "traction substation",
             "The overhead contact line draws power from the", "in this area."),
            (ROAD, "arterial rode", "arterial road",
             "The revised route follows an", "through the new road network."),
            (ICT, "message cue", "message queue",
             "The broker moves each event from the", "to a subscriber."),
            (CIVIL, "water proofing layer", "waterproofing layer",
             "The architect specified the", "beneath the screed."),
            (BUSINESS, "agreement in principal", "agreement in principle",
             "Our companies reached an", "before drafting the new terms."),
            (AI, "neural network waits", "neural network weights",
             "Freeze the", "before extracting feature vectors."),
        ]:
            with self.subTest(scene=scene):
                raw = f"{earlier} {phrase} {later}"
                table = entries(scene)
                self.assertEqual(g.corrected_final(raw, table), raw.replace(phrase, clean))
                weak = f"Please show me the {phrase}."
                self.assertEqual(g.corrected_final(weak, table), weak)

    def test_common_verbs_and_nonrail_coaching_are_not_recognizer_errors(self):
        for scene, text in [
            (AI, "The neural network waits for more tokens as the model trains."),
            (AI, "The classifier lost function during model training."),
            (CIVIL, "Do not steal structure plans from the architect during construction."),
            (RAIL, "The I CF coach speaks at business conferences."),
            (RAIL, "The I CF coaches speak at business conferences."),
            (RAIL, "Our L HB coach develops training programs."),
            (RAIL, "Inspect the hallway near the train. The I CF coach is a consultant."),
        ]:
            with self.subTest(text=text):
                if scene == RAIL:
                    table = g.IndexedTerms([dict(src=c+"型客车", dst=c+" coach", note="机务车辆")
                                            for c in ("ICF", "LHB")], scene=RAIL)
                else:
                    table = entries(scene)
                self.assertEqual(g.corrected_final(text, table), text)
