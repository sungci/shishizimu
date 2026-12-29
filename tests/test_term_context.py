"""Regression coverage for scoped prompt injection and bounded correction."""
from pathlib import Path
import unittest
from core import glossary as g
from core.term_context import ClauseContexts, SCENES, cues, scope, topic_scores
from core.phonetic import syllables

ROOT = Path(__file__).resolve().parents[1]


def railway(*lines):
    return g.IndexedTerms(g.parse_glossary_text("\n".join(lines))[1], scene="铁道工程")


class SceneContextTests(unittest.TestCase):
    def test_catalog_does_not_duplicate_secondary_professions(self):
        rows = g.list_glossaries(ROOT / "glossaries")
        self.assertEqual([g["id"] for g in rows[:6]], list(SCENES))
        self.assertEqual([g["name"] for g in rows[:6]], ["铁道工程", "交通工程", "ICT技术", "工民建筑工程", "商务洽谈", "AI"])
        self.assertFalse(any("::" in item["id"] for item in rows))
        for item in rows[:6]:
            self.assertNotIn("categories", item)
            self.assertGreater(item["count"], 0)

    def test_scene_shares_index_with_context_without_user_selection(self):
        entries = railway("控制室\tcontrol room\t建筑", "道岔\tTurnout\t轨道", "桥墩\tPier\t桥涵")
        s = g.GlossarySnapshot("铁道工程", "rail", "", 0, 1, "base", entries, (), "")
        self.assertFalse(hasattr(s, "prioritize"))
        contextual = scope(s.entries, recent=(("桥涵", 4),))
        self.assertIs(contextual.lookup, s.entries.lookup)
        text = "从控制室去道岔和桥墩"
        self.assertEqual({e["src"] for e in g.match_terms_for_text(text, contextual)}, {"控制室", "道岔", "桥墩"})
        self.assertEqual(g.match_terms_for_text(text, contextual, max_terms=1)[0]["src"], "桥墩")
        self.assertEqual(g.match_terms_for_text(text, entries, max_terms=1)[0]["src"], "控制室")

    def test_custom_table_does_not_enable_new_heuristics(self):
        terms = g.IndexedTerms(g.parse_glossary_text("钢轨\tRail\t轨道\n道床\tBallast bed\t轨道")[1])
        self.assertEqual(g.corrected_input("捣固稻床",terms),"捣固稻床")
        self.assertEqual(cues("轨道",terms),())

    def test_pinyin_homophone_near_and_preservation(self):
        t = railway("转辙机\tPoint machine\t信号","道床\tBallast bed\t轨道","隧道衬砌\tTunnel lining\t隧道")
        self.assertEqual(g.corrected_input("道岔旁有转折机。",t),"道岔旁有转辙机。")
        self.assertEqual(g.corrected_input("捣固稻床",t),"捣固道床")
        self.assertEqual(g.corrected_input("施工的隧道撑砌",t),"施工的隧道衬砌")
        for text in ("转折机","稻床","道岔旁有转舌机","隧道施工的‘隧道称砌’","捣固稻场","我不是转折机而是小李"):
            self.assertEqual(text,g.corrected_input(text,t))
        self.assertEqual(syllables("银行行业行车"),["yin","hang","hang","ye","xing","che"])

    def test_no_edit_inside_other_term_alias_or_on_unresolved_tie(self):
        terms = railway("线路工程\tline works\t线路", "线路工成\ttrack works\t轨道")
        self.assertEqual(g.corrected_input("铁路的线路工城",terms),"铁路的线路工城")
        terms = railway("转辙机\tPoint machine\t信号", "试验台\tTest bed\t设备\t转折机")
        self.assertEqual(g.corrected_input("铁路转折机",terms),"铁路转折机")
        t = railway("轨道四线\tFour tracks\t线路","无线传输\tWireless\t通信")
        for text in ("铁路轨道似线","铁路吴线传输"):
            self.assertEqual(text,g.corrected_input(text,t))

    def test_ambiguous_scene_words_need_independent_evidence(self):
        for gid, text in [("AI","I lost my token at the gym."), ("AI","They drew an inference."),
                          ("交通工程-通用","It was a roundabout answer."),("商务洽谈","A quotation from the book.")]:
            terms=g.load_glossary_file(ROOT/"glossaries"/(gid+".txt"))["entries"]
            self.assertEqual([],g.match_terms_for_text(text,terms,"中文"))

    def test_quotes_unicode_boundaries_and_masked_history(self):
        t = railway("无砟轨道\tballastless track\t轨道","轨枕\tSleeper\t轨道")
        self.assertEqual(list(g.term_spans("İstanbul 轨枕", t)),[(9, 11)])
        for text in ('不是无渣轨道而是无砟轨道','轨道施工中“鬼枕”是错别字'):
            self.assertEqual(g.corrected_input(text,t),text)
        for example in ("I am a heavy sleeper.", "I play bridge."):
            self.assertEqual(cues(example,t),())

    def test_no_join_across_adjacent_chinese_words(self):
        terms = railway("钢轨\tRail\t轨道","轨距\tTrack gauge\t轨道","轨道车\tRail car\t轨道",
                        "接触网\tCatenary\t供电","转向架\tBogie\t机务车辆")
        for text in ("刚刚轨道车才过去。", "这一批钢轨具体有多长？", "车站经常接触往来旅客。", "列车的话题转向假期。"):
            self.assertEqual(g.corrected_input(text,terms), text)
        self.assertEqual(g.corrected_input("两根刚轨的端面要打磨。",scope(terms,recent=(("轨道",4),))),
                         "两根钢轨的端面要打磨。")

    def test_exact_sound_always_outranks_near(self):
        t=railway("接地线形\tshape\t线路","接地线芯\tcore\t供电")
        scoped=scope(t,recent=(("供电",4),))
        self.assertEqual(g.corrected_input("铁路接地线型",scoped),"铁路接地线形")

    def test_same_track_expiry_and_revisions(self):
        t = railway("辙叉\tFrog\t轨道\t\t\tguard","道岔\tTurnout\t轨道","隧道\tTunnel\t隧道")
        c = ClauseContexts()
        def row(src,at,track="mic",confirmed=True):
            return dict(text=src,track=track,confirmed=confirmed,start=at,end=at+1)
        lines = [row("道岔",0),row("隧道",1,"system"),row("另一句",2,confirmed=False)]
        c.prepare(lines,0,1,t)
        self.assertEqual(c.before[2],(("轨道",4),))
        self.assertEqual(c.before[1],())
        recent=scope(t,recent=c.before[2])
        self.assertEqual(g.match_terms_for_text("Check the wear on the frog",recent,"中文")[0]["src"],"辙叉")
        self.assertFalse(g.match_terms_for_text("The frog jumps",recent,"中文"))
        lines[0]["text"]="隧道"
        c.prepare(lines,0,1,t)
        self.assertEqual(c.before[2],(("隧道",4),))
        c.prepare([row("复查",34)],3,1,t)
        self.assertEqual(c.before[3],())
        c.prepare([row("复查",35)],4,2,t)
        self.assertEqual(c.before[4],())
        c.prepare([row("道岔",i) for i in range(160)],0,3,t)
        self.assertLessEqual(len(c.before),96)
        self.assertEqual(c.before[159],(("轨道",7),))
        self.assertEqual(topic_scores([["桥涵"],["轨道"],["轨道"],["桥涵"]]),(("桥涵",4),("轨道",3)))

    def test_final_leak_requires_literal_and_avoids_aliases_and_quotes(self):
        terms = railway("无砟轨道\tballastless track\t轨道\t\tslab track")
        for source,answer,target,expected in [
            ("检查无砟轨道","Check 无砟轨道 now.","英语","Check ballastless track now."),
            ("Check ballastless track","检查ballastless track。","中文","检查无砟轨道。"),
            ("检查无砟轨道","Check slab track (无砟轨道).","英语","Check slab track (无砟轨道)."),
            ("检查无砟轨道","Check “无砟轨道”.","英语","Check “无砟轨道”."),
            ("检查无砟轨道","Check 无砟轨道板.","英语","Check 无砟轨道板."),
            ("检查无砟轨道","The track looks fine.","英语","The track looks fine.")]:
            self.assertEqual(g.repair_translation(source,answer,target,terms),expected)
