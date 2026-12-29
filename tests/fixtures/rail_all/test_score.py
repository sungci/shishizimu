"""Pure fixture checks, no ASR/MT or live system access."""
import importlib.util
from pathlib import Path
import unittest

MODULE=Path(__file__).resolve().parent/'score.py'

class QualityChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec=importlib.util.spec_from_file_location('rail_all_voice_score',MODULE)
        cls.s=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.s)


        import json
        snapshot=(MODULE.parent/'fixture-plan.json').read_text('utf8')
        if cls.s.sha(snapshot.encode('utf8'))!=cls.s.PLAN_SHA:
            raise ValueError('Fixture timeline snapshot differs')
        cls.plan=json.loads(snapshot)
        cls.rendered=(cls.s.ROOT/'plan.json').is_file()
        if cls.rendered and cls.s.checkplan()!=cls.plan:
            raise ValueError('Rendered plan differs from source fixture')
        if not cls.rendered and __name__=='__main__':
            raise FileNotFoundError("Generate the local test audio before the acoustic checks")

    def test_frozen_trials_and_tracks(self):
        data=self.plan['scenes']
        self.assertEqual(len(data),1)
        for q,expected in zip(data[0]['samples'],self.s.labels()['rail'],strict=True):
            self.assertEqual({k:q[k] for k in expected},expected)
        for scene in data:
            for side in [0,1]:
                rows=[r for r in scene['samples'] if r['side']==side]
                self.assertEqual(sum(r['kind']=='pro' for r in rows),30)
                self.assertEqual(sum(r['kind']=='daily' for r in rows),30)
                self.assertTrue(any(r['history'] for r in rows))

    def test_english_boundaries_abbreviation(self):
        self.assertTrue(self.s.english(['DNS'],'check D. N. S. now'))
        self.assertFalse(self.s.english(['PO'],'report now'))
        self.assertTrue(self.s.english(['turn out'],'turn-out'))
        self.assertFalse(self.s.english(['wall'],'the walls'))

    def test_diagnostic_changes_preserve_order(self):
        ref='The network port is on the left.'
        self.assertEqual(self.s.delta('The net work','The network',ref),'help')
        self.assertEqual(self.s.delta('network fort','network port',ref),'help')
        self.assertEqual(self.s.delta('network port','network fort',ref),'harm')
        self.assertEqual(self.s.delta('network fort','network sort',ref),'tie')
        self.assertEqual(self.s.delta('network','network boat',ref),'harm')

    def test_different_lanes_can_overlap(self):
        rows=[dict(i=0,track='mic',audio_end=1.3),dict(i=1,track='system',audio_end=1.4),
              dict(i=2,track='mic',audio_end=4.9),dict(i=3,track='system',audio_end=8.1)]
        q=dict(start=1.,end=5.,side=1)
        self.assertEqual([r['i'] for r in self.s.match(rows,q)], [0,2])
        self.assertEqual([r['i'] for r in self.s.match(rows,dict(q,side=0))], [1])
        self.assertEqual(self.s.match(rows,dict(q,start=9,end=13)),[])

    def test_daily_false_match_is_not_just_translation_error(self):
        trial=dict(accept=['海港'],forbid=['网络端口'],terms=['port'],kind='daily')
        words=self.s.flags(trial,'to port','去网络端口',[],[])
        self.assertTrue(words['wrong'])
        self.assertFalse(words['hint_wrong'])
        words=self.s.flags(trial,'to port','去海港',['网络端口'],[])
        self.assertFalse(words['wrong'])
        self.assertTrue(words['hint_wrong'])
        self.assertTrue(words['hit'])

    def test_no_substring_match_on_different_source(self):
        graph={3:{'firstcase'},6:{'firstcasedifferent'}}
        self.assertEqual(self.s.locate(graph,'First case'),[3])
        self.assertEqual(self.s.locate(graph,'not here'),[])

    def test_word_boundaries_affect_meaning(self):
        self.assertEqual(self.s.delta('the gate way','the gateway','The gate way'),'harm')
        self.assertEqual(self.s.delta('the gate way','the gateway','The gateway'),'help')
        self.assertEqual(self.s.delta('DNS','D N S','D N S'),'format')
        self.assertFalse(self.s.hit(['PO'],'Please import a file'))
        self.assertTrue(self.s.hit(['PO'],'购买 P.O. 编号'))

    def test_log_attribution(self):
        events=[{'i':0,'src':'The lost function changed.'},{'i':1,'src':'The light works.'}]
        aliases={0:{'thelostfunctionchanged','thelostfunction'},1:{'thelightworks'}}
        corr=[{'raw':'The lost function','corrected':'The loss function'},
              {'raw':'The lost function changed','corrected':'The loss function changed'},
              {'raw':'Unsent','corrected':'Unknown'}]
        calls=[dict(prompt='〖待翻译文本〗\nThe loss function',final=False,answer='损失函数'),
               dict(prompt='loss function 翻译成 损失函数\n〖待翻译文本〗\nThe loss function changed.',final=True,answer='损失函数变了。')]
        edits,sent,unassigned,unmatched=self.s.align(events,aliases,corr,calls)
        self.assertEqual([e['phase'] for e in edits[0]],['preview','final'])
        self.assertEqual(len(sent[0]),1)
        self.assertFalse(unmatched)
        self.assertEqual(len(unassigned),1)

    def test_frozen_source_not_duplicated_from_earlier_suites(self):
        rows=self.s.labels()
        self.assertEqual(sum(map(len,rows.values())),120)
        phrases={self.s.packed(s) for r in rows['rail'] for s in [r['text'], *r['history']]}
        self.assertEqual(len(phrases),148)
        paths = [MODULE.parent.parent / 'industries' / f'{name}.tsv'
                 for name in ('hard', 'holdout', 'freshcheck', 'unseen')]
        extra = self.s.ROOT.parent / 'extra' / 'source.tsv'
        if extra.is_file():
            paths.append(extra)
        for path in paths:
            old = {self.s.packed(s) for line in path.read_text('utf8').splitlines()
                   for s in line.split('|')[6:]}
            self.assertFalse(phrases & old, path.name)


    def test_hash_pin_and_uniform_rate_distribution(self):
        data=self.plan
        self.assertEqual(self.plan['sha256_source'],self.s.sha((MODULE.parent/'source.tsv').read_text('utf8').encode('utf8')))
        for section in data['scenes']:
            samples=section['samples']
            for pro,daily in zip(samples[::2],samples[1::2]):
                self.assertEqual(pro['rate'],daily['rate'])
                self.assertNotEqual(pro['side'],daily['side'])
                self.assertEqual(pro['tag'],daily['tag'])
            for kind in ('pro','daily'):
                self.assertEqual(sum(bool(t['history']) for t in samples if t['kind']==kind),14)

    def test_alternatives_have_no_conflicting_labels(self):
        for items in self.s.labels().values():
            for t in items:
                for accepted in t['accept']:
                    self.assertFalse(self.s.hit(t['forbid'],accepted))
                    self.assertTrue(self.s.flags(t,t['text'],accepted,[],[])['hit'])
                for blocked in t['forbid']:
                    res=self.s.flags(t,t['text'],blocked,[blocked],[])
                    self.assertTrue(res['wrong'])
                    self.assertTrue(res['hint_wrong'])
                    self.assertFalse(res['hit'])

    def test_context_lane_and_gap(self):
        plan=self.plan
        for section in plan['scenes']:
            blob=(self.s.ROOT/section['pcm']).read_bytes() if self.rendered else None
            for sample in section['samples']:
                if not sample['history']:
                    continue
                channel=sample['side']
                first=int(sample['history_start']*16000)*4
                last=round(sample['history_end']*16000)*4
                start=round(sample['start']*16000)*4
                self.assertEqual(start-last,160000)
                self.assertTrue(0<=first<last<start)
                self.assertTrue(0<=channel<=1)
                self.assertEqual(len(sample['history_audio']),64)
                if blob is not None:
                    self.assertTrue(any(blob[first+channel*2:last:4]))
                    self.assertFalse(any(blob[last+channel*2:start:4]))
                    self.assertFalse(any(blob[last+channel*2+1:start:4]))

    def test_disciplines_and_sides(self):
        from collections import Counter
        rows=self.s.labels()['rail']
        self.assertEqual(len(set(q['discipline'] for q in rows)),12)
        for role in ['pro','daily']:
            subset=[r for r in rows if r['kind']==role]
            self.assertEqual(set(Counter(r['discipline'] for r in subset).values()),{5})
            self.assertEqual(Counter(r['tag'] for r in subset),dict(compound=22,sense=12,context=14,pronunciation=12))
            self.assertEqual({r['rate'] for r in subset},{0})
        self.assertEqual(self.plan['scenes'][0]['seconds'],473)

    def test_coverage_counts_missing_rows_as_misses(self):
        row=self.plan['scenes'][0]['samples'][0]
        result=self.s.grade(row,[],{},{},"rail")
        self.assertFalse(result['hit'])
        self.assertFalse(result['has_src'])
        self.assertFalse(result['call_complete'])
        self.assertFalse(result['has_dst'])
        self.assertIsNone(result['first_mt_ms'])

if __name__=='__main__': unittest.main()
