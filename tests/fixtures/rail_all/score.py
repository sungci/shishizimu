"""Evaluate the frozen speech challenge without invoking any model or server.

Usage: python -B -X utf8 tests/fixtures/rail_all/score.py RY5 RZ5
Reports go to the local benchmark directory. Never edits the immutable labels or replay logs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from generate import ROOT,DOMAINS,checkplan,labels,check,sha
LAB=ROOT.parent
import rail_frames as ev
PLAN_SHA='c490ca3ca84b7dbd154b6b4135bcbe74365c890eb582b73893d263da325259bd'
LAT=('first_src_ms','first_mt_ms','first_preview_ms','seal_ms','final_ms')

def packed(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())

def english(terms,text):
    # Keep lexical boundaries. Treat spoken/spaced initialisms and punctuation equivalently.
    for term in terms:
        if term.isupper() and term.isascii() and term.isalpha():
            pattern=r"[\W_]*".join(map(re.escape,term))
        else:
            pattern=r"[\W_]+".join(re.escape(w) for w in re.findall(r'[a-z0-9]+',term.lower()))
        if pattern and re.search(r'(?<![a-z0-9])'+pattern+r'(?![a-z0-9])',text,re.I):
            return True
    return False

def hit(labels,phrase):
    hay=packed(phrase)
    return any(english([word],phrase) if word.isascii() else bool(packed(word) and packed(word) in hay)
               for word in labels)

def distance(raw,ref):
    # Levenshtein cost to the closest contiguous reference segment. Corrections can
    # be previews, so matching the unspoken suffix as a deletion would be biased.
    previous=[0]*(len(ref)+1)
    for i,x in enumerate(raw,1):
        row=[i]
        for j,y in enumerate(ref,1):
            row.append(min(previous[j]+1,row[-1]+1,previous[j-1]+int(x!=y)))
        previous=row
    return min(previous)

def spoken(text):
    # Preserve lexical word boundaries, normalize only punctuation and spelled-out initials.
    phrase=' '.join(re.findall(r'[a-z0-9]+|[\u4e00-\u9fff]+',unicodedata.normalize('NFKC',text).casefold()))
    return re.sub(r'\b(?:[a-z] ){1,6}[a-z]\b',lambda m:m[0].replace(' ',''),phrase)

def delta(raw,corrected,reference):
    a,b,ref=map(spoken,(raw,corrected,reference))
    if a==b:
        return 'format'
    cost=distance(b,ref)-distance(a,ref)
    return 'harm' if cost>0 else 'help' if cost<0 else 'tie'

def locate(aliases,source):
    key=packed(source)
    if not key: return []
    direct=[i for i,versions in aliases.items() if key in versions]
    if direct: return direct
    if len(key)<5: return []
    return [i for i,versions in aliases.items() if any(key in v for v in versions)]

def match(events,sample):
    return [e for e in events if e['track']==ev.LANES[sample['side']] and
            sample['start']-.3<=e['audio_end']<=sample['end']+1.5]

def flags(trial,src,dst,hints,changes):
    allowed,blocked=trial['accept'],trial['forbid']
    wrong=hit(blocked,dst)
    helpful=any(x['result']=='help' for x in changes)
    harmful=any(x['result']=='harm' for x in changes)
    return dict(hit=hit(allowed,dst) and not wrong,wrong=wrong,asr_term=english(trial['terms'],src),
                hint_hit=any(hit(allowed,x) for x in hints),
                hint_wrong=any(hit(blocked,x) for x in hints),
                corrected=bool(changes),beneficial=helpful,harmful=harmful,
                nonformat=any(x['result']!='format' for x in changes))

def readlines(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(s) for s in f if s.strip()]

def calltext(call):
    return call['prompt'].rsplit('〖待翻译文本〗',1)[-1].strip()

def hints(prompt):
    return [line.split(" 翻译成 ",1)[1].strip() for line in prompt.splitlines() if " 翻译成 " in line]

def align(events,aliases,corrections,calls):
    # line ids come from actual /watch frames, including previews. A rewrite
    # contributes to final statistics only if its modified text reached a final request.
    finals={e['i']:{packed(e['src'])} for e in events if e['src']}
    sent=defaultdict(list)
    changed=defaultdict(list)
    unassigned=[]
    for c in corrections:
        indices=locate(aliases,c['raw'])
        if len(indices)!=1:
            unassigned.append(dict(raw=c['raw'],corrected=c['corrected'],indices=indices))
            continue
        i=indices[0]
        target=packed(c['corrected'])
        stages=set()
        for call in calls:
            if target==packed(calltext(call)):
                if call['final'] and locate(finals,c['raw'])==[i]:
                    stages.add('final')
                    finals[i].add(target)
                elif not call['final']:
                    stages.add('preview')
        if not stages:
            stages.add('unsent')
        for phase in sorted(stages):
            change=dict(raw=c['raw'],corrected=c['corrected'],phase=phase)
            if change not in changed[i]:
                changed[i].append(change)
    unmatched_calls=[]
    for call in calls:
        if not call['final'] or 'answer' not in call:
            continue
        text=calltext(call)
        indices=locate(finals,text)
        if len(indices)!=1:
            unmatched_calls.append(dict(source=text,indices=indices))
            continue
        sent[indices[0]].append(call)
    return changed,sent,unassigned,unmatched_calls

def grade(trial,selected,changed,sent,scene):
    src=' '.join(e['src'] for e in selected).strip()
    dst=''.join(e['dst'] for e in selected)
    indices=[e['i'] for e in selected]
    actual=[c for i in indices for c in sent[i]]
    actual_terms=[h for c in actual for h in hints(c['prompt'])]
    all_edits=[dict(edit,result=delta(edit['raw'],edit['corrected'],trial['text']))
               for i in indices for edit in changed[i]]
    edits=[u for u in all_edits if u['phase']=='final']
    preview=[u for u in all_edits if u['phase']=='preview']
    return dict(id=trial['id'],scene=scene,discipline=trial['discipline'],kind=trial['kind'],tag=trial['tag'],side=trial['side'],
                context=bool(trial['history']),reference=trial['text'],terms=trial['terms'],
                accept=trial['accept'],forbid=trial['forbid'],rows=indices,
                asr=src,translation=dst,hints=actual_terms,
                inputs=[calltext(c) for c in actual],edits=all_edits,
                **flags(trial,src,dst,actual_terms,edits),
                has_src=bool(src),has_dst=bool(dst),has_call=bool(actual),
                call_complete=bool(indices) and all(sent[i] for i in indices),
                preview_changed=bool(preview),preview_harm=any(v['result']=='harm' for v in preview),
                first_src_ms=ev.ms(ev.earliest([e['first'] for e in selected]),trial['start']),
                first_mt_ms=ev.ms(ev.earliest([e['first_mt'] for e in selected]),trial['start']),
                first_preview_ms=ev.ms(ev.earliest([e['preview'] for e in selected]),trial['start']),
                seal_ms=ev.ms(ev.latest([e['seal'] for e in selected]),trial['end']),
                final_ms=ev.ms(ev.latest([e['final'] for e in selected]),trial['end']))

def verify_replay(directory,scene):
    manifest=ev.read(directory/'manifest.json')
    check(manifest['audio']==scene['sha256'] and manifest['duration']==scene['seconds'],'Wrong audio')
    check(manifest['model']==ev.MODEL_SHA and manifest['args']==ev.ARGS,'Different model configuration')
    check(f"glossaries/{scene['glossary']}.txt" in manifest['files'],'Scene glossary was not packaged')
    check(ev.read(directory/'handshake.json')['independent_tracks'],'Not dual track')
    for name in ('health','health-end'):
        health=ev.read(directory/(name+'.json'))
        check(health['glossary']==scene['glossary'] and health['glossary_count']>0,'Different glossary')
        check(all(health.get(k)==v for k,v in ev.EXPECTED_META.items()),'Different live configuration')
        check(health['asr_scheduler']['mode']=='performance','Scheduler changed')
        check(not health.get('mt_degraded') and not health.get('mt_failed'),'MT error')
    done=ev.read(directory/'done.json')
    check(done['synced'] and not done['ack']['untranslated'] and done['n']==(scene['seconds']*64000+2047)//2048,'Replay incomplete')
    check(ev.read(directory/'watch.json')==ev.read(directory/'final.json'),'Different watched and finalized data')
    return manifest,done

def one_scene(directory,scene):
    manifest,done=verify_replay(directory,scene)
    aliases=defaultdict(set)
    def capture(state,changed,frame):
        for i in changed:
            if i<len(state) and state[i].get('track') in ev.LANES:
                aliases[i].add(packed(state[i].get('text','')))
    events,meta=ev.observe(directory,frame_hook=capture)
    check(meta['watch_rows']==done['rows'],'Incomplete observer')
    journal=ev.read(directory/'final.json')
    check(all(journal[e['i']]['text'].strip()==e['src'] for e in events),'ASR mismatches at drain')
    calls=readlines(directory/'calls.jsonl')
    corrections=readlines(directory/'corrections.jsonl')
    changed,sent,unassigned,unmatched=align(events,aliases,corrections,calls)
    used=set()
    rows=[]
    for trial in scene['samples']:
        selected=match(events,trial)
        check(not (used&{e['i'] for e in selected}),'An ASR row matched more than one trial')
        used.update(e['i'] for e in selected)
        rows.append(grade(trial,selected,changed,sent,scene['id']))
    audit=dict(seconds=scene['seconds'],drain_ms=round(done['drain_seconds']*1000,1),
               audio=manifest['audio'],app=manifest['app'],correction_calls=len(corrections),
               observed=len(events),target_lines=len(used),unassigned_rewrites=unassigned,
               other_rewrites={i:v for i,v in changed.items() if i not in used},
               unmatched_final_calls=unmatched)
    return rows,audit,manifest

def group(rows):
    fields=('has_src','has_dst','has_call','call_complete','asr_term','hit','wrong','hint_hit','hint_wrong',
            'corrected','nonformat','beneficial','harmful','preview_changed','preview_harm')
    return dict(n=len(rows),**{k:sum(bool(r[k]) for r in rows) for k in fields})

def aggregate(rows):
    def sub(kind):
        return group([r for r in rows if r['kind']==kind])
    return dict(pro=sub('pro'),daily=sub('daily'),all=group(rows),
                latency={f:ev.stats(r[f] for r in rows) for f in LAT})

def write(path,obj):
    text=json.dumps(obj,ensure_ascii=False,indent=1)+'\n'
    if path.exists():
        check(path.read_text('utf8')==text,'Existing result differs '+path.name)
    else:
        with path.open('x',encoding='utf8',newline='\n') as out:
            out.write(text)

def score(name,scenes):
    check(re.fullmatch(r'[A-Za-z0-9]+',name) is not None,'Use a simple replay tag')
    run=LAB/name
    check(run.resolve(strict=True)==run,'Unexpected replay folder')
    records=[]
    checks={}
    manifest_first=None
    for scene in scenes:
        folder=run/scene['id']
        check(folder.resolve(strict=True)==folder,'Unexpected replay directory')
        rows,audit,manifest=one_scene(folder,scene)
        if manifest_first is None:
            manifest_first=manifest
        check(all(manifest[k]==manifest_first[k] for k in ['app','model','args','files']),'Mixed builds in one arm')
        records.extend(rows)
        checks[scene['id']]=audit
    digest=sha(json.dumps(manifest_first['files'],sort_keys=True,separators=(',',':')).encode('utf8'))
    counts=aggregate(records)
    result=dict(tag=name,plan=PLAN_SHA,files=digest,model=manifest_first['model'],app=manifest_first['app'],
                **counts,by_scene={key:aggregate([r for r in records if r['scene']==key]) for key in checks},
                by_discipline={key:aggregate([r for r in records if r['discipline']==key])
                               for key in sorted({r['discipline'] for r in records})},
                by_tag={tag:aggregate([r for r in records if r['tag']==tag]) for tag in sorted({r['tag'] for r in records})},
                with_history=aggregate([r for r in records if r['context']]),audit=checks)
    suffix='' if len(scenes)==len(DOMAINS) else '-partial'
    prefix=name+suffix
    write(ROOT/(prefix+'-summary.json'),result)
    write(ROOT/(prefix+'-details.json'),records)
    from io import StringIO
    buf=StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(records[0]))
    writer.writeheader()
    for r in records:
        writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
    spreadsheet=ROOT/(prefix+'-trials.csv')
    encoded=buf.getvalue().encode('utf-8-sig')
    if spreadsheet.exists():
        check(spreadsheet.read_bytes()==encoded,'Existing CSV differs '+spreadsheet.name)
    else:
        with spreadsheet.open('xb') as f:
            f.write(encoded)
    print(name, json.dumps(counts,ensure_ascii=False))
    print('unassigned changes',sum(len(a['unassigned_rewrites']) for a in checks.values()),
          'unmatched final calls',sum(len(a['unmatched_final_calls']) for a in checks.values()))
    return records

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+')
    parser.add_argument('--scenes',nargs='+',choices=list(DOMAINS))
    opts=parser.parse_args()
    check(sha((ROOT/'plan.json').read_bytes())==PLAN_SHA,'Plan hash mismatch')
    plan=checkplan()
    selected=[s for s in plan['scenes'] if not opts.scenes or s['id'] in opts.scenes]
    for tag in opts.runs:
        score(tag,selected)

if __name__=='__main__':
    main()
