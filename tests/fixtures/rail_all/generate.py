"""Build the original dual-track rail speech suite with offline Windows SAPI.

The current file and source.tsv can live in the fixed tests directory or
in the local benchmark directory. The output is never put inside a deployment.
"""
from __future__ import annotations
from array import array
import base64
import hashlib
import json
from pathlib import Path
import math
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE if HERE.name=='railall' else HERE.parents[2]/'build/g32/eng/railall'
LABELS=HERE/'source.tsv'
SHA='559442788d104e4fda5a34b2e608ba684a29cc5fcb2e3b05db04a48faf528b74'
PLAN=ROOT/'plan.json'
DOMAINS={'rail':'铁道工程'}
DISCIPLINES=('survey','earthworks','bridges','tunnels','track','yards',
             'vehicles','traction','power','signals','telecom','operations')
RATE=16000
VOICE="Microsoft Zira Desktop"
# Match the previous Windows SAPI renderer. No sound card access.
PS=r"""
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$fmt=[System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)
$v=[System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $v.SelectVoice('Microsoft Zira Desktop')
    if ($v.Voice.Name -ne 'Microsoft Zira Desktop') {throw 'Unexpected speech synthesizer'}
    $v.Volume=100
    $v.SetOutputToNull()
    $items=[Console]::In.ReadToEnd() | ConvertFrom-Json
    foreach($item in $items) {
        $v.Rate=$item.rate
        $buf=[System.IO.MemoryStream]::new()
        try {
            $v.SetOutputToAudioStream($buf,$fmt)
            $v.Speak([string]$item.text)
            $v.SetOutputToNull()
            [Console]::Out.WriteLine($item.id + ' ' + [Convert]::ToBase64String($buf.ToArray()))
        } finally { $buf.Dispose() }
    }
} finally { $v.Dispose() }
"""

def check(cond,msg):
    if not cond:
        raise ValueError(msg)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def norm(t):
    return re.sub('[^a-z0-9]', '', t.lower())

def labels():
    check(sha(LABELS.read_text('utf8').encode('utf8'))==SHA,'Unfrozen labels')
    data={key:[] for key in DOMAINS}
    seen=set()
    for row in LABELS.read_text('utf8').splitlines():
        discipline,tag,positive,targets,accept,forbid,text,*history=row.split('|')
        scene='rail'
        check(discipline in DISCIPLINES and tag in ('pronunciation','context','sense','compound'),row)
        check((tag=='context')==bool(history),row)
        check(positive in ('+','-') and len(history)<=1, row)
        i=len(data[scene])
        check((i%2==0)==(positive=='+'),row)
        check(any(norm(t) in norm(text) for t in targets.split('/')),row)
        check(norm(text) not in seen and norm(text),row)
        seen.add(norm(text))
        role='pro' if positive=='+' else 'daily'
        trial=dict(id=f'{scene}-{i//2+1:02d}-{role}',kind=role,tag=tag,
                   side=(i%2+i//2)%2,rate=0,discipline=discipline,
                   text=text,history=history,terms=targets.split('/'),
                   accept=accept.split('/'),forbid=forbid.split('/'))
        data[scene].append(trial)
    rows=data['rail']
    check(len(rows)==120 and len(seen)==120,'Expected 120 distinct targets')
    for j,(a,b) in enumerate(zip(rows[::2],rows[1::2])):
        check(a['discipline']==b['discipline']==DISCIPLINES[j//5],'Wrong discipline order')
        check(a['tag']==b['tag'] and a['side']!=b['side'],'Unbalanced pair')
    for trial in rows:
        check(all(trial['accept']) and all(trial['forbid']),trial['id'])
        check(not any(f in word for f in trial['forbid'] for word in trial['accept']),trial['id'])
        for source in trial['history']:
            check(norm(source) and norm(source) not in seen,trial['id'])
            seen.add(norm(source))
    check(len(seen)==148,'Expected 28 distinct context sentences')
    return data

def render(data):
    tasks=[]
    for trials in data.values():
        for t in trials:
            if t['history']:
                tasks.append(dict(id=t['id']+'_before',rate=t['rate'],text=t['history'][0]))
            tasks.append(dict(id=t['id'],rate=t['rate'],text=t['text']))
    call=['pwsh.exe','-NonInteractive','-NoProfile','-EncodedCommand',
          base64.b64encode(PS.encode('utf-16-le')).decode('ascii')]
    run=subprocess.run(call,input=json.dumps(tasks).encode('ascii'),cwd=ROOT,check=True,stdout=subprocess.PIPE,
                       timeout=240,creationflags=subprocess.CREATE_NO_WINDOW)
    table={}
    for task,packet in zip(tasks,run.stdout.splitlines(),strict=True):
        name,chunk=packet.split(b' ',1)
        ident=task['id']
        check(name.decode('ascii')==ident,'Wrong sample order')
        src=array('h',base64.b64decode(chunk,validate=True))
        peak=max(map(abs,src))
        check(256<peak<32767 and len(src)>RATE,'Silent or clipped speech '+ident)
        # Match previous peak level and keep the complete original utterance.
        table[ident]=array('h',(round(26028*x/peak) for x in src)).tobytes()
    check(len(table)==len(tasks),'Repeated sample id')
    return table

def assemble(data,table):
    scenes=[]
    payloads={}
    for key,rows in data.items():
        tracks=[bytearray(),bytearray()]
        times=[]
        for left,right in zip(rows[::2],rows[1::2]):
            for trial in (left,right):
                lane=tracks[trial['side']]
                lane.extend(bytes(32000))
                if trial['history']:
                    trial['history_start']=len(lane)/32000
                    lane.extend(table[trial['id']+'_before'])
                    trial['history_end']=len(lane)/32000
                    trial['history_audio']=sha(table[trial['id']+'_before'])
                    lane.extend(bytes(80000))
                trial['start']=len(lane)/32000
                audio=table[trial['id']]
                lane.extend(audio)
                trial['end']=len(lane)/32000
                trial['audio']=sha(audio)
                times.append(trial)
            edge=max(map(len,tracks))+64000
            for lane in tracks:
                lane.extend(bytes(edge-len(lane)))
        secs=math.ceil(len(tracks[0])/32000.)
        blob=bytearray(64000*secs)
        for side,channel in enumerate(tracks):
            blob[2*side:2*len(channel):4]=channel[0::2]
            blob[2*side+1:2*len(channel):4]=channel[1::2]
        payloads[key]=blob
        scenes.append(dict(id=key,glossary=DOMAINS[key],pcm=f'{key}.pcm',
                           seconds=secs,sha256=sha(blob),samples=times))
    return dict(sha256_source=SHA,rate=RATE,format='s16le',voice=VOICE,lanes=['system','mic'],scenes=scenes),payloads

def checkplan():
    data=labels()
    raw=PLAN.read_bytes()
    check((ROOT/'plan.sha256').read_text('ascii').strip()==sha(raw),'Changed plan')
    plan=json.loads(raw)
    check(plan['sha256_source']==SHA and plan['rate']==RATE and plan['format']=='s16le' and plan['voice']==VOICE and plan['lanes']==['system','mic'],'Format changed')
    check([j['id'] for j in plan['scenes']]==list(DOMAINS),'Wrong domains')
    for item in plan['scenes']:
        key=item['id']
        check(item['glossary']==DOMAINS[key] and item['pcm']==key+'.pcm',key)
        blob=(ROOT/item['pcm']).read_bytes()
        check(len(blob)==64000*item['seconds'] and sha(blob)==item['sha256'],key)
        last=[-2.,-2.]
        for e,r in zip(item['samples'],data[key],strict=True):
            check(all(e[k]==v for k,v in r.items()),'Label drift '+r['id'])
            j=e['side']
            check(e.get('history_start',e['start'])>=last[j]+2.99,'Incorrect spacing')
            last[j]=e['end']
            lo,hi=round(e['start']*RATE)*4,round(e['end']*RATE)*4
            audio=bytearray((hi-lo)//2)
            audio[0::2]=blob[lo+j*2:hi:4]
            audio[1::2]=blob[lo+j*2+1:hi:4]
            check(sha(audio)==e['audio'],'Lane mismatch '+r['id'])
            if e['history']:
                left=round(e['history_start']*RATE)*4
                right=round(e['history_end']*RATE)*4
                clip=bytearray((right-left)//2)
                clip[0::2]=blob[left+j*2:right:4]
                clip[1::2]=blob[left+j*2+1:right:4]
                check(sha(clip)==e['history_audio'],'History lane mismatch '+r['id'])
        check(300<=item['seconds']<=600,'Unexpected clip duration')
    return plan

def main():
    if sys.argv[1:]==['--verify']:
        plan=checkplan()
    else:
        check(not sys.argv[1:] and not PLAN.exists(),'Already generated, use --verify')
        check(sys.byteorder=='little','Expected little endian')
        data=labels()
        ROOT.mkdir(parents=True,exist_ok=True)
        plan,chunks=assemble(data,render(data))
        check(all(300<=q['seconds']<=600 for q in plan['scenes']),'Unexpected duration')
        for key,blob in chunks.items():
            with (ROOT/f'{key}.pcm').open('xb') as f:
                f.write(blob)
        with PLAN.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(plan,ensure_ascii=False,indent=1)+'\n')
        with (ROOT/'plan.sha256').open('x',encoding='ascii') as f:
            f.write(sha(PLAN.read_bytes())+'\n')
        plan=checkplan()
    print(sha(PLAN.read_bytes()),[(s['id'],s['seconds'],len(s['samples'])) for s in plan['scenes']])

if __name__=='__main__':
    main()
