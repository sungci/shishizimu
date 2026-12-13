// Run under Node with locally installed Playwright and Chromium, from the repository root.
// Same network guards as tests/browser_tail.cjs. All inputs and meeting data are synthetic.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, "..", 'subtitle.html'), 'utf8');


async function run() {
  const browser = await chromium.launch({headless:true});
  try {
    const context = await browser.newContext({serviceWorkers:'block', viewport:{width:1366, height:768}});
    const failures = [];
    await context.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.origin === 'http://127.0.0.1:7999' && route.request().method() === 'GET') {
        if (url.pathname === '/subtitle') return route.fulfill({contentType:'text/html; charset=utf-8', body:html});
        if (url.pathname === '/health') return route.fulfill({json:{
          engine:true, asr_lang:'auto', asr_device:'cpu', asr_model:'small', target:'双语互译',
          mt_degraded:false, glossaries:[],
        }});
      }
      failures.push('unexpected HTTP request ' + url.pathname);
      return route.abort();
    });
    await context.routeWebSocket('**/*', socket => {
      failures.push('unexpected WebSocket');
      return socket.close();
    });
    await context.addInitScript(() => {
      const deny = () => { throw Error('unexpected capture'); };
      Object.defineProperty(navigator, 'mediaDevices', {value:{getUserMedia:deny, getDisplayMedia:deny}});
    });
    const page = await context.newPage();
    page.on('pageerror', error => failures.push(error.message));

    await page.goto('http://127.0.0.1:7999/subtitle');
    const stats = await page.evaluate(() => {
      const out = {};
      const test = (name, ok, x) => {
        const prop = out[name] ??= {tested:0,failures:0,examples:[]};
        prop.tested++;
        if (!ok) {prop.failures++;if(prop.examples.length<2)prop.examples.push(x)}
      };
      for (const rate of [8000, 16000, 22050, 44100, 48000, 96000]) {
        const resample = createResampler(rate);
        let input = 0, output = 0;
        for (const size of [2048,2048,2048,1,17,441,1024,4096]) {
          const samples = resample(new Float32Array(size).fill(0.5));
          input += size;
          output += samples.length;
          test('A05_fractional_audio_clock', output === Math.floor(input*16000/rate)
            && samples.every(s=>s===0.5), [rate,input,output]);
        }
      }
      for (const rate of [8000, 16000, 22050, 44100, 48000, 96000]) {
        const signal = Float32Array.from({length:8192}, (_,i)=>Math.sin(i*0.03));
        const whole = createResampler(rate)(signal);
        for (const block of [1,7,127,128,2048]) {
          const convert = createResampler(rate);
          let offset = 0, ok = true;
          for (let j=0;j<signal.length;j+=block) {
            for (const s of convert(signal.subarray(j,j+block))) {
              if (Math.abs(s-whole[offset++]) > 1e-6) ok=false;
            }
          }
          test('A06_block_independent_audio',ok && offset===whole.length,[rate,block,offset]);
        }
      }
      const row = i => ({speaker:1,start:String(i*3),text:'已确认第'+i+'项。'});
      for (const count of [1,7,119,120,121,1200]) {
        clearRenderedSubtitles();
        const submitted = Array.from({length:count},(_,i)=>row(i));
        renderLines(submitted);
        const cards = [...stage.querySelectorAll('.seg')];
        test('F01_immediate_visible',cards.length===Math.min(count,120) && cards.at(-1).querySelector('.src').textContent===row(count-1).text,count);
        for (const pos of new Set([0,count-1,Math.max(0,count-121),Math.max(0,count-100)])){
          const edited={...row(pos),translation:'Task '+pos};
          submitted[pos]=edited;
          renderLines([],'',count,[[pos,edited]]);
          test('F02_patch_all_history',JSON.stringify(transcript.lines)===JSON.stringify(submitted),[count,pos]);
          const visible=[...stage.querySelectorAll('.seg')];
          test('F03_preserve_DOM_order',visible.every((v,i)=>v===cards[i]&&v.querySelector('.src').textContent===submitted[count-visible.length+i].text),[count,pos]);
        }
      }
      for(const pre of ['成本5','库存125','本周预算500']) {
        for(const suffix of ['0元','.50元','．50元','，000元','万元','，不，改为10元']) {
          clearRenderedSubtitles();
          const previous={speaker:1,start:'10',text:pre,translation:'old value'};
          renderLines([previous]);
          renderLines([{...previous,translation:'',text:pre+suffix,preview:previous}]);
          const el=stage.querySelector('.seg');
          test('F04_no_stale_amount',el.querySelector('.dst').textContent!=='old value',[pre,suffix]);
          test('F05_no_source_rollback',el.querySelector('.src').textContent===pre+suffix,[pre,suffix]);
        }
      }
      for (const suffix of ['正在补全','提醒','多'.repeat(256)]) {
        clearRenderedSubtitles();
        renderLines([{speaker:1,text:'今天我们讨论'}],suffix);
        renderLines([{speaker:1,text:'今天我们讨论',refined_text:'今天我们讨论。',translation:'Today'}],suffix);
        const interim=stage.querySelector('.live-source');
        test('F06_revisions',interim && interim.textContent.endsWith(suffix.slice(-20)) && interim.textContent.length<=41, suffix.length);
        finishPairs();
        test('F07_no_draft_after_stop',!stage.querySelector('.live-source'),suffix.length);
      }
      // Editing an off-screen translation must not repaint 120 visible cards.
      clearRenderedSubtitles();
      const history = Array.from({length:1200}, (_,i)=>row(i));
      renderLines(history);
      let painted = 0;
      const original = showSource;
      showSource = (...args) => { painted++; return original(...args); };
      try {
        for (const idx of [0,10,1079,1080,1151,1198]) {
          painted = 0;
          const patch = {...row(idx),translation:'Backfilled ' + idx};
          renderLines([row(1199)], '', 1199, [[idx,patch]]);
          test('F09_sparse_backfill', painted <= 3 && transcript.lines[idx] === patch, [idx,painted]);
        }
      } finally { showSource = original; }
      const timings={};
      for(const backlog of [0,25,300,1199]){
        clearRenderedSubtitles();
        const start=1199-backlog;
        const rows=Array.from({length:1200},(_,i)=>i>=start? row(i):{...row(i),translation:'translated '+i});
        renderLines(rows);
        const cost=[];
        for(let i=0;i<70;i++){
          const next=[{...row(1199),text:'当前识别'+i}];
          const t=performance.now();
          renderLines(next,'最新',1199);
          const bottom=stage.querySelector('.seg:last-child .src') || [...stage.querySelectorAll('.seg .src')].at(-1);
          const box=bottom.getBoundingClientRect();
          if(i>=10)cost.push(performance.now()-t);
          test('F08_tail',bottom.textContent.includes('当前识别'+i) && box.height>0,[backlog,i]);
        }
        cost.sort((a,b)=>a-b);
        timings[backlog]={p50_ms:cost[29],p95_ms:cost[56]};
      }
      return {out,timings};
    });
    assert.deepEqual(failures,[]);
    console.log(JSON.stringify(stats));
    if (Object.values(stats.out).some(x=>x.failures)) process.exitCode=1;
  } finally {await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=2});
