// node tests/browser_tail.cjs  (same Playwright and Chromium as browser_smoke.cjs)
// Only synthetic incremental frames. Never connect to a meeting or open a capture device.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, '..', 'subtitle.html'), 'utf8');

const opening = {speaker:1, start:'00:00:00', text:'今天整理绘本。', translation:'Today we sort picture books.'};
const tail = (text, translation = '', preview) => ({speaker:2, start:'00:00:05', text, translation, preview});
const prefix = '午后图书馆会把绘本按颜色分组，志愿者负责整理纸盒，老师带着小朋友核对书架上的标签，'
  + '然后大家一起选出喜欢的故事，在窗边画下故事里的小动物，最后把当天整理过的绘本重新放回书架，按原有编号排好';
const original = tail(prefix, 'At the library we group books by color, sort boxes, check labels, choose stories, '
  + 'draw the animals and put the books back in number order.');
const partial = tail(prefix + '，再核对每一张', original.translation + ' Then check each');
const final = tail(partial.text + '卡', partial.translation + ' card.');
assert.deepEqual([original, partial, final].map(line => line.text.length), [93, 100, 101]);

async function run() {
  const browser = await chromium.launch({headless:true});
  try {
    const context = await browser.newContext({serviceWorkers:'block', viewport:{width:864, height:1488}});
    const failures = [];
    let exported;
    const config = {asr_lang:'auto',asr_model:'x-asr-160',mt_stream:true};
    await context.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.origin === 'http://127.0.0.1:7999' && url.pathname === '/config' && route.request().method() === 'POST') {
        Object.assign(config, route.request().postDataJSON());
        return route.fulfill({json:{ok:true, ...config}});
      }
      if (url.origin === 'http://127.0.0.1:7999' && route.request().method() === 'GET') {
        if (url.pathname === '/subtitle') return route.fulfill({contentType:'text/html; charset=utf-8', body:html});
        if (url.pathname === '/health') return route.fulfill({json:{
          engine:true, asr_lang:'auto', asr_device:'cpu', asr_model:'small', target:'双语互译',
          mt_degraded:false, glossaries:[], ...config,
        }});
      }
      if (url.origin === 'http://127.0.0.1:7999' && url.pathname === '/export/defaults')
        return route.fulfill({json:{directory:'test', parts:[], has_current:true}});
      if (url.origin === 'http://127.0.0.1:7999' && url.pathname === '/export' && route.request().method() === 'POST') {
        exported = route.request().postDataJSON();
        return route.fulfill({json:{ok:true, count:1, path:'test.docx'}});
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
    await page.clock.install({time:new Date('2026-01-01T00:00:00Z')});
    await page.clock.pauseAt(new Date('2026-01-01T00:00:10Z'));
    await page.goto('http://127.0.0.1:7999/subtitle');

    const reset = epoch => page.evaluate(id => { clearRenderedSubtitles(); beginSession(id); }, epoch);
    const render = (...args) => page.evaluate(frame => renderLines(...frame), args);
    const edit = line => render([], '', 2, [[1, line]]);
    const finish = () => page.evaluate(() => finishPairs());
    const read = () => page.evaluate(() => {
      const visible = node => !!node?.getClientRects().length && getComputedStyle(node).visibility !== 'hidden';
      const text = node => visible(node) ? node.textContent : '';
      return {
        draft:text(document.querySelector('#liveBarText')),
        rows:[...document.querySelectorAll('#stage .seg')].filter(visible).map(row => ({
          src:text(row.querySelector('.src')), dst:text(row.querySelector('.dst')),
          waiting:visible(row.querySelector('.waiting')), preview:row.matches('.preview'),
        })),
      };
    });
    const matches = (row, line) => row && !row.waiting && row.src === line.text && row.dst === line.translation;
    // A bottom-aligned streaming line must not collapse between two MT responses.
    for (const width of [931,390,1366]) {
      await page.setViewportSize({width,height:680});
      await reset(width+50);
      const base=Array.from({length:18},(_,i)=>({...opening,start:String(i)}));
      const text='The station has a covered entrance for pedestr';
      const more=text+'ians';
      const tr='车站设有带顶棚的步行入口。'.repeat(5);
      const live={speaker:1,track:'system',start:'00:01:30',confirmed:false,text,
        preview:{text,translation:tr}};
      const snapshot=()=>page.evaluate(()=>{
        const row=[...stage.querySelectorAll('.seg')].at(-1);
        return {src:row.querySelector('.src').textContent,dst:row.querySelector('.dst').textContent,
          draft:row.classList.contains('preview'),height:row.getBoundingClientRect().height,
          top:stage.scrollTop,gap:stage.scrollHeight-stage.clientHeight-stage.scrollTop};
      });
      const push=async line=>{
        await render([line],'',base.length); await page.clock.runFor(34);return snapshot();
      };
      await render(base);
      const first=await push(live);
      const gap=await push({...live,text:more,preview:undefined});
      assert.equal(gap.src,more);
      assert.ok(gap.draft && gap.dst===tr,'short MT gap should not flash blank');
      assert.ok(Math.abs(first.top-gap.top)<2 && Math.abs(first.height-gap.height)<2);
      const next=await push({...live,text:more,preview:{text:more,translation:'车站设有带顶棚的步行入口。'}});
      assert.equal(next.dst,'车站设有带顶棚的步行入口。');
      const wait=await push({...live,text:more+'.',preview:undefined,confirmed:true});
      assert.ok(wait.draft && wait.dst===next.dst && wait.top>=first.top-1);
      const done=await push({...live,text:more+'.',confirmed:true,translation:'定稿。'});
      assert.ok(!done.draft && done.dst==='定稿。' && done.top>=first.top-1 && done.gap<2, JSON.stringify({width,first,wait,done}));
      await page.clock.runFor(1000);
      assert.equal((await snapshot()).dst,'定稿。');
      await push(live); await push({...live,text:more,preview:undefined});
      await page.clock.runFor(800);
      assert.equal((await snapshot()).dst,'','a delayed preview must expire');
      for (const [a,b] of [['We can','not proceed'],['We can','’t approve'],['The cost is 4','0 dollars'],
         ['The station en','trance is not safe'],['We will agree','d yesterday'],['The next rail','ing on the balcony'],
         ['The train leave','s on Monday'],['The price is',' forty dollars'],['费用为二','十元'],['今天上午','不收取费用'],['The platform num','ber is 12']]) {
        await push({...live,text:a,preview:{text:a,translation:'旧预译'}});
        const update=await push({...live,text:a+b,preview:undefined});
        assert.equal(update.dst,'',a+b);
      }
      for(const replacement of [{track:'mic'},{speaker:3},{start:'00:01:32'},{text:'A different sentence'}]){
        await push(live);
        const changed=await push({...live,text:more,preview:undefined,...replacement});
        assert.equal(changed.dst,'');
      }
      await push(live);
      const mic={...live,track:'mic',speaker:8,text:'计划周五发车',start:'00:01:31',
        preview:{text:'计划周五发车',translation:'Departure on Friday'}};
      await render([{...live,confirmed:true,preview:undefined},mic],'',base.length);
      await page.clock.runFor(34);
      const incoming=await snapshot();
      await render([], '', base.length+2, [[base.length,{...live,confirmed:true,translation:'定稿。'}]]);
      await page.clock.runFor(34);
      const settled=await snapshot();
      assert.equal(settled.dst,'Departure on Friday');
      assert.ok(settled.top>=incoming.top-1,'a late final on the other track lifted the current row');
      await push(live);
      await render([{...live,text:more,preview:undefined}], '',base.length,[], '', '',false,'version2');
      assert.equal((await snapshot()).dst,'','a glossary change must invalidate the display draft');
      await push(live);await push({...live,text:more,preview:undefined});
      await page.evaluate(()=>setMtDegraded(true));
      assert.equal((await snapshot()).dst,'');
      await page.evaluate(()=>setMtDegraded(false));
      await push(live);await push({...live,text:more,preview:undefined});
      await finish();
      assert.equal((await snapshot()).dst,'');
    }
    for (const width of [390, 864, 1366, 1920]) {
      await page.setViewportSize({width,height:800});
      await reset(width);
      for (const line of [original, partial, final]) {
        await render([opening, {...line, confirmed:false, translation:'',preview:original}], '', 0, [], '隐藏草译', prefix, true);
        const {rows}=await read();
        assert.ok(matches(rows[0],opening));
        assert.equal(rows[1].src,line.text);
        assert.equal(rows[1].dst,original.translation);
        assert.equal(rows[1].preview,true);
        assert.ok(!await page.locator('#stage').innerText().then(t=>t.includes('隐藏草译')));
      }
      await edit({...final,confirmed:true,translation:''});
      assert.ok((await read()).rows[1].waiting);
      await edit(final);
      assert.ok(matches((await read()).rows[1],final));
      await finish();
      assert.ok(matches((await read()).rows[1],final));
      await reset(width+1);
      const remote = {speaker:1, track:'system', start:'00:01:00', text:'We will meet on Friday',
        confirmed:false, preview:{text:'We will meet',translation:'我们将开会'}};
      const local = {speaker:8, track:'mic', start:'00:01:01', text:'请检查两条线路', confirmed:false,
        preview:{text:'请检查两条线路',translation:'Check both lines'}};
      await render([{...remote,preview:undefined},local]);
      const pendingWidth = await page.locator('.seg .src').first().evaluate(n=>n.getBoundingClientRect().width);
      await render([remote,local]);
      assert.equal(await page.locator('.seg .src').first().evaluate(n=>n.getBoundingClientRect().width),pendingWidth);
      assert.ok(await page.evaluate(() => liveBarText.getBoundingClientRect().left >=
        byId('draftWindow').getBoundingClientRect().left - 1), 'Preview status must fit the reading bar');
      await page.evaluate(() => {
        window.savedRows = [...stage.querySelectorAll('.seg')];
        window.savedSrc = savedRows[0].querySelector('.src');
        window.savedLocal = savedRows[1].innerHTML;
        window.srcWidth = savedSrc.getBoundingClientRect().width;
      });
      const remoteUpdate = {...remote, text:remote.text+' morning',
        preview:{text:remote.text,translation:'我们周五开会'}};
      await page.evaluate(() => preferTranslation(true));
      await render([], '', 2, [[0,remoteUpdate]]);
      const paired = (await read()).rows;
      assert.deepEqual(paired.map(r=>[r.src,r.dst,r.preview]),[
        [remoteUpdate.text,remoteUpdate.preview.translation,true],
        [local.text,local.preview.translation,true],
      ]);
      assert.ok(await page.evaluate(() => {
        const rows = [...stage.querySelectorAll('.seg')];
        return rows.every((r,i) => savedRows[i] === r) && savedSrc === rows[0].querySelector('.src') &&
          savedLocal === rows[1].innerHTML && savedSrc.getBoundingClientRect().width === srcWidth &&
          rows.every(r => r.scrollWidth <= r.clientWidth + 1 &&
            getComputedStyle(r.querySelector('.dst'), '::before').content.includes('预译'));
      }), 'A sparse preview update must preserve both cards, label and source columns');
      await render([], '', 2, [[0,{...remoteUpdate,text:'We will not meet'}]]);
      const corrected=(await read()).rows[0];
      assert.equal(corrected.src,'We will not meet');
      assert.equal(corrected.dst,'');
      assert.equal(corrected.preview,false);
      await render([], '', 2, [[0,{...remoteUpdate,confirmed:true}]]);
      const waiting = (await read()).rows[0];
      assert.ok(waiting.waiting && !waiting.preview && waiting.src === remoteUpdate.text);
      await render([], '', 2, [[0,{...remoteUpdate,confirmed:true,translation:'我们周五上午开会。'}]]);
      const sealed = (await read()).rows[0];
      assert.deepEqual([sealed.src,sealed.dst,sealed.preview],['','我们周五上午开会。',false]);
      await page.evaluate(() => preferTranslation(false));
      assert.equal((await read()).rows[0].src,remoteUpdate.text);
      if (width===1366) {
        const defaults = page.waitForResponse('**/export/defaults');
        await page.evaluate(() => exportBtn.click());
        await defaults;
        await page.waitForFunction(() => !exportDoBtn.disabled, null, {polling:50});
        const saved = page.waitForResponse('**/export');
        await page.evaluate(() => exportDoBtn.click());
        await saved;
        assert.deepEqual(exported.records,[]);
        assert.ok(exported.use_journal && !JSON.stringify(exported).includes(local.preview.translation));
        await page.evaluate(() => exportPanel.close());
      }
      await finish();
      const stopped=(await read()).rows[1];
      assert.deepEqual([stopped.src,stopped.dst,stopped.preview],[local.text,'',false]);
      await page.evaluate(() => beginSession('next'));
      assert.ok(!(await page.locator('#stage').innerText()).includes(local.preview.translation));
      await reset(width+3);
      await render([{...remote,preview:{text:'',translation:'过时预译'}}]);
      assert.equal((await read()).rows[0].dst,'');
      await render([{...remote,confirmed:undefined}]);
      assert.ok((await read()).rows[0].waiting, 'Legacy draft fields must stay hidden');
      await render([local]);
      await page.evaluate(() => setMtDegraded(true));
      assert.equal((await read()).rows[0].preview,false);
      await page.evaluate(() => setMtDegraded(false));
      await page.selectOption('#targetLang','不翻译');
      await page.evaluate(()=>configQueue);
      assert.equal((await read()).rows[0].dst,'');
      await page.selectOption('#targetLang','双语互译');
      await page.evaluate(()=>configQueue);
      await reset(width+4);
      const labels = Array.from({length:8}, (_,i)=>({...opening,speaker:i+1,text:'Text '+i}));
      await render(labels);
      const colors=()=>page.locator('.seg .spk').evaluateAll(nodes=>nodes.map(n=>getComputedStyle(n).color));
      const palette=await colors();
      assert.equal(new Set(palette).size,8);
      await render(labels.reverse());
      assert.deepEqual(await colors(),palette.reverse());
      const warning = () => page.locator('#stage .seg .dst').first().getAttribute('data-warning');
      await render([{...opening,fact_warning:'术语「自耦变压器」'}]);
      assert.equal(await warning(),null);
      for(const [field,value,expected] of [['date_warning',true,'日期'],['fact_warning','数字','数字'],['fact_warning','否定','否定含义']]){
        await render([{...opening,[field]:value}]);
        assert.equal(await warning(),'请核对'+expected);
      }
      await render([{...opening,text:'使用 API',same_lang:true,translation:''}]);
      assert.equal((await read()).rows[0].dst,'');
    }
    const version = fs.readFileSync(path.join(__dirname, '..', 'core', '__init__.py'), 'utf8')
      .match(/^__version__\s*=\s*["']([0-9]+\.[0-9]+\.[0-9]+)["']/m)[1];
    assert.ok((await page.title()).includes(version));
    assert.equal(await page.locator('.version').first().innerText(), version);
    await page.evaluate(() => syncGlossaryOptions([
      {id:'交通工程',name:'交通工程',count:16842},
      {id:'交通工程::轨道',name:'交通工程 · 轨道',count:354},
      {id:'none',name:'不使用术语表',count:0},
    ], '交通工程::轨道'));
    assert.equal(await page.locator('#glossarySel').inputValue(), '交通工程::轨道');
    assert.equal(await page.locator('#glossarySel option:checked').textContent(), '交通工程 · 轨道（354 条）');
    assert.ok((await page.locator('[name="custom_tier"] option[value="1.8b"]').textContent()).includes('StreamRevise'));
    assert.equal(await page.locator('#asrLang').count(),0);
    assert.equal(await page.locator('header select').count(),2);
    await page.selectOption('#targetLang','英语');
    await page.evaluate(()=>configQueue);
    assert.equal(config.target_lang,'英语');
    assert.deepEqual(failures, []);
    console.log('Caption replay passed for dual previews, source retention, final transitions and legacy frames.');
  } finally {
    await browser.close();
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
