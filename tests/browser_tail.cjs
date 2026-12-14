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
    for (const width of [390, 864, 1366, 1920]) {
      await page.setViewportSize({width,height:800});
      await reset(width);
      for (const line of [original, partial, final]) {
        await render([opening, {...line, confirmed:false, translation:'',preview:original}], '', 0, [], '隐藏草译', prefix, true);
        const {rows}=await read();
        assert.ok(matches(rows[0],opening));
        assert.equal(rows[1].src,line.text);
        assert.equal(rows[1].dst,'');
        assert.equal(rows[1].preview,false);
        assert.ok(!await page.locator('#stage').innerText().then(t=>t.includes('隐藏草译')));
      }
      await edit({...final,confirmed:true,translation:''});
      assert.ok((await read()).rows[1].waiting);
      await edit(final);
      assert.ok(matches((await read()).rows[1],final));
      await finish();
      assert.ok(matches((await read()).rows[1],final));
      await reset(width+1);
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
    assert.equal(await page.locator('#asrLang').count(),0);
    assert.equal(await page.locator('header select').count(),2);
    await page.selectOption('#targetLang','英语');
    await page.evaluate(()=>configQueue);
    assert.equal(config.target_lang,'英语');
    assert.deepEqual(failures, []);
    console.log('Caption 2.1 replay passed for all widths, hidden drafts, sparse updates, eight speakers and language controls.');
  } finally {
    await browser.close();
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
