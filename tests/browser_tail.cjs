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
    const config = {asr_lang:'auto', native_available:true, mt_stream:true};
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
    let fullSource;
    async function expectPair(label, line, preview, first = opening, source = line.text) {
      const {rows, draft} = await read();
      const b = rows[1];
      if (rows.length !== 2 || !matches(rows[0], first) || !matches(b, {...line,text:source}) || b.preview !== preview) {
        const actual = rows.map(r => r.src.length + '/' + (r.waiting ? 'waiting' : r.dst.length)
          + (r.preview ? ' preview' : '')).join(', ');
        failures.push(label + ': expected B ' + line.text.length + '/' + line.translation.length
          + (preview ? ' preview' : ' final') + ', visible src/dst [' + actual + ']');
      }
      return draft;
    }

    // Reproduce the relative timing with a paused browser clock, including the old 350 + 2400 deadline.
    await reset(1);
    let now = 0;
    async function at(ms, frame, expected, preview) {
      if (ms > now) await page.clock.runFor(ms - now);
      now = ms;
      if (frame) {
        await render([frame], '', 1);
        fullSource = frame.text;
      }
      await expectPair(ms + ' ms', expected, preview, opening, fullSource);
    }
    await render([opening, original]);
    await at(0, null, original, false);
    await at(350, tail(partial.text), original, true);
    await at(1671, tail(final.text), original, true);
    await at(2529, tail(final.text, '', partial), partial, true);
    for (const ms of [2749, 2750, 2751, 4070]) await at(ms, null, partial, true);
    await at(4071, final, final, false);
    await finish();
    await expectPair('finalized', final, false);

    // As the same utterance grows, the newest compatible preview wins even if old edits arrive later.
    await reset(2);
    const red = tail('红色书架放绘本', 'Picture books go on the red shelf.');
    const blue = tail(red.text + '，蓝色书架放地图', red.translation + ' Maps go on the blue shelf.');
    const green = tail(blue.text + '，绿色书架放童话', blue.translation + ' Fairy tales go on the green shelf.');
    await render([opening, tail(blue.text, '', red)]);
    await expectPair('early translation', red, true, opening, blue.text);
    await edit(tail(green.text, '', blue));
    await expectPair('longer preview', blue, true, opening, green.text);
    await edit(tail(green.text, '', red));
    await expectPair('late shorter preview', blue, true, opening, green.text);
    for (const suffix of ['，另', '，另外准备', '，另外准备纸盒']) {
      await page.clock.runFor(950);
      await edit(tail(green.text + suffix));
      await expectPair('append ' + suffix, blue, true, opening, green.text + suffix);
    }
    const done = tail(green.text + '，另外准备纸盒', green.translation + ' Also prepare boxes.');
    await edit(done);
    const revised = {...opening, translation:'Today we organize picture books.'};
    await render([], '下一句', 2, [[0, revised]]);
    await page.clock.runFor(2500);
    await expectPair('late correction preserves the live suffix', done, true, revised, done.text + '下一句');
    await finish();
    await expectPair('after stop', done, false, revised);

    const approved = tail('读书会批准五百元预算', 'The book club approved a budget of 500 yuan.');
    for (const [epoch, old, text, translation] of [
      [3, approved, '读书会没有批准五百元预算', 'The book club did not approve a budget of 500 yuan.'],
      [4, approved, '读书会批准五千元预算', 'The book club approved a budget of 5,000 yuan.'],
      // A longer number starts with the old digits but invalidates their translation.
      [5, tail('读书会批准预算500', approved.translation), '读书会批准预算5000元',
        'The book club approved a budget of 5,000 yuan.'],
      [6, approved, approved.text + '，不，刚才说错了，预算还没有通过',
        'Correction: the book club has not approved the budget yet.'],
      [9, tail('读书会预算五百', approved.translation), '读书会预算五百万元',
        'The book club has a budget of five million yuan.'],
      [10, tail('活动定在周五', 'We meet on Friday.'), '活动定在周五，刚说的有误，改为周六',
        'Correction: we meet on Saturday.'],
      [11, tail('预算为5', 'The budget is 5.'), '预算为5 million', 'The budget is 5 million.'],
      [12, tail('活动从2026年', 'Starting in 2026'), '活动从2026年12月开始', 'Starting in December 2026.'],
      [13, tail('金额为1,', 'The cost is 1.'), '金额为1,000元', 'The cost is 1,000 yuan.'],
    ]) {
      await reset(epoch);
      await render([opening, old]);
      await edit(tail(text, '', old));
      const corrected = await read();
      if (corrected.rows.some(r => r.dst === old.translation || r.src === old.text)
          || !(corrected.draft.includes(text) || corrected.rows.some(r => r.src === text))) {
        failures.push('incompatible rewrite: ' + text);
      }
      await page.clock.runFor(2401);
      const waiting = await read();
      if (waiting.rows[1]?.src !== text || !waiting.rows[1]?.waiting) failures.push('lost rewrite: ' + text);
      const translated = tail(text, translation);
      await edit(translated);
      await finish();
      await expectPair('corrected translation', translated, false);
    }

    // A sentence boundary is not necessarily accompanied by a silence event.
    await reset(25);
    await render([opening], '新的发言');
    assert.equal(await page.locator('#leadDraft .live-source:visible').count(), 1);
    assert.equal((await read()).rows[0].src, opening.text);
    await render([], '', 1);
    assert.equal(await page.locator('#leadDraft:visible').count(), 0);

    await reset(26);
    await render([], '明天下午', 0, [], 'Tomorrow afternoon');
    assert.equal(await page.locator('#leadDraft .dst:visible').textContent({timeout:800}), 'Tomorrow afternoon');
    const growing = tail('明天');
    await render([growing], '下午开会', 0, [], 'Tomorrow afternoon');
    assert.equal((await read()).rows[0].dst, 'Tomorrow afternoon');
    assert.equal((await read()).rows[0].src, '明天下午开会');
    assert.equal(await page.locator('#stage .dst:visible').count(), 1);
    await render([], '不开会', 1);
    assert.ok((await read()).rows[0].waiting, 'remove stale translation on a negation');
    await render([opening], '下一句', 0, [], 'Next sentence');
    assert.ok(matches((await read()).rows[0], opening));
    assert.equal(await page.locator('#leadDraft .dst:visible').textContent({timeout:800}), 'Next sentence');
    await finish();
    assert.equal(await page.locator('#leadDraft:visible').count(), 0);
    assert.equal(await page.locator('#stage .dst:visible').count(), 1);

    // A preview belongs to the spoken prefix, even when Whisper confirms it with punctuation.
    await reset(28);
    const term = '第一天由技术部门介绍产品的主要功能';
    const en = 'Technical staff introduce the main features.';
    await render([], term, 0, [], en, term);
    await render([tail('第一天，由技术部门')], '介绍产品的主要功能第二天');
    assert.equal((await read()).rows[0].dst, en, 'keep detached translation when it moves inline');
    await render([tail('第一天，由技术部门介绍产品的主要功能。'), {...tail('第二天练习'),start:'00:00:09'}]);
    assert.equal((await read()).rows[0].dst, en, 'settling a clause must not blank its preview');
    await render([tail('第一天，由技术部门介绍产品的主要功能。','Confirmed.')]);
    assert.equal((await read()).rows[0].dst, 'Confirmed.');
    await reset(29);
    await render([], '预算为500', 0, [], 'Budget 500', '预算为500');
    await render([], '预算为5000元');
    assert.equal(await page.locator('#leadDraft .dst:visible').count(), 0, 'withdraw a modified amount');
    await reset(30);
    await render([tail('今天讨论')], '项目预算', 0, [], 'Discuss the budget', '今天讨论项目预算');
    await render([], '项目预算和进度', 1, [], 'Discuss', '今天讨论');
    assert.equal((await read()).rows[0].dst, 'Discuss the budget', 'short stream must not replace a complete phrase');
    await render([], '项目预算没有通过', 1);
    assert.ok((await read()).rows[0].waiting);
    await reset(31);
    assert.equal(await page.locator('#stage .dst:visible').count(), 0);

    await reset(7);
    const fresh = tail('一条从未翻译过的新句子');
    await render([], '第一批识别草稿');
    assert.equal(await page.locator('#stage .live-source:visible').textContent({timeout:800}), '第一批识别草稿');
    assert.equal(await page.evaluate(()=>transcript.lines.length), 0);
    await render([opening, fresh]);
    assert.equal(await page.locator('#stage .live-source:visible').count(), 0);
    const initial = await read();
    assert.ok(matches(initial.rows[0], opening));
    assert.equal(initial.rows[1]?.src, fresh.text, 'never wait for translation to show source');
    assert.equal(initial.rows[1].waiting, true);
    await render([], '还在继续', 2);
    assert.ok((await read()).rows[1].src.includes('还在继续'));
    // A single runaway hypothesis must not expand the current row to a page of text.
    await render([], '语音'.repeat(130), 2);
    assert.ok((await read()).rows[1].src.length < fresh.text.length + 50);
    await render([], '很快就改回来了', 2);
    assert.equal((await read()).rows[1].src, fresh.text + '很快就改回来了');
    await render([], '', 2);
    await page.clock.runFor(2401);
    const timeout = await read();
    if (timeout.rows[1]?.src !== fresh.text || !timeout.rows[1]?.waiting) failures.push('missing fallback');

    // A whole translation can arrive before the ASR buffer has been committed.
    // Retain those extra source words even when the polisher adds punctuation.
    const early = {...fresh, refined_text:fresh.text + '。', translation:'An early result.'};
    await render([opening, fresh], '还有十四个字没有说完');
    await render([early], '还有十四个字没有说完', 1);
    assert.equal((await read()).rows[1].src, fresh.text + '还有十四个字没有说完');
    assert.equal((await read()).rows[1].dst, early.translation);
    await render([{speaker:-2}], '还有十四个字没有说完', 2);
    assert.equal(await page.locator('#stage .live-source:visible').textContent({timeout:800}), '还有十四个字没有说完');
    assert.equal((await read()).rows[1].src, early.refined_text);
    await render([], '', 2);
    assert.equal(await page.locator('#stage .live-source:visible').count(), 0);
    assert.equal((await read()).rows[1].src, early.refined_text);
    await render([opening, {...fresh, same_lang:true}], '继续原文');
    assert.equal((await read()).rows[1].src, fresh.text + '继续原文');
    await finish();
    assert.equal((await read()).rows[1].src, fresh.text);

    // A full-length draft is still provisional and must survive until the full-context pass.
    await reset(8);
    await render([opening, tail(original.text, '', original)]);
    await expectPair('draft covers the entire interim text', original, true);
    await page.clock.runFor(2500);
    await edit(tail(original.text));
    await expectPair('same interim text after timeout', original, true);
    await edit(tail(original.text + '，未来还会举办非常有趣的活动'));
    await expectPair('ordinary extension', original, true, opening, original.text + '，未来还会举办非常有趣的活动');
    const polished = tail(original.text, 'The full sentence was translated again.');
    await edit(polished);
    await expectPair('full-context pass', polished, false);
    await edit({...tail(original.text + '，然后登记'), speaker:3});
    if ((await read()).rows.some(r => r.dst === polished.translation)) failures.push('pair crossed speakers');

    // Voice identification may revise the label of an expanding segment. Never attach
    // the provisional translation to the new speaker or keep it indefinitely.
    const started = {...red, end:'00:00:07'};
    const reassigned = {...tail(blue.text), speaker:3, end:'00:00:11'};
    const label = () => page.locator('#stage .seg').nth(1).locator('.spk span').textContent();
    await reset(14);
    await render([opening, started]);
    await edit(reassigned);
    await page.clock.runFor(586);
    await expectPair('voice reclassification keeps the old pair together', red, true, opening, blue.text);
    assert.equal(await label(), '发言人 2');
    await edit({...reassigned, preview:{text:blue.text, translation:'The', streaming:true}});
    await expectPair('first token of a voice revision cannot replace a readable pair', red, true, opening, blue.text);
    assert.equal(await label(), '发言人 2');
    await edit({...reassigned, translation:blue.translation});
    await expectPair('new voice and matching pair swap together', blue, false);
    assert.equal(await label(), '发言人 3');
    await reset(15);
    await render([opening, started]);
    await edit(reassigned);
    await page.clock.runFor(1400);
    await edit({...reassigned, text:green.text, end:'00:00:12'});
    await page.clock.runFor(1001);
    assert.equal(await label(), '发言人 3');
    assert.equal((await read()).rows[1].waiting, true);
    await reset(16);
    await render([opening, started]);
    await edit({...reassigned, text:red.text + '，不，刚才说错了'});
    assert.equal(await label(), '发言人 3');
    assert.equal((await read()).rows[1].waiting, true);
    // A deferred boundary can shorten the previous line by several words. Recover
    // its longest safe earlier translation until the full translation arrives.
    await reset(32);
    const a = tail('请大家看一下屏幕上的表格左边是北京地区的数据', 'Look at the table. Beijing is on the left.');
    const b = tail(a.text + '右边是上海地区的数据', a.translation + ' Shanghai is on the right.');
    await render([tail(a.text, '', a)]);
    await render([tail(b.text, '', b)]);
    await render([tail(b.text + '从图上可以看出', '', {text:b.text + '从图上可以看出', translation:b.translation + ' The chart shows…'})]);
    await render([tail(b.text + '从图上'), {...tail('可以看出最近三个月的订单'), start:'00:00:12'}]);
    assert.equal((await read()).rows[0].dst, b.translation);
    await render([tail('请大家不要看屏幕上的表格'), {...tail('可以看出最近三个月的订单'),start:'00:00:12'}]);
    assert.ok((await read()).rows[0].waiting);
    await reset(33);
    const settings = await page.evaluate(async () => {
      await pollHealth();
      const select = document.getElementById('asrLang');
      if (![...select.options].some(option => option.value === 'stream')) return 'missing';
      select.value = 'stream';
      select.dispatchEvent(new Event('change'));
      await configQueue;
      await pollHealth();
      const chosen = select.value;
      requesting = true;
      select.value = 'auto';
      select.dispatchEvent(new Event('change'));
      const guarded = select.value;
      requesting = false;
      document.getElementById('streamBtn').click();
      await configQueue;
      await pollHealth();
      return [chosen, guarded, document.getElementById('streamBtn').getAttribute('aria-pressed')];
    });
    assert.deepEqual(settings, ['stream','stream','false']);
    assert.deepEqual(failures, []);
    console.log('Caption tail replay passed: timing, extensions, previews, rewrites, drafts and final pairs.');
  } finally {
    await browser.close();
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
