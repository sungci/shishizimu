// Isolated Playwright exercise of the full-scene selector. No device or network access.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const root = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'subtitle.html'), 'utf8');

function fixtures() {
  const catalog = ['铁道工程', '交通工程-通用', 'ICT技术', '工民建筑工程', '商务洽谈', 'AI'].map(id => {
    const lines = fs.readFileSync(path.join(root, 'glossaries', id + '.txt'), 'utf8').split(/\r?\n/);
    const entries = lines.filter(x => !x.startsWith('#') && x.includes('\t'));
    return {id,name:id.replace('-通用',''),count:entries.length};
  });
  return [...catalog,{id:'none',name:'不使用术语表',count:0}];
}

async function main() {
  const browser = await chromium.launch({headless:true});
  try {
    const config = {glossary:'铁道工程',glossaries:fixtures(),target:'双语互译',engine:true};
    const errors = [], patches = [];
    const page = await browser.newPage({serviceWorkers:'block'});
    page.setDefaultTimeout(6000);
    page.on('pageerror', e=>errors.push(e.message));
    page.on('console', m=>{ if (m.type()==='error') errors.push(m.text()); });
    await page.route('**/*', route=>{
      const req = route.request();
      const url = new URL(req.url());
      if (url.pathname === '/subtitle') return route.fulfill({contentType:'text/html; charset=utf-8', body:html});
      if (url.pathname === '/health') return route.fulfill({json:config});
      if (url.pathname === '/config' && req.method() === 'POST') {
        patches.push(req.postDataJSON());
        Object.assign(config, patches.at(-1));
        return route.fulfill({json:{ok:true,...config}});
      }
      errors.push(url.pathname);
      return route.abort();
    });
    await page.routeWebSocket('**/*', socket=>socket.close());
    await page.goto('http://127.0.0.1:7999/subtitle');
    await page.click('#settingsBtn');
    await page.click('[data-pane=setup]');
    const bounds = async () => assert.deepEqual(await page.evaluate(() => {
      const selectors = ['#settingsPanel','.settingBody','#termsField','#glossarySel'];
      return selectors.filter(id => {
        const el = document.querySelector(id);
        return el.scrollWidth > el.clientWidth + 1;
      });
    }),[]);
    const snap = async name => {
      if (process.env.SUBTITLE_SHOTS) {
        await page.locator('#settingsPanel').screenshot({path:path.join(process.env.SUBTITLE_SHOTS,name+'.png')});
      }
    };
    assert.equal(await page.locator('#glossarySel').inputValue(),'铁道工程');
    assert.equal(await page.locator('#glossarySel option').count(),7);
    const scene = page.getByRole('combobox', {name:'术语表 · 行业场景'});
    assert.equal(await scene.count(),1);
    assert.equal(await page.locator('#termsField input,#termsField button,#priorityBox').count(),0);
    assert.equal(await scene.getAttribute('aria-describedby'),'glossaryHint');
    const hint = page.locator('#glossaryHint');
    assert.match(await hint.innerText(),/完整词表|全表/);
    const label = await scene.locator('option:checked').innerText();
    assert.ok(label.includes(config.glossaries[0].count.toLocaleString('zh-CN')));
    assert.deepEqual(patches,[]);
    const setup = await page.evaluate(()=>getForm());
    for (const [width,height] of [[1366,768],[768,432],[390,844],[320,568]]) {
      await page.setViewportSize({width,height});
      await bounds();
      const field = await page.locator('#termsField').boundingBox();
      const select = await scene.boundingBox();
      assert.ok(select && field && Math.abs(field.width - select.width) < 1);
      await snap('full-'+width);
    }
    for (const item of config.glossaries.slice(1)) {
      await scene.selectOption(item.id);
      await page.evaluate(()=>configQueue);
      assert.deepEqual(patches.at(-1),{glossary:item.id});
      assert.equal(await scene.inputValue(),item.id);
      assert.deepEqual(await page.evaluate(()=>getForm()),setup);
      await bounds();
    }
    // pushConfig schedules a separate health refresh after the POST resolves.
    await hint.filter({hasText:/停用|不使用/}).waitFor();
    await scene.selectOption('交通工程-通用');
    await scene.selectOption('铁道工程');
    await page.evaluate(()=>configQueue);
    await page.evaluate(()=>pollHealth());
    assert.deepEqual(patches.slice(-2),[{glossary:'交通工程-通用'},{glossary:'铁道工程'}]);
    assert.equal(await scene.inputValue(),'铁道工程');
    assert.match(await hint.innerText(),/完整词表|全表/);
    assert.deepEqual(errors,[]);
    console.log('Single full-table selector, mobile bounds, session-only patches and scene isolation OK');
  } finally { await browser.close(); }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
