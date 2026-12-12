// Optional integration check. Requires Playwright and its headless Chromium.
// Only mocked endpoints and synthetic meeting text are used.
const {chromium} = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const html = fs.readFileSync(path.join(__dirname, '..', 'subtitle.html'), 'utf8');
const output = process.argv[2];
const data = {
  engine:true, asr_lang:'auto', asr_device:'cpu', asr_model:'small', target:'双语互译',
  denoise:true, refine_available:true, asr_refine:true, refine_tier:'1.5b',
  glossary:'交通工程', glossaries:[{id:'交通工程',name:'交通工程'}],
};
const lines = [
  {speaker:1, start:'00:00:08', text:'我们先确认一下本周的施工进度。', translation:"Let's start with this week's construction progress."},
  {speaker:2, start:'00:00:16', text:'The first section of the bridge will open to traffic this Friday.', translation:'大桥的第一段将在本周五通车。'},
  {speaker:1, start:'00:00:24', text:'好的。请把验收报告和现场照片一并发给我。', translation:'Please send me the inspection report along with the site photos.'},
];
async function run() {
  const browser = await chromium.launch({headless:true});
  try {
    const page = await browser.newPage();
    let clears = 0, exports = 0, viewer;
    const errors = [];
    const shot = name => output && page.screenshot({path:path.join(output,name+'.png')});
    page.on('pageerror',e=>errors.push(e.message));
    await page.route('**/*', r=>{
      const url = new URL(r.request().url());
      assert.equal(url.hostname,'127.0.0.1');
      switch (url.pathname) {
        case '/subtitle': return r.fulfill({contentType:'text/html; charset=utf-8',body:html});
        case '/health': return r.fulfill({json:data});
        case '/config': return r.fulfill({json:{ok:true}});
        case '/export/defaults': return r.fulfill({json:{directory:'D:\\会议\\exports'}});
        case '/export':
          assert.equal(r.request().postDataJSON().use_journal,true);
          exports++;
          return r.fulfill({json:{ok:true,path:'会议记录.docx'}});
        case '/journal/clear':
          clears++;
          return r.fulfill({json:{ok:true,journal_revision:1}});
        default: return r.abort();
      }
    });
    await page.routeWebSocket('**/watch*', socket=> {viewer = socket;});
    await page.goto('http://127.0.0.1:7999/subtitle');
    await page.getByText('服务就绪').waitFor({timeout:3000});
    async function checkBounds() {
      const issues = await page.evaluate(() => {
        const out = [];
        if (document.documentElement.scrollWidth>innerWidth || document.documentElement.scrollHeight>innerHeight) out.push('page scroll');
        for (const e of document.querySelectorAll('button,select,input')) {
          if (!e.offsetWidth) continue;
          const r=e.getBoundingClientRect();
          if (r.left<0 || r.right>innerWidth+1 || (!e.closest('dialog') && r.bottom>innerHeight+1)) out.push(e.id||e.className);
        }
        return out;
      });
      assert.deepEqual(issues, []);
    }
    for (const [width,height] of [[1920,1080],[1366,768],[911,512],[768,432],[390,740],[340,510]]) {
      await page.setViewportSize({width,height});
      await checkBounds();
      await page.evaluate(()=>document.activeElement.blur());
      if (width===1366 || width===911) await shot('idle-'+width);
      await page.click('#settingsBtn');
      await checkBounds();
      if (width===911) await shot('settings');
      await page.click('#clearBtn');
      assert.equal(await page.evaluate(()=>document.activeElement.textContent),'取消');
      await page.keyboard.press('Escape');
      await page.keyboard.press('Escape');
      await page.click('#exportBtn');
      await checkBounds();
      await page.keyboard.press('Escape');
      console.log('layout',width,height);
    }
    assert.equal(clears,0);
    await page.setViewportSize({width:1366,height:768});
    await page.selectOption('#source','agent');
    await page.keyboard.press('Control+Enter');
    await page.getByText('停止观看').waitFor({timeout:4000});
    await page.getByText('等待桌面收音',{exact:true}).waitFor({timeout:4000});
    data.desktop_audio = {receiving:true,source:'mix'};
    await page.getByText('正在观看',{exact:true}).waitFor({timeout:6000});
    const emit = frame => viewer.send(JSON.stringify({journal_revision:0,session_epoch:3,...frame}));
    emit({lines,buffer_transcription:'We also need to review the next milestone'});
    await page.locator('.seg').nth(2).waitFor({timeout:3000});
    await page.evaluate(()=>document.activeElement.blur());
    await shot('meeting');
    await page.click('#focusBtn');
    await shot('projection');
    await page.keyboard.press('Escape');
    await page.click('#hideBtn');
    assert.equal(await page.locator('.seg:visible').count(),0);
    emit({lines:[{...lines[0],text:'新发言。'}],lines_from:3});
    await page.getByText('新发言。',{exact:true}).waitFor({timeout:3000});
    assert.equal(await page.locator('.seg:visible').count(),1);
    await page.click('#hideBtn');
    assert.equal(await page.locator('.seg:visible').count(),3);
    await page.click('#exportBtn');
    await page.click('#exportDoBtn');
    await page.locator('#exportMsg').filter({hasText:'已保存'}).waitFor({timeout:3000});
    assert.equal(exports,1);
    await page.keyboard.press('Escape');
    assert.equal(clears,0);
    emit({lines:Array.from({length:1200},(_,i)=>({...lines[i%2],text:'第'+i+'句。'}))});
    await page.getByText('第1199句。').waitFor({timeout:3000});
    assert.equal(await page.locator('.seg').count(),120);
    emit({lines:[],lines_from:1200,line_edits:[[1199,{...lines[1],text:'第1199句。',translation:'迟到补译'}]]});
    await page.getByText('迟到补译').waitFor({timeout:3000});
    await page.click('#settingsBtn');
    await page.click('#clearBtn');
    await page.click('#confirmClear');
    await page.locator('#settingsPanel').waitFor({state:'hidden',timeout:3000});
    assert.equal(clears,1);
    assert.equal(await page.locator('.seg').count(),0);
    await page.click('#btn');
    assert.match(await page.locator('#agentNote').textContent(),/正在采集/);
    // Exercise the real capture graph with an in-memory track and no physical device.
    await page.routeWebSocket('**/asr*', socket => socket.onMessage(msg => {
      if (msg.length === 0) socket.send(JSON.stringify({type:'ready_to_stop', untranslated:0}));
    }));
    await page.evaluate(() => {
      const ctx = new AudioContext();
      const input = ctx.createMediaStreamDestination();
      window.synthetic = input.stream;
      navigator.mediaDevices.getUserMedia = async () => window.synthetic;
    });
    await page.selectOption('#source','mic');
    await page.click('#btn');
    await page.getByText('麦克风采集中',{exact:true}).waitFor({timeout:4000});
    await page.click('#btn');
    await page.getByText('已停止',{exact:true}).waitFor({timeout:4000});
    assert.equal(await page.evaluate(()=>window.synthetic.getAudioTracks()[0].readyState), 'ended');
    assert.deepEqual(errors, []);
    console.log('viewer, patch, focus, hide/restore, export, clear and 1200 lines passed');
  } finally {
    await browser.close();
  }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
