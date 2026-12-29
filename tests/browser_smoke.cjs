// Optional integration check. Requires Playwright and its headless Chromium.
// Only mocked endpoints and synthetic meeting text are used.
const {chromium} = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const html = fs.readFileSync(path.join(__dirname, '..', 'subtitle.html'), 'utf8');
const output = process.argv[2];
if (output) fs.mkdirSync(output, {recursive:true});
const data = {
  engine:true, asr_lang:'auto', asr_device:'cpu', asr_model:'x-asr-160', target:'双语互译',
  denoise:true, refine_available:false, asr_refine:false, refine_tier:'none',
  glossary:'铁道工程', glossaries:[{
    id:'铁道工程',name:'铁道工程',count:17873,
  },{
    id:'none',name:'不使用术语表',count:0,
  }],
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
    page.setDefaultTimeout(4500);
    let clears = 0, splits = 0, exports = 0, viewer, lastExport;
    const part = {id:'20261212-162200-000000-2', label:'2026-12-12 16:22:00 · 2 条'};
    const errors = [];
    const shot = name => output && page.screenshot({path:path.join(output,name+'.png')});
    page.on('pageerror',e=>errors.push(e.message));
    await page.route('**/*', r=>{
      const url = new URL(r.request().url());
      assert.equal(url.hostname,'127.0.0.1');
      switch (url.pathname) {
        case '/subtitle': return r.fulfill({contentType:'text/html; charset=utf-8',body:html});
        case '/health': return r.fulfill({json:data});
        case '/config': {
          const patch = r.request().postDataJSON();
          if ('glossary' in patch) {
            assert.deepEqual(patch,{glossary:'none'});
            data.glossary = patch.glossary;
          }
          return r.fulfill({json:{ok:true}});
        }
        case '/journal/split':
          splits++;
          return r.fulfill({json:{ok:true,part,journal_revision:2}});
        case '/export/defaults':
          return r.fulfill({json:{directory:'D:\\会议\\exports',parts:splits ? [part] : [],has_current:!splits}});
        case '/export':
          assert.equal(r.request().postDataJSON().use_journal,true);
          exports++;
          lastExport = r.request().postDataJSON();
          return r.fulfill({json:{ok:true,path:'会议记录.docx'}});
        case '/journal/clear':
          clears++;
          return r.fulfill({json:{ok:true,journal_revision:1}});
        default: return r.abort();
      }
    });
    await page.routeWebSocket('**/watch*', socket=> {viewer = socket;});
    await page.addInitScript(() => localStorage.setItem('shishizimu_export_dir', 'X:\\old\\exports'));
    await page.goto('http://127.0.0.1:7999/subtitle');
    await page.getByText('服务就绪').waitFor({state:'attached',timeout:3000});
    assert.equal(await page.locator('#emptyStart').isEnabled(),true);
    assert.equal(await page.locator('#liveBar').isVisible(),false);
    async function checkBounds() {
      const issues = await page.evaluate(() => {
        const out = [];
        if (document.documentElement.scrollWidth>innerWidth || document.documentElement.scrollHeight>innerHeight) out.push('page scroll');
        for (const e of document.querySelectorAll('button,select,input')) {
          if (!e.offsetWidth) continue;
          const r=e.getBoundingClientRect();
          if (r.left<0 || r.right>innerWidth+1 || (!e.closest('dialog') && r.bottom>innerHeight+1)) out.push(e.id||e.className);
        }
        const bar = document.querySelector('header').getBoundingClientRect();
        const controls = [...document.querySelectorAll('header select,header button')].map(e=>e.getBoundingClientRect());
        // Allow space for the native arrow as well as both sides of the select.
        const ctx = document.createElement('canvas').getContext('2d');
        for (const select of document.querySelectorAll('header select')) {
          const style = getComputedStyle(select);
          ctx.font = [style.fontWeight,style.fontSize,style.fontFamily].join(' ');
          const text = Math.max(...Array.from(select.options, o=>ctx.measureText(o.textContent).width));
          if (text + parseFloat(style.paddingLeft) + parseFloat(style.paddingRight) + 18 > select.clientWidth)
            out.push(select.id+' clipped at '+innerWidth);
        }
        if (controls.length !== 5 || controls.some(r=>!r.width || r.bottom>bar.bottom || r.top<0)) out.push('missing top control');
        if (innerWidth>=840 && Math.max(...controls.map(r=>r.top)) - Math.min(...controls.map(r=>r.top))>3) out.push('toolbar wrapped');
        if (controls.some((a,i)=>controls.slice(i+1).some(b=>a.left<b.right && b.left<a.right && a.top<b.bottom && b.top<a.bottom))) out.push('toolbar overlap');
        if (!document.querySelector('.notice:not([hidden])') && Math.abs(byId('stage').getBoundingClientRect().bottom-innerHeight)>1) out.push('space below captions');
        return out;
      });
      assert.deepEqual(issues, []);
    }
    for (const [width,height] of [[1920,1080],[1366,768],[864,1488],[911,512],[768,432],[680,440],[610,360],[609,825],[390,740],[340,510],[320,568]]) {
      await page.setViewportSize({width,height});
      await checkBounds();
      await page.evaluate(()=>document.activeElement.blur());
      if (width===1366 || width===911) await shot('idle-'+width);
      await page.click('#settingsBtn');
      await checkBounds();
      if (width===911) {
        await shot('settings');
        assert.equal(await page.locator('#readingPane select').count(),2);
        assert.equal(await page.locator('#readingPane #glossarySel,#readingPane #channelMode,#asrLang').count(),0);
      }
      await page.click('[data-pane=runtime]');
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
    const labels=await page.locator('#source option').allTextContents();
    assert.match(labels.join(' '), /现场会议.*网页会议.*客户端会议/);
    await page.selectOption('#source','agent');
    await page.keyboard.press('Control+Enter');
    await page.getByText('停止观看').waitFor({timeout:4000});
    await page.getByText('等待桌面收音',{exact:true}).waitFor({timeout:4000});
    assert.equal(await page.locator('#emptyStart').isDisabled(),true);
    // The empty view follows the same command as Ctrl+Enter, including watch-only mode.
    await page.click('#btn');
    await page.getByRole('button',{name:'在此查看字幕'}).click();
    await page.getByText('停止观看').waitFor({timeout:4000});
    assert.equal(await page.locator('#startHelp').isVisible(),false);
    data.desktop_audio = {receiving:true,source:'mix'};
    await page.getByText('正在观看',{exact:true}).waitFor({timeout:6000});
    const emit = frame => viewer.send(JSON.stringify({journal_revision:0,session_epoch:3,...frame}));
    emit({lines,buffer_transcription:'We also need to review the next milestone'});
    await page.locator('.seg').nth(2).waitFor({timeout:3000});
    await page.evaluate(()=>document.activeElement.blur());
    await shot('meeting');
    // Both the toolbar and the keyboard use the same setting, even after reflow.
    await page.click('#largerText');
    assert.equal(await page.locator('#fontSize').inputValue(), 'lg');
    assert.ok(await page.locator('#largerText').isDisabled());
    await page.keyboard.press('Alt+ArrowDown');
    assert.equal(await page.locator('#fontSize').inputValue(), 'md');
    await page.click('#smallerText');
    assert.equal(await page.evaluate(()=>localStorage.getItem('subtitleFontSize')), 'sm');
    assert.ok(await page.locator('#smallerText').isDisabled());
    await page.click('#largerText');
    await page.click('#scrollLockBtn');
    await page.locator('#stage').press('End');
    assert.equal(await page.locator('#scrollLockBtn').getAttribute('aria-pressed'), 'false');
    await page.evaluate(() => {
      liveBar.querySelector('.tag-pending').textContent = '已断句';
      showDraft('下一段');
    });
    assert.equal(await page.locator('#liveBar .tag-pending').textContent(), '识别中');
    await page.click('#translationBtn');
    assert.equal(await page.locator('.src:visible').count(),0);
    assert.equal(await page.locator('.dst:visible').count(),3);
    await page.click('#translationBtn');
    assert.deepEqual(await page.locator('header nav button').evaluateAll(buttons => buttons.map(b => b.id)),
                     ['settingsBtn','exportBtn']);
    await page.evaluate(() => document.activeElement.blur());
    const bounds = await page.locator('#stage').boundingBox();
    await page.keyboard.press('f');
    assert.deepEqual(await page.locator('#stage').boundingBox(), bounds);
    assert.ok(await page.locator('.dock').isVisible());
    await page.click('#hideBtn');
    assert.equal(await page.locator('.seg:visible').count(),0);
    assert.equal(await page.locator('#emptyStart').isDisabled(),true);
    assert.equal(await page.locator('#hideBtn').getAttribute('aria-pressed'),'true');
    emit({lines:[{...lines[0],text:'新发言。'}],lines_from:3});
    await page.getByText('新发言。',{exact:true}).waitFor({timeout:3000});
    assert.equal(await page.locator('.seg:visible').count(),1);
    await page.click('#hideBtn');
    assert.equal(await page.locator('.seg:visible').count(),4);
    await page.click('#exportBtn');
    await page.click('#exportDoBtn');
    await page.locator('#exportMsg').filter({hasText:'已保存'}).waitFor({timeout:3000});
    assert.equal(exports,1);
    assert.equal(lastExport.part,'');
    assert.equal(lastExport.directory, 'D:\\会议\\exports');
    await page.keyboard.press('Escape');
    assert.equal(clears,0);
    emit({lines:Array.from({length:1200},(_,i)=>({...lines[i%2],text:'第'+i+'句。'}))});
    await page.getByText('第1199句。').waitFor({timeout:3000});
    assert.equal(await page.locator('.seg').count(),120);
    emit({lines:[],lines_from:1200,line_edits:[[1199,{...lines[1],text:'第1199句。',translation:'迟到补译'}]]});
    await page.getByText('迟到补译').waitFor({timeout:3000});
    await page.click('#settingsBtn');
    await page.selectOption('#fontSize','sm');
    await page.keyboard.press('Escape');
    for (const [width,height] of [[1366,768],[864,1488],[911,512],[680,440],[390,740],[340,510]]) {
      await page.setViewportSize({width,height});
      await checkBounds();
      const dims=await page.evaluate(async()=>{
        const paint=()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
        const frames=[];
        await paint();
        for (const draft of ['','短句','A long draft '.repeat(20),'','字'.repeat(160)]) {
          renderLines([],draft,transcript.lines.length);
          await paint();
          const stageRect=stage.getBoundingClientRect();
          // After a sentence ends the next speaker's partial occupies a row
          // of its own. Check the committed row in both states.
          const last=Array.from(stage.querySelectorAll('.seg')).at(-1).getBoundingClientRect();
          if (leadDraft.hidden === !!draft) throw Error('missing or stale live row');
          if (draft && leadText.scrollHeight - leadText.clientHeight - leadText.scrollTop > 1) {
            throw Error('newest provisional words below the live row');
          }
          const preview=liveBarText.getBoundingClientRect();
          const clip=byId('draftWindow').getBoundingClientRect();
          if (Math.abs(preview.right-clip.right)>1 || clip.width<=0) throw Error('draft tail not visible');
          frames.push([stageRect.top,stageRect.bottom,last.top,document.querySelector('.dock').offsetHeight,byId('agentNote').offsetHeight]);
        }
        return frames;
      });
      assert.deepEqual(dims[0],dims[3]); // No shift left behind after the draft is withdrawn.
      for (const i of [2,4]) assert.deepEqual(dims[i],dims[1]); // Long and short drafts use one slot.
      assert.deepEqual(dims[0].filter((_,i)=>i!==2),dims[1].filter((_,i)=>i!==2));
      assert.ok(dims[1][2] < dims[0][2] && dims[0][2]-dims[1][2] < 108, 'one compact provisional row');
      if (width>=680) assert.ok(dims[0][3]<=48);
      const maxTop = width>=840 ? 95 : width>=610 ? 125 : 160;
      assert.ok(dims[0][0]-dims[0][4]<=maxTop, 'controls occupy '+(dims[0][0]-dims[0][4])+' at '+width);
    }
    await page.setViewportSize({width:864,height:1488});
    await page.click('#scrollLockBtn');
    const drift=await page.evaluate(async()=>{
      const paint=()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
      stage.scrollTop=stage.scrollHeight/2;
      await paint();
      const anchor=stage.querySelectorAll('.seg')[65];
      const top=anchor.getBoundingClientRect().top;
      const above=transcript.lines.length-115;
      renderLines([],'',transcript.lines.length,[[above,{...transcript.lines[above],translation:'修订内容'.repeat(170)}]]);
      await paint();
      const delta=Math.abs(anchor.getBoundingClientRect().top-top);
      renderLines([{speaker:1,text:'新发言',translation:'New statement'}],'',transcript.lines.length);
      await paint();
      return [delta,Math.abs(anchor.getBoundingClientRect().top-top)];
    });
    for (const amount of drift) assert.ok(amount<=1,'reading position changed by '+amount);
    await page.click('#scrollBtn');
    // Roll back several rows at the DOM limit. Restored entries belong at the top.
    await page.evaluate(()=>{
      renderLines([], '', 1190);
      const first=stage.querySelector('.seg .src').textContent;
      if(first!=='第1070句。') throw Error('restored rows out of order');
    });
    const demo=[
      [1,'我们先核对这周的施工进度，再看下周需要协调的事项。','Let’s review progress this week and flag anything that needs coordination next week.'],
      [2,'The first section of the bridge will open to traffic this Friday.','大桥第一段将在本周五通车。'],
      [1,'引桥的照明测试完成了吗？','Have we finished testing the approach lighting?'],
      [2,'Yes. We tested all the lights last night. Two signs still need to be moved.','完成了。昨晚所有照明设备都做了测试，还有两块标志牌需要移位。'],
      [3,'标志牌的位置已经确认，今天下午可以完成调整。','The locations have been confirmed. We can move the signs this afternoon.'],
      [1,'好的。请把验收报告和现场照片一起发给我。','Please send me the inspection report along with the site photos.'],
      [3,'I’ll send both before noon tomorrow.','我明天中午前把两份材料一起发过去。'],
      [1,'我们再看一下排水工程。','Let’s move on to drainage.'],
      [2,'After the rain we found standing water near the west entrance.','雨后我们在西入口附近发现了积水。'],
      [1,'西入口的排水沟这周能清理完吗？','Can we clear the drainage ditch at the west entrance this week?'],
      [3,'The crew will be there on Thursday morning.','施工队周四上午到场。'],
      [1,'请同时检查出水口，避免下次降雨时出现同样的问题。','Please check the outlet as well, so this doesn’t happen again next time it rains.'],
      [2,'We’ll check it and record the water level after the next rainfall.','我们会检查，并在下次降雨后记录水位。'],
      [1,'还有哪些工作需要桥面封闭？','What other work requires a full bridge closure?'],
      [3,'Only the final road markings. We can finish them overnight.','只剩最后的路面标线，可以在夜间完成。'],
      [1,'那就按周四晚上的计划执行。','Let’s proceed as scheduled on Thursday night.'],
      [2,'The traffic team has already approved the diversion plan.','交管部门已经批准了交通导改方案。'],
      [1,'请在明天下午三点之前把通知发给沿线各单位。','Please notify everyone along the route by three tomorrow afternoon.'],
    ].map(([speaker,text,translation],i)=>({speaker,text,translation,start:'00:0'+Math.floor(i/6)+':'+(i%6)+'0'}));
    emit({lines:demo,buffer_transcription:'The next section of the report covers the remaining work.'});
    await page.getByText(demo[demo.length-1].text,{exact:true}).waitFor({timeout:3000});
    await page.evaluate(()=>document.activeElement.blur());
    await page.waitForTimeout(140);
    await shot('03-portrait');
    await page.setViewportSize({width:1366,height:768});
    await page.waitForTimeout(180);
    await shot('02-bilingual');
    for(const width of [1366,864,610,390]){
      await page.setViewportSize({width,height:768});
      await page.evaluate(()=>{
        const card = document.querySelector('.seg');
        const [meta,src,dst] = [...card.children].map(e=>e.getBoundingClientRect());
        if (innerWidth >= 620 ? meta.right + 10 > src.left : meta.bottom > src.top) throw Error('speaker runs into speech');
        if (innerWidth >= 1120 ? src.right + 10 > dst.left : src.bottom > dst.top) throw Error('pair overlaps');
      });
    }
    await page.setViewportSize({width:1366,height:768});
    await page.evaluate(()=>{
      clearRenderedSubtitles();
      const first = {speaker:1,text:'First',translation:'第一'};
      const second = {speaker:1,text:'Second'};
      const third = {speaker:1,text:'Third',translation:'第三'};
      renderLines([first,second,third]);
      const visible = () => [...stage.querySelectorAll('.seg:not([hidden])')].map(e=>[e.children[1].textContent,e.children[2].textContent].join('=')).join('|');
      if (visible() !== 'First=第一|Second=翻译中…|Third=第三') throw Error('second source delayed');
      const pendingRow = stage.querySelectorAll('.seg')[1];
      renderLines([], '', 3, [[1,{...second,translation:'第二'}]]);
      if (visible() !== 'First=第一|Second=第二|Third=第三' || stage.querySelectorAll('.seg')[1] !== pendingRow)
        throw Error('out-of-order pair or row replaced');
      renderLines([{...first,translation:'',text:'First part',preview:first}]);
      if (visible()!=='First part=翻译中…') throw Error('truncated source during preview');
      renderLines([{...first,translation:'',text:'Changed part',preview:first}]);
      if (visible()!=='Changed part=翻译中…') throw Error('obsolete preview was shown or source vanished');
    });
    await page.evaluate(()=>{
      clearRenderedSubtitles();
      const items=[{speaker:1,text:'待译内容'},{speaker:2,text:'同语种文本',same_lang:true},
        {speaker:3,text:'明天',translation:'Today',date_warning:true},
        {speaker:4,text:'试验',translation:'Test'},
        {speaker:5,text:'15 公里',translation:'15 meters',fact_warning:'单位'}];
      renderLines(items);
    });
    await page.click('#translationBtn');
    assert.deepEqual(await page.locator('.src:visible').allTextContents(),['待译内容','同语种文本','明天','15 公里']);
    assert.equal(await page.getByText('15 meters').getAttribute('data-warning'),'请核对单位');
    await page.getByText('翻译中…',{exact:true}).waitFor();
    assert.deepEqual(await page.locator('.src:visible').allTextContents(),['待译内容','同语种文本','明天','15 公里']);
    await page.evaluate(()=>renderLines([{speaker:5,text:'15 公里',translation:'15 km'}], '', 4));
    assert.equal(await page.getByText('15 km').getAttribute('data-warning'),null);
    await page.click('#translationBtn');
    await page.click('#settingsBtn');
    await page.click('[data-pane=runtime]');
    await page.click('#clearBtn');
    await page.click('#confirmClear');
    await page.locator('#settingsPanel').waitFor({state:'hidden',timeout:3000});
    assert.equal(clears,1);
    assert.equal(await page.locator('.seg').count(),0);
    await page.click('#btn');
    assert.match(await page.locator('#agentNote').textContent(),/停止收音/);
    // Exercise the real capture graph with an in-memory track and no physical device.
    let stereoSignal = false;
    await page.routeWebSocket('**/asr*', socket => socket.onMessage(msg => {
      if (msg.length && new URL(socket.url()).searchParams.get('channels') === '2') {
        const samples = new Int16Array(Uint8Array.from(msg).buffer);
        if (samples.some((v,i) => !(i%2) && Math.abs(v) > 80)) {
          assert.ok(!samples.some((v,i) => i%2 && v), 'system audio leaked to mic');
          stereoSignal = true;
        }
      }
      if (msg.length === 0) socket.send(JSON.stringify({type:'ready_to_stop', untranslated:0}));
    }));
    await page.evaluate(() => {
      const ctx = new AudioContext();
      const input = ctx.createMediaStreamDestination();
      window.synthetic = input.stream;
      navigator.mediaDevices.getUserMedia = async () => window.synthetic;
    });
    await page.selectOption('#source','mic');
    await page.locator('#switchPanel').waitFor();
    assert.equal(await page.locator('#source').inputValue(),'agent');
    assert.equal(await page.locator('#confirmSwitch').isVisible(),false);
    await page.keyboard.press('Escape');
    data.desktop_audio=null;
    await page.evaluate(()=>pollHealth());
    await page.selectOption('#source','mic');
    await page.click('#btn');
    await page.getByText('麦克风采集中',{exact:true}).waitFor({timeout:4000});
    await page.selectOption('#source','mix');
    await page.locator('#switchPanel').waitFor();
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('#source').inputValue(),'mic');
    assert.equal(await page.evaluate(()=>window.synthetic.getAudioTracks()[0].readyState),'live');
    await page.selectOption('#source','mix');
    await page.click('#confirmSwitch');
    await page.waitForFunction(()=>sourceSel.value==='mix' && !ws);
    assert.equal(await page.evaluate(()=>window.synthetic.getAudioTracks()[0].readyState), 'ended');
    assert.deepEqual(errors, []);
    console.log('viewer, patch, keyboard, hide/restore, export, clear and 1200 lines passed');
    // Independent, silent local Web Audio destinations. No physical capture or audible output.
    await page.evaluate(() => {
      const ctx = new AudioContext();
      const out = ctx.createMediaStreamDestination(), mic = ctx.createMediaStreamDestination();
      window.testOsc = ctx.createOscillator();
      testOsc.connect(out);
      testOsc.start();
      navigator.mediaDevices.getDisplayMedia = async () => out.stream;
      navigator.mediaDevices.getUserMedia = async () => mic.stream;
    });
    await page.click('#btn');
    await page.waitForFunction(()=>byId('systemInput').dataset.state==='active' && byId('micInput').dataset.state==='quiet');
    assert.equal(await page.evaluate(()=>processor.bufferSize === (audioCtx.sampleRate===16000 ? 1024 : 2048)),true);
    assert.equal(stereoSignal,true,'stereo PCM did not arrive');
    assert.equal(await page.locator('#channelMode').isDisabled(),true);
    await page.evaluate(()=>renderLines([{speaker:8,track:'mic',text:'保存本场',translation:'Save this meeting.'}]));
    await page.getByText('本机麦克风',{exact:true}).waitFor({timeout:2500});
    await page.click('#splitBtn');
    await page.getByRole('button',{name:'停止收音并分场'}).waitFor();
    await shot('08-split');
    await page.keyboard.press('Escape');
    assert.equal(splits,0);
    assert.equal(await page.evaluate(()=>ws.readyState===1),true);
    await page.click('#splitBtn');
    await page.click('#confirmSwitch');
    await page.getByText('准备开始下一场',{exact:true}).waitFor();
    assert.equal(splits,1);
    assert.equal(await page.locator('.seg').count(),0);
    assert.equal(await page.evaluate(()=>!ws && !streams.length),true);
    await page.click('#exportBtn');
    await page.waitForFunction(()=>exportPart.selectedIndex===1);
    await shot('09-parts');
    await page.selectOption('#exportPart','');
    await page.selectOption('#exportPart',part.id);
    assert.match(await page.inputValue('#exportFilename'),/2026-12-12_16-22-00/);
    await page.click('#exportDoBtn');
    await page.locator('#exportMsg').filter({hasText:'已保存'}).waitFor();
    assert.equal(lastExport.part,part.id);
    await page.keyboard.press('Escape');
    console.log('independent web signals, split, cancel, last-line drain and selected export passed');
    await page.routeWebSocket('**/asr*', socket => socket.onMessage(msg => {
      if (msg.length === 0) socket.close();
    }));
    await page.evaluate(() => {
      window.synthetic = new AudioContext().createMediaStreamDestination().stream;
      navigator.mediaDevices.getUserMedia = async () => window.synthetic;
    });
    await page.selectOption('#source','mic');
    await page.click('#btn');
    await page.getByText('麦克风采集中',{exact:true}).waitFor();
    await page.selectOption('#source','mix');
    await page.click('#confirmSwitch');
    await page.locator('#notice').filter({hasText:'已取消操作'}).waitFor();
    assert.equal(await page.locator('#source').inputValue(),'mic');
    assert.equal(await page.evaluate(()=>window.synthetic.getAudioTracks()[0].readyState), 'ended');

    // Use the exact packaged page variant, without a live microphone or real configuration.
    const form = {
      install_dir:'D:\\实时字幕',data_dir:'D:\\实时字幕',portable_mode:true,quality_preset:'fast',
      custom_asr:'x-asr-160',custom_tier:'auto',asr_lang:'auto',target_lang:'双语互译',
      audio_source:'agent_mix',denoise:true,refine_tier:'none',download_source:'auto',
      channel_mode:'auto',
    };
    const state = {
      phase:'setup',configured:false,port:0,progress:0,message:'',audio:'idle',audio_message:'',
      revision:0,form,logs:[],models:{tier:'1.8b',asr_model:'x-asr-160',refine_tier:'none'},
    };
    let posted = 0, starts = 0, stops = 0, refused = false, pendingStop, quit = 0, ready = false;
    await page.route('**/subtitle',r=>r.fulfill({contentType:'text/html; charset=utf-8',
      body:html.replace('<head>','<head><meta name="caption-host" content="local">')}));
    await page.route('**/app/**',async r=>{
      const action = new URL(r.request().url()).pathname.slice(5);
      const body = () => r.request().postDataJSON();
      switch (action) {
        case 'presence': return r.fulfill({contentType:'text/event-stream',body:': alive\n\n'});
        case 'state':
          if(ready && state.phase==='installing'){
            Object.assign(state,{phase:'ready',message:'字幕服务已就绪',configured:true,port:8111,revision:state.revision+1});
          }
          break;
        case 'connect': return r.fulfill({json:{...state,auto_start:state.configured}});
        case 'apply':
          assert.deepEqual(body(),form);
          posted++;
          Object.assign(state,{phase:'installing',message:'正在检查当前配置…',progress:5});
          break;
        case 'probe':
          assert.deepEqual(Object.keys(body()).sort(),Object.keys(form).sort());
          return r.fulfill({json:{hardware:'CPU 16 线程 · 内存 32 GB · NVIDIA RTX 4060',free_gb:88,
            ready:true,asr_model:'x-asr-160',tier:'1.8b',refine_tier:'none',refine_choices:['none','none']}});
        case 'audio/start':
          starts++;
          state.audio = 'recording';
          state.audio_inputs = {system:'active',mic:'quiet'};
          data.desktop_audio = {receiving:true,source:'mix',signal:true};
          break;
        case 'audio/stop':
          stops++;
          if (refused) return r.fulfill({status:409,json:{error:'未收到末句确认，未切换音源。'}});
          await new Promise(resolve=>{pendingStop=resolve;});
          state.audio = 'idle';
          data.desktop_audio = null;
          break;
        case 'exit': quit++; break;
        default: throw Error('unexpected request '+action);
      }
      return r.fulfill({json:state});
    });
    await page.setViewportSize({width:852,height:697});
    await page.goto('http://127.0.0.1:7999/subtitle');
    await page.locator('#checkResult').filter({hasText:'已就绪'}).waitFor();
    const details = await page.locator('#checkResult').textContent();
    for (const text of ['X-ASR 160 ms','Hy-MT3 1.8B StreamRevise Q4_K_M','RTX 4060']) assert.ok(details.includes(text));
    assert.equal(await page.locator('#setupPane #channelMode, #setupPane [name=denoise]').count(),2);
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('#settingsPanel').isVisible(),true);
    assert.equal(starts,0);
    await checkBounds();
    await shot('01-setup');
    await page.click('#advancedSetup summary');
    await page.uncheck('[name=portable_mode]');
    await page.locator('#dataRow').waitFor();
    await page.check('[name=portable_mode]');
    await page.selectOption('[name=custom_asr]','x-asr-480');
    await page.selectOption('[name=quality_preset]','accurate');
    assert.equal(await page.inputValue('[name=custom_asr]'),'x-asr-480');
    await page.selectOption('[name=quality_preset]','fast');
    await page.selectOption('[name=custom_asr]','x-asr-160');
    for(const [width,height] of [[340,510],[390,740],[768,432],[1366,768]]){
      await page.setViewportSize({width,height});
      await checkBounds();
    }
    await page.selectOption('[name=audio_source]','mix');
    assert.match(await page.textContent('#sourceInfo'),/标签页/);
    await page.selectOption('[name=audio_source]','agent_mix');
    await page.click('#applyBtn');
    await page.waitForFunction(()=>byId('setupFields').disabled);
    assert.equal(posted,1);
    ready=true;
    await page.waitForFunction(()=>watchWs?.readyState===1 && !settingsPanel.open);
    assert.equal(starts,1);
    assert.ok(viewer.url().includes('127.0.0.1:8111/watch'));
    await page.evaluate(()=>pollHealth());
    await page.getByText('电脑收音中',{exact:true}).waitFor();
    await page.locator('#systemInput[data-state=active]').waitFor();
    await page.locator('#micInput[data-state=quiet]').waitFor();
    emit({lines:demo,buffer_transcription:'The next section of the report covers the remaining work.'});
    await page.getByText(demo.at(-1).text,{exact:true}).waitFor();
    await page.waitForTimeout(180);
    await shot('02-bilingual');
    await page.setViewportSize({width:864,height:1488});
    await page.waitForTimeout(180);
    await shot('03-portrait');
    const last = {speaker:12, start:'00:03:00', text:'下一段报告涉及剩余工程，', translation:'The next section of the report covers the remaining work.'};
    const extra = {...last, text:last.text+'我们会把时间表发给大家', translation:'', preview:last};
    emit({lines:[...demo,extra]});
    await page.locator('.seg .waiting').last().waitFor();
    await page.evaluate(() => {
      if (stage.querySelector('.preview')) throw Error('draft leaked');
      const tag = [...stage.querySelectorAll('.seg .spk')].at(-1);
      if (tag.offsetHeight > stage.querySelector('.spk').offsetHeight + 1) throw Error('speaker badge wrapped');
    });
    await page.setViewportSize({width:1366,height:768});
    await page.waitForFunction(()=>stage.scrollHeight - stage.clientHeight - stage.scrollTop < 1);
    await shot('07-preview');
    for(const width of [1440,1400,1399,1290,1289,1200,1199,1140,1139,1024,1023,990,989,840,839,610,609,390,340]){
      await page.setViewportSize({width,height:720});
      await checkBounds();
      if (width===1024 || width===839 || width===390) {
        await page.waitForFunction(()=>autoScroll && stage.scrollHeight - stage.clientHeight - stage.scrollTop <= 1);
        await shot('menu-'+width);
      }
    }
    await page.waitForFunction(()=>autoScroll && stage.scrollHeight - stage.clientHeight - stage.scrollTop <= 1);
    await page.mouse.move(160,480);
    await page.mouse.wheel(0,-260);
    await page.waitForFunction(()=>!autoScroll && stage.scrollHeight - stage.clientHeight - stage.scrollTop > 40);
    await page.click('#scrollBtn');
    await page.waitForFunction(()=>autoScroll && stage.scrollHeight - stage.clientHeight - stage.scrollTop <= 1);
    await page.setViewportSize({width:852,height:697});
    await page.selectOption('#source','mix');
    await page.locator('#switchPanel').waitFor();
    assert.equal(await page.evaluate(()=>document.activeElement.id),'cancelSwitch');
    assert.equal(stops,0);
    assert.equal(await page.locator('#source').inputValue(),'agent');
    await shot('04-switch');
    await page.keyboard.press('Escape');
    assert.equal(stops,0);
    await page.click('#settingsBtn');
    await page.click('[data-pane=setup]');
    assert.equal(await page.locator('#setupPane #checkResult').count(),0);
    await shot('05-preferences');
    await page.selectOption('#glossarySel','none');
    await page.evaluate(()=>configQueue);
    assert.equal(await page.locator('#applyBtn').innerText(),'完成');
    assert.equal(data.glossary,'none');
    await page.click('#applyBtn');
    assert.equal(stops,0);
    assert.equal(posted,1);
    await page.click('#settingsBtn');
    await page.click('[data-pane=runtime]');
    await page.locator('#runtimePane #checkResult').filter({hasText:'RTX 4060'}).waitFor();
    await page.evaluate(()=>showProbe({...hostState.models,hardware:'CPU 8 线程',mt_ready:false,asr_ready:true,missing:['翻译模型']},'简体中文'));
    assert.match(await page.locator('#checkResult').textContent(),/待补齐/);
    assert.equal(await page.locator('#runtimeState').textContent(),'');
    for(const size of [{width:390,height:640},{width:852,height:697}]){
      await page.setViewportSize(size);
      await checkBounds();
    }
    assert.equal(await page.locator('#runtimePane [data-folder]').count(),0);
    await page.click('#checkBtn');
    await page.locator('#checkResult').filter({hasText:'RTX 4060'}).waitFor();
    await shot('06-runtime');
    await page.click('#repairBtn');
    await page.waitForSelector('#switchPanel');
    await page.click('#cancelSwitch');
    await page.click('[data-pane=setup]');
    await page.selectOption('[name=audio_source]','mic');
    await page.click('#applyBtn');
    await page.locator('#switchPanel').waitFor();
    await page.click('#cancelSwitch');
    assert.equal(posted,1);
    assert.equal(stops,0);
    await page.keyboard.press('Escape');
    refused=true;
    await page.selectOption('#source','mix');
    await page.click('#confirmSwitch');
    await page.locator('#notice').filter({hasText:'未收到末句确认'}).waitFor();
    assert.equal(await page.locator('#source').inputValue(),'agent');
    assert.equal(stops,1);
    assert.equal(starts,1);
    refused=false;
    await page.selectOption('#source','mix');
    await page.click('#confirmSwitch');
    await page.waitForFunction(()=>byId('confirmSwitch').disabled);
    assert.equal(await page.locator('#source').inputValue(),'agent');
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('#switchPanel').isVisible(),true);
    emit({lines:[{speaker:1,text:'最后一句。',translation:'The final sentence.'}],lines_from:demo.length});
    await page.getByText('The final sentence.').waitFor();
    pendingStop();
    await page.waitForFunction(()=>sourceSel.value==='mix' && !watchWs && !btn.disabled);
    assert.equal(starts,1);
    assert.equal(stops,2);
    assert.equal(await page.locator('#source').inputValue(),'mix');
    await page.reload();
    await page.waitForFunction(()=>watchWs?.readyState===1 && !settingsPanel.open);
    assert.equal(starts,2);
    assert.equal(posted,1);
    // Drive state changes explicitly so the auto-poll cannot race a manual reconnect.
    await page.evaluate(()=>clearTimeout(pollTimer));
    // A delayed health response after a failed agent used to turn Start into Watch.
    state.audio = 'error';
    state.audio_message = '收音中断，请重新开始。';
    data.desktop_audio = {source:'mix',receiving:false,signal:false};
    await page.evaluate(async()=>{await refreshHost(); await pollHealth();});
    assert.doesNotMatch(await page.textContent('#agentNote'),/Ctrl\+C/);
    assert.equal(await page.textContent('#btn'),'开始字幕');
    data.desktop_audio = null;
    await page.click('#btn');
    await page.waitForFunction(()=>watchWs?.readyState===1 && !busy);
    assert.equal(starts,3);
    assert.equal(await page.textContent('#btn'),'停止收音');

    // A live external producer remains read-only. Once it exits, refresh before starting.
    state.audio = 'idle';
    data.desktop_audio = {source:'system',receiving:true,signal:false};
    await page.evaluate(async()=>{await refreshHost(); await pollHealth();});
    await page.click('#btn');
    await page.waitForFunction(()=>watchWs?.readyState===1);
    assert.equal(starts,3);
    await page.click('#btn');
    data.desktop_audio = null;
    await page.click('#btn');
    await page.waitForFunction(()=>watchWs?.readyState===1 && !busy);
    assert.equal(starts,4);

    // Losing the local controller must not leave an apparently usable start/stop button.
    await page.route('**/app/state', r=>r.abort());
    await page.evaluate(()=>refreshHost());
    assert.equal(await page.textContent('#btn'),'重新连接');
    assert.equal(await page.locator('#emptyStart').isDisabled(),true);
    await page.setViewportSize({width:320,height:568});
    assert.ok(await page.locator('#agentNote').evaluate(e =>
      e.scrollWidth <= e.clientWidth && e.scrollHeight <= e.clientHeight));
    await page.unroute('**/app/state');
    await page.click('#btn');
    await page.waitForFunction(()=>btn.textContent==='停止收音' && !btn.disabled);
    assert.equal(starts,4);
    assert.equal(stops,2);
    assert.deepEqual(errors, []);
    console.log('onboarding, defaults, managed WS, source warning, delayed/failed drain and relaunch passed');
  } finally {
    await browser.close();
  }
}
run().catch(e=>{console.error(e);process.exitCode=1;});
