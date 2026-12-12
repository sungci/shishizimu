const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { test } = require('node:test');
const { runInNewContext } = require('node:vm');

const page = readFileSync(join(__dirname, '..', 'subtitle.html'), 'utf8');
const capture = page.slice(page.indexOf('async function acquireStreams'), page.indexOf('function finalizeWsClose'));

test('incremental grouping matches full rendering across revisions, silence, and clear', () => {
  const ctx = {};
  runInNewContext(page.slice(page.indexOf('function speakerSlot'), page.indexOf('function removePending()'))
    + '\nthis.state = transcript;', ctx);
  const rows = [];
  function apply(from, lines, edits = []) {
    for (const [index, row] of edits) rows[index] = row;
    rows.splice(from, rows.length - from, ...lines);
    assert.notEqual(ctx.updateTranscript(lines, from, edits), null);
    assert.equal(JSON.stringify(ctx.state.groups), JSON.stringify(ctx.groupSpeechLines(rows)));
  }
  const line = i => ({ speaker: 1, text: `第${i}句。` });
  apply(0, Array.from({ length: 1200 }, (_, i) => line(i)));
  assert.equal(ctx.state.groups.length, 1200, 'each sentence is its own pair');
  const first = ctx.state.groups[0];
  const middle = ctx.state.groups[100];
  apply(1199, [line(1199)], [[2, { ...line(2), translation: 'late translation' }]]);
  assert.equal(middle, ctx.state.groups[100]);
  apply(1199, [{ ...line(1199), translation: 'late translation' }, { speaker: -2 }]);
  assert.equal(first, ctx.state.groups[0]);
  apply(1201, [], [[3, { ...line(3), refined_text: 'changed source' }], [4, { ...line(4), same_lang: true }]]);
  apply(1201, [{ speaker: 2, text: 'next' }]);
  apply(1194, [{ ...line(1194), refined_text: 'revised' }]);
  apply(10, []);
  assert.equal(ctx.updateTranscript([], 11), null);
  apply(0, []);
  apply(0, [line(0)]);
});

function track() {
  return { stopped: false, stop() { this.stopped = true; }, addEventListener() {} };
}

class MediaStream {
  constructor(tracks) { this.tracks = tracks; }
  getTracks() { return this.tracks; }
  getAudioTracks() { return [this.tracks[0]]; }
  getVideoTracks() { return this.tracks.slice(1); }
}

function loadCapture(mediaDevices) {
  const context = {
    navigator: { mediaDevices },
    preview: { srcObject: null, play: async () => {} },
    MediaStream,
    streams: [], sources: [], processor: null, silentGain: null, audioCtx: null,
  };
  runInNewContext(capture, context);
  return context;
}

test('stopping mix capture releases mic, audio, and video tracks', async () => {
  const mic = track();
  const audio = track();
  const video = track();
  const context = loadCapture({
    getUserMedia: async () => new MediaStream([mic]),
    getDisplayMedia: async () => new MediaStream([audio, video]),
  });
  context.streams = await context.acquireStreams('mix');
  assert.equal(context.streams.length, 2);
  context.cleanupAudioCapture();
  assert.equal(mic.stopped, true);
  assert.equal(audio.stopped, true);
  assert.equal(video.stopped, true);
});

test('mix mode invokes getDisplayMedia before getUserMedia and streams tab audio before delayed mic resolves', async () => {
  const order = [];
  const mic = track();
  const audio = track();
  const video = track();
  let resolveMic;
  const micPromise = new Promise((r) => { resolveMic = r; });
  const attachedMic = [];
  const context = loadCapture({
    getDisplayMedia: async () => {
      order.push('display');
      return new MediaStream([audio, video]);
    },
    getUserMedia: async () => {
      order.push('mic');
      return micPromise;
    },
  });
  const streams = await context.acquireStreams('mix', {
    deferMic: true,
    onMicStream: (s) => {
      context.streams.push(s);
      attachedMic.push(s);
    },
  });
  context.streams = streams;
  assert.deepEqual(order, ['display', 'mic']);
  assert.equal(streams.length, 1);
  assert.equal(attachedMic.length, 0);

  resolveMic(new MediaStream([mic]));
  await streams._micPromise;
  assert.equal(attachedMic.length, 1);

  context.cleanupAudioCapture();
  assert.equal(mic.stopped, true);
  assert.equal(audio.stopped, true);
  assert.equal(video.stopped, true);
});

test('mix mode falls back to tab audio only when microphone is rejected', async () => {
  const audio = track();
  const video = track();
  let deniedCalled = false;
  const context = loadCapture({
    getUserMedia: async () => { throw Error('NotAllowedError: Permission denied'); },
    getDisplayMedia: async () => new MediaStream([audio, video]),
  });
  context.hint = { textContent: '' };
  context.streams = await context.acquireStreams('mix', {
    onMicDenied: () => { deniedCalled = true; },
  });
  assert.equal(context.streams.length, 1);
  assert.equal(deniedCalled, true);
  context.cleanupAudioCapture();
  assert.equal(audio.stopped, true);
  assert.equal(video.stopped, true);
});

test('cancelling display selection never requests mic and rejects cleanly', async () => {
  let micRequested = false;
  const context = loadCapture({
    getUserMedia: async () => { micRequested = true; return new MediaStream([track()]); },
    getDisplayMedia: async () => { throw Error('user cancelled'); },
  });
  await assert.rejects(() => context.acquireStreams('mix'), /user cancelled/);
  assert.equal(micRequested, false);
});

test('late display and mic approvals after cleanupAudioCapture stop their tracks immediately', async () => {
  const lateAudio = track();
  const lateVideo = track();
  const lateMic = track();
  let resolveDisplay;
  let resolveMic;
  const context = loadCapture({
    getDisplayMedia: () => new Promise((r) => { resolveDisplay = r; }),
    getUserMedia: () => new Promise((r) => { resolveMic = r; }),
  });

  const pendingDisplay = context.acquireStreams('mix');
  context.cleanupAudioCapture();
  resolveDisplay(new MediaStream([lateAudio, lateVideo]));
  await assert.rejects(() => pendingDisplay, /采集已取消/);
  assert.equal(lateAudio.stopped, true);
  assert.equal(lateVideo.stopped, true);

  const audio2 = track();
  const video2 = track();
  const context2 = loadCapture({
    getDisplayMedia: async () => new MediaStream([audio2, video2]),
    getUserMedia: () => new Promise((r) => { resolveMic = r; }),
  });
  const streams = await context2.acquireStreams('mix', { deferMic: true });
  context2.streams = streams;
  context2.cleanupAudioCapture();
  resolveMic(new MediaStream([lateMic]));
  await streams._micPromise;
  assert.equal(lateMic.stopped, true);
  assert.equal(audio2.stopped, true);
  assert.equal(video2.stopped, true);
});

test('microphone denial prompts once and constraint failure alone permits fallback', async () => {
  let attempts = 0;
  const denied = loadCapture({
    getUserMedia: async () => { attempts++; throw Object.assign(Error('denied'), {name:'NotAllowedError'}); },
  });
  await assert.rejects(denied.acquireStreams('mic'), /denied/);
  assert.equal(attempts, 1);
  const retry = loadCapture({
    getUserMedia: async ({audio}) => {
      if (audio !== true) throw Object.assign(Error('unsupported'), {name:'OverconstrainedError'});
      return new MediaStream([track()]);
    },
  });
  const result = await retry.acquireStreams('mic');
  assert.equal(result.length, 1);
  const missing = loadCapture({});
  await assert.rejects(missing.acquireStreams('mic'), /无法使用麦克风/);
});

function retryContext(getUserMedia, permission = 'granted') {
  const context = loadCapture({ getUserMedia });
  context.__captureToken = 1;
  context.setTimeout = fn => fn();
  context.navigator.permissions = { query: async () => ({state:permission}) };
  return context;
}

test('mic reconnect pins the physical device and avoids constraint fallback', async () => {
  const calls = [];
  const old = Object.assign(track(), {readyState:'live', getSettings:()=>({deviceId:'original'})});
  const context = retryContext(async ({audio}) => {
    calls.push(audio.deviceId.exact);
    if (calls.length < 3) throw Object.assign(Error('missing'),{name:'OverconstrainedError'});
    return new MediaStream([old]);
  });
  context.navigator.mediaDevices.enumerateDevices = async () => [
    {kind:'audioinput', deviceId:'default', groupId:'other'},
    {kind:'audioinput', deviceId:'original', groupId:'previous'},
  ];
  const recovered = await context.recoverMic(1, {deviceId:'default', groupId:'previous'});
  assert.equal(recovered.getAudioTracks()[0],old);
  assert.deepEqual(calls,['original','original','original']);
});

test('recovery stops at three failures and never prompts or switches inputs', async () => {
  let calls = 0;
  const fail = async () => {calls++;throw Object.assign(Error('absent'),{name:'NotFoundError'});};
  for (const permission of ['prompt','denied']) {
    assert.equal(await retryContext(fail,permission).recoverMic(1,{deviceId:'old'}),null);
  }
  const noAlias = retryContext(fail);
  assert.equal(await noAlias.recoverMic(1,{deviceId:'default'}),null);
  assert.equal(calls,0);
  assert.equal(await noAlias.recoverMic(1,{deviceId:'old'}),null);
  assert.equal(calls,3);
  const other = Object.assign(track(),{readyState:'live', getSettings:()=>({deviceId:'other'})});
  const context = retryContext(async ()=>new MediaStream([other]));
  assert.equal(await context.recoverMic(1,{deviceId:'old'}),null);
  assert.equal(other.stopped,true);
});

test('stop while retrying invalidates both delayed and in-flight microphone requests', async () => {
  let calls = 0;
  const delayed = retryContext(async ()=>{calls++;});
  const pending = delayed.recoverMic(1,{deviceId:'old'});
  delayed.cleanupAudioCapture();
  assert.equal(await pending,null);
  assert.equal(calls,0);
  const late = track();
  const active = retryContext(async ()=>{
    active.cleanupAudioCapture();
    return new MediaStream([late]);
  });
  assert.equal(await active.recoverMic(1,{deviceId:'old'}),null);
  assert.equal(late.stopped,true);
});
