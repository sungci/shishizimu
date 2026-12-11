const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { test } = require('node:test');
const { runInNewContext } = require('node:vm');

const page = readFileSync(join(__dirname, '..', 'subtitle.html'), 'utf8');
const capture = page.slice(page.indexOf('async function acquireStreams'), page.indexOf('function finalizeWsClose'));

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
