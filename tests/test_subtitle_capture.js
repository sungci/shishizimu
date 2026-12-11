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

test('mix mode falls back to tab audio only when microphone is unavailable', async () => {
  const audio = track();
  const video = track();
  const context = loadCapture({
    getUserMedia: async () => { throw Error('NotFoundError: Requested device not found'); },
    getDisplayMedia: async () => new MediaStream([audio, video]),
  });
  context.hint = { textContent: '' };
  context.streams = await context.acquireStreams('mix');
  assert.equal(context.streams.length, 1);
  assert.match(context.hint.textContent, /仅采集浏览器标签页声音/);
  context.cleanupAudioCapture();
  assert.equal(audio.stopped, true);
  assert.equal(video.stopped, true);
});

test('cancelling display selection releases the mic in mix mode', async () => {
  const mic = track();
  const context = loadCapture({
    getUserMedia: async () => new MediaStream([mic]),
    getDisplayMedia: async () => { throw Error('user cancelled'); },
  });
  await assert.rejects(() => context.acquireStreams('mix'), /user cancelled/);
  assert.equal(mic.stopped, true);
});
