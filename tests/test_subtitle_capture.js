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

test('stopping tab capture releases its audio and video tracks', async () => {
  const audio = track();
  const video = track();
  const context = loadCapture({ getDisplayMedia: async () => new MediaStream([audio, video]) });
  context.streams = await context.acquireStreams('tab');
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
