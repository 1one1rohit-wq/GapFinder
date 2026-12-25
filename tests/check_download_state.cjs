// Execute the real helper without a browser dependency; fail on document navigation.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.resolve(__dirname, '../ui_server/static/downloads.js'), 'utf8');

async function check(outcome) {
  const status = {style: {}, textContent: ''};
  const button = {disabled: false};
  const stream = {closed: false, close() { throw Error('SSE must stay open'); }};
  const log = [{step: 'profile', ok: true}];
  const anchors = [], timers = [], revoked = [];
  const context = {
    runId: 'run_original', es: stream, _eventLog: log, screen: 'running',
    show() { throw Error('Download must not change view'); },
    document: {
      getElementById(id) { assert.equal(id, 'download-status'); return status; },
      body: {appendChild(a) { anchors.push(a); }},
      createElement(tag) {
        assert.equal(tag, 'a');
        return {click() {
          assert.equal(this.href, 'blob:test');
          assert.equal(this.target, undefined);
          assert.equal(this.download, 'run_original.zip');
        }, remove() { this.removed = true; }};
      }
    },
    URL: {createObjectURL() { return 'blob:test'; }, revokeObjectURL(url) { revoked.push(url); }},
    setTimeout(fn, delay) { assert.ok(delay > 0); timers.push(fn); },
    fetch: async (url, options) => {
      assert.equal(url, '/api/audit/run_original/download');
      assert.equal(options.cache, 'no-store');
      assert.equal(button.disabled, true);
      // An SSE message can arrive while the download is pending.
      log.push({step: 'baseline', ok: false});
      if (outcome === 'network') throw Error('network unavailable');
      return {ok: outcome !== 'http', status: 500,
        blob: async () => { if (outcome === 'body') throw Error('interrupted body'); return {}; }};
    }
  };
  Object.defineProperty(context, 'location', {set() {throw Error('Must not navigate');}});
  context.window = context;
  vm.createContext(context);
  vm.runInContext(source, context);
  await context.download('/api/audit/run_original/download', 'run_original.zip', button);
  assert.equal(context.runId, 'run_original');
  assert.equal(context.es, stream);
  assert.equal(context._eventLog, log);
  assert.equal(context.screen, 'running');
  assert.equal(log.length, 2);
  assert.equal(button.disabled, false);
  assert.equal(stream.closed, false);
  if (outcome === 'success') {
    assert.equal(anchors.length, 1);
    assert.equal(anchors[0].removed, true);
    assert.equal(status.textContent, 'Download ready.');
    assert.deepEqual(revoked, []);
    timers.forEach(fn => fn());
    assert.deepEqual(revoked, ['blob:test']);
  } else {
    assert.equal(anchors.length, 0);
    assert.match(status.textContent, /Download failed:.*Please try again/);
    assert.equal(timers.length, 0);
  }
}

(async () => {
  for (const outcome of ['success', 'http', 'network', 'body']) await check(outcome);
  console.log('Download state regression checks passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
