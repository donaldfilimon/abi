'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
const tick = () => new Promise(resolve => setImmediate(resolve));
async function browser(views) {
  const nodes = new Map(); const created = []; const timers = []; const requests = [];
  function node() { return { textContent: '', children: [], listeners: {}, append(...items) { this.children.push(...items); }, prepend(...items) { this.children.unshift(...items); }, replaceChildren(...items) { this.children = items; }, addEventListener(name, handler) { this.listeners[name] = handler; } }; }
  const element = id => { if (!nodes.has(id)) nodes.set(id, node()); return nodes.get(id); };
  const context = vm.createContext({ document: { cookie: '', getElementById: element, createElement() { const n = node(); created.push(n); return n; } }, location: { origin: 'http://127.0.0.1:3000' }, setTimeout(fn) { timers.push(fn); }, fetch: async url => {
    requests.push(url); if (url === '/v1/account') return { ok: false, status: 401 };
    return { ok: true, status: 200, json: async () => views.shift() };
  } });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../app.js'), 'utf8'), context); await tick();
  vm.runInContext('showJob({binding:{job_id:"job"},state:"dispatched"})', context);
  const watch = created.find(n => n.textContent === 'Watch encrypted stream');
  return { context, element, created, timers, requests, watch };
}
test('watch polls encrypted frame counts through cancellation acknowledgement', async () => {
  const b = await browser([
    { receipt: { binding: { job_id: 'job' }, state: 'cancel_requested' }, frames: [{ payload: { ciphertext: [1, 2, 3] } }] },
    { receipt: { binding: { job_id: 'job' }, state: 'cancelled' }, frames: [{ payload: { ciphertext: [1, 2, 3] } }] },
  ]);
  b.watch.listeners.click(); await tick();
  assert.match(b.element('job-job').children[0].textContent, /cancel_requested.*1 encrypted frames/);
  assert.equal(b.timers.length, 1); b.timers.shift()(); await tick();
  assert.match(b.element('job-job').children[0].textContent, /cancelled.*1 encrypted frames/);
  assert.equal(b.timers.length, 0);
  assert.deepEqual(b.requests.filter(p => p.includes('/v1/jobs/')), ['/v1/jobs/job', '/v1/jobs/job']);
});
test('logout stops a pending watch response from restoring private job metadata', async () => {
  const b = await browser([{ receipt: { binding: { job_id: 'job' }, state: 'dispatched' }, frames: [] }]);
  b.watch.listeners.click(); vm.runInContext('stopWatching()', b.context); await tick();
  assert.equal(b.timers.length, 0);
});
test('a scheduled watch stops before sending another request after sign-out', async () => {
  const b = await browser([{ receipt: { binding: { job_id: 'job' }, state: 'queued' } }]);
  b.watch.listeners.click(); await tick();
  await b.element('logout').listeners.click();
  b.timers.shift()(); await tick();
  assert.equal(b.requests.filter(p => p === '/v1/jobs/job').length, 1);
  assert.match(b.element('message').textContent, /Sign in/);
});
test('a late pair preview, cancellation and failure cannot restore a retired account', async () => {
  const b = await browser([]);
  const pending = new Map();
  b.context.fetch = url => new Promise(resolve => pending.set(url, resolve));
  b.element('code').value = 'disposable';
  b.element('pair').listeners.submit({ preventDefault() {} });
  const cancel = b.created.find(n => n.textContent === 'Cancel');
  cancel.listeners.click();
  b.watch.listeners.click();
  const logout = b.element('logout').listeners.click();
  pending.get('/v1/logout')({ ok: true, status: 204 });
  await logout;
  pending.get('/v1/enrollments/claim')({ ok: true, json: async () => ({ tenant: 'prior' }) });
  pending.get('/v1/jobs/job/cancel')({ ok: true, json: async () => ({ binding: { job_id: 'job' }, state: 'cancelled' }) });
  pending.get('/v1/jobs/job')({ ok: false, status: 401 });
  await tick();
  assert.equal(b.element('code').value, '');
  assert.equal(b.element('preview').textContent, '');
  assert.equal(b.element('preview').hidden, true);
  assert.match(b.element('job-job').children[0].textContent, /dispatched/);
  assert.match(b.element('message').textContent, /^Sign in/);
});
