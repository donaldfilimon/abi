'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const tick = () => new Promise(setImmediate);
function browser(reply) {
  const handlers = new Map(); const nodes = new Map(); const posts = [];
  function node(id) {
    return {
      files: [], value: '', children: [], listeners: {},
      replaceChildren() { this.children = []; },
      append(...items) { this.children.push(...items); },
      addEventListener(event, fn) {
        this.listeners[event] = fn;
        if (id) handlers.set(`${id}:${event}`, fn);
      },
      click() { this.listeners.click?.(); },
    };
  }
  const element = id => { if (!nodes.has(id)) nodes.set(id, node(id)); return nodes.get(id); };
  const context = vm.createContext({
    document: { getElementById: element, createElement: () => node(), cookie: '' },
    location: { origin: 'http://127.0.0.1:3000' }, Blob, URL, setTimeout: fn => fn(),
    fetch: async (url, options) => {
      if (options.method === 'POST') posts.push({ url, body: options.body && JSON.parse(options.body) });
      if (reply && url !== '/v1/account') return { ok: true, status: 200, json: () => reply(url) };
      return { ok: false, status: 401 };
    },
  });
  vm.runInContext(fs.readFileSync(`${__dirname}/../app.js`, 'utf8'), context);
  return { context, element, handlers, posts };
}
function submission() {
  const id = 'a1b2c3d4-1234-4321-8765-a1b2c3d4e5f6';
  return { submission: { binding: { protocol: 'abi.relay-job.v1', audience: 'http://127.0.0.1:3000', job_id: id, account_id: id, tenant_id: id, node_id: id, capability: 'model.infer', expires_at: 200, submitted_at: 100, max_result_bytes: 65536, reply_key: Array(32).fill(1) }, payload: { encapsulated_key: Array(32).fill(2), ciphertext: Array(32).fill(3) } }, delivery: { until_unix_s: 86500, binding_digest: 'a'.repeat(43), submission_digest: 'b'.repeat(43) } };
}
async function upload(value, b = browser()) {
  await tick();
  b.element('job-file').files = [{ size: 1024, text: async () => JSON.stringify(value) }];
  b.handlers.get('submit-job:submit')({ preventDefault() {} });
  await tick(); return b;
}
test('durable wrapper uses v2 and excludes private keys and plaintext', async () => {
  assert.equal((await upload(submission())).posts[0].url, '/v2/jobs');
  for (const mutate of [v => v.reply_key_seed = [1], v => v.delivery.prompt = 'private', v => v.submission.payload.prompt = 'private', v => v.delivery.until_unix_s = 9999999]) { const v = submission(); mutate(v); assert.equal((await upload(v)).posts.length, 0); }
});
test('acknowledgement validates local artifact without browser decryption claims', async () => {
  const b = browser(); const ack = { job_id: submission().submission.binding.job_id, ack: { manifest_digest: 'a'.repeat(43), contiguous: 2, terminal_digest: null } };
  await new Promise(setImmediate); b.element('ack-file').files = [{ size: 1024, text: async () => JSON.stringify(ack) }]; b.handlers.get('ack-job:submit')({ preventDefault() {} }); await new Promise(setImmediate); assert.equal(b.posts.length, 1); assert.match(b.posts[0].url, /\/v2\/jobs\/.*\/delivery\/ack/);
  ack.ack.plaintext = 'private'; b.handlers.get('ack-job:submit')({ preventDefault() {} }); await new Promise(setImmediate); assert.equal(b.posts.length, 1);
});
test('delivery messages distinguish partial, recovering, unavailable and expiry', () => {
  const b = browser(); const page = { policy: { policy: { until_unix_s: 99999999999 } }, receipt: { state: 'unresolved' }, packets: [] };
  b.context.page = page; assert.match(vm.runInContext('deliveryLabel(page)', b.context), /unavailable/); page.packets = [{}]; assert.match(vm.runInContext('deliveryLabel(page)', b.context), /Partial/); page.receipt.state = 'completed'; assert.match(vm.runInContext('deliveryLabel(page)', b.context), /Recovering/); page.policy.policy.until_unix_s = 0; assert.match(vm.runInContext('deliveryLabel(page)', b.context), /expired/);
});

test('governed tool ciphertext requires durable wrapper and offers no decision authority', async () => {
  const value = submission(); value.submission.binding.capability = 'tool.execute';
  assert.equal((await upload(value)).posts[0].url, '/v2/jobs');
  assert.equal((await upload(value.submission)).posts.length, 0);
  value.approval = { decision: 'approved' };
  assert.equal((await upload(value)).posts.length, 0);
});

test('retrying a durable upload keeps the next page, including the last legal delta cursor', async () => {
  const file = submission();
  const receipt = { binding: file.submission.binding, state: 'completed' };
  const cursors = [];
  const pages = [
    { packets: [{ kind: 'delta' }], next: 1 },
    { packets: Array(15).fill({ kind: 'delta' }), next: 16 },
    { packets: [{ kind: 'terminal' }], next: 16 },
    { packets: [], next: 0 },
  ];
  const b = browser(url => {
    if (url === '/v2/jobs') return receipt;
    cursors.push(url.split('?after=')[1]);
    return { receipt, policy: { policy: { until_unix_s: 99999999999 } }, ...pages.shift() };
  });
  for (let i = 0; i < 4; i++) {
    await upload(file, b);
    b.element('job-' + receipt.binding.job_id).children[1].click();
    await tick();
    if (i < 2) assert.match(b.element('message').textContent, /page downloaded/);
    if (i === 2) assert.match(b.element('message').textContent, /result downloaded/);
  }
  assert.deepEqual(cursors, ['0', '1', '16', '0']);
  assert.match(b.element('message').textContent, /Recovering/);
});

async function watchDurable(reply) {
  const file = submission();
  const receipt = { binding: file.submission.binding, state: 'completed' };
  const timers = [], cursors = [];
  const b = await upload(file, browser(url => {
    if (url === '/v2/jobs') return receipt;
    const after = Number(url.split('?after=')[1]);
    cursors.push(after);
    return {
      receipt, epoch: 'original', manifest: { terminal_digest: 'a'.repeat(43) },
      policy: { policy: { until_unix_s: 99999999999 } },
      ...reply(after, cursors.length),
    };
  }));
  b.context.setTimeout = fn => timers.push(fn);
  const row = b.element('job-' + receipt.binding.job_id);
  row.children[2].click();
  await tick();
  return {
    b, row, cursors, timers, message: b.element('message'),
    async poll() { assert.equal(timers.length, 1); timers.shift()(); await tick(); },
  };
}

test('watch reaches a terminal-only page without moving the manual download cursor', async () => {
  const w = await watchDurable(after => after === 0
    ? { packets: [{ kind: 'delta' }, { kind: 'delta' }], next: 2 }
    : { packets: [{ kind: 'terminal' }], next: 2 });
  const firstMessage = w.message.textContent;
  await w.poll();
  assert.deepEqual(w.cursors, [0, 2]);
  assert.doesNotMatch(firstMessage, /reconnect|available/);
  assert.match(w.message.textContent, /Encrypted completion available/);
  assert.match(w.row.children[0].textContent, /3 encrypted frames/);
  assert.equal(w.timers.length, 0);
  w.row.children[1].click();
  await tick();
  assert.deepEqual(w.cursors, [0, 2, 0]);
  assert.match(w.message.textContent, /page downloaded/);
  w.timers.shift()(); // release the download URL
});

test('watch restarts at zero across relay epochs and waits for an empty cache to refill', async () => {
  const prefix = { packets: Array(16).fill({ kind: 'delta' }), next: 16 };
  const last = { packets: [{ kind: 'terminal' }], next: 16 };
  const pages = [prefix, last, { packets: [], next: 0 }, prefix, last];
  const w = await watchDurable((_, n) => ({ epoch: n === 1 ? 'old' : 'new', ...pages.shift() }));
  await w.poll();
  assert.doesNotMatch(w.message.textContent, /available/);
  await w.poll();
  assert.match(w.message.textContent, /worker to reconnect/);
  await w.poll();
  await w.poll();
  assert.deepEqual(w.cursors, [0, 16, 0, 0, 16]);
  assert.match(w.message.textContent, /Encrypted completion available/);
  assert.equal(w.timers.length, 0);
});

test('watch stops at cancellation, expiry or a non-progressing or out-of-range cursor', async () => {
  const binding = submission().submission.binding;
  for (const [change, message] of [
    [{ receipt: { binding, state: 'cancelled' }, cancelled: true }, /cancelled/],
    [{ policy: { policy: { until_unix_s: 0 } } }, /expired/],
    [{ next: 0 }, /cursor/],
    [{ packets: Array(17).fill({ kind: 'delta' }), next: 17 }, /cursor/],
  ]) {
    const w = await watchDurable(() => ({ packets: [{ kind: 'delta' }], next: 1, ...change }));
    assert.match(w.message.textContent, message);
    assert.equal(w.timers.length, 0);
    assert.equal(w.row.children[2].textContent, 'Watch encrypted stream');
  }
});

test('signing out discards a pending terminal page', async () => {
  const w = await watchDurable(() => ({ packets: [{ kind: 'delta' }], next: 1 }));
  let release;
  w.b.context.fetch = url => {
    if (url === '/v1/logout') return { ok: true, status: 204 };
    assert.match(url, /delivery\?after=1$/);
    return new Promise(resolve => { release = resolve; });
  };
  await w.poll();
  w.b.element('logout').click();
  await tick();
  release({ ok: true, json: async () => ({
    receipt: { binding: submission().submission.binding, state: 'completed' },
    policy: { policy: { until_unix_s: 99999999999 } },
    epoch: 'original', manifest: { terminal_digest: 'a'.repeat(43) },
    packets: [{ kind: 'terminal' }], next: 1,
  }) });
  await tick();
  assert.match(w.message.textContent, /^Sign in/);
  assert.equal(w.timers.length, 0);
});

test('an earlier watch cannot restore a job after the cancellation receipt', async () => {
  const file = submission();
  const binding = file.submission.binding;
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  const b = await upload(file, browser(url => {
    if (url === '/v2/jobs') return { binding, state: 'queued' };
    if (url.endsWith('/cancel')) return { binding, state: 'cancelled' };
    return pending;
  }));
  const row = b.element('job-' + binding.job_id);
  row.children[2].click();
  await tick();
  row.children[3].click();
  await tick();
  assert.match(b.element('message').textContent, /cancelled/);
  release({ receipt: { binding, state: 'dispatched' }, policy: { policy: { until_unix_s: 0 } } });
  await tick();
  assert.match(b.element('message').textContent, /cancelled/);
  assert.match(row.children[0].textContent, /cancelled/);
  assert.equal(row.children[2].textContent, 'Watch encrypted stream');
});

test('receipt messages reflect the current state and leave uncertainty unresolved', async () => {
  const file = submission();
  for (const [state, expected] of [
    ['queued', /queued/], ['offered', /offered/], ['dispatched', /dispatched/],
    ['cancel_requested', /Cancellation requested/], ['cancelled', /cancelled/],
    ['completed', /completed/], ['expired', /expired/], ['unresolved', /unresolved/],
  ]) {
    const b = await upload(file, browser(() => ({ binding: file.submission.binding, state })));
    const status = b.element('message').textContent;
    assert.match(status, expected);
    if (state !== 'queued') assert.doesNotMatch(status, /queued/);
    if (state === 'unresolved') assert.doesNotMatch(status, /refused|denied|failed|completed/);
  }
});
