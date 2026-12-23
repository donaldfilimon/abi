'use strict';
const element = id => document.getElementById(id);
function message(text) { element('message').textContent = text; }
function csrf() { const values = document.cookie.split(';').map(s => s.trim()); const value = values.find(s => s.startsWith('__Host-abi_csrf=') || s.startsWith('abi_csrf=')); return value ? value.slice(value.indexOf('=') + 1) : ''; }
async function api(path, method = 'GET', body) {
  const response = await fetch(path, { method, credentials: 'same-origin', headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': csrf() }, body: body ? JSON.stringify(body) : undefined });
  if (response.status === 429 && method === 'POST' && (path === '/v1/jobs' || path === '/v2/jobs')) {
    throw new Error('Your workspace queue is full. Cancel a queued job or wait for one to finish.');
  }
  if (!response.ok) throw new Error(response.status === 401 ? 'Your session expired or this action was refused. Sign in again.' : 'Request refused. Check the code, expiry, and node status.');
  return response.status === 204 ? null : response.json();
}
let activeAccount;
function clearAccount() {
  stopWatching();
  activeAccount = undefined;
  element('signed-out').hidden = false;
  element('account').hidden = true;
  element('preview').hidden = true;
  for (const id of ['tenant', 'preview']) element(id).textContent = '';
  for (const id of ['nodes', 'jobs']) element(id).replaceChildren();
  for (const id of ['code', 'job-file', 'ack-file']) element(id).value = '';
  message('Sign in to manage your private nodes.');
}
async function refresh() {
  const generation = watchGeneration;
  try {
    const view = await api('/v1/account');
    if (generation !== watchGeneration) return;
    if (activeAccount && (activeAccount.account_id !== view.account.account_id || activeAccount.tenant_id !== view.account.tenant_id)) clearAccount();
    activeAccount = view.account;
    element('signed-out').hidden = true; element('account').hidden = false;
    element('tenant').textContent = `Account ${view.account.account_id} · Workspace ${view.account.tenant_id}`;
    element('nodes').replaceChildren(); element('empty').hidden = view.nodes.length > 0;
    for (const node of view.nodes) {
      const item = document.createElement('li'); const text = document.createElement('p');
      text.textContent = `${node.node_id} — ${node.revoked ? 'Revoked' : Date.now() >= node.expires_at * 1000 ? 'Credential expired' : 'Enrolled'} · ${node.capabilities.join(', ')}`;
      item.append(text);
      if (!node.revoked) { const button = document.createElement('button'); button.className = 'secondary'; button.textContent = 'Revoke'; button.addEventListener('click', () => run(async current => { await api(`/v1/nodes/${encodeURIComponent(node.node_id)}/revoke`, 'POST'); if (current()) await refresh(); })); item.append(button); }
      element('nodes').append(item);
    }
    message('Account connected. Enrollment status does not imply a worker is online.');
  } catch { if (generation === watchGeneration) clearAccount(); }
}
async function run(action) {
  const generation = watchGeneration;
  try { await action(() => generation === watchGeneration); }
  catch (error) { if (generation === watchGeneration) message(error.message); }
}
element('pair').addEventListener('submit', event => { event.preventDefault(); run(async current => {
  const preview = await api('/v1/enrollments/claim', 'POST', { user_code: element('code').value.trim() });
  if (!current()) return;
  element('code').value = ''; element('preview').hidden = false; element('preview').textContent = JSON.stringify(preview, null, 2);
  message('Code consumed. Check this exact account, workspace, public key, and capabilities on your node before approving locally.');
}); });
element('refresh').addEventListener('click', () => run(refresh));
element('logout').addEventListener('click', () => run(async current => { await api('/v1/logout', 'POST'); if (current()) clearAccount(); }));
element('delete').addEventListener('click', () => run(async current => { if (window.confirm('Delete your account and revoke every enrolled node?')) { await api('/v1/account', 'DELETE'); if (current()) clearAccount(); } }));

const watchedJobs = new Map();
const durableJobs = new Map();
let watchGeneration = 0;
refresh();
function stopWatching() { watchGeneration += 1; for (const token of watchedJobs.values()) token.active = false; watchedJobs.clear(); durableJobs.clear(); }
// A repeat upload returns the existing receipt, even after a page reload.
function receiptMessage(receipt) {
  switch (receipt.state) {
    case 'queued': return 'Encrypted job queued on your enrolled node.';
    case 'offered': return 'The relay offered this job to your node. Check its status there.';
    case 'dispatched': return 'The relay dispatched this job. Watch the stream for encrypted output.';
    case 'cancel_requested': return 'Cancellation requested. Waiting for the worker to confirm it stopped.';
    case 'cancelled': return 'This job was cancelled.';
    case 'completed': return 'This job already completed. Check for encrypted output or reopen the saved result locally.';
    case 'expired': return 'This job expired.';
    case 'unresolved': return 'The outcome is unresolved. Check the original job on your node before starting new work.';
    default: return 'Job status unavailable. Check your node.';
  }
}
function showJob(receipt, frameCount) {
  const id = receipt.binding.job_id;
  const durable = durableJobs.get(id);
  // A pending poll must not replace a confirmed cancellation with older data.
  const watching = watchedJobs.get(id);
  if (watching && ['cancelled', 'expired'].includes(receipt.state)) {
    watching.active = false;
    watchedJobs.delete(id);
  }
  let item = document.getElementById(`job-${id}`);
  if (!item) { item = document.createElement('li'); item.id = `job-${id}`; element('jobs').prepend(item); }
  item.replaceChildren(); const label = document.createElement('p'); label.textContent = `${id} · ${receipt.state}`;
  if (frameCount !== undefined) label.textContent += ` · ${frameCount} encrypted frames`;
  item.append(label);
  const refresh = document.createElement('button'); refresh.className = 'secondary'; refresh.textContent = 'Download encrypted output';
  refresh.addEventListener('click', () => run(async current => {
    const view = await api(durable ? `/v2/jobs/${encodeURIComponent(id)}/delivery?after=${durable.after}` : `/v1/jobs/${encodeURIComponent(id)}`); if (!current()) return; showJob(view.receipt, view.frames?.length || view.packets?.length || 0);
    if (view.result || view.frames?.length || view.packets?.length) {
      const url = URL.createObjectURL(new Blob([JSON.stringify(view)], { type: 'application/json' }));
      const link = document.createElement('a'); link.href = url; link.download = `abi-result-${id}.json`; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
      // The terminal packet can follow delta 16 on its own page. Only a
      // complete download should start over on the next click.
      if (durable) {
        const terminal = view.packets.some(p => p.kind === 'terminal');
        durable.after = terminal ? 0 : view.next;
        message(terminal
          ? 'Encrypted result downloaded. Import it with your local client.'
          : 'Encrypted page downloaded. Import it locally and check for the next page.');
      } else { message('Encrypted result downloaded. Open it with your local client and private reply key.'); }
    } else if (!durable && view.receipt.state === 'completed') {
      message('This job completed. Encrypted output is no longer held by the relay.');
    } else { message(durable ? deliveryLabel(view) : receiptMessage(view.receipt)); }
  })); item.append(refresh);
  const watch = document.createElement('button'); watch.className = 'secondary'; watch.textContent = watchedJobs.has(id) ? 'Watching encrypted stream' : 'Watch encrypted stream';
  watch.addEventListener('click', () => {
    if (watchedJobs.has(id)) return;
    // Watching must never consume a page the user still needs to download.
    const token = { active: true, after: 0 }; watchedJobs.set(id, token);
    const poll = async () => {
      if (!token.active) return;
      try {
        const view = await api(durable ? `/v2/jobs/${encodeURIComponent(id)}/delivery?after=${token.after}` : `/v1/jobs/${encodeURIComponent(id)}`);
        if (!token.active) return;
        const status = durable ? watchDelivery(view, token) : {
          count: view.frames?.length || view.packets?.length || 0,
          done: !['queued', 'offered', 'dispatched', 'cancel_requested'].includes(view.receipt.state),
        };
        if (status.done) { token.active = false; watchedJobs.delete(id); }
        showJob(view.receipt, status.count);
        if (durable) message(status.text);
        if (token.active) setTimeout(poll, 1000);
      } catch (error) { if (!token.active) return; token.active = false; watchedJobs.delete(id); message(error.message); }
    }; poll();
  }); item.append(watch);
  if (receipt.state === 'queued' || receipt.state === 'offered' || receipt.state === 'dispatched') {
    const cancel = document.createElement('button'); cancel.className = 'secondary'; cancel.textContent = 'Cancel';
    cancel.addEventListener('click', () => run(async current => {
      const receipt = await api(`/v1/jobs/${encodeURIComponent(id)}/cancel`, 'POST');
      if (!current()) return;
      showJob(receipt);
      message(receiptMessage(receipt));
    })); item.append(cancel);
  }
}
element('submit-job').addEventListener('submit', event => { event.preventDefault(); run(async current => {
  const file = element('job-file').files[0]; if (!file || file.size > 384 * 1024) throw new Error('Choose a bounded encrypted submission JSON file.');
  const submission = JSON.parse(await file.text());
  if (!current()) return;
  const durable = isDurableSubmission(submission);
  if (!durable && !isSealedSubmission(submission)) throw new Error('Choose a sealed job from the local client. Plaintext or unexpected fields will not be uploaded.');
  const receipt = await api(durable ? '/v2/jobs' : '/v1/jobs', 'POST', submission);
  if (!current()) return;
  const id = receipt.binding.job_id;
  if (durable && !durableJobs.has(id)) durableJobs.set(id, { after: 0 });
  showJob(receipt); element('job-file').value = ''; message(receiptMessage(receipt));
}); });

function isSealedSubmission(value, allowTools = false) {
  const object = (v, keys) => v && typeof v === 'object' && !Array.isArray(v) && Object.keys(v).length === keys.length && keys.every(k => Object.hasOwn(v, k));
  const bytes = (v, length) => Array.isArray(v) && v.length === length && v.every(n => Number.isInteger(n) && n >= 0 && n <= 255);
  const uuid = v => typeof v === 'string' && /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(v);
  if (!object(value, ['binding', 'payload']) || !object(value.payload, ['encapsulated_key', 'ciphertext'])) return false;
  const b = value.binding; const p = value.payload;
  if (!object(b, ['protocol', 'audience', 'job_id', 'account_id', 'tenant_id', 'node_id', 'capability', 'expires_at', 'submitted_at', 'max_result_bytes', 'reply_key'])) return false;
  return b.protocol === 'abi.relay-job.v1' && b.audience === location.origin && (b.capability === 'model.infer' || (allowTools && b.capability === 'tool.execute'))
    && [b.job_id, b.account_id, b.tenant_id, b.node_id].every(uuid)
    && [b.expires_at, b.submitted_at, b.max_result_bytes].every(Number.isSafeInteger)
    && b.max_result_bytes >= 4096 && b.max_result_bytes <= 65536
    && bytes(b.reply_key, 32) && bytes(p.encapsulated_key, 32)
    && Array.isArray(p.ciphertext) && p.ciphertext.length >= 16 && p.ciphertext.length <= 65552 && bytes(p.ciphertext, p.ciphertext.length);
}

function isDurableSubmission(value) {
  const exact = (v, keys) => v && typeof v === 'object' && !Array.isArray(v) && Object.keys(v).length === keys.length && keys.every(k => Object.hasOwn(v, k));
  const digest = v => typeof v === 'string' && /^[A-Za-z0-9_-]{43}$/.test(v);
  if (!exact(value, ['submission', 'delivery']) || !isSealedSubmission(value.submission, true) || !exact(value.delivery, ['until_unix_s', 'binding_digest', 'submission_digest'])) return false;
  const p = value.delivery; const b = value.submission.binding;
  return Number.isSafeInteger(p.until_unix_s) && p.until_unix_s >= b.submitted_at + 60 && p.until_unix_s <= b.submitted_at + 7 * 86400 && digest(p.binding_digest) && digest(p.submission_digest);
}
function isDeliveryAck(value) {
  const exact = (v, keys) => v && typeof v === 'object' && !Array.isArray(v) && Object.keys(v).length === keys.length && keys.every(k => Object.hasOwn(v, k));
  const digest = v => typeof v === 'string' && /^[A-Za-z0-9_-]{43}$/.test(v);
  return exact(value, ['job_id', 'ack']) && typeof value.job_id === 'string' && /^[0-9a-f-]{36}$/.test(value.job_id)
    && exact(value.ack, ['manifest_digest', 'contiguous', 'terminal_digest']) && digest(value.ack.manifest_digest)
    && Number.isInteger(value.ack.contiguous) && value.ack.contiguous >= 0 && value.ack.contiguous <= 16
    && (value.ack.terminal_digest === null || digest(value.ack.terminal_digest));
}
function terminalAvailable(page) {
  return page.manifest?.terminal_digest && page.packets?.some(p => p.kind === 'terminal');
}
function watchDelivery(page, token) {
  const count = token.after + page.packets.length;
  const text = deliveryLabel(page);
  if (Date.now() >= page.policy.policy.until_unix_s * 1000 || ['cancelled', 'expired'].includes(page.receipt.state)) {
    return { count, text, done: true };
  }
  if (page.cancelled || page.receipt.state !== 'completed') return { count, text };
  // A restarted relay has a new transient cache. Recheck the prefix before
  // counting packets from the new process, even if it has the terminal.
  if (token.after && token.epoch !== page.epoch) {
    token.after = 0;
    return { count: 0, text: 'Relay restarted. Checking encrypted output from the first page.' };
  }
  if (!page.packets.length || !page.manifest?.terminal_digest) return { count, text };
  if (terminalAvailable(page)) return { count, text, done: true };
  // A page can fill the byte budget before the terminal fits. Advance by
  // exactly its deltas, at most once per poll, including the final cursor 16.
  if (page.next !== count || page.next > 16) {
    return { count, text: 'Unexpected delivery cursor. Check the original job on your node.', done: true };
  }
  token.after = page.next;
  token.epoch = page.epoch;
  return { count, text: 'This job completed. Checking the next encrypted page.' };
}
function deliveryLabel(page) {
  if (Date.now() >= page.policy.policy.until_unix_s * 1000) return 'Delivery retention expired.';
  if (page.cancelled) return receiptMessage(page.receipt) + ' Only the verified saved prefix can be imported.';
  if (page.receipt.state === 'unresolved') return page.packets?.length ? 'Partial output; execution remains unresolved.' : 'Worker output unavailable. ' + receiptMessage(page.receipt);
  if (page.receipt.state === 'completed') return terminalAvailable(page) ? 'Encrypted completion available. Import locally, then upload its receipt acknowledgement.' : 'This job completed. Recovering encrypted output requires your worker to reconnect.';
  return receiptMessage(page.receipt);
}
element('ack-job').addEventListener('submit', event => { event.preventDefault(); run(async current => {
  const file = element('ack-file').files[0]; if (!file || file.size > 4096) throw new Error('Choose a bounded local receipt acknowledgement.');
  const value = JSON.parse(await file.text()); if (!isDeliveryAck(value)) throw new Error('Choose an acknowledgement exported by your local verified client.');
  if (!current()) return;
  await api(`/v2/jobs/${encodeURIComponent(value.job_id)}/delivery/ack`, 'POST', value.ack);
  if (!current()) return;
  element('ack-file').value = ''; message('Owning client receipt acknowledged. Worker ciphertext remains retained until its immutable delivery deadline.');
}); });
