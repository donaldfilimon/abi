// Manual macOS check launched by the Rust test issuer. Only the authority
// comes from the installed archive. All user-node clients are local examples.
import { isDeepStrictEqual } from 'node:util';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { click, signIn, until, upload, wait } from './lifecycle.mjs';

const [flag, profile, origin, authority, clients, scratchWorker] = Bun.argv.slice(2);
if (flag !== '--profile' || !profile || !/^http:\/\/127\.0\.0\.1:\d+$/.test(origin)) {
  throw new Error('Use the local installed authority test.');
}
const node = join(profile, 'accepted');
const client = name => join(clients, name);
const prompt = 'Synthetic transport check';
const children = new Set();
let stage = 'initialize private authority';
function check(value) {
  if (!value) throw new Error(stage);
}
function run(...cmd) {
  const result = Bun.spawnSync({ cmd, timeout: 10000, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe' });
  check(result.exitCode === 0);
  return result.stdout.toString();
}
function start(...cmd) {
  const child = Bun.spawn({ cmd, timeout: 60000, stdin: 'pipe', stdout: 'pipe', stderr: 'pipe' });
  children.add(child);
  return child;
}
async function stop(child) {
  const expiry = setTimeout(() => child.kill(), 5000);
  child.kill('SIGINT');
  const status = await child.exited;
  clearTimeout(expiry);
  check(status === 0);
  children.delete(child);
}
async function serve() {
  const server = start(authority, 'serve', join(profile, 'config.json'));
  const first = await server.stdout.getReader().read();
  check(new TextDecoder().decode(first.value).trim() ===
    'ABI account authority listening on ' + new URL(origin).host);
  return server;
}

async function pair(view, identity, approve, capability = 'model.infer') {
  stage = approve ? 'confirm exact enrollment' : 'decline enrollment';
  const tools = capability === 'tool.execute';
  const directory = tools ? join(profile, 'scratch-node') : approve ? node : join(profile, 'declined');
  const before = await view.evaluate('document.querySelector("#nodes").childElementCount');
  const enrollment = start(client('enroll'), origin, directory, ...(tools ? ['--tools'] : []));
  let output = '';
  let submitted = false;
  let confirmed = false;
  for await (const chunk of enrollment.stdout) {
    output += new TextDecoder().decode(chunk);
    const match = output.match(/pair with code:\n([^\n]+)\nLocal public key: (\[[^\n]+\])\n/);
    if (match && !submitted) {
      await click(view, '#code');
      await view.evaluate(`void (document.querySelector('#code').value = ${JSON.stringify(match[1])})`);
      await click(view, '#pair button');
      submitted = true;
    }
    if (submitted && !confirmed && output.includes('anything else to refuse:')) {
      const preview = output.split('Exact local approval preview:\n')[1].split('\nType the account ID')[0];
      const claim = JSON.parse(preview);
      await wait(view, `document.querySelector('#preview').textContent.includes("${claim.enrollment_id}")`);
      const shown = JSON.parse(await view.evaluate('document.querySelector("#preview").textContent'));
      check(isDeepStrictEqual(shown, claim) && isDeepStrictEqual(claim.public_key, JSON.parse(match[2])));
      check(identity === `Account ${claim.account_id} · Workspace ${claim.tenant_id}`);
      check(isDeepStrictEqual(claim.capabilities, [capability]));
      enrollment.stdin.write((approve ? claim.account_id : 'decline') + '\n');
      await enrollment.stdin.end();
      confirmed = true;
    }
  }
  const status = await enrollment.exited;
  children.delete(enrollment);
  check(confirmed && status === (approve ? 0 : 1));
  check(await Bun.file(join(directory, 'node-certificate.json')).exists() === approve);
  if (!approve) check((await new Response(enrollment.stderr).text()).includes('local enrollment refused'));
  await click(view, '#refresh');
  await wait(view, 'document.querySelector("#message").textContent.includes("Account connected")');
  await wait(view, `document.querySelector("#nodes").childElementCount === ${before + Number(approve)}`);
  return directory;
}

async function submit(view, name, command = 'prepare-durable', text = prompt) {
  const job = join(profile, name);
  const input = join(profile, name + '.txt');
  await Bun.write(input, text);
  run(client('relay_job'), command, node, input, job, 'local-echo-v1');
  const submission = await Bun.file(join(job, 'submission.json')).json();
  await upload(view, submission);
  const id = (submission.submission ?? submission).binding.job_id;
  await wait(view, `document.getElementById('job-${id}')?.textContent.includes('queued')`);
  return id;
}

async function refuseToolOnModelNode() {
  stage = 'refuse tool preparation on a model-only enrollment';
  const proposal = join(profile, 'proposal.json');
  const destination = join(profile, 'tool-job');
  const revision = 'scratch-create-v1';
  await Bun.write(proposal, JSON.stringify({
    protocol: 'abi.governed-tool.v1', tool: 'create_scratch', revision,
    parameters: { content: 'Synthetic tool proposal' },
  }));
  const result = Bun.spawnSync({
    cmd: [client('relay_job'), 'prepare-tool', node, proposal, destination, revision],
    timeout: 5000, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe',
  });
  check(result.exitCode === 1 && !result.stdout.length &&
    result.stderr.toString().startsWith('Local job operation refused') && !existsSync(destination));
  console.log('Model-only enrollment refused tool preparation before creating a job directory.');
}

async function retryReceipts(view) {
  // A reload loses the page-local job list. Upload the original sealed files,
  // never a replacement submission with a fresh job ID.
  const states = [['first', 'completed'], ['cancelled', 'cancelled'], ['interrupted', 'unresolved']];
  check(await view.evaluate('document.querySelector("#jobs").childElementCount === 0'));
  let matches = true;
  for (const [name, state] of states) {
    stage = 'reopen ' + state + ' receipt after reload';
    const file = await Bun.file(join(profile, name, 'submission.json')).json();
    const id = file.submission.binding.job_id;
    await upload(view, file);
    await wait(view, `document.getElementById("job-${id}")?.textContent.includes("${state}") && !document.querySelector("#job-file").value`);
    const text = await view.evaluate('document.querySelector("#message").textContent');
    const queued = /queued/i.test(text);
    console.log('Retried ' + state + ' receipt. UI reported queued:', queued);
    matches &&= !queued && text.includes(state) && !/refused|denied/i.test(text);
    const page = await view.evaluate(`api('/v2/jobs/${id}/delivery?after=0')`);
    check(page.receipt.state === state && page.receipt.binding.job_id === id);
    // The relay restarted and has no transient ciphertext. A missing page
    // should keep the initial cursor and the original result commitment.
    check(!page.packets.length && page.next === 0);
    if (state === 'completed') {
      check(page.manifest?.terminal_digest);
      await click(view, '#job-' + id + ' button:first-of-type');
      await wait(view, 'document.querySelector("#message").textContent.includes("worker to reconnect")');
    } else {
      check(!page.manifest?.terminal_digest);
    }
  }
  stage = 'show existing receipt states instead of a new queue confirmation';
  check(matches && await view.evaluate('document.querySelector("#jobs").childElementCount') === states.length);
}

async function startWorker(initialize) {
  stage = 'start local probe worker';
  const worker = start(client('relay_worker'), node, ...(initialize ? ['--initialize'] : []),
    '--loopback-development');
  const first = await worker.stdout.getReader().read();
  check(new TextDecoder().decode(first.value).includes('local-echo-v1 worker ready'));
  return worker;
}
async function rejectLegacy(view) {
  const worker = await startWorker(true);
  stage = 'refuse an ephemeral job without a delivery policy';
  const id = await submit(view, 'legacy', 'prepare');
  check(await worker.exited === 1);
  children.delete(worker);
  const diagnostic = (await new Response(worker.stderr).text()).trim();
  check(diagnostic.startsWith('Worker stopped during relay or recovery.') &&
    diagnostic.includes('prepare-durable') && !diagnostic.includes(id));
  stage = 'confirm offer without dispatch';
  const result = await view.evaluate(`api('/v1/jobs/${id}')`);
  check(result.receipt.state === 'offered' && !result.result);
  await click(view, '#job-' + id + ' button:last-child');
  await wait(view, `document.getElementById('job-${id}').textContent.includes('cancelled')`);
  console.log('The durable example refused a v1 offer without producing a result. Cancellation confirmed.');
}
async function echo(view, name, prior) {
  const worker = await startWorker(false);
  if (prior) {
    stage = 'recover the original encrypted packets after restart';
    const previous = prior.receipt.binding.job_id;
    await until(async () => {
      check(worker.exitCode === null);
      const recovered = await view.evaluate(`api('/v2/jobs/${previous}/delivery?after=0')`);
      if (!recovered.packets.some(p => p.kind === 'terminal')) {
        await Bun.sleep(150);
        return false;
      }
      check(recovered.packets.filter(p => p.kind === 'terminal').length === 1 &&
        isDeepStrictEqual(recovered.packets, prior.packets));
      const directory = join(profile, 'first');
      const file = join(directory, 'recovered.json');
      const ack = join(directory, 'delivery-ack.json');
      const original = await Bun.file(ack).json();
      await Bun.write(file, JSON.stringify(recovered));
      run(client('relay_job'), 'import', directory, file);
      check(isDeepStrictEqual(await Bun.file(ack).json(), original));
      check(run(client('relay_job'), 'open-durable', directory).trim() === prompt);
      return true;
    });
    console.log('The restarted worker restored byte-identical encrypted packets before the next request.');
  }
  stage = 'submit durable job';
  // A new job must be new work. Restore the original job's output above
  // instead of disguising its request as a second execution.
  const text = prior ? 'Check the reopened local workspace' : prompt;
  const id = await submit(view, name, 'prepare-durable', text);
  stage = 'watch sealed job ' + name;
  await click(view, '#job-' + id + ' button:nth-of-type(2)');
  try {
    await wait(view, 'document.querySelector("#message").textContent.includes("Encrypted completion available")');
  } catch (err) {
    const page = await view.evaluate(`api('/v2/jobs/${id}/delivery?after=0')`);
    const state = page.receipt.state;
    const known = ['queued', 'offered', 'dispatched', 'completed', 'unresolved', 'cancelled'];
    console.error('Worker exit', worker.exitCode, 'state', known.includes(state) ? state : 'other',
      'packets', page.packets.length);
    throw err;
  }
  stage = 'interrupt worker before the client imports the completed output';
  await stop(worker);
  stage = 'open verified local result';
  // Read through the signed-in page's own API without a system download dialog.
  const result = await view.evaluate(`api('/v2/jobs/${id}/delivery?after=0')`);
  check(result.receipt.binding.job_id === id && result.receipt.state === 'completed');
  const page = join(profile, name, 'output.json');
  await Bun.write(page, JSON.stringify(result));
  run(client('relay_job'), 'import', join(profile, name), page);
  check(run(client('relay_job'), 'open-durable', join(profile, name)).trim() === text);
  stage = 'acknowledge local import';
  const ack = await Bun.file(join(profile, name, 'delivery-ack.json')).json();
  check(ack.job_id === id && ack.ack.terminal_digest);
  await upload(view, ack, '#ack-file', '#ack-job');
  await wait(view, 'document.querySelector("#message").textContent.includes("Owning client receipt acknowledged")');
  console.log('Worker exited on one Ctrl-C. The client verified, opened and acknowledged its completed output.');
  return result;
}

async function checkRepeatedInput(view) {
  const worker = await startWorker(false);
  stage = 'reject a prior canonical request submitted with another job identity';
  const id = await submit(view, 'repeated');
  await until(() => worker.exitCode !== null);
  check(await worker.exited === 1);
  children.delete(worker);
  const page = await view.evaluate(`api('/v2/jobs/${id}/delivery?after=0')`);
  check(!page.packets.length && !page.manifest?.terminal_digest);
  check(run(client('relay_job'), 'open-durable', join(profile, 'first')).trim() === prompt);
  console.log('A new identity for the original request produced no replacement output.');
}

async function exercise() {
  run(authority, 'init', join(profile, 'control.sqlite'), origin);
  let server = await serve();
  using view = new Bun.WebView({ width: 1050, height: 900, dataStore: 'ephemeral' });
  stage = 'create synthetic account';
  const identity = await signIn(view, 'alice');
  async function restartAuthority() {
    await stop(server);
    server = await serve();
    await view.navigate('about:blank');
    await view.navigate(origin);
    await wait(view, 'document.querySelector("#nodes")?.textContent.includes("Enrolled")');
    check(await view.evaluate('document.querySelector("#tenant").textContent') === identity);
  }
  await pair(view, identity, false);
  stage = 'refuse startup after declined enrollment';
  const refusedStart = Bun.spawnSync({
    cmd: [client('relay_worker'), join(profile, 'declined'), '--loopback-development'],
    timeout: 5000, stdout: 'pipe', stderr: 'pipe',
  });
  check(refusedStart.exitCode === 1 && !refusedStart.stdout.length &&
    refusedStart.stderr.toString().startsWith('Worker refused startup'));
  await pair(view, identity, true);
  await refuseToolOnModelNode();
  stage = 'cancel queued job';
  const cancelled = await submit(view, 'cancelled');
  await click(view, '#job-' + cancelled + ' button:last-child');
  await wait(view, `document.getElementById('job-${cancelled}').textContent.includes('cancelled')`);
  await rejectLegacy(view);
  const first = await echo(view, 'first');
  // No worker is running. A queued handoff at authority restart is unresolved.
  await submit(view, 'interrupted', 'prepare-durable', 'Interrupted local handoff');
  stage = 'reopen authority and enrolled workspace';
  await restartAuthority();
  const previous = await view.evaluate(`api('/v1/jobs/${cancelled}')`);
  check(previous.receipt.state === 'cancelled' && !previous.result);
  await retryReceipts(view);
  check(run(client('relay_job'), 'open-durable', join(profile, 'first')).trim() === prompt);
  await checkRepeatedInput(view);
  // A refusal must not leave a partial journal entry that blocks startup.
  await echo(view, 'reopened', first);
  if (scratchWorker !== undefined) {
    stage = 'separate tool-only enrollment';
    check(scratchWorker === join(profile, 'governed_relay_worker'));
    const tools = await pair(view, identity, true, 'tool.execute');
    const { exerciseScratch } = await import('./scratch.mjs');
    stage = 'local scratch review';
    await exerciseScratch({ view, profile, node, tools, scratchWorker, client, run, restartAuthority });
  }
  stage = 'revoke enrollment and refuse submission';
  const modelIndex = await view.evaluate(`Array.from(document.querySelectorAll('#nodes li'))
    .findIndex(row => row.textContent.includes('model.infer'))`);
  check(modelIndex >= 0);
  await click(view, `#nodes li:nth-child(${modelIndex + 1}) button`);
  await wait(view, 'document.querySelector("#nodes").textContent.includes("Revoked")');
  const before = await view.evaluate('document.querySelector("#jobs").childElementCount');
  const refused = join(profile, 'refused');
  run(client('relay_job'), 'prepare-durable', node, join(profile, 'first.txt'), refused, 'local-echo-v1');
  await upload(view, await Bun.file(join(refused, 'submission.json')).json());
  await wait(view, 'document.querySelector("#message").textContent.includes("refused")');
  check(await view.evaluate('document.querySelector("#jobs").childElementCount') === before);
  await stop(server);
  console.log('Installed authority passed WebKit signup, decline, enrollment, cancellation, two local echoes across worker and service restart, and revoked-node refusal.');
}

try {
  await exercise();
} catch (err) {
  // Pairing codes, browser state, private files and child output stay private.
  console.error('Installed journey failed during ' + stage, err?.name, err?.line);
  process.exitCode = 1;
} finally {
  for (const child of children) {
    if (child.exitCode === null) child.kill();
    await child.exited;
  }
}
