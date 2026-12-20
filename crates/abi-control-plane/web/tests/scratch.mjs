// Opt-in installed_scratch_onboarding fixture only. All decisions concern
// two fresh, fixed demo proposals inside this run's private test profile.
import { Database } from 'bun:sqlite';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, readdirSync, realpathSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { isDeepStrictEqual as same } from 'node:util';
import { until, upload, wait } from './lifecycle.mjs';

function check(ok) {
  if (!ok) throw new Error('scratch fixture mismatch');
}

export async function exerciseScratch({ view, profile, node, tools, scratchWorker, client, run, restartAuthority }) {
  const scratch = join(tools, 'governed-scratch');
  const ledger = join(tools, 'tool-approvals.sqlite');
  const history = join(tools, 'tool-worker-control.log');
  const model = await Bun.file(join(node, 'node-certificate.json')).json();
  const tool = await Bun.file(join(tools, 'node-certificate.json')).json();
  check(tool.node_id !== model.node_id && tool.claim.account_id === model.claim.account_id &&
    tool.claim.tenant_id === model.claim.tenant_id && same(tool.claim.capabilities, ['tool.execute']) &&
    same(model.claim.capabilities, ['model.infer']));
  check(tools === join(profile, 'scratch-node') && scratchWorker === join(profile, 'governed_relay_worker'));
  const command = [scratchWorker, tools, '--loopback-development'];
  const refusal = Bun.spawnSync({
    cmd: [...command, '--initialize'], cwd: profile, timeout: 5000,
    stdin: 'ignore', stdout: 'pipe', stderr: 'pipe',
  });
  check(refusal.exitCode === 1 && refusal.stderr.toString().includes('interactive') &&
    ![history, ledger, scratch].some(existsSync));

  let stage = 'terminal startup';
  let worker;
  let transcript;
  async function start(initialize) {
    transcript = '';
    worker = Bun.spawn({
      cmd: initialize ? [...command, '--initialize'] : command, cwd: profile, timeout: 40000,
      terminal: { cols: 160, rows: 32, data(_, chunk) {
        // Keep the private preview in memory only. Never echo PTY bytes.
        if (transcript.length < 65536) transcript += Buffer.from(chunk).toString();
      } },
    });
    await until(() => {
      check(worker.exitCode === null);
      return transcript.includes('Local create_new scratch demonstration ready.');
    });
  }
  async function stop() {
    if (!worker) return;
    if (worker.exitCode === null && !worker.signalCode) worker.kill('SIGINT');
    await worker.exited;
    worker.terminal.close();
    worker = undefined;
    transcript = '';
  }
  function approvals() {
    const db = new Database(ledger, { readonly: true });
    try {
      return db.query(`SELECT a.state, p.preview_json, i.state AS execution
        FROM local_governed_approvals p JOIN tool_approvals a USING(call_id)
        LEFT JOIN governed_tool_intents i ON i.approval_call_id = p.call_id`).all();
    } finally { db.close(); }
  }
  // Build both requests locally. No preview or proposition is taken from
  // the browser, from an existing job directory or from caller-supplied JSON.
  async function propose(name) {
    stage = 'prepare ' + name;
    const directory = join(profile, name);
    const input = directory + '.json';
    const parameters = { content: name + '-' + crypto.randomUUID() };
    const revision = 'scratch-create-v1';
    await Bun.write(input, JSON.stringify({ protocol: 'abi.governed-tool.v1', tool: 'create_scratch', revision, parameters }));
    run(client('relay_job'), 'prepare-tool', tools, input, directory, revision);
    const file = await Bun.file(join(directory, 'submission.json')).json();
    const binding = file.submission.binding;
    check(binding.node_id === tool.node_id && binding.tenant_id === tool.claim.tenant_id &&
      binding.account_id === tool.claim.account_id && binding.capability === 'tool.execute');
    const id = binding.job_id;
    const effect = join(realpathSync(scratch), 'effect-' + id + '.txt');
    const offset = transcript.length;
    await upload(view, file);
    await wait(view, `document.getElementById("job-${id}") && !document.querySelector("#job-file").value`);
    stage = 'match private terminal preview for ' + name;
    let prompt;
    await until(() => {
      check(worker.exitCode === null && transcript.length < 65536);
      prompt = /Type exactly: approve (sha256:[0-9a-f]{64})\r?\nOr: deny \1\r?\n/.exec(transcript.slice(offset));
      return !!prompt;
    });
    const printed = transcript.slice(offset, offset + prompt.index);
    check(printed.includes('{'));
    const preview = JSON.parse(printed.slice(printed.indexOf('{')));
    const rows = approvals().filter(r => JSON.parse(r.preview_json).request.attempt_id === id);
    check(rows.length === 1 && rows[0].state === 'pending' && rows[0].execution === null);
    check(same(preview, JSON.parse(rows[0].preview_json)));
    const digest = createHash('sha256').update('abi-local-approval-preview-v1\0').update(rows[0].preview_json).digest('hex');
    check(prompt[1] === 'sha256:' + digest && preview.version === 1 &&
      preview.request.attempt_id === id && preview.account_id === binding.account_id &&
      preview.node_id === binding.node_id && preview.tenant_id === binding.tenant_id &&
      preview.user_id === 'uid-' + process.geteuid() && preview.tool_id === 'create_scratch' &&
      preview.operation === 'local.scratch.create' && preview.grant_id === 'startup-scratch-grant' &&
      preview.resource === effect && !existsSync(effect) && same(preview.parameters, parameters) &&
      same(preview.expected_effects, ['Create this previously absent file with exactly the approved content; refuse overwrite.']) &&
      preview.created_at_ms <= Date.now() && Date.now() < preview.expires_at_ms &&
      preview.expires_at_ms <= binding.expires_at * 1000);
    return { id, directory, effect, parameters, digest: prompt[1], file };
  }
  const delivery = job => view.evaluate(`api('/v2/jobs/${job.id}/delivery?after=0')`);
  async function completed(job) {
    let page;
    await until(async () => {
      check(worker.exitCode === null);
      page = await delivery(job);
      return page.receipt.state === 'completed' && page.packets.some(p => p.kind === 'terminal');
    });
    check(page.packets.filter(p => p.kind === 'terminal').length === 1);
    return page;
  }
  async function importResult(job, page) {
    const output = join(job.directory, 'page.json');
    await Bun.write(output, JSON.stringify(page));
    run(client('relay_job'), 'import', job.directory, output);
    const result = JSON.parse(run(client('relay_job'), 'open-durable', job.directory));
    check(result.results.length === 1 && result.results[0].status === 'ok');
    const payload = JSON.parse(result.results[0].payload);
    check(payload.written === true &&
      payload.digest === 'sha256:' + createHash('sha256').update(job.parameters.content).digest('hex'));
    const ack = await Bun.file(join(job.directory, 'delivery-ack.json')).json();
    check(ack.job_id === job.id && ack.ack.terminal_digest);
    return ack;
  }
  try {
    await start(true);
    const accepted = await propose('scratch-allowed');
    stage = 'approve one fixed scratch creation';
    check(!readdirSync(scratch).length);
    worker.terminal.write('approve ' + accepted.digest + '\n');
    const page = await completed(accepted);
    const original = statSync(accepted.effect, { bigint: true });
    const admitted = readFileSync(history);
    function verifyEffect() {
      const current = statSync(accepted.effect, { bigint: true });
      check(current.ino === original.ino && current.mtimeNs === original.mtimeNs &&
        readFileSync(accepted.effect, 'utf8') === accepted.parameters.content &&
        readdirSync(scratch).length === 1 && same(readFileSync(history), admitted));
    }
    verifyEffect();
    stage = 'import and acknowledge the tool result';
    const ack = await importResult(accepted, page);
    await upload(view, ack, '#ack-file', '#ack-job');
    await wait(view, 'document.querySelector("#message").textContent.includes("Owning client receipt acknowledged")');
    const denied = await propose('scratch-denied');
    stage = 'deny the second distinct scratch proposal';
    check(denied.digest !== accepted.digest && denied.id !== accepted.id);
    worker.terminal.write('deny ' + denied.digest + '\n');
    await until(async () => (await delivery(denied)).receipt.state === 'unresolved');
    function verifyDecisions() {
      const rows = approvals();
      check(rows.length === 2 && !existsSync(denied.effect));
      const byJob = job => rows.find(row => JSON.parse(row.preview_json).request.attempt_id === job.id);
      check(byJob(accepted).state === 'consumed' && byJob(accepted).execution === 'succeeded');
      check(byJob(denied).state === 'denied' && byJob(denied).execution === null);
      verifyEffect();
    }
    verifyDecisions();
    stage = 'restart authority and worker for delivery recovery';
    await stop();
    await restartAuthority();
    const empty = await delivery(accepted);
    check(!empty.packets.length && same(empty.manifest, page.manifest));
    await start(false);
    await upload(view, accepted.file);
    await wait(view, 'document.querySelector("#message").textContent.includes("already completed")');
    const recovered = await completed(accepted);
    check(same(recovered.manifest, page.manifest) && same(recovered.packets, page.packets));
    check(same(await importResult(accepted, recovered), ack));
    await upload(view, denied.file);
    await wait(view, 'document.querySelector("#message").textContent.includes("unresolved")');
    const refused = await delivery(denied);
    check(worker.exitCode === null && !worker.signalCode &&
      refused.receipt.state === 'unresolved' && !refused.packets.length && !refused.manifest?.terminal_digest &&
      !transcript.includes('Type exactly: approve'));
    verifyDecisions();
    console.log('Separate model and tool enrollments. One approved scratch effect and one denial. Restart restored the exact result and acknowledgement without a second effect or review.');
  } catch (error) {
    console.error('Scratch fixture failed during ' + stage, error?.name, error?.line);
    throw new Error('Private scratch fixture failed');
  } finally {
    await stop();
  }
}
