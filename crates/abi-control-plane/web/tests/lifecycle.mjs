// Invoked by service::tests::browser_ui against its private loopback server.
// Real WebKit forms, file inputs, navigation and isolated cookie stores.
import { join } from 'node:path';

const [flag, profile, origin] = Bun.argv.slice(2);
if (flag !== '--profile' || !profile || !/^http:\/\/127\.0\.0\.1:\d+$/.test(origin)) {
  throw new Error('Start this check with the Rust loopback fixture.');
}
let stage = 'start';
function check(value) {
  if (!value) throw new Error(stage);
}
async function until(condition) {
  const deadline = Date.now() + 10000;
  while (Date.now() < deadline) {
    if (await condition()) return;
    await Bun.sleep(25);
  }
  throw new Error(stage);
}
async function wait(view, condition) {
  await until(async () => {
    // WebKit can replace the current JavaScript context during a redirect.
    try { return await view.evaluate(`Boolean(${condition})`); } catch { return false; }
  });
}
async function click(view, selector) {
  const target = `document.querySelector(${JSON.stringify(selector)})`;
  await wait(view, `${target}?.offsetWidth && !${target}.disabled`);
  await view.evaluate(`${target}.scrollIntoView({ block: 'center' })`);
  await view.click(selector);
}
async function signIn(view, name) {
  stage = 'sign in with a test identity';
  await view.navigate(origin);
  await click(view, '#signed-out a');
  await click(view, '#' + name);
  await wait(view, 'document.querySelector("#account")?.offsetWidth');
  return view.evaluate('document.querySelector("#tenant").textContent');
}
async function pair(view, name) {
  stage = 'enter pairing code';
  const code = await Bun.file(join(profile, name + '.pair')).text();
  await click(view, '#code');
  await view.evaluate(`void (document.querySelector('#code').value = ${JSON.stringify(code)})`);
  stage = 'claim pairing';
  await click(view, '#pair button');
  await wait(view, 'document.querySelector("#preview").textContent.includes("model.infer")');
  stage = 'wait for local confirmation';
  const jobs = join(profile, name + '.jobs');
  await until(() => Bun.file(jobs).exists());
  stage = 'refresh enrollment';
  await click(view, '#refresh');
  await wait(view, 'document.querySelector("#nodes").textContent.includes("Enrolled")');
  stage = 'load test jobs';
  return Bun.file(jobs).json();
}
async function upload(view, job, file = '#job-file', form = '#submit-job') {
  // The encrypted file comes from the test node, never a live file picker.
  await view.evaluate(`(() => {
    const files = new DataTransfer();
    files.items.add(new File([${JSON.stringify(JSON.stringify(job))}], 'job.json', { type: 'application/json' }));
    document.querySelector(${JSON.stringify(file)}).files = files.files;
  })()`);
  await click(view, form + ' button');
}
async function add(view, job) {
  await upload(view, job);
  await wait(view, `document.getElementById("job-${job.binding.job_id}")?.textContent.includes("queued")`);
}

async function run() {
  using alice = new Bun.WebView({ width: 1050, height: 900, dataStore: 'ephemeral' });
  using bob = new Bun.WebView({ width: 1050, height: 900, dataStore: 'ephemeral' });
  const first = await signIn(alice, 'alice');
  const second = await signIn(bob, 'bob');
  check(first && second && first !== second);
  const a = await pair(alice, 'alice');
  const b = await pair(bob, 'bob');
  stage = 'distinct node and workspace identities';
  check(first.includes(a[0].binding.tenant_id) && second.includes(b[0].binding.tenant_id));
  check(a[0].binding.node_id !== b[0].binding.node_id);
  check(!(await bob.evaluate('document.querySelector("#nodes").textContent')).includes(a[0].binding.node_id));

  stage = 'private job form rejects an operator capability';
  const operator = structuredClone(a[0]);
  operator.binding.capability = 'operator.train';
  await upload(alice, operator);
  await wait(alice, 'document.querySelector("#message").textContent.includes("Choose a sealed job")');
  check(await alice.evaluate('document.querySelector("#jobs").childElementCount === 0'));

  stage = 'fill only the first private queue';
  check(a.length === 11);
  for (const job of a.slice(0, 10)) await add(alice, job);
  await upload(alice, a[10]);
  await wait(alice, 'document.querySelector("#message").textContent.includes("queue is full")');
  check(await alice.evaluate('document.querySelector("#jobs").childElementCount === 10'));
  stage = 'second tenant still admits a job';
  await add(bob, b[0]);
  stage = 'leave a running watch and reopen the second account';
  await click(bob, '#jobs li button:nth-of-type(2)');
  await wait(bob, 'document.querySelector("#jobs").textContent.includes("Watching encrypted stream")');
  await bob.navigate('about:blank');
  await bob.navigate(origin);
  await wait(bob, 'document.querySelector("#nodes")?.textContent.includes("Enrolled")');
  check(await bob.evaluate('document.querySelector("#tenant").textContent') === second);
  // Watches are page-local. The server still counts the first job once.
  check(await bob.evaluate('!document.querySelector("#jobs").children.length && !document.querySelector("#job-file").value'));
  for (const job of b.slice(1, 10)) await add(bob, job);
  await upload(bob, b[10]);
  await wait(bob, 'document.querySelector("#message").textContent.includes("queue is full")');
  check(await bob.evaluate('document.querySelector("#jobs").childElementCount === 9'));
  stage = 'cancel a queued job and reuse its slot';
  await click(alice, '#jobs li:first-child button:last-child');
  await wait(alice, 'document.querySelector("#message").textContent.includes("Cancellation requested")');
  await add(alice, a[10]);

  stage = 'revoke and recover the first account';
  await click(alice, '#nodes button');
  await wait(alice, 'document.querySelector("#nodes").textContent.includes("Revoked")');
  await alice.evaluate(`(() => {
    document.querySelector('#code').value = 'discard';
    for (const id of ['job-file', 'ack-file']) {
      const files = new DataTransfer();
      files.items.add(new File(['{}'], 'discard.json', {type:'application/json'}));
      document.getElementById(id).files = files.files;
    }
  })()`);
  await click(alice, '#logout');
  await wait(alice, 'document.querySelector("#signed-out").offsetWidth');
  stage = 'clear retired pairing and job state on sign-out';
  check(await alice.evaluate(`['#preview','#tenant','#nodes','#jobs'].every(q => !document.querySelector(q).textContent)
    && ['#code','#job-file','#ack-file'].every(q => !document.querySelector(q).value)`));
  check(await signIn(alice, 'alice') === first);
  await wait(alice, 'document.querySelector("#nodes").textContent.includes("Revoked")');

  stage = 'decline, then confirm deletion of the disposable account';
  await click(alice, 'summary');
  // WebView has no manual dialog handler. Exercise both answers to the
  // native prompt in this temporary page only.
  await alice.evaluate('void (window.confirm = () => false)');
  await click(alice, '#delete');
  check(await alice.evaluate('!document.querySelector("#account").hidden'));
  await alice.evaluate('void (window.confirm = () => true)');
  await click(alice, '#delete');
  await wait(alice, 'document.querySelector("#signed-out").offsetWidth');
  stage = 'peer account remains enrolled';
  await bob.navigate(origin);
  await wait(bob, 'document.querySelector("#nodes")?.textContent.includes("Enrolled")');
  check(await bob.evaluate('document.querySelector("#tenant").textContent') === second);
  console.log('WebKit passed two accounts, node approval, queue isolation, operator refusal, cancellation, revoke, sign-out, recovery and deletion.');
}
export { click, signIn, until, upload, wait };

if (import.meta.main) {
  try {
    await run();
  } catch (err) {
    // Never print a browser URL, pairing code, file contents or response.
    console.error('WebKit lifecycle failed during ' + stage, err?.name, err?.line);
    process.exitCode = 1;
  }
}
