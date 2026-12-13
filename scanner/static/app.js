import * as THREE from 'three';
import { STLLoader } from '/static/vendor/three/STLLoader.js';
import { OrbitControls } from '/static/vendor/three/OrbitControls.js';

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
let current = null;          // selected scan name
let lastJobId = null, lastJobStatus = null;

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  let data = null;
  try { data = await r.json(); } catch { /* not json */ }
  if (!r.ok) throw new Error((data && data.error) || `${r.status} ${r.statusText}`);
  return data;
}

// ---------------------------------------------------------------- tabs
function showTab(name) {
  $$('.tabs button').forEach((b) => b.classList.toggle('active', b.dataset.tab === name));
  $$('.tab').forEach((t) => t.classList.toggle('active', t.id === 'tab-' + name));
  if (name !== 'live') liveOff();
  if (name === 'scan') viewer.resize();
}
$$('.tabs button').forEach((b) => b.addEventListener('click', () => showTab(b.dataset.tab)));

// ---------------------------------------------------------------- scan list and state polling
function flags(s) {
  return (s.captured ? 'C' : '·') + (s.built ? 'B' : '·') + (s.measured ? 'M' : '·');
}

function renderList(scans) {
  const ul = $('#scanlist');
  const html = scans.slice().reverse().map((s) =>
    `<li data-name="${s.name}" class="${s.name === current ? 'sel' : ''}">` +
    `<span class="flags">${flags(s)}</span><span>${s.name}</span><span class="when">${s.merged_from ? 'merged ' + s.merged_from.length : (s.captured_at || '')}</span></li>`).join('');
  if (ul.dataset.html !== html) {
    ul.innerHTML = html || '<li class="hint">No scans yet</li>';
    ul.dataset.html = html;
    ul.querySelectorAll('li[data-name]').forEach((li) => li.addEventListener('click', () => selectScan(li.dataset.name)));
  }
}

let mergeKey = '';
function renderMerge(scans) {
  const built = scans.filter((s) => s.built);
  const key = built.map((s) => s.name).join('|');
  if (key === mergeKey) return;
  const ticked = new Set($$('#mergelist input:checked').map((i) => i.value));
  mergeKey = key;
  $('#mergelist').innerHTML = built.length ? built.slice().reverse().map((s) =>
    `<label class="check"><input type="checkbox" value="${s.name}" ${ticked.has(s.name) ? 'checked' : ''}> ${s.name}` +
    `${s.merged_from ? ' <span class="hint">(merged)</span>' : ''}</label>`).join('') : 'No built scans yet';
  $$('#mergelist input').forEach((i) => i.addEventListener('change', mergeButton));
  mergeButton();
}
function mergeButton() {
  const ticked = $$('#mergelist input:checked').map((i) => i.value);
  const main = $('#mergemain');
  const chosen = ticked.includes(main.value) ? main.value : ticked[0];
  main.innerHTML = ticked.length ? ticked.map((n) => `<option>${n}</option>`).join('') : '<option value="">tick scans first</option>';
  if (ticked.length) main.value = chosen;
  main.disabled = !ticked.length;
  $('#mergebtn').disabled = ticked.length < 2;
}
$('#mergeform').addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const fd = new FormData(ev.target);
  const main = $('#mergemain').value;                         // goes first: the merge keeps it whole
  const sources = [main, ...$$('#mergelist input:checked').map((i) => i.value).filter((n) => n !== main)];
  try {
    await api('/api/merge', { name: fd.get('name').trim(), sources, orient: fd.get('orient') });
    current = fd.get('name').trim();
  } catch (e) { alert(e.message); }
});

function renderJob(job) {
  const pill = $('#jobpill'), box = $('#jobbox');
  if (!job) { pill.className = 'pill idle'; pill.textContent = 'idle'; return; }
  pill.className = 'pill ' + job.status;
  pill.textContent = job.status === 'running' ? `${job.kind} ${job.scan} · ${Math.round(100 * job.progress)}%`
                                             : `${job.kind} ${job.scan}: ${job.status}`;
  box.classList.remove('hidden');
  $('#jobtitle').textContent = `${job.kind} — ${job.scan}`;
  const mins = Math.floor(job.elapsed / 60), secs = Math.round(job.elapsed % 60);
  $('#jobtext').textContent = `${job.status} · ${mins}:${String(secs).padStart(2, '0')} · ${job.text || ''}`;
  $('#jobbar').style.width = `${Math.round(100 * job.progress)}%`;
  $('#jobbar').style.background = job.status === 'failed' ? 'var(--bad)' : job.status === 'stopped' ? 'var(--warn)'
    : job.status === 'done' ? 'var(--ok)' : 'var(--accent)';
  const log = $('#joblog');
  const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
  const lines = job.lines.concat(job.error ? ['', job.error] : []);
  log.innerHTML = lines.map((l) => {
    const e = l.replace(/&/g, '&amp;').replace(/</g, '&lt;');
    return /WARNING|!!|Abort|error|failed/i.test(l) ? `<span class="warn">${e}</span>` : e;
  }).join('\n');
  if (atBottom) log.scrollTop = log.scrollHeight;
  $('#stopjob').disabled = job.status !== 'running';
  const running = job.status === 'running';
  $$('#actions button, #newform button').forEach((b) => (b.disabled = running));
  // a job just finished: refresh what it changed
  if (job.id === lastJobId && lastJobStatus === 'running' && !running && job.scan === current) selectScan(current, true);
  lastJobId = job.id; lastJobStatus = job.status;
}

async function poll() {
  try {
    const st = await api('/api/state');
    renderList(st.scans);
    renderMerge(st.scans);
    renderJob(st.job);
  } catch (e) { $('#jobpill').textContent = 'server not reachable'; $('#jobpill').className = 'pill failed'; }
  setTimeout(poll, 1000);
}

// ---------------------------------------------------------------- one scan
async function selectScan(name, keepView) {
  current = name;
  if (location.hash !== `#scan=${name}`) history.replaceState(null, '', `#scan=${encodeURIComponent(name)}`);
  $('#scantab').disabled = false;
  $('#scantab').textContent = `Scan: ${name}`;
  $$('#scanlist li').forEach((li) => li.classList.toggle('sel', li.dataset.name === name));
  if (!keepView) showTab('scan');
  const s = await api(`/api/scans/${encodeURIComponent(name)}`);
  $('#scanname').textContent = name;
  const bits = [];
  if (s.captured) bits.push(`${s.frames} poses, ${s.captured_at}`);
  if (s.setup) bits.push(`setup from ${s.setup_source}`);
  if (s.merged_from) {
    bits.push(`merged from ${s.merged_from.join(', ')}`);
    const inp = s.merge.inputs.slice(1);
    bits.push(inp.map((i) => `${i.name}: ${(i.overlap * 100).toFixed(0)}% overlap, ${i.residual_median_mm.toFixed(2)} mm`).join('; '));
    if (inp.some((i) => i.weak_share < 0.03)) bits.push('⚠ one scan is weakly fixed along one direction: add a scan with the object in another orientation');
    if (inp.some((i) => i.ambiguous)) bits.push('⚠ ambiguous alignment: check the result');
  }
  if (s.built && !s.merged_from) bits.push(`built ${s.built_at}, fx ${s.fx}` + (s.axis_fit_mm ? `, axis fit ${s.axis_fit_mm.toFixed(2)} mm` : ''));
  else if (s.built) bits.push(`built ${s.built_at}`);
  $('#scanstatus').textContent = bits.join(' · ') || 'empty';
  const f = `/files/${encodeURIComponent(name)}`;
  const thumb = s.files['preview.png'] ? `${f}/recon/preview.png` : s.thumb ? `${f}/color_000.png` : '';
  $('#thumb').src = thumb ? `${thumb}?t=${Date.now()}` : '';
  $('#thumb').style.display = thumb ? '' : 'none';
  for (const [id, file] of [['#dl-closed', 'mesh.stl'], ['#dl-open', 'mesh_open.stl']]) {
    const a = $(id);
    a.classList.toggle('off', !s.files[file]);
    a.href = `${f}/recon/${file}?download`;
  }
  $('#measure').textContent = s.measure ? s.measure.replace(/^.*mesh_open\.stl:.*\n/, '') : (s.built ? 'Not measured yet: press Measure.' : '—');
  $$('#actions button[data-act]').forEach((b) => {
    const needsMeshOnly = b.dataset.act === 'measure' || b.dataset.act === 'verify';
    b.style.display = s.merged_from && !needsMeshOnly ? 'none' : '';   // a merge has nothing to build or calibrate
    if (b.dataset.act !== 'calibrate' && b.dataset.act !== 'check')
      b.disabled = needsMeshOnly ? !s.built : (!s.captured || (b.dataset.reuse && !s.built));
  });
  renderVerify(s.verify, f);
  viewer.load(s.built ? `${f}/recon/${$('input[name=which]:checked').value}` : null);
}

function renderVerify(v, f) {
  $('#verify').classList.toggle('hidden', !v);
  if (!v) return;
  const sign = (x, d = 2) => (x >= 0 ? '+' : '') + x.toFixed(d);
  const errs = v.dimensions.filter((d) => d.scan !== null).map((d) => d.scan - d.true);
  const rms = errs.length ? Math.sqrt(errs.reduce((a, e) => a + e * e, 0) / errs.length) : null;
  $('#verifysum').textContent =
    `Surface error ${v.surface.mean_mm.toFixed(2)} mm mean, ${v.surface.p95_mm.toFixed(2)} mm at 95% · ` +
    `${v.surface.covered_pct.toFixed(0)}% of the part seen` + (rms === null ? '' : ` · dimensions ${rms.toFixed(2)} mm rms`) +
    ` · scale: horizontal ${sign(v.scale.horizontal_pct)}%, vertical ${sign(v.scale.vertical_pct)}%, ` +
    `surface offset ${sign(v.scale.offset_mm)} mm`;
  const design = v.dimensions.some((d) => !d.measured_part);
  $('#verifytable').innerHTML = '<tr><th>Dimension (mm)</th><th>True</th><th>Scan</th><th>Error</th></tr>' +
    v.dimensions.map((d) => `<tr><td>${d.name.replace(/_/g, ' ')}</td><td>${d.true.toFixed(2)}${d.measured_part ? '' : '*'}</td>` +
      (d.scan === null ? '<td colspan="2" class="hint">not seen</td>'
                       : `<td>${d.scan.toFixed(2)}</td><td>${sign(d.scan - d.true)}</td>`) + '</tr>').join('') +
    (design ? '<tr><td colspan="4" class="hint">* design value: put your caliper measurement in cad/refpart_dims.toml</td></tr>' : '');
  const img = `${f}/recon/refcheck.png?t=${Date.now()}`;
  $('#verifyimg').src = img;
  $('#verifylink').href = img;
}

$$('#actions button[data-act]').forEach((b) => b.addEventListener('click', async () => {
  if (!current) return;
  if (b.dataset.act === 'calibrate' &&
      !confirm('Solve the Kinect scale from the marker sheet in this scan and save it for all future builds?')) return;
  try {
    await api(`/api/scans/${encodeURIComponent(current)}/${b.dataset.act}`, b.dataset.reuse ? { reuse_axis: true } : {});
  } catch (e) { alert(e.message); }
}));
$$('input[name=which]').forEach((r) => r.addEventListener('change', () => current && selectScan(current, true)));
$('#delscan').addEventListener('click', async () => {
  if (!current) return;
  const name = current;
  let info;
  try { info = await api(`/api/scans/${encodeURIComponent(name)}`); } catch (e) { alert(e.message); return; }
  const what = info.captured ? `${info.frames} captured poses and ` : '';
  const used = info.used_by && info.used_by.length
    ? `\n\n${info.used_by.join(', ')} was merged from it and keeps its own mesh (it just loses the link).` : '';
  if (!confirm(`Delete scan "${name}"?\n\nThis removes ${what}the mesh files (${info.size_mb} MB) from disk and cannot be undone.${used}`)) return;
  try {
    await fetch(`/api/scans/${encodeURIComponent(name)}`, { method: 'DELETE' }).then(async (r) => {
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `${r.status} ${r.statusText}`);
    });
    current = null;
    history.replaceState(null, '', '#');
    $('#scantab').disabled = true;
    $('#scantab').textContent = 'Scan';
    showTab('live');
    poll();
  } catch (e) { alert(e.message); }
});
$('#stopjob').addEventListener('click', () => api('/api/job/stop', {}));

$('#newform').addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const fd = new FormData(ev.target);
  const name = fd.get('name').trim();
  const body = {};
  if (fd.get('poses')) body.poses = Number(fd.get('poses'));
  if (fd.get('avg')) body.avg = Number(fd.get('avg'));
  if (fd.get('allow_far')) body.allow_far = true;
  liveOff();
  try {
    await api(`/api/scans/${encodeURIComponent(name)}/${fd.get('all') ? 'all' : 'capture'}`, body);
    current = name;
  } catch (e) {
    if (/exists/.test(e.message) && confirm(`${name} already exists. Replace it?`)) {
      body.overwrite = true;
      await api(`/api/scans/${encodeURIComponent(name)}/${fd.get('all') ? 'all' : 'capture'}`, body).catch((e2) => alert(e2.message));
    } else alert(e.message);
  }
});

// ---------------------------------------------------------------- live view and turntable
let liveOn = false;
function liveOff() {
  if (!liveOn) return;
  liveOn = false;
  $('#liveimg').src = '';
  $('#liveoff').style.display = '';
  $('#livebtn').textContent = 'Start live view';
}
$('#livebtn').addEventListener('click', () => {
  if (liveOn) { liveOff(); api('/api/live/stop', {}); return; }
  liveOn = true;
  $('#liveoff').style.display = 'none';
  $('#liveimg').src = `/api/live.mjpg?t=${Date.now()}`;
  $('#livebtn').textContent = 'Stop live view';
});
$('#liveimg').addEventListener('error', () => { if (liveOn) { liveOff(); $('#liveoff').textContent = 'Live view unavailable (Kinect busy or unplugged)'; } });

async function table(body) {
  try {
    const r = await api('/api/turntable', body);
    $('#pos').textContent = `pos ${r.pos.toFixed(1)}°`;
  } catch (e) { $('#pos').textContent = e.message; }
}
$$('[data-step]').forEach((b) => b.addEventListener('click', () => table({ cmd: 'step', deg: Number(b.dataset.step) })));
$('#goto0').addEventListener('click', () => table({ cmd: 'goto', deg: 0 }));

// ---------------------------------------------------------------- 3D viewer
const viewer = (() => {
  const el = $('#view3d');
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  el.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(35, 1, 1, 5000);
  camera.up.set(0, 0, 1);                                     // scans are Z-up, millimetres
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.zoomSpeed = 1.5;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8899aa, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  scene.add(sun);
  const grid = new THREE.GridHelper(200, 20, 0xb0b8c0, 0xd5dade);
  grid.rotation.x = Math.PI / 2;                              // grid in the platter plane (z = 0), 10 mm squares
  scene.add(grid);
  let mesh = null, url = null;
  const loader = new STLLoader();

  function resize() {
    const w = el.clientWidth, h = el.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);

  function load(u) {
    $('#noview').style.display = u ? 'none' : '';
    if (u === url) return;
    url = u;
    if (mesh) { scene.remove(mesh); mesh.geometry.dispose(); mesh = null; }
    $('#viewinfo').textContent = '';
    if (!u) return;
    $('#viewinfo').textContent = 'loading…';
    loader.load(`${u}${u.includes('?') ? '&' : '?'}t=${Date.now()}`, (geo) => {
      if (url !== u) return;
      geo.computeVertexNormals();
      geo.computeBoundingBox();
      const bb = geo.boundingBox, size = new THREE.Vector3(), c = new THREE.Vector3();
      bb.getSize(size); bb.getCenter(c);
      mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0xc9b79c, roughness: 0.8, metalness: 0.0,
        side: THREE.DoubleSide }));
      scene.add(mesh);
      const r = Math.max(size.x, size.y, size.z);
      controls.target.copy(c);
      camera.position.set(c.x + 1.6 * r, c.y - 1.6 * r, c.z + 1.0 * r);
      sun.position.copy(camera.position);
      controls.update();
      $('#viewinfo').textContent = `${size.x.toFixed(1)} × ${size.y.toFixed(1)} × ${size.z.toFixed(1)} mm · ` +
        `${(geo.attributes.position.count / 3).toLocaleString()} triangles`;
      resize();
    }, undefined, () => { $('#viewinfo').textContent = 'could not load the mesh'; });
  }

  (function loop() {
    requestAnimationFrame(loop);
    controls.update();
    sun.position.copy(camera.position);
    renderer.render(scene, camera);
  })();
  resize();
  return { load, resize };
})();

poll();
const m = location.hash.match(/^#scan=(.+)$/);
if (m) selectScan(decodeURIComponent(m[1])).catch(() => history.replaceState(null, '', '#'));
