const PROJECTS = [
  // 17 Charan ASCII (Pygame + NumPy)
  { id: "black-hole", title: "Black Hole", group: "Charan ASCII", mode: "pygame", path: "projects/BLACK-HOLE/black_hole.py", pkgs: [], assets: [] },
  { id: "birthday-cake", title: "Birthday Cake", group: "Charan ASCII", mode: "pygame", path: "projects/BIRTHDAY-CAKE/birthday_cake.py", pkgs: [], assets: [] },
  { id: "butterfly", title: "Butterfly", group: "Charan ASCII", mode: "pygame", path: "projects/BUTTERFLY/butterfly.py", pkgs: [], assets: [] },
  { id: "cat-knight", title: "Cat Knight", group: "Charan ASCII", mode: "pygame", path: "projects/CAT-KNIGHT/cat_knight.py", pkgs: [], assets: ["projects/CAT-KNIGHT/cat_knight_frames.npz"] },
  { id: "diamond-ring", title: "Diamond Ring", group: "Charan ASCII", mode: "pygame", path: "projects/DIAMOND-RING/diamond_ring.py", pkgs: [], assets: [] },
  { id: "flip-phone", title: "Flip Phone", group: "Charan ASCII", mode: "pygame", path: "projects/FLIP-PHONE/flip_phone.py", pkgs: [], assets: [] },
  { id: "gnome", title: "Gnome", group: "Charan ASCII", mode: "pygame", path: "projects/GNOME/gnome.py", pkgs: [], assets: [] },
  { id: "goldfish", title: "Goldfish", group: "Charan ASCII", mode: "pygame", path: "projects/GOLDFISH/goldfish.py", pkgs: [], assets: [] },
  { id: "good-luck", title: "Good Luck", group: "Charan ASCII", mode: "pygame", path: "projects/GOOD-LUCK/good_luck.py", pkgs: ["opencv-python"], spritesDir: "projects/GOOD-LUCK/sprites" },
  { id: "i-love-you", title: "I Love You", group: "Charan ASCII", mode: "pygame", path: "projects/I-LOVE-YOU/i_love_you.py", pkgs: ["opencv-python"], spritesDir: "projects/I-LOVE-YOU/sprites" },
  { id: "money-rain", title: "Money Rain", group: "Charan ASCII", mode: "pygame", path: "projects/MONEY-RAIN/money_rain.py", pkgs: [], assets: [] },
  { id: "night-tide", title: "Night Tide", group: "Charan ASCII", mode: "pygame", path: "projects/NIGHT-TIDE/night_tide.py", pkgs: [], assets: [] },
  { id: "rose", title: "Rose", group: "Charan ASCII", mode: "pygame", path: "projects/ROSE/rose.py", pkgs: [], assets: [] },
  { id: "skipped-a-beat", title: "Skipped a Beat", group: "Charan ASCII", mode: "pygame", path: "projects/SKIPPED-A-BEAT/skipped_a_beat.py", pkgs: [], assets: ["projects/SKIPPED-A-BEAT/skipped_a_beat_frames.npz"] },
  { id: "snowman", title: "Snowman", group: "Charan ASCII", mode: "pygame", path: "projects/SNOWMAN/snowman.py", pkgs: [], assets: [] },
  { id: "swan", title: "Swan", group: "Charan ASCII", mode: "pygame", path: "projects/SWAN/swan.py", pkgs: ["scipy"], assets: ["projects/SWAN/swan_shape.npz"] },
  { id: "watching", title: "Watching", group: "Charan ASCII", mode: "pygame", path: "projects/WATCHING/watching.py", pkgs: [], assets: [] },

  // 3 Standalone 3D / Ray-Marched ASCII
  { id: "kitten-ascii", title: "3D Kitten & Yarn", group: "3D / Parametric ASCII", mode: "render", path: "projects/KITTEN-ASCII/kitten_ascii.py", pkgs: ["opencv-python"], assets: [] },
  { id: "heart-ascii", title: "3D Heart (30 Languages)", group: "3D / Parametric ASCII", mode: "render", path: "projects/HEART-ASCII/heart_ascii.py", pkgs: ["opencv-python"], assets: [] },
  { id: "rose-ascii", title: "3D Blooming Rose", group: "3D / Parametric ASCII", mode: "render", path: "projects/ROSE-ASCII/rose_ascii.py", pkgs: ["opencv-python"], assets: [] },
];

const canvas = document.getElementById("stageCanvas");
const ctx = canvas.getContext("2d", { alpha: false });
const projectListEl = document.getElementById("projectList");
const searchInput = document.getElementById("searchInput");
const overlayStatus = document.getElementById("overlayStatus");
const statusText = document.getElementById("statusText");
const runtimeBadge = document.getElementById("runtimeBadge");
const currentTitleEl = document.getElementById("currentTitle");
const currentMetaEl = document.getElementById("currentMeta");
const fpsLabel = document.getElementById("fpsLabel");

const btnPrev = document.getElementById("btnPrev");
const btnNext = document.getElementById("btnNext");
const btnPause = document.getElementById("btnPause");
const btnRestart = document.getElementById("btnRestart");
const btnScreenshot = document.getElementById("btnScreenshot");
const btnSource = document.getElementById("btnSource");
const sourceModal = document.getElementById("sourceModal");
const sourceTitle = document.getElementById("sourceTitle");
const sourceCode = document.getElementById("sourceCode");
const btnCloseModal = document.getElementById("btnCloseModal");

let pyodide = null;
let loadedPkgs = new Set(["numpy", "pillow"]);
let mountedFiles = new Set();
let activeProject = null;
let frameCount = 0;
let lastFpsTime = performance.now();
let rgbaCache = null;

function setStatus(msg, show = true) {
  statusText.textContent = msg;
  overlayStatus.classList.toggle("hidden", !show);
}

function renderSidebar(filter = "") {
  const q = filter.trim().toLowerCase();
  const groups = ["Charan ASCII", "3D / Parametric ASCII"];
  projectListEl.innerHTML = "";

  for (const g of groups) {
    const items = PROJECTS.filter(
      (p) => p.group === g && (p.title.toLowerCase().includes(q) || p.id.includes(q))
    );
    if (!items.length) continue;

    const label = document.createElement("div");
    label.className = "group-label";
    label.textContent = `${g} (${items.length})`;
    projectListEl.appendChild(label);

    for (const p of items) {
      const btn = document.createElement("button");
      btn.className = "proj-item" + (activeProject?.id === p.id ? " active" : "");
      btn.innerHTML = `<span>${p.title}</span><span class="proj-tag">${p.pkgs.length ? p.pkgs[0].replace("-python", "") : "numpy"}</span>`;
      btn.onclick = () => selectProject(p);
      projectListEl.appendChild(btn);
    }
  }
}

function ensureDir(vfsPath) {
  const parts = vfsPath.split("/").slice(0, -1);
  let cur = "";
  for (const part of parts) {
    if (!part) continue;
    cur += "/" + part;
    try {
      pyodide.FS.mkdir(cur);
    } catch (_) {}
  }
}

async function mountUrlToVfs(url, vfsPath) {
  if (mountedFiles.has(vfsPath)) return;
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch ${url}: ${resp.status}`);
  const buf = new Uint8Array(await resp.arrayBuffer());
  ensureDir(vfsPath);
  pyodide.FS.writeFile(vfsPath, buf);
  mountedFiles.add(vfsPath);
}

function drawRgbFrame(w, h, flatProxy) {
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const buf = flatProxy.getBuffer("u8clamped");
  try {
    const imgData = new ImageData(new Uint8ClampedArray(buf.data), w, h);
    ctx.putImageData(imgData, 0, 0);
  } finally {
    buf.release();
  }

  frameCount++;
  const now = performance.now();
  if (now - lastFpsTime >= 500) {
    const fps = (frameCount * 1000) / (now - lastFpsTime);
    fpsLabel.textContent = `FPS: ${fps.toFixed(1)} · ${w}×${h}`;
    frameCount = 0;
    lastFpsTime = now;
  }
}

function downloadScreenshot(w, h, flatProxy, filename) {
  drawRgbFrame(w, h, flatProxy);
  const a = document.createElement("a");
  a.download = filename.split("/").pop() || "ascii_frame.png";
  a.href = canvas.toDataURL("image/png");
  a.click();
}

async function initPyodideRuntime() {
  setStatus("Loading Pyodide WebAssembly runtime...");
  pyodide = await loadPyodide();

  setStatus("Loading NumPy & Pillow...");
  await pyodide.loadPackage(["numpy", "pillow"]);

  setStatus("Mounting fonts & browser runtime shim...");
  await mountUrlToVfs("assets/fonts/consola.ttf", "/fonts/consola.ttf");
  await mountUrlToVfs("assets/fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf");
  await mountUrlToVfs("assets/fonts/consolab.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf");
  await mountUrlToVfs("assets/fonts/consolab.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf");

  await mountUrlToVfs("pygame_shim.py", "/app/pygame_shim.py");
  await mountUrlToVfs("runner.py", "/app/runner.py");

  await pyodide.runPythonAsync(`
import sys
sys.path.insert(0, "/app")
import pygame_shim, runner
  `);

  const shimMod = pyodide.pyimport("pygame_shim");
  shimMod.set_callbacks(drawRgbFrame, downloadScreenshot);

  runtimeBadge.textContent = "Python WASM Ready";
  await selectProject(PROJECTS[0]);
}

async function selectProject(proj) {
  if (!pyodide) return;
  activeProject = proj;
  renderSidebar(searchInput.value);

  currentTitleEl.textContent = proj.title;
  currentMetaEl.textContent = `${proj.group} · ${proj.path}`;
  btnPrev.disabled = true;
  btnNext.disabled = true;
  btnPause.disabled = true;
  btnRestart.disabled = true;
  btnScreenshot.disabled = true;
  btnSource.disabled = true;
  btnPause.textContent = "Pause";

  try {
    setStatus(`Stopping previous animation...`);
    await pyodide.runPythonAsync(`await runner.stop_current()`);

    for (const pkg of proj.pkgs) {
      if (!loadedPkgs.has(pkg)) {
        setStatus(`Installing ${pkg} in browser (no local install)...`);
        await pyodide.loadPackage(pkg);
        loadedPkgs.add(pkg);
      }
    }

    const vfsScript = `/app/${proj.path}`;
    setStatus(`Loading ${proj.title}...`);
    await mountUrlToVfs(proj.path, vfsScript);

    for (const asset of proj.assets || []) {
      setStatus(`Fetching asset ${asset.split("/").pop()}...`);
      await mountUrlToVfs(asset, `/app/${asset}`);
    }

    if (proj.spritesDir) {
      setStatus(`Fetching phrase sprites...`);
      const jsonUrl = `${proj.spritesDir}/phrases.json`;
      await mountUrlToVfs(jsonUrl, `/app/${jsonUrl}`);
      const phrases = await (await fetch(jsonUrl)).json();
      await Promise.all(
        phrases.map((_, idx) => {
          const fname = `${String(idx).padStart(2, "0")}.png`;
          return mountUrlToVfs(`${proj.spritesDir}/${fname}`, `/app/${proj.spritesDir}/${fname}`);
        })
      );
    }

    setStatus("", false);
    frameCount = 0;
    lastFpsTime = performance.now();
    btnPrev.disabled = false;
    btnNext.disabled = false;
    btnPause.disabled = false;
    btnRestart.disabled = false;
    btnScreenshot.disabled = false;
    btnSource.disabled = false;

    await pyodide.runPythonAsync(`runner.start_project(${JSON.stringify(vfsScript)}, ${JSON.stringify(proj.mode)})`);
  } catch (err) {
    console.error(err);
    setStatus(`Error: ${err.message}`, true);
  }
}

function stepProject(delta) {
  if (!PROJECTS.length) return;
  const idx = activeProject ? PROJECTS.findIndex((p) => p.id === activeProject.id) : 0;
  const nextIdx = (idx + delta + PROJECTS.length) % PROJECTS.length;
  selectProject(PROJECTS[nextIdx]);
}

btnPrev.onclick = () => stepProject(-1);
btnNext.onclick = () => stepProject(1);

btnPause.onclick = async () => {
  if (!pyodide) return;
  const paused = await pyodide.runPythonAsync(`runner.toggle_pause()`);
  btnPause.textContent = paused ? "Resume" : "Pause";
};

btnRestart.onclick = async () => {
  if (!pyodide) return;
  await pyodide.runPythonAsync(`runner.restart_anim()`);
};

btnScreenshot.onclick = async () => {
  if (!pyodide) return;
  if (activeProject?.mode === "pygame") {
    await pyodide.runPythonAsync(`runner.screenshot_anim()`);
  } else {
    const a = document.createElement("a");
    a.download = `${activeProject?.id || "ascii"}.png`;
    a.href = canvas.toDataURL("image/png");
    a.click();
  }
};

btnSource.onclick = async () => {
  if (!activeProject) return;
  sourceTitle.textContent = activeProject.path;
  sourceCode.textContent = "Loading...";
  sourceModal.classList.remove("hidden");
  const txt = await (await fetch(activeProject.path)).text();
  sourceCode.textContent = txt;
};

btnCloseModal.onclick = () => sourceModal.classList.add("hidden");
sourceModal.onclick = (e) => { if (e.target === sourceModal) sourceModal.classList.add("hidden"); };

searchInput.addEventListener("input", (e) => renderSidebar(e.target.value));

window.addEventListener("keydown", (e) => {
  if (document.activeElement === searchInput) return;
  if (e.key === "ArrowRight") { e.preventDefault(); if (!btnNext.disabled) btnNext.click(); }
  if (e.key === "ArrowLeft") { e.preventDefault(); if (!btnPrev.disabled) btnPrev.click(); }
  if (e.code === "Space") { e.preventDefault(); btnPause.click(); }
  if (e.key === "r" || e.key === "R") btnRestart.click();
  if (e.key === "s" || e.key === "S") btnScreenshot.click();
});

renderSidebar();
initPyodideRuntime();
