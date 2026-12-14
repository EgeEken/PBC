"use strict";

/* Replay real Quality bitstreams, using bundled images first and random online photos afterward. */
const SLOTS = [
  {y:0,op:1,scale:1,z:3}, {y:185,op:.5,scale:.92,z:2}, {y:380,op:0,scale:.85,z:1},
  {y:-380,op:0,scale:.85,z:1}, {y:-185,op:.5,scale:.92,z:2}
];
const pairs = [], demoCache = new Map();
let randomPending=false, randomRetryAt=0, randomController=null;
const randomBuffer=[];
let offset = 0, firstCycle = true, landingActive = true, demoTimer, demoGeneration = 0;
const cycleFill = document.getElementById("cycle-fill");
const rosterNote = document.getElementById("roster-note");
const liveLanding = () => landingActive && !document.hidden && !window.matchMedia("(max-width:860px)").matches;
const role = p => ((pairs.indexOf(p)-offset)%5+5)%5;
const activePair = () => pairs.find(p => role(p) === 0);
function demoAsset(sample, kind) {
  const key = sample + "/" + kind;
  if (!demoCache.has(key)) {
    const promise = fetch("/api/demo/"+key+"?revision=31v16-pass2").then(r => {
      if (!r.ok) throw Error("Demo unavailable");
      return r.blob();
    }).catch(e => { demoCache.delete(key); throw e; });
    demoCache.set(key,promise);
  }
  return demoCache.get(key);
}
function setDemoImage(p, blob) {
  if (p.url) URL.revokeObjectURL(p.url);
  p.url = blob ? URL.createObjectURL(blob) : null;
  if (p.url) p.rec.src = p.url;
  else p.rec.removeAttribute("src");
}
function assignSample(p, sequence) {
  if(p.sequence===sequence && (sequence<4 || p.randomAssets || !randomBuffer.length))return;
  p.sequence=sequence;
  p.sample=sequence%4+1;
  if(p.sourceUrl)URL.revokeObjectURL(p.sourceUrl);
  p.sourceUrl=null;p.randomAssets=null;
  p.src.onerror=()=>{p.src.onerror=null;p.src.src="/samples/"+p.sample+".jpg";};
  p.src.src="/demo/"+p.sample+"-source.webp";
  setDemoImage(p,null);
  if(sequence>=4 && randomBuffer.length){
    const assets=randomBuffer.shift();
    p.randomAssets=assets;
    p.sourceUrl=URL.createObjectURL(assets.source);
    p.src.src=p.sourceUrl;
  }
}
function prepareRandom(){
  if(!liveLanding() || randomPending || randomBuffer.length>=2 || Date.now()<randomRetryAt)return;
  randomPending=true;
  const controller=new AbortController();randomController=controller;
  const seed=Math.floor(Math.random()*2147483647);
  fetch("/api/random_demo/"+seed,{signal:AbortSignal.any([controller.signal,AbortSignal.timeout(60000)])}).then(async response=>{
    if(!response.ok)throw Error("Random photo HTTP "+response.status);
    const parts=await response.formData();
    const assets={animation:parts.get("animation"),final:parts.get("final"),source:parts.get("source")};
    if(!assets.animation||!assets.final||!assets.source)throw Error("Invalid random demo response");
    randomBuffer.push(assets);
  }).catch(e=>{if(!controller.signal.aborted){randomRetryAt=Date.now()+5000;console.warn("[PBC random demo]",e.message);}})
    .finally(()=>{randomPending=false;randomController=null;if(randomBuffer.length)prepareRandom();});
}
function layoutAll() {
  pairs.forEach(p => {
    const r = role(p), s = SLOTS[r];
    p.el.style.transform = "translate(-50%, calc(-50% + "+s.y+"px)) scale("+s.scale+")";
    p.el.style.opacity = firstCycle && r === 4 ? 0 : s.op;
    p.el.style.zIndex = s.z;
    p.el.classList.toggle("active",r===0);
    p.tag.textContent = r===0 ? "canvas · live" : "canvas";
  });
}
function pauseRoster() {
  if(!liveLanding())randomController?.abort();
  ++demoGeneration;
  clearTimeout(demoTimer);
  cycleFill.style.transition = "none";
  cycleFill.style.transform = "scaleX(0)";
}
async function playRoster() {
  pauseRoster();
  if (!liveLanding()) return;
  const gen = demoGeneration, p = activePair();
  try {
    const next = pairs.find(x=>role(x)===1);
    // Keep completed online assets across carousel rotations instead of discarding late responses.
    prepareRandom();
    if(gen!==demoGeneration || !liveLanding())return;
    const assets=p.randomAssets;
    const animation = assets?.animation || await demoAsset(p.sample,"animation");
    const still = assets?.final || await demoAsset(p.sample,"final");
    if (gen!==demoGeneration || !liveLanding()) return;
    setDemoImage(p,animation);
    await p.rec.decode().catch(()=>{});
    if (gen!==demoGeneration || !liveLanding()) return;
    rosterNote.textContent = "The real algorithm works faster than this, this is just a visual demonstration";
    cycleFill.style.transition="none";
    cycleFill.style.transform="scaleX(1)";
    void cycleFill.offsetWidth;
    cycleFill.style.transition="transform 5s linear";
    cycleFill.style.transform="scaleX(0)";
    demoTimer=setTimeout(()=>{
      if(gen!==demoGeneration || !liveLanding())return;
      setDemoImage(p,still);
      offset++;
      firstCycle=false;
      const recycled=pairs.find(x=>role(x)===2);
      recycled.el.classList.add("no-anim");
      assignSample(recycled,offset+2);
      layoutAll();
      requestAnimationFrame(()=>recycled.el.classList.remove("no-anim"));
      playRoster();
    },5000);
    demoAsset(next.sample,"animation").catch(()=>{});
  } catch(e) {
    if(gen!==demoGeneration || !liveLanding())return;
    rosterNote.textContent="Preparing the actual compression preview…";
    demoTimer=setTimeout(playRoster,2500);
  }
}
function initRoster() {
  const roster=document.getElementById("roster");
  for(let i=0;i<5;i++){
    const el=document.createElement("div");
    el.className="pair no-anim";
    el.innerHTML='<div class="cell"><img alt=""><span class="tag">source</span></div><div class="cell canvas-cell"><img alt=""><span class="tag">canvas</span></div>';
    const [src,rec]=el.querySelectorAll("img");
    const p={el,src,rec,tag:el.querySelector(".canvas-cell .tag")};
    pairs.push(p);assignSample(p,i);roster.append(el);
  }
  layoutAll();
  requestAnimationFrame(()=>pairs.forEach(p=>p.el.classList.remove("no-anim")));
  document.addEventListener("visibilitychange",()=>document.hidden?pauseRoster():playRoster());
  window.matchMedia("(max-width:860px)").addEventListener("change",playRoster);
  playRoster();
}

/* ============================================================
   NAVIGATION
============================================================ */
let plotlyLoad;
function loadPlotly() {
  if (!plotlyLoad) {
    plotlyLoad = new Promise(resolve => {
      const script = document.createElement("script");
      script.src = "https://cdn.plot.ly/plotly-2.35.2.min.js";
      script.onload = resolve;
      script.onerror = () => {
        script.remove();
        plotlyLoad = null;
        resolve();
      };
      document.head.appendChild(script);
    });
  }
  return plotlyLoad;
}

function enterApp() {
  document.getElementById("landing").hidden = true;
  document.getElementById("app").hidden = false;
  landingActive = false;
  pauseRoster();
  gotoView("compress");
}
function exitToLanding() {
  document.getElementById("app").hidden = true;
  document.getElementById("sweep-lab").hidden = true;
  document.getElementById("landing").hidden = false;
  landingActive = true;
  playRoster();
}
document.getElementById("enter-btn").addEventListener("click", enterApp);
document.getElementById("back-home").addEventListener("click", exitToLanding);
document.getElementById("enter-sweep").addEventListener("click",()=>{
  document.getElementById("landing").hidden=true;
  document.getElementById("sweep-lab").hidden=false;
  landingActive=false;pauseRoster();
  window.BenchmarkPage.show("database");
});
document.getElementById("sweep-back").addEventListener("click",()=>{
  window.BenchmarkPage.hide();
  exitToLanding();
});
document.querySelectorAll("#app .nav-item").forEach(n => n.addEventListener("click", () => gotoView(n.dataset.view)));

function gotoView(v) {
  document.querySelectorAll("#app .nav-item").forEach(x => x.classList.toggle("active", x.dataset.view === v));
  document.getElementById("view-compress").hidden = v !== "compress";
  document.getElementById("view-decode").hidden = v !== "decode";
  document.getElementById("view-registry").hidden = v !== "registry";
  if (v === "registry") hideLastResult();
}

/* ============================================================
   PARAMETERS  (PBC3.0)
   Auto   → pick one of the PBC3Config presets.
   Semi   → the high-impact parameters as sliders/inputs.
   Manual → every PBC3Config field.
============================================================ */
const AUTO_CONFIGS = [
  { id: "compression", label: "Compression" },
  { id: "balanced", label: "Balanced" },
  { id: "quality", label: "Quality" },
  { id: "high_quality", label: "High Quality" },
];
const PRESET_LEARNED_Q = { compression: 0.4, balanced: 0.6, quality: 0.8, high_quality: 0.95 };

const PARAMS = [
  // ---- Neural network filler (all modes) ----
  { id: "learned_filler_enabled", label: "Neural network filler", hint: "tiny learned policy — faster on heavy presets, adds one quality dial", group: "Neural network filler", modes: ["Semi", "Manual"], type: "check", value: true },
  { id: "learned_filler_q", label: "Quality dial", hint: "learned-filler quality, relative to the preset", group: "Neural network filler", modes: ["Semi", "Manual"], type: "slider", min: 0.1, max: 0.95, step: 0.05, value: 0.35, full: true },

  // ---- Search (Semi shows the first four; the rest are Manual-only) ----
  { id: "patch_count", label: "Patch count", hint: "more patches = higher quality, larger files, slower", group: "Search", modes: ["Semi", "Manual"], type: "slider", min: 0, max: 500, step: 1, value: 20, full: true },
  { id: "search_depth", label: "Search depth", group: "Search", modes: ["Semi", "Manual"], type: "slider", min: 0, max: 2000, step: 10, value: 200 },
  { id: "proposal_depth", label: "Proposal depth", group: "Search", modes: ["Semi", "Manual"], type: "slider", min: 0, max: 500, step: 5, value: 50 },
  { id: "exact_depth", label: "Exact depth", group: "Search", modes: ["Semi", "Manual"], type: "slider", min: 0, max: 200, step: 1, value: 10 },
  { id: "top_k", label: "Top-k", group: "Search", modes: ["Manual"], type: "slider", min: 1, max: 200, step: 1, value: 20 },
  { id: "anchor_block_size", label: "Anchor block size", group: "Search", modes: ["Manual"], type: "slider", min: 1, max: 64, step: 1, value: 8 },
  { id: "cell_sizes_per_candidate", label: "Cell sizes / candidate", group: "Search", modes: ["Manual"], type: "slider", min: 1, max: 16, step: 1, value: 3 },

  // ---- Quality schedule (Semi + Manual) ----
  { id: "search_q_start", label: "Search q start", group: "Quality schedule", modes: ["Semi", "Manual"], type: "slider", min: 0, max: 1, step: 0.01, value: 0.4 },
  { id: "search_q_end", label: "Search q end", group: "Quality schedule", modes: ["Semi", "Manual"], type: "slider", min: 0, max: 1, step: 0.01, value: 0.1 },
  { id: "q_init", label: "Q init", group: "Quality schedule", modes: ["Semi", "Manual"], type: "slider", min: 0, max: 1, step: 0.01, value: 0.7 },
  { id: "q_start", label: "Q start", group: "Quality schedule", modes: ["Semi", "Manual"], type: "slider", min: 0, max: 1, step: 0.01, value: 0.9 },
  { id: "q_end", label: "Q end", group: "Quality schedule", modes: ["Semi", "Manual"], type: "slider", min: 0, max: 1, step: 0.01, value: 0.9 },

  // ---- Downsampling (Semi + Manual; Manual adds the init-layer knobs) ----
  { id: "downsample_rate", label: "Downsample rate", hint: "auto = derive from max pixels", group: "Downsampling", modes: ["Semi", "Manual"], type: "slider", min: 1, max: 16, step: 0.1, value: 2, autoToggle: { value: -1 } },
  { id: "auto_downsample_max_pixels", label: "Auto downsample max pixels", group: "Downsampling", modes: ["Semi", "Manual"], type: "slider", min: 10000, max: 4000000, step: 10000, value: 250000, full: true },
  { id: "warmup_ratio", label: "Warmup ratio", hint: "off = no warmup. Otherwise: fraction of patches applied on the initial low-res canvas before switching up to a higher-res one", group: "Downsampling", modes: ["Manual"], type: "slider", min: 0, max: 1, step: 0.01, value: 0.6, full: true, autoToggle: { value: -1, label: "off" } },
  { id: "warm_downsample_max_pixels", label: "Warm downsample max pixels", hint: "post-warmup canvas size; 'full res' = no limit. Ignored unless it exceeds the initial canvas size", group: "Downsampling", modes: ["Manual"], type: "slider", min: 10000, max: 8000000, step: 10000, value: 750000, full: true, autoToggle: { value: -1, label: "full res" } },
  { id: "auto_downsample_init", label: "Auto downsample init", group: "Downsampling", modes: ["Manual"], type: "check", value: true },
  { id: "init_search_depth", label: "Init search depth", group: "Downsampling", modes: ["Manual"], type: "slider", min: 0, max: 50, step: 1, value: 7 },
  { id: "downsample_init_cell_size", label: "Init cell size", group: "Downsampling", modes: ["Manual"], type: "slider", min: 1, max: 64, step: 1, value: 12 },
  { id: "downsample_palette_bitcount", label: "Init palette bitcount", group: "Downsampling", modes: ["Manual"], type: "slider", min: 1, max: 9, step: 1, value: 6 },

  // ---- Patch & cell sizing (Manual) ----
  { id: "min_patch_size", label: "Min patch size", group: "Patch & cell sizing", modes: ["Manual"], type: "slider", min: 1, max: 1024, step: 1, value: 16 },
  { id: "max_patch_size", label: "Max patch size", group: "Patch & cell sizing", modes: ["Manual"], type: "slider", min: 1, max: 2000, step: 1, value: 400 },
  { id: "min_cell_size", label: "Min cell size", group: "Patch & cell sizing", modes: ["Manual"], type: "slider", min: 1, max: 64, step: 1, value: 1 },
  { id: "max_cell_size", label: "Max cell size", group: "Patch & cell sizing", modes: ["Manual"], type: "slider", min: 1, max: 256, step: 1, value: 64 },

  // ---- Color (Manual) ----
  { id: "color_space", label: "Color space", group: "Color", modes: ["Manual"], type: "select", options: ["RGB", "YCbCr"], value: "YCbCr" },
  { id: "channel_cycle", label: "Channel cycle", group: "Color", modes: ["Manual"], type: "select", options: ["Off", "Sum", "Max"], value: "Sum" },

  // ---- Palette & bit allocation (Manual) ----
  { id: "patch_palette_bitcount", label: "Patch palette bitcount", group: "Palette & bits", modes: ["Manual"], type: "slider", min: 1, max: 9, step: 1, value: 2 },
  { id: "mask_size", label: "Mask size", group: "Palette & bits", modes: ["Manual"], type: "slider", min: 1, max: 1023, step: 1, value: 4 },
  { id: "positive_bias", label: "Positive bias", group: "Palette & bits", modes: ["Manual"], type: "check", value: true },

  // ---- Advanced (Manual) ----
  { id: "quality_target_mae", label: "Quality target MAE", hint: "0 = off (stop early once MAE drops below this)", group: "Advanced", modes: ["Manual"], type: "slider", min: 0, max: 50, step: 0.1, value: 0, full: true },
  { id: "use_lzma", label: "Use LZMA", group: "Advanced", modes: ["Manual"], type: "check", value: false },
  { id: "random_seed", label: "Random seed", group: "Advanced", modes: ["Manual"], type: "slider", min: 0, max: 1000000, step: 1, value: 2003 },
];

const paramState = {};
PARAMS.forEach(p => paramState[p.id] = p.value);
paramState.preset = "quality";
let PRESET_VALUES = {};
fetch("/api/presets").then(r => r.json()).then(d => {
  PRESET_VALUES = d;
  applyPreset(paramState.preset);
  if (paramsBody.innerHTML) renderParams();
}).catch(() => {
  if (paramState.preset in PRESET_LEARNED_Q) paramState.learned_filler_q = PRESET_LEARNED_Q[paramState.preset];
});

function applyPreset(name) {
  paramState.preset = name;
  if (name in PRESET_LEARNED_Q) paramState.learned_filler_q = PRESET_LEARNED_Q[name];
  const cfg = PRESET_VALUES[name];
  if (!cfg) return;
  PARAMS.forEach(p => {
    if (!(p.id in cfg)) return;
    paramState[p.id] = (p.type === "check") ? !!cfg[p.id] : cfg[p.id];
    if (p.autoToggle) paramState[p.id + "__auto"] = (cfg[p.id] === p.autoToggle.value);
  });
}
function markCustom() {
  if (paramState.preset === "custom") return;
  paramState.preset = "custom";
  renderPresetButtons();
}
PARAMS.filter(p => p.autoToggle).forEach(p => paramState[p.id + "__auto"] = true);

let paramMode = "Auto";
const paramsBody = document.getElementById("params-body");

document.querySelectorAll("#param-mode .seg-btn").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("#param-mode .seg-btn").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  paramMode = b.dataset.mode;
  if (paramMode === "Auto") {
    const preset = (paramState.preset && paramState.preset !== "custom") ? paramState.preset : "quality";
    applyPreset(preset);
  }
  renderParams();
}));

function renderPresetButtons() {
  const root=document.getElementById("preset-buttons");
  root.replaceChildren();
  for(const p of AUTO_CONFIGS){
    const b=document.createElement("button");
    b.className="seg-btn"+(p.id===paramState.preset?" active":"");
    b.textContent=p.label;
    b.setAttribute("aria-pressed",String(p.id===paramState.preset));
    b.onclick=()=>{applyPreset(p.id);renderParams();};
    root.append(b);
  }
}

function renderParams() {
  const items = PARAMS.filter(p => p.modes.includes(paramMode));
  renderPresetButtons();
  let html = "";
  let group = null;
  html += `<div class="param-grid">`;
  items.forEach(p => {
    if (p.group !== group) { group = p.group; html += `<div class="param-group-title">${group}</div>`; }
    html += control(p);
  });
  html += `</div>`;
  if (paramMode !== "Auto")
    html += `<p class="card-date" style="opacity:.7;margin-top:.6rem">Changing a parameter switches the preset to “Custom”; pick a preset to reset all parameters.</p>`;
  paramsBody.innerHTML = html;

  paramsBody.querySelectorAll("[data-pid]").forEach(el => {
    if (el.dataset.pid === "__preset") return;
    el.addEventListener("input", () => {
      const id = el.dataset.pid;
      paramState[id] = el.type === "checkbox" ? el.checked : el.value;
      if (el.type === "range" || el.type === "number")
        paramsBody.querySelectorAll(`[data-pid="${id}"]`).forEach(o => { if (o !== el) o.value = el.value; });
      markCustom();
    });
  });

  paramsBody.querySelectorAll("[data-auto]").forEach(cb => {
    const id = cb.dataset.auto;
    cb.checked = !!paramState[id + "__auto"];
    const sync = () => {
      paramState[id + "__auto"] = cb.checked;
      paramsBody.querySelectorAll(`[data-pid="${id}"]`).forEach(el => el.disabled = cb.checked);
    };
    cb.addEventListener("change", () => { sync(); markCustom(); });
    sync();
  });
}

function control(p) {
  const v = paramState[p.id];
  const hint = p.hint ? ` <i>${p.hint}</i>` : "";
  if (p.type === "select")
    return `<div class="param"><label>${p.label}${hint}</label><select data-pid="${p.id}">${p.options.map(o => `<option ${o == v ? "selected" : ""}>${o}</option>`).join("")}</select></div>`;
  if (p.type === "check")
    return `<div class="param"><label>${p.label}${hint}</label><label class="check-row"><input type="checkbox" data-pid="${p.id}" ${v ? "checked" : ""}> enabled</label></div>`;
  return `<div class="param ${p.full ? "full" : ""}">
      <label>${p.label}${hint}</label>
      <div class="slider-row">
        <input type="range" data-pid="${p.id}" min="${p.min}" max="${p.max}" step="${p.step}" value="${v}">
        <input type="number" class="num" data-pid="${p.id}" min="${p.min}" max="${p.max}" step="${p.step}" value="${v}">
        ${p.autoToggle ? `<label class="check-inline"><input type="checkbox" data-auto="${p.id}"> ${p.autoToggle.label || "auto"}</label>` : ""}
      </div></div>`;
}

renderParams();

/* ============================================================
   IMAGE INPUT  (compress)
============================================================ */
let currentFile = null;
const fileInput = document.getElementById("file-input");
const dropzone = document.getElementById("dropzone");
const preview = document.getElementById("preview");
const compressBtn = document.getElementById("compress-btn");

dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => fileInput.files[0] && setFile(fileInput.files[0]));
["dragover", "dragenter"].forEach(ev => dropzone.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach(ev => dropzone.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.remove("drag"); }));
dropzone.addEventListener("drop", e => { const f = e.dataTransfer.files[0]; if (f) setFile(f); });

function setFile(f) {
  if (!f.type.startsWith("image/")) return toast("Please drop an image file");
  currentFile = f;
  if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
  preview.src = URL.createObjectURL(f);
  preview.hidden = false;
  document.getElementById("dropzone-empty").hidden = true;
  compressBtn.disabled = false;
}

/* ============================================================
   PBC INPUT  (decode)
============================================================ */
let decodeFile = null;
const decodeInput = document.getElementById("decode-input");
const decodeZone = document.getElementById("decode-zone");
const decodeBtn = document.getElementById("decode-btn");

decodeZone.addEventListener("click", () => decodeInput.click());
decodeInput.addEventListener("change", () => decodeInput.files[0] && setDecodeFile(decodeInput.files[0]));
["dragover", "dragenter"].forEach(ev => decodeZone.addEventListener(ev, e => { e.preventDefault(); decodeZone.classList.add("drag"); }));
["dragleave", "drop"].forEach(ev => decodeZone.addEventListener(ev, e => { e.preventDefault(); decodeZone.classList.remove("drag"); }));
decodeZone.addEventListener("drop", e => { const f = e.dataTransfer.files[0]; if (f) setDecodeFile(f); });

function setDecodeFile(f) {
  if (!f.name.toLowerCase().endsWith(".pbc")) return toast("Please provide a .pbc file");
  decodeFile = f;
  document.getElementById("decode-name").textContent = f.name;
  decodeBtn.disabled = false;
}

/* ============================================================
   GLOBAL JOB QUEUE  (compress / decode / codec-match)
   Body-level container → visible from any section. Compress runs
   sequentially (CPU-bound); decode + codec matches run immediately.
============================================================ */
const orbStatus = document.getElementById("orb-status");

const jobQueueEl = document.createElement("div");
jobQueueEl.className = "job-queue";
document.body.appendChild(jobQueueEl);

const JOB_LABELS = { queued: "Queued", run: "Working…", done: "Done", error: "Failed" };

function renderJob(job) {
  const el = document.createElement("div");
  el.className = "job queued";
  el.innerHTML = `
    <div class="job-head"><span class="job-title"></span><span class="job-state">Queued</span></div>
    <div class="job-bar"><span></span></div>
    <div class="job-meta">waiting…</div>`;
  el.querySelector(".job-title").textContent = job.name;
  return el;
}
function createJob(name) {
  const job = { name, status: "queued" };
  job.el = renderJob(job);
  jobQueueEl.appendChild(job.el);
  return job;
}
function setJobState(job, state, label) {
  job.status = state;
  job.el.className = "job " + state;
  job.el.querySelector(".job-state").textContent = label || JOB_LABELS[state];
}
function setJobMeta(job, html) { job.el.querySelector(".job-meta").innerHTML = html; }
function finishJob(job) {
  if(job.status==="error"){
    const dismiss=document.createElement("button");
    dismiss.className="chip job-dismiss";dismiss.textContent="Dismiss";
    dismiss.onclick=()=>job.el.remove();
    job.el.append(dismiss);
    return;
  }
  setTimeout(() => { job.el.classList.add("out"); setTimeout(() => job.el.remove(), 400); },4000);
}
async function readImageResult(response) {
  const parts = await response.formData();
  const data = JSON.parse(parts.get("metadata"));
  data.pbcBlob = parts.get("pbc");
  data.previewBlob = parts.get("preview");
  data.reconstructed_image = URL.createObjectURL(data.previewBlob);
  return data;
}

function fullImage(d) {
  if (d.preview_is_full_size) return Promise.resolve(d.previewBlob);
  if (!d.fullImageRequest) {
    const fd = new FormData();
    fd.append("file", d.pbcBlob, "image.pbc");
    fd.append("delivery", "png");
    d.fullImageRequest = fetch("/api/decode", { method: "POST", body: fd })
      .then(response => {
        if (!response.ok) throw new Error("Could not load full resolution");
        return response.blob();
      })
      .catch(error => {
        d.fullImageRequest = null;
        throw error;
      });
  }
  return d.fullImageRequest;
}


function buildCompressForm(file) {
  const fd = new FormData();
  const custom = paramState.preset === "custom";
  const effectiveMode = custom && paramMode === "Auto" ? "Manual" : paramMode;

  fd.append("image", file);
  fd.append("delivery", "preview");
  fd.append("mode", effectiveMode);

  if (effectiveMode === "Auto") {
    fd.append("auto_config", paramState.preset || "quality");
  } else {
    PARAMS.forEach(p => {
      if (p.autoToggle && paramState[p.id + "__auto"]) { fd.append(p.id, p.autoToggle.value); return; }
      const v = paramState[p.id];
      fd.append(p.id, p.type === "check" ? (v ? "true" : "false") : v);
    });
  }
  return fd;
}

/* ---- Compress: sequential queue ---- */
const compressJobs = [];
let compressRunning = false;

compressBtn.addEventListener("click", () => {
  if (!currentFile) return;
  const job = createJob(currentFile.name);
  job.file = currentFile;
  job.fd = buildCompressForm(currentFile);
  const cancel = document.createElement("button");
  cancel.className = "chip job-cancel";
  cancel.type = "button";
  cancel.textContent = "Cancel";
  cancel.onclick = () => {
    cancel.disabled = true;
    if (job.controller) {
      job.controller.abort();
    } else {
      compressJobs.splice(compressJobs.indexOf(job), 1);
      setJobState(job, "done", "Cancelled");
      setJobMeta(job, "");
      finishJob(job);
      if (!compressRunning && !compressJobs.length) orbStatus.textContent = "";
    }
  };
  job.el.appendChild(cancel);
  compressJobs.push(job);
  orbStatus.textContent = `queued · ${compressJobs.length} pending`;
  runCompressQueue();
});

async function runCompressQueue() {
  if (compressRunning) return;
  const job = compressJobs.find(j => j.status === "queued");
  if (!job) return;
  compressRunning = true;
  await runCompress(job);
  compressRunning = false;
  runCompressQueue();
}

async function runCompress(job) {
  job.controller = new AbortController();
  setJobState(job, "run", "Queued / encoding…");
  const t0 = performance.now();
  const timer = setInterval(() => setJobMeta(job, `${((performance.now() - t0) / 1000).toFixed(1)}s`), 100);
  orbStatus.textContent = "queued / encoding…";
  try {
    const res = await fetch("/api/compress", { method: "POST", body: job.fd, signal: job.controller.signal });
    if (!res.ok) {
      const error = await res.json().catch(() => ({}));
      throw new Error(error.detail || error.error || `Request failed (${res.status})`);
    }
    const data = await readImageResult(res);
    if (job.controller.signal.aborted) {
      URL.revokeObjectURL(data.reconstructed_image);
      throw new DOMException("Cancelled", "AbortError");
    }
    const total = (performance.now() - t0) / 1000;
    data.original_image = URL.createObjectURL(job.file);
    setJobState(job, "done", "Done");
    let s = `total ${total.toFixed(1)}s · encode ${data.time_seconds.toFixed(2)}s · overhead ${Math.max(0, total - data.time_seconds).toFixed(1)}s`;
    if (data.stage_timings) {
      const top = Object.entries(data.stage_timings).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k, v]) => `${k} ${v}s`).join(" · ");
      s += `<br><span style="opacity:.65">server: ${top}</span>`;
      if(Number.isFinite(data.encode_cpu_seconds)&&Number.isFinite(data.encode_wall_seconds))s+=`<br>CPU ${data.encode_cpu_seconds.toFixed(2)}s / wall ${data.encode_wall_seconds.toFixed(2)}s`;
      const queue=Number(res.headers.get("X-Codec-Queue-Seconds"));if(queue>0)s+=` · queue ${queue.toFixed(2)}s`;
    }
    setJobMeta(job, s);
    addToRegistry(data); showLastResult(data);
    orbStatus.textContent = `done · ${data.compression_rate}x`;
  } catch (e) {
    const cancelled = job.controller.signal.aborted;
    setJobState(job, cancelled ? "done" : "error", cancelled ? "Cancelled" : "Failed");
    job.el.querySelector(".job-meta").textContent = cancelled ? "" : e.message;
    orbStatus.textContent = cancelled ? "cancelled" : "failed";
    if (!cancelled) console.error(e);
  } finally {
    compressJobs.splice(compressJobs.indexOf(job), 1);
    clearInterval(timer);
    job.el.querySelector(".job-cancel").remove();
    finishJob(job);
  }
}

/* ---- Decode: runs immediately ---- */
decodeBtn.addEventListener("click", () => { if (decodeFile) runDecode(decodeFile); });

async function runDecode(file) {
  const job = createJob(file.name);
  setJobState(job, "run", "Decoding…");
  const t0 = performance.now();
  const timer = setInterval(() => setJobMeta(job, `${((performance.now() - t0) / 1000).toFixed(1)}s`), 100);
  document.getElementById("decode-status").textContent = "decoding…";
  const fd = new FormData();
  fd.append("file", file);
  fd.append("delivery", "preview");
  try {
    const res = await fetch("/api/decode", { method: "POST", body: fd });
    if (!res.ok) throw new Error(await res.text());
    const data = await readImageResult(res);
    const total = (performance.now() - t0) / 1000;
    setJobState(job, "done", "Done");
    setJobMeta(job, `decoded ${data.compression_rate}× in ${total.toFixed(1)}s`);
    addToRegistry(data); showLastResult(data);
    document.getElementById("decode-status").textContent = `done · ${data.compression_rate}x`;
  } catch (e) {
    setJobState(job, "error", "Failed");
    setJobMeta(job, "failed — invalid .pbc?");
    document.getElementById("decode-status").textContent = "failed";
    console.error(e);
  } finally {
    clearInterval(timer);
    finishJob(job);
  }
}

/* ============================================================
   LAST-RESULT FLY-IN
============================================================ */
const lastResult = document.getElementById("last-result");
document.getElementById("lr-close").addEventListener("click", hideLastResult);
document.getElementById("lr-img").addEventListener("click", () => gotoView("registry"));

function showLastResult(d) {
  document.getElementById("lr-img").src = d.reconstructed_image;
  document.getElementById("lr-rate").textContent = d.compression_rate + "×";
  document.getElementById("lr-size").textContent = d.compressed_kb + " KB";
  lastResult.hidden = false;
  lastResult.classList.remove("out");
  void lastResult.offsetWidth;
}

function hideLastResult() {
  if (lastResult.hidden) return;
  lastResult.classList.add("out");
  setTimeout(() => { lastResult.hidden = true; }, 460);
}

/* ============================================================
   REGISTRY
============================================================ */
const registry = [];
const grid = document.getElementById("registry-grid");

function addToRegistry(d) {
  d.id = globalThis.crypto?.randomUUID?.() || String(Date.now())+"-"+Math.random().toString(36).slice(2);
  d.date = new Date().toLocaleString();
  if (!viewer.hidden && viewIndex>=0) viewIndex++;
  registry.unshift(d);
  document.getElementById("reg-count").textContent = registry.length;
  document.getElementById("registry-empty").hidden=true;
  grid.prepend(card(d));
  // Full-resolution decode is requested only when the viewer is opened.
}

function renderRegistry() {
  document.getElementById("registry-empty").hidden = registry.length > 0;
  grid.innerHTML = "";
  registry.forEach(d => grid.appendChild(card(d)));
}

// PBC reports compression as N× (original_raw / compressed). To keep codec comparisons
// in the same terms, convert a codec's bpp to the equivalent rate: 24 bits-per-pixel
// raw (3 bytes RGB) / bpp.
const bppToRate = (bpp) => 24 / bpp;

const CODEC_COLOR = { jpeg: "#7d8cff", jp2: "#4fa3ff", avif: "#34d39a", webp: "#54c0ff", jxl: "#c084fc", pulse:"#f4aa45", jpeg_ai:"#ed729f", vvc:"#f49a7c" };
const CODEC_LABEL = { jpeg: "JPEG", jp2: "JPEG2000", webp: "WebP", jxl: "JPEG XL", avif: "AVIF", pulse:"PULSE", jpeg_ai:"JPEG AI", vvc:"VVC" };
const CODEC_ORDER=Object.keys(CODEC_LABEL);
const EXPERIMENTAL_REGISTRY={pulse:"PULSE",jpeg_ai:"JPEG_AI",vvc:"VVC"};
let registryAvailability={};
fetch("/api/benchmark/experimental").then(r=>r.json()).then(data=>{registryAvailability=data.codecs||{};renderRegistry();}).catch(()=>{});
const PBC_COLOR = "#ff3b41";

function card(d) {
  const el = document.createElement("div");
  el.className = "card";
  el.dataset.resultId = d.id;
  const stats = d.decoded ? `
        <div class="stat"><span class="k">Dimensions</span><span class="v">${d.width}×${d.height}px</span></div>
        <div class="stat"><span class="k">Decoded</span><span class="v">${d.original_raw_kb} KB</span></div>
        <div class="stat"><span class="k">File (.pbc)</span><span class="v hl">${d.compressed_kb} KB</span></div>
        <div class="stat"><span class="k">Rate</span><span class="v hl">${d.compression_rate}× · ${d.compression_percent}%</span></div>
        <div class="stat"><span class="k">Decode time</span><span class="v">${Number(d.time_seconds).toFixed(3)}s</span></div>`
    : `
        <div class="stat"><span class="k">Dimensions</span><span class="v">${d.width}×${d.height}px</span></div>
        <div class="stat"><span class="k">Original</span><span class="v">${d.original_raw_kb} KB</span></div>
        <div class="stat"><span class="k">Compressed</span><span class="v hl">${d.compressed_kb} KB</span></div>
        <div class="stat"><span class="k">Rate</span><span class="v hl">${d.compression_rate}× · ${d.compression_percent}%</span></div>
        <div class="stat"><span class="k">MSE</span><span class="v">${Number(d.mse).toFixed(2)}</span></div>
        <div class="stat"><span class="k">Time</span><span class="v">${Number(d.time_seconds).toFixed(3)}s</span></div>`;
  const badge = d.decoded
    ? `<span class="fs-btn" style="left:8px;right:auto;width:auto;padding:0 8px;opacity:1;color:var(--red);font-size:9px;letter-spacing:.12em;text-transform:uppercase;cursor:default">decoded</span>`
    : "";

  const compareRows=[["jpeg","jp2","webp"],["jxl","avif"],["pulse","jpeg_ai","vvc"]]
    .map(row=>row.filter(k=>!d[k+"_image"])).filter(row=>row.length);
  const compareBlock=(!d.decoded && d.original_image && compareRows.length)
    ? '<div class="compare-codecs"><span class="k">Compare to:</span>'+compareRows.map(row=>'<div class="compare-codec-row">'+row.map(k=>{
      const info=registryAvailability[EXPERIMENTAL_REGISTRY[k]], disabled=!!EXPERIMENTAL_REGISTRY[k]&&(!info?.ready||info.registry_ready===false);
      return '<button class="chip" data-act="cmp-'+k+'" style="color:'+CODEC_COLOR[k]+';border-color:'+CODEC_COLOR[k]+'" '+(disabled?'disabled title="Codec or registry matching unavailable in this deployment"':'')+'>'+CODEC_LABEL[k]+'</button>';
    }).join("")+'</div>').join("")+'</div>' : "";
  const haveAnim = !!d.animation_url;
  const animBlock = d.pbcBlob
    ? `<div class="foot-row">
          <button class="chip" data-act="anim"
            style="${haveAnim ? "color:#3fd6c0;border-color:#3fd6c0" : "color:#ff9d42;border-color:#ff9d42"}">
            ${haveAnim ? "View animation" : "Create animation"}</button>
        </div>`
    : "";
  el.innerHTML = `
    <div class="card-media">
      ${badge}
      <button class="fs-btn" data-act="fs" title="Full screen">⤢</button>
      <img src="${d.reconstructed_image}">
    </div>
    <div class="card-body">
      <div class="stat-grid">${stats}</div>
      <div class="card-date">${d.date}${d.params ? " · " + escapeParams(d.params) : ""}</div>
      <div class="card-foot">
        <div class="foot-row">
          <button class="chip" data-act="png">.png</button>
          <button class="chip" data-act="pbc">.pbc</button>
        </div>
        ${compareBlock}
        ${animBlock}
        <button class="chip del" data-act="delete">Delete</button>
      </div>
    </div>`;
  el.querySelector('[data-act="fs"]').onclick = () => openViewer(d);
  el.querySelector(".card-media img").ondblclick = () => openViewer(d);
  el.querySelector('[data-act="png"]').onclick = () => savePng(d);
  el.querySelector('[data-act="pbc"]').onclick = () => savePbc(d);
  for(const k of CODEC_ORDER){
    const button=el.querySelector('[data-act="cmp-'+k+'"]');
    if(button&&!button.disabled){button.disabled=!!d[k+"_busy"];button.onclick=()=>compareCodec(d,k,button);}
  }
  const animBtn = el.querySelector('[data-act="anim"]');
  if (animBtn) animBtn.onclick = () => createAnimation(d, animBtn);
  el.querySelector('[data-act="delete"]').onclick = () => {
    if (registry[viewIndex] === d) closeViewer();
    d.deleted = true;
    for (const url of [d.reconstructed_image, d.full_image, d.original_image, d.animation_url, ...Object.keys(CODEC_LABEL).map(k=>d[k+"_image"])]) {
      if (url?.startsWith("blob:")) URL.revokeObjectURL(url);
    }
    const removed=registry.indexOf(d);
    registry.splice(removed, 1);
    if (viewIndex>removed) viewIndex--;
    document.getElementById("reg-count").textContent = registry.length;
    el.remove();
    document.getElementById("registry-empty").hidden=registry.length>0;
  };
  return el;
}

// Encode the registry entry's original image with JPEG/AVIF at PBC3's bpp, then expose
// it as a "Hold for …" / side-by-side option in the fullscreen viewer. Once generated the
// codec is cached on the entry, so the chip is removed and a repeat click is impossible.
let comparisonQueue=Promise.resolve();
async function compareCodec(d, codec, btn) {
  if (!d.original_image || d[codec+"_image"] || d[codec+"_busy"]) return;
  d[codec+"_busy"]=true;
  const label=CODEC_LABEL[codec];
  btn.disabled=true;btn.textContent=label+"…";
  const job=createJob(label+" match");
  setJobState(job,"queued",label+" queued");
  const previous=comparisonQueue;
  let release;
  comparisonQueue=new Promise(resolve=>{release=resolve;});
  const queuedAt=performance.now();
  let startedAt=null;
  const updateElapsed=()=>{
    const seconds=Math.floor((performance.now()-(startedAt??queuedAt))/1000);
    const elapsed=[Math.floor(seconds/3600),Math.floor(seconds/60)%60,seconds%60].map(v=>String(v).padStart(2,"0")).join(":");
    setJobMeta(job,(startedAt===null?"Queued · ":"Matching · ")+elapsed);
  };
  updateElapsed();
  const timer=setInterval(updateElapsed,1000);
  try {
    await previous;
    if(d.deleted){setJobState(job,"done","Cancelled");return;}
    startedAt=performance.now();
    setJobState(job,"run",label+" matching…");
    updateElapsed();
    const fd=new FormData();
    fd.append("image",await (await fetch(d.original_image)).blob(),"original");
    fd.append("pbc",d.pbcBlob,"image.pbc");
    fd.append("codec",codec);
    fd.append("target_bpp",d.pbcBlob.size*8/(d.width*d.height));
    const res=await fetch("/api/match_codec",{method:"POST",body:fd});
    if(!res.ok){
      const body=await res.text();
      let detail=body;
      try{detail=JSON.parse(body).detail||body;}catch{}
      throw Error("HTTP "+res.status+" · "+(typeof detail==="string"?detail:JSON.stringify(detail)));
    }
    const parts=await res.formData(), done=JSON.parse(parts.get("metadata"));
    if(d.deleted)return;
    const url=URL.createObjectURL(parts.get("preview"));
    const decoded=new Image();decoded.src=url;
    try{await decoded.decode();}catch(e){URL.revokeObjectURL(url);throw e;}
    if(d.deleted){URL.revokeObjectURL(url);return;}
    d[codec+"_image"]=url;
    for(const k of ["bpp","q","variant","mse","psnr","size_kb","compressed_bytes","encode_seconds","decode_seconds","target_gap","search_seconds","match_status","match_error","match_probes"]) d[codec+"_"+k]=done[k];
    if(done.match_probes)console.info("[PBC match]",label,{target:done.target_bpp,actual:done.bpp,status:done.match_status,probes:done.match_probes,error:done.match_error});
    if (!Number.isFinite(d.decode_seconds)) d.decode_seconds=done.pbc_decode_seconds;
    d.mse=done.pbc_mse;d.psnr=done.pbc_psnr;
    setJobState(job,"done",label+" "+(done.variant||("q"+done.q)));
    setJobMeta(job,done.size_kb.toFixed(2)+" KB · MSE "+done.mse.toFixed(2)+" · match "+done.search_seconds.toFixed(2)+"s");
    if(!viewer.hidden && registry[viewIndex]===d){
      if(fullComparison)renderViewer();
      else {holdCodecs[codec].hidden=false;fullComparisonBtn.hidden=CODEC_ORDER.filter(k=>d[k+"_image"]).length<2;}
    }
  } catch(e) {
    setJobState(job,"error",label+" failed");
    job.el.querySelector(".job-meta").textContent=e.message.slice(0,1800);
    toast(label+" comparison failed");
    console.error(e);
    btn.disabled=false;btn.textContent=label;
  } finally {clearInterval(timer);release();d[codec+"_busy"]=false;if(!d.deleted)grid.querySelector('[data-result-id="'+d.id+'"]')?.replaceWith(card(d));finishJob(job);}
}

/* ============================================================
   ANIMATION  (create via /api/animate, view in the animation viewer)
============================================================ */
async function createAnimation(d, btn) {
  if (d.animation_url) { openAnimViewer(d); return; }
  btn.disabled = true;
  btn.textContent = "Rendering…";
  const job = createJob("Animation");
  setJobState(job, "run", "Rendering animation…");
  setJobMeta(job, "decoding frames + encoding video…");
  const t0 = performance.now();
  const timer = setInterval(() => setJobMeta(job, `${((performance.now() - t0) / 1000).toFixed(1)}s`), 200);
  try {
    const fd = new FormData();
    fd.append("file", d.pbcBlob, "image.pbc");
    if (d.original_image) {
      const ob = await (await fetch(d.original_image)).blob();
      fd.append("original", ob, "original.png");
    }
    const res = await fetch("/api/animate", { method: "POST", body: fd });
    if (!res.ok) throw new Error(await res.text());
    const blob = await res.blob();
    if (!registry.includes(d)) return;
    d.animation_blob = blob;
    d.animation_type = blob.type;
    d.animation_url = URL.createObjectURL(blob);
    setJobState(job, "done", "Animation ready");
    setJobMeta(job, `${(blob.size / 1048576).toFixed(2)} MB · ${((performance.now() - t0) / 1000).toFixed(1)}s`);
    renderRegistry();
    openAnimViewer(d);
  } catch (e) {
    setJobState(job, "error", "Animation failed");
    setJobMeta(job, "see console");
    toast("Animation failed");
    console.error(e);
    btn.disabled = false;
    btn.textContent = "Create animation";
  } finally {
    clearInterval(timer);
    finishJob(job);
  }
}

/* ============================================================
   ANIMATION VIEWER
============================================================ */
const animViewer = document.getElementById("anim-viewer");
const animVideo = document.getElementById("anim-video");
const animGif = document.getElementById("anim-gif");
let animBlob = null, animName = "pbc_animation.mp4";
document.getElementById("anim-close").addEventListener("click", closeAnimViewer);
animViewer.addEventListener("click", e => { if (e.target === animViewer) closeAnimViewer(); });
animVideo.addEventListener("click", e => {
  e.preventDefault();           // stop the browser's own click-to-toggle
  animVideo.paused ? animVideo.play() : animVideo.pause();
});
animVideo.addEventListener("seeking", () => { if (!animVideo.paused) animVideo.pause(); });
document.getElementById("anim-download").addEventListener("click", () => { if (animBlob) download(animBlob, animName); });
window.addEventListener("keydown", e => { if (!animViewer.hidden && e.key === "Escape") closeAnimViewer(); });

function openAnimViewer(d) {
  const isGif = d.animation_type === "image/gif";
  animGif.hidden = !isGif;
  animVideo.hidden = isGif;
  animBlob = d.animation_blob;
  animName = `pbc_animation_${d.id}.${isGif ? "gif" : "mp4"}`;
  if (isGif) {
    animGif.src = d.animation_url;
  } else {
    animVideo.src = d.animation_url;
    animVideo.controls = true;
    animVideo.play().catch(() => {});
  }
  animViewer.hidden = false;
}

function closeAnimViewer() {
  animViewer.hidden = true;
  try { animVideo.pause(); } catch (_) {}
}

function escapeParams(p) {
  if (!p || p.mode === "Auto") return p && p.auto_config ? `Auto · ${p.auto_config}` : "Auto";
  return Object.entries(p).filter(([k]) => k !== "mode")
    .map(([k, v]) => `${k}=${Array.isArray(v) ? v.join(",") : v}`).join(" · ") || p.mode;
}

/* ============================================================
   FULLSCREEN VIEWER
   - Hold mode (default): press-and-hold a button to swap the single image.
   - Side-by-side mode: the same buttons become toggles that place the chosen
     reference next to PBC3. Row vs. stacked is whichever fits the bigger image
     given the current window + image aspect ratio.
   The caption reserves two lines of height at all times, so swapping in the
   comparison text never shifts the image or the buttons.
============================================================ */
const viewer = document.getElementById("viewer");
const viewerStage = document.getElementById("viewer-stage");
const holdBtn = document.getElementById("hold-original");
const holdCodecs=Object.fromEntries(CODEC_ORDER.map(k=>[k,document.getElementById("hold-"+k)]));
const sbsToggle = document.getElementById("viewer-sbs");
const prevBtn = document.getElementById("viewer-prev");
const nextBtn = document.getElementById("viewer-next");
const capEl = document.getElementById("viewer-caption");
let viewIndex = -1;
let sideBySide = false, fullComparison = false, comparisonSort=null;
let rdHidden=new Set(),rdLogX=false,rdLogY=false;
const fullComparisonBtn=document.getElementById("full-comparison");
const dashboard=document.getElementById("comparison-dashboard");
fullComparisonBtn.onclick=()=>{fullComparison=!fullComparison;if(fullComparison){comparisonSort=null;activeCompare=null;rdHidden.clear();rdLogX=rdLogY=false;}renderViewer();};
let activeCompare = null;            // side-by-side selected comparison key
let viewerDownTarget = null;         // where the last pointerdown started (backdrop-close guard)

document.getElementById("viewer-close").addEventListener("click", closeViewer);
// Only close on a genuine click that both started AND ended on the backdrop — a
// drag that releases over the backdrop (e.g. letting go of a hold button) must not close.
viewer.addEventListener("pointerdown", e => { viewerDownTarget = e.target; });
viewer.addEventListener("click", e => { if (e.target === viewer && viewerDownTarget === viewer) closeViewer(); });
prevBtn.addEventListener("click", () => step(-1));
nextBtn.addEventListener("click", () => step(1));
sbsToggle.addEventListener("change", () => { sideBySide = sbsToggle.checked; activeCompare = null; fullComparison=false; renderViewer(); });
window.addEventListener("keydown", e => {
  if (viewer.hidden) return;
  if (e.key === "Escape") closeViewer();
  else if (e.key === "ArrowLeft") step(-1);
  else if (e.key === "ArrowRight") step(1);
});
let resizeFrame;
window.addEventListener("resize", () => {
  if(viewer.hidden||fullComparison||!sideBySide||!activeCompare)return;
  cancelAnimationFrame(resizeFrame);
  resizeFrame=requestAnimationFrame(()=>{
    const d=registry[viewIndex];if(!d)return;
    const row=Math.min(.47*innerWidth/d.width,.72*innerHeight/d.height);
    const col=Math.min(.90*innerWidth/d.width,.35*innerHeight/d.height);
    if(!viewerStage.classList.contains(col>row?"col":"row"))renderViewer();
  });
});

function openViewer(d) {
  viewIndex = registry.indexOf(d);
  activeCompare = null;
  fullComparison=false;comparisonSort=null;
  viewer.hidden = false;
  renderViewer();
  loadViewerImage(d);
}

function loadViewerImage(d) {
  if (d.preview_is_full_size || d.full_image) return;
  fullImage(d).then(async blob => {
    if (!registry.includes(d) || d.full_image) return;
    const url=URL.createObjectURL(blob),im=new Image();im.src=url;
    try{await im.decode();}catch(e){URL.revokeObjectURL(url);throw e;}
    if (!registry.includes(d) || d.full_image){URL.revokeObjectURL(url);return;}
    d.full_image = url;
    if (!viewer.hidden && registry[viewIndex] === d && (sideBySide || !viewer.querySelector(".holding"))) {
      renderViewer();
    }
  }).catch(error => {
    if (!viewer.hidden && registry[viewIndex] === d) toast(error.message);
  });
}
function closeViewer() { viewer.hidden = true; viewerCamera.reset(); }
function step(dir) {
  const i = viewIndex + dir;
  if (i >= 0 && i < registry.length) { viewerCamera.reset(); viewIndex = i; activeCompare = null; fullComparison=false; renderViewer(); loadViewerImage(registry[i]); }
}

function compareSrcOf(d, kind) {
  return kind==="original"?d.original_image:CODEC_LABEL[kind]?d[kind+"_image"]:null;
}

function viewerCaption(d) {
  if (d.decoded) return `Decoded in ${Number(d.time_seconds).toFixed(3)}s  |  ${d.compression_rate}× compression`;
  return `Compressed ${d.compression_rate}× in ${Number(d.time_seconds).toFixed(3)}s  |  MSE: ${Number(d.mse).toFixed(2)}`;
}

// Two-line, colored comparison summary (size + MSE only; no composite quality).
// Reusable pieces of the comparison summary (size + MSE only).
function codecCompareParts(d, codec) {
  const label=CODEC_LABEL[codec], color=CODEC_COLOR[codec], q=d[codec+"_q"];
  const fmtSize=d[codec+"_compressed_bytes"]/1024, fmtMse=d[codec+"_mse"];
  const ratio=(a,b)=>Number.isFinite(a)&&Number.isFinite(b)&&b>0?(a/b).toFixed(2)+"x":"—";
  const pbc=s=>'<span style="color:'+PBC_COLOR+';font-weight:600">'+s+'</span>';
  const cc=s=>'<span style="color:'+color+';font-weight:600">'+s+'</span>';
  const sizeRatio=ratio(d[codec+"_compressed_bytes"],d.pbcBlob.size), mseRatio=ratio(fmtMse,d.mse);
  return {
    pbcStat:pbc("PBC")+": "+(d.pbcBlob.size/1024).toFixed(2)+" KB · "+d.mse.toFixed(2)+" MSE",
    codecStat:cc(label)+": "+fmtSize.toFixed(2)+" KB · "+fmtMse.toFixed(2)+" MSE",
    sentence:cc(label+" ("+(d[codec+"_variant"]||("q="+q))+")")+" compressed this image with "+pbc(sizeRatio)+" the file size and "+pbc(mseRatio)+" the MSE.<br>It encoded in "+pbc(ratio(d[codec+"_encode_seconds"],d.encode_seconds))+" the time and decoded in "+pbc(ratio(d[codec+"_decode_seconds"],d.decode_seconds))+"."
  };
}

function renderComparisonDashboard(d) {
  const rows=[{name:"PBC",color:PBC_COLOR,mse:d.mse,psnr:d.psnr,bpp:d.bpp,encode_seconds:d.encode_seconds,decode_seconds:d.decode_seconds}];
  for(const k of CODEC_ORDER){
    if(!d[k+"_image"])continue;
    const r={name:CODEC_LABEL[k],color:CODEC_COLOR[k],codec:k};
    for(const key of ["mse","psnr","bpp","encode_seconds","decode_seconds"])r[key]=d[k+"_"+key];
    rows.push(r);
  }
  const quality=["Quality (MSE)","mse",v=>v.toFixed(2),"Lower is better"];
  const metrics=[quality,["Bitrate","bpp",v=>v.toFixed(5)+" bpp","Lower is better"],["Encode time","encode_seconds",v=>(v*1000).toFixed(1)+" ms","Lower is better"],["Decode time","decode_seconds",v=>(v*1000).toFixed(1)+" ms","Lower is better"]];
  dashboard.replaceChildren();
  const header=document.createElement("div");header.className="comparison-title";header.innerHTML='<h2>Full comparison</h2>';
  dashboard.append(header);
  const layout=document.createElement("div");layout.className="comparison-grid";dashboard.append(layout);
  const sorted=comparisonSort?rows.slice().sort((a,b)=>(Number.isFinite(a[comparisonSort])?a[comparisonSort]:Infinity)-(Number.isFinite(b[comparisonSort])?b[comparisonSort]:Infinity)):rows;
  for(const [title,key,fmt,note] of metrics){
    const el=document.createElement("section");el.className="comparison-panel";
    const h=document.createElement("h3");h.textContent=title;el.append(h);
    const sort=document.createElement("button");sort.className="comparison-sort"+(comparisonSort===key?" active":"");sort.textContent="Sort ↑";sort.setAttribute("aria-pressed",String(comparisonSort===key));sort.onclick=()=>{comparisonSort=comparisonSort===key?null:key;renderComparisonDashboard(d);};el.append(sort);
    const desc=document.createElement("small");desc.textContent=note;el.append(desc);
    const max=Math.max(1e-12,...rows.map(r=>Number.isFinite(r[key])?r[key]:0));
    for(const r of sorted){
      const line=document.createElement("div");line.className="comparison-bar-row";
      const label=document.createElement("span");label.textContent=r.name;
      const track=document.createElement("div");track.className="comparison-track";
      const bar=document.createElement("div");bar.style.background=r.color;bar.style.width=(Number.isFinite(r[key])?r[key]/max*100:0)+"%";track.append(bar);
      const value=document.createElement("span");value.textContent=Number.isFinite(r[key])?fmt(r[key]):"—";
      if(key==="mse" && Number.isFinite(r.psnr)) value.title=r.psnr.toFixed(2)+" dB PSNR";
      if(key==="bpp" && r.codec && Number.isFinite(d[r.codec+"_target_gap"])){
        const k=r.codec, gap=d[k+"_target_gap"]*100;
        value.title=(d[k+"_variant"]||("q"+d[k+"_q"]))+" · target "+d.bpp.toFixed(5)+" bpp · "+(gap>=0?"+":"")+gap.toFixed(1)+"%"+(d[k+"_match_status"]?" · "+d[k+"_match_status"].replaceAll("_"," "):"");
        if(d[k+"_match_probes"])value.title+="\nProbes: "+d[k+"_match_probes"].map(p=>p.q+": "+p.bpp.toFixed(5)).join(", ");
        if(d[k+"_match_error"])value.title+="\n"+d[k+"_match_error"];
      }
      line.append(label,track,value);el.append(line);
    }
    layout.append(el);
    if(key==="mse"){
      const rd=document.createElement("section");rd.className="comparison-panel comparison-rd";rd.innerHTML='<div class="comparison-rd-head"><h3>Rate–distortion</h3></div><small>Lower left is better</small><div class="comparison-rd-plot"></div>';layout.append(rd);
      const chart=rd.querySelector(".comparison-rd-plot");
      const all=rows.filter(r=>Number.isFinite(r.bpp)&&Number.isFinite(r.mse));
      const controls=document.createElement("div");controls.className="comparison-rd-controls";rd.querySelector(".comparison-rd-head").append(controls);
      const legend=document.createElement("div");legend.className="comparison-rd-legend";rd.append(legend);
      function draw(){
        controls.replaceChildren();legend.replaceChildren();chart.replaceChildren();
        for(const [label,active,action] of [["Log X",rdLogX,()=>{rdLogX=!rdLogX;}],["Log Y",rdLogY,()=>{rdLogY=!rdLogY;}]]){
          const btn=document.createElement("button");btn.className="rd-axis-btn"+(active?" active":"");btn.textContent=label;btn.setAttribute("aria-pressed",String(active));btn.onclick=()=>{action();draw();};controls.append(btn);
        }
        for(const r of all){
          const btn=document.createElement("button");btn.className="rd-legend-btn"+(rdHidden.has(r.name)?" inactive":"");btn.style.color=r.color;btn.textContent="● "+r.name;btn.setAttribute("aria-pressed",String(!rdHidden.has(r.name)));btn.onclick=()=>{rdHidden.has(r.name)?rdHidden.delete(r.name):rdHidden.add(r.name);draw();};legend.append(btn);
        }
        const points=all.filter(r=>!rdHidden.has(r.name)&&(!rdLogX||r.bpp>0)&&(!rdLogY||r.mse>0));
        if(!points.length){chart.textContent="No visible points";return;}
        const ns="http://www.w3.org/2000/svg";
        const svg=document.createElementNS(ns,"svg");svg.setAttribute("viewBox","0 0 320 169");svg.setAttribute("role","img");svg.setAttribute("aria-label","MSE against bitrate");chart.append(svg);
        const node=(name,attrs,content)=>{const n=document.createElementNS(ns,name);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(content!==undefined)n.textContent=content;svg.append(n);return n;};
        function axis(key,log){
          const f=log?Math.log10:v=>v, inv=log?v=>10**v:v=>v, vals=points.map(r=>f(r[key]));
          let lo=Math.min(...vals),hi=Math.max(...vals);const pad=(hi-lo)*.08||Math.max(Math.abs(hi)*.08,.05);
          lo=log?lo-pad:Math.max(0,lo-pad);hi+=pad;
          return {position:v=>(f(v)-lo)/(hi-lo),tick:i=>inv(lo+(hi-lo)*i/4)};
        }
        const x=axis("bpp",rdLogX),y=axis("mse",rdLogY);
        const tick=v=>{
          if(v===0)return "0";
          if(Math.abs(v)<.0001||Math.abs(v)>=100000)return v.toExponential(1).replace("e+","e");
          return String(Number(v.toPrecision(3)));
        };
        const px=r=>47+256*x.position(r.bpp),py=r=>132-116*y.position(r.mse);
        for(let i=0;i<=4;i++){
          const xx=47+i*64,yy=132-i*29;
          node("line",{x1:xx,x2:xx,y1:16,y2:132,stroke:"#303035"});
          node("line",{x1:47,x2:303,y1:yy,y2:yy,stroke:"#303035"});
          node("text",{x:xx,y:145,"text-anchor":"middle",fill:"#999","font-size":9},tick(x.tick(i)));
          node("text",{x:41,y:yy+3,"text-anchor":"end",fill:"#999","font-size":9},tick(y.tick(i)));
        }
        node("text",{x:175,y:162,"text-anchor":"middle",fill:"#bbb","font-size":11},rdLogX?"bpp (log)":"bpp");
        node("text",{x:10,y:74,transform:"rotate(-90 10 74)","text-anchor":"middle",fill:"#bbb","font-size":11},rdLogY?"MSE (log)":"MSE");
        let best=Infinity;
        const frontier=points.slice().sort((a,b)=>a.bpp-b.bpp||a.mse-b.mse).filter(r=>{
          if(r.mse>=best)return false;
          best=r.mse;return true;
        });
        if(frontier.length>1){
          const line=node("polyline",{points:frontier.map(r=>px(r)+","+py(r)).join(" "),fill:"none",stroke:"#b8b8bf","stroke-width":1.3,"stroke-dasharray":"4 3","stroke-linejoin":"round"});
          const tip=document.createElementNS(ns,"title");tip.textContent="Pareto frontier of visible measured points";line.append(tip);
        }
        for(const r of points){const n=node("circle",{cx:px(r),cy:py(r),r:4.5,fill:r.color,stroke:"#111","stroke-width":1});const t=document.createElementNS(ns,"title");t.textContent=r.name+" · "+r.bpp.toFixed(5)+" bpp · "+r.mse.toFixed(2)+" MSE";n.append(t);}
        const paretoKey=document.createElement("span");paretoKey.className="rd-pareto-key";paretoKey.textContent="┄ Pareto frontier";legend.append(paretoKey);
        if(all.some(r=>!rdHidden.has(r.name)&&(rdLogY&&r.mse<=0||rdLogX&&r.bpp<=0))){const note=document.createElement("small");note.textContent="Zero values omitted on log axes";chart.append(note);}
      }
      draw();
    }
  }
}

// Hold mode: both lines stacked at the bottom (real <div> lines, not <br>).
function codecCompareCaptionHTML(d, codec) {
  const p = codecCompareParts(d, codec);
  return `<div>${p.pbcStat}&nbsp;&nbsp;|&nbsp;&nbsp;${p.codecStat}</div><div>${p.sentence}</div>`;
}

function updateCaption() {
  const d = registry[viewIndex];
  if (!d) return;
  if (sideBySide && (CODEC_ORDER.includes(activeCompare)))
    capEl.innerHTML = `<div>${codecCompareParts(d, activeCompare).sentence}</div>`; // stats moved on top
  else
    capEl.textContent = viewerCaption(d);
}

function renderViewer() {
  const d = registry[viewIndex];
  if (!d) return;

  const count=CODEC_ORDER.filter(k=>d[k+"_image"]).length;
  fullComparisonBtn.hidden=count<2;
  if(count<2)fullComparison=false;
  fullComparisonBtn.classList.toggle("holding",fullComparison);
  viewerStage.hidden=fullComparison;capEl.hidden=fullComparison;dashboard.hidden=!fullComparison;viewer.classList.toggle("dashboard-open",fullComparison);
  if(fullComparison){activeCompare=null;for(const btn of [holdBtn,...Object.values(holdCodecs)])btn.classList.remove("holding");renderComparisonDashboard(d);return;}
  viewerStage.classList.remove("dual", "row", "col");
  const frame=(src,dual,layout)=>{
    const f=document.createElement("div");f.className="viewer-img-frame fixed-viewer-frame";
    const scale=Math.min((dual?(layout==="col"?.90:.43):.88)*innerWidth/d.width,(dual&&layout==="col"?.32:.70)*innerHeight/d.height);
    f.style.width=Math.max(1,d.width*scale)+"px";f.style.height=Math.max(1,d.height*scale)+"px";
    const img=document.createElement("img");img.draggable=false;img.alt="";f.append(img);setViewerImage(img,src);
    return f;
  };
  const compareSrc = sideBySide ? compareSrcOf(d, activeCompare) : null;
  if (compareSrc) {
    const vw = window.innerWidth, vh = window.innerHeight;
    const rowScale = Math.min(0.47 * vw / d.width, 0.72 * vh / d.height);
    const colScale = Math.min(0.90 * vw / d.width, 0.35 * vh / d.height);
    viewerStage.classList.add("dual", colScale > rowScale ? "col" : "row");

    let leftCap, rightCap;
    if (CODEC_ORDER.includes(activeCompare)) {
      const p = codecCompareParts(d, activeCompare);
      leftCap = `<figcaption class="cmp-stat">${p.codecStat}</figcaption>`;
      rightCap = `<figcaption class="cmp-stat">${p.pbcStat}</figcaption>`;
    } else {
      leftCap = `<figcaption>Original</figcaption>`;
      rightCap = `<figcaption>PBC</figcaption>`;
    }
    const layout=colScale>rowScale?"col":"row";
    const fig=(caption,src)=>{const f=document.createElement("figure");f.className="cmp-cell";f.innerHTML=caption;f.append(frame(src,true,layout));return f;};
    viewerStage.replaceChildren(fig(leftCap,compareSrc),fig(rightCap,d.full_image || d.reconstructed_image));
  } else {
    viewerStage.replaceChildren(frame(d.full_image || d.reconstructed_image,false));
  }

  holdBtn.hidden = !d.original_image;
  holdBtn.textContent=sideBySide?"Original":"Hold for original";
  holdBtn.classList.toggle("holding",sideBySide&&activeCompare==="original");
  for(const k of CODEC_ORDER){
    const button=holdCodecs[k];
    button.hidden=!d[k+"_image"];
    button.textContent=sideBySide?CODEC_LABEL[k]:"Hold for "+CODEC_LABEL[k];
    button.classList.toggle("holding",sideBySide&&activeCompare===k);
  }

  updateCaption();
  prevBtn.disabled = viewIndex <= 0;
  nextBtn.disabled = viewIndex >= registry.length - 1;
}

function setViewerImage(img,src){
  const token=Symbol();img.loadToken=token;
  img.style.visibility="hidden";
  if(!src){img.removeAttribute("src");return;}
  const ready=new Image();ready.src=src;
  ready.decode().then(()=>{
    if(img.loadToken!==token)return;
    img.src=src;img.style.visibility="visible";
  }).catch(()=>{});
}
function wireHold(btn, kind, getCaptionHTML) {
  const release = () => {
    const d = registry[viewIndex];
    const img = viewerStage.querySelector("img");
    if (d && img) setViewerImage(img,d.full_image || d.reconstructed_image);
    if (d) capEl.textContent = viewerCaption(d);
    btn.classList.remove("holding");
  };
  btn.addEventListener("pointerdown", e => {
    e.preventDefault();
    const d = registry[viewIndex];
    if (!d) return;
    if(fullComparison){fullComparison=false;activeCompare=kind;sideBySide=true;sbsToggle.checked=true;renderViewer();return;}
    if (sideBySide) {                               // toggle this reference on/off
      activeCompare = activeCompare === kind ? null : kind;
      renderViewer();
      return;
    }
    // Capture the pointer so the hold survives the cursor drifting off the button
    // (e.g. when the caption grows) and we always get the matching pointerup.
    try { btn.setPointerCapture(e.pointerId); } catch (_) {}
    const img = viewerStage.querySelector("img");
    const src = compareSrcOf(d, kind);
    if (!img || !src) return;
    setViewerImage(img,src);
    if (getCaptionHTML) capEl.innerHTML = getCaptionHTML(d);
    btn.classList.add("holding");
  });
  btn.addEventListener("pointerup", () => { if (!sideBySide) release(); });
  btn.addEventListener("pointercancel", () => { if (!sideBySide) release(); });
}
wireHold(holdBtn, "original");
for(const k of CODEC_ORDER)wireHold(holdCodecs[k],k,d=>codecCompareCaptionHTML(d,k));
/* ============================================================
   DOWNLOAD
============================================================ */
function savePbc(d) {
  download(d.pbcBlob, `pbc_${d.id}.pbc`);
}

async function savePng(d) {
  try {
    download(await fullImage(d), `pbc_${d.id}.png`);
  } catch (error) {
    toast(error.message);
  }
}

function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

/* ============================================================
   TOAST
============================================================ */
let toastTimer;
function toast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), 2600);
}

/* ============================================================
   BOOT
============================================================ */
initRoster();
