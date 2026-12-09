/* ===== PlantCare AI Full-Stack Frontend ===== */
let DISEASES = [
  {
    id: 'powdery-mildew',
    plant: 'Multiple Plants',
    disease: 'Powdery Mildew',
    healthy: false,
    summary: 'A common fungal disease that coats leaves and stems in a white or pale-grey talcum-like powder.',
    symptoms: ['White or pale-grey powdery patches on upper leaf surfaces', 'Leaves curling or yellowing as spots spread'],
    causes: ['Erysiphales fungi', 'Warm days with cool, humid nights'],
    treatment: ['Prune affected leaves', 'Apply neem oil or wettable sulphur as labelled'],
    prevention: ['Space plants for airflow', 'Water at the soil base']
  }
];
let PLANTVILLAGE_META = {};

const TF_MODEL_URL = 'indexeddb://plantcare-tfjs-model';
const TF_META_KEY = 'plantcare_tfjs_meta_v1';
const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const IMAGE_EXT_RE = /\.(jpe?g|png|webp|gif|bmp|heic|heif|avif)$/i;
const IMAGE_ACCEPT = 'image/*,.jpg,.jpeg,.png,.webp,.heic,.heif';
const PRETRAINED_MODEL_ID = 'onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX';

const AI = {
  pretrainedPipe: null,
  pretrainedStatus: 'idle',
  pretrainedProgress: 0,
  pretrainedError: '',
  baseModel: null,
  baseStatus: 'idle',
  baseError: '',
  headModel: null,
  meta: null
};

async function ensurePretrainedClassifier() {
  if (AI.pretrainedPipe) return AI.pretrainedPipe;
  AI.pretrainedStatus = 'loading';
  AI.pretrainedProgress = 0;
  AI.pretrainedError = '';
  try {
    const { pipeline, env } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.0/dist/transformers.min.js');
    env.allowLocalModels = false;
    AI.pretrainedPipe = await pipeline('image-classification', PRETRAINED_MODEL_ID, {
      dtype: 'fp32',
      progress_callback: (p) => {
        if (p && p.status === 'progress' && typeof p.progress === 'number') {
          AI.pretrainedProgress = Math.round(p.progress);
          const el = document.getElementById('pretrainedProgressText');
          if (el) el.textContent = `Downloading 38-class fruit & vegetable model (${AI.pretrainedProgress}%)…`;
        }
      }
    });
    AI.pretrainedStatus = 'ready';
    return AI.pretrainedPipe;
  } catch (e) {
    AI.pretrainedStatus = 'error';
    AI.pretrainedError = e?.message || 'Could not load the 38-class fruit & vegetable model.';
    throw new Error(AI.pretrainedError);
  }
}

function parsePlantVillageLabel(label) {
  if (PLANTVILLAGE_META[label]) {
    const [plant, disease, healthy, diseaseId] = PLANTVILLAGE_META[label];
    return { plant, disease, healthy, diseaseId };
  }
  const text = String(label || '').trim();
  if (/^healthy\s+/i.test(text)) {
    const plant = text.replace(/^healthy\s+/i, '').replace(/\s+plant$/i, '').trim() || 'Plant';
    return { plant, disease: 'Healthy', healthy: true, diseaseId: null };
  }
  if (/\s+with\s+/i.test(text)) {
    const [plant, disease] = text.split(/\s+with\s+/i);
    return { plant: plant.trim(), disease: disease.trim(), healthy: false, diseaseId: null };
  }
  return { plant: 'Plant', disease: text || 'Unknown', healthy: /healthy/i.test(text), diseaseId: null };
}

function loadSavedMeta() {
  try { return JSON.parse(localStorage.getItem(TF_META_KEY)) || null; } catch { return null; }
}
function saveMeta(meta) {
  AI.meta = meta;
  try { localStorage.setItem(TF_META_KEY, JSON.stringify(meta)); } catch {}
}
async function ensureMobileNet() {
  if (AI.baseModel) return AI.baseModel;
  AI.baseStatus = 'loading';
  AI.baseError = '';
  if (!window.tf || !window.mobilenet) {
    AI.baseStatus = 'error';
    AI.baseError = 'TensorFlow.js or MobileNet failed to load. Check your internet connection and reload.';
    throw new Error(AI.baseError);
  }
  try {
    AI.baseModel = await mobilenet.load({ version: 2, alpha: 1.0 });
    AI.baseStatus = 'ready';
    return AI.baseModel;
  } catch (e) {
    AI.baseStatus = 'error';
    AI.baseError = e?.message || 'Could not load MobileNet weights.';
    throw new Error(AI.baseError);
  }
}
function bufToBase64(buf) {
  const bytes = new Uint8Array(buf);
  let bin = '';
  for (let i = 0; i < bytes.length; i += 0x8000) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(bin);
}
function base64ToBuf(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}
async function loadModelPayloadIntoTF(data) {
  if (!window.tf) return false;
  const weightData = base64ToBuf(data.weightDataBase64);
  const loaded = await tf.loadLayersModel({
    load: async () => ({ modelTopology: data.modelTopology, weightSpecs: data.weightSpecs, weightData })
  });
  if (AI.headModel) AI.headModel.dispose();
  AI.headModel = loaded;
  saveMeta(data.meta);
  try { await loaded.save(TF_MODEL_URL); } catch {}
  return true;
}
async function buildModelPayload() {
  let captured = null;
  await AI.headModel.save({
    save: async (artifacts) => {
      captured = artifacts;
      return {
        modelArtifactsInfo: {
          dateSaved: new Date(),
          modelTopologyType: 'JSON',
          weightDataBytes: artifacts.weightData ? artifacts.weightData.byteLength : 0
        }
      };
    }
  });
  return {
    format: 'plantcare-tfjs-v1',
    meta: AI.meta,
    modelTopology: captured.modelTopology,
    weightSpecs: captured.weightSpecs,
    weightDataBase64: bufToBase64(captured.weightData)
  };
}
async function restoreTrainedModel() {
  if (AI.headModel && AI.meta) return true;
  const meta = loadSavedMeta();
  if (meta && Array.isArray(meta.classes) && meta.classes.length >= 2 && window.tf) {
    try {
      AI.headModel = await tf.loadLayersModel(TF_MODEL_URL);
      AI.meta = meta;
      return true;
    } catch {
      try { localStorage.removeItem(TF_META_KEY); } catch {}
      AI.headModel = null;
      AI.meta = null;
    }
  }
  try {
    const res = await fetch('/api/models/plant-care');
    if (res.ok) {
      const data = await res.json();
      if (data.format === 'plantcare-tfjs-v1') {
        return await loadModelPayloadIntoTF(data);
      }
    }
  } catch {}
  return false;
}
function loadImageEl(src) {
  return new Promise((res, rej) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => res(img);
    img.onerror = () => rej(new Error('Your browser could not read this image. Try a JPG or PNG (on iPhone, set Camera > Formats to "Most Compatible").'));
    img.src = src;
  });
}
async function resizeImage(file, size = 224) {
  const u = URL.createObjectURL(file);
  try {
    const img = await loadImageEl(u);
    const c = document.createElement('canvas');
    c.width = size; c.height = size;
    const ctx = c.getContext('2d');
    const s = Math.max(size / img.width, size / img.height);
    const w = img.width * s, h = img.height * s;
    ctx.drawImage(img, (size - w) / 2, (size - h) / 2, w, h);
    return c.toDataURL('image/jpeg', 0.88);
  } finally {
    URL.revokeObjectURL(u);
  }
}
async function resetTrainedModel() {
  if (AI.headModel) { AI.headModel.dispose(); AI.headModel = null; }
  AI.meta = null;
  try { localStorage.removeItem(TF_META_KEY); } catch {}
  try { if (window.tf) await tf.io.removeModel(TF_MODEL_URL); } catch {}
  try { await fetch('/api/models/plant-care', { method: 'DELETE' }); } catch {}
}
async function exportTrainedModelFile() {
  const ok = await restoreTrainedModel();
  if (!ok || !AI.headModel || !AI.meta) {
    S.trainError = 'No trained model available to save yet.';
    render();
    return;
  }
  const payload = await buildModelPayload();
  const blob = new Blob([JSON.stringify(payload)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'plant-care.json';
  a.rel = 'noopener';
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 4000);
}
async function importTrainedModelFile(file) {
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    if (data.format !== 'plantcare-tfjs-v1' || !data.modelTopology || !data.weightSpecs || !data.weightDataBase64 || !data.meta?.classes) {
      throw new Error('Invalid model file. Choose a plant-care.json file exported by PlantCare AI.');
    }
    await loadModelPayloadIntoTF(data);
    await fetch('/api/models/plant-care', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data)
    }).catch(() => {});
    S.detectMode = 'custom';
    S.trainError = '';
    S.trainMsg = `Loaded model from "${file.name}" (${data.meta.classes.length} classes, ${data.meta.accuracy}% accuracy).`;
  } catch (e) {
    S.trainError = e?.message || 'Could not load model file.';
  }
  render();
}

/* ===== Prediction Service ===== */
const toList = v => Array.isArray(v) ? v : v ? [String(v)] : [];
function findDiseaseGuide(plantName, disease, diseaseId) {
  if (diseaseId) {
    const byId = DISEASES.find(d => d.id === diseaseId);
    if (byId) return byId;
  }
  const diseaseKey = String(disease || '').toLowerCase();
  const plantKey = String(plantName || '').toLowerCase();
  const exact = DISEASES.find(d => d.disease.toLowerCase() === diseaseKey && d.plant.toLowerCase() === plantKey);
  if (exact || (plantKey && plantKey !== 'unknown')) return exact || null;
  return DISEASES.find(d => d.disease.toLowerCase() === diseaseKey) || null;
  }
function buildGuidance(plant, disease, isHealthy, guide) {
  if (guide) return { symptoms: guide.symptoms, treatment: guide.treatment, prevention: guide.prevention, diseaseId: guide.id };
  if (isHealthy) {
    return {
      symptoms: [`Even green ${plant.toLowerCase()} foliage`, 'No visible spots, lesions or powdery coating', 'Healthy leaf structure'],
      treatment: ['No treatment needed', 'Continue regular watering and balanced nutrition'],
      prevention: ['Water at the soil base', 'Inspect leaves weekly', 'Keep spacing open for airflow'],
      diseaseId: null
    };
  }
  return {
    symptoms: [`Visual pattern matches ${disease} on ${plant}`, 'Check both upper and lower leaf surfaces closely'],
    treatment: ['Prune and dispose of heavily affected leaves', 'Inspect neighbouring plants for early spread', 'Consult local agricultural guidance for targeted treatment'],
    prevention: ['Maintain good airflow and spacing between plants', 'Water at the soil base rather than over leaves', 'Rotate crops and clean plant debris after harvest'],
    diseaseId: null
  };
}
function normalize(d, source) {
  let c = Number(d.confidence); if (c <= 1) c *= 100;
  return {
    plantName: d.plant_name,
    disease: d.disease,
    confidence: Math.round(c * 10) / 10,
    isHealthy: d.healthy !== undefined ? Boolean(d.healthy) : /healthy/i.test(d.disease),
    symptoms: toList(d.symptoms),
    treatment: toList(d.treatment),
    prevention: toList(d.prevention),
    scores: Array.isArray(d.scores) ? d.scores : null,
    diseaseId: d.diseaseId || null,
    source
  };
}
async function predictWithPretrainedModel(file) {
  const classifier = await ensurePretrainedClassifier();
  const dataUrl = await resizeImage(file, 224);
  const rawResults = await classifier(dataUrl, { top_k: 5 });
  const ranked = (rawResults || []).map(item => {
    const parsed = parsePlantVillageLabel(item.label);
    return { ...parsed, prob: item.score || 0 };
  });
  if (!ranked.length) throw new Error('Pre-trained model returned no predictions.');
  const top = ranked[0];
  const guide = findDiseaseGuide(top.plant, top.disease, top.diseaseId);
  const info = buildGuidance(top.plant, top.disease, top.healthy, guide);
  return normalize({
    plant_name: top.plant,
    disease: top.disease,
    healthy: top.healthy,
    confidence: top.prob * 100,
    symptoms: info.symptoms,
    treatment: info.treatment,
    prevention: info.prevention,
    diseaseId: info.diseaseId,
    scores: ranked.slice(0, 4).map(r => ({
      label: r.plant + ' · ' + r.disease,
      confidence: Math.round(r.prob * 1000) / 10
    }))
  }, 'pretrained');
}
async function predictWithTrainedModel(file) {
  await ensureMobileNet();
  const restored = await restoreTrainedModel();
  if (!restored || !AI.headModel || !AI.meta) {
    throw new Error('No trained custom model found.');
  }
  const dataUrl = await resizeImage(file, 224);
  const img = await loadImageEl(dataUrl);
  const probs = tf.tidy(() => {
    const emb = AI.baseModel.infer(img, true).flatten().expandDims(0);
    return AI.headModel.predict(emb);
  });
  const values = Array.from(await probs.data());
  probs.dispose();

  const ranked = AI.meta.classes
    .map((cls, idx) => ({ ...cls, prob: values[idx] || 0 }))
    .sort((a, b) => b.prob - a.prob);
  const top = ranked[0];
  const guide = findDiseaseGuide(top.plant, top.disease, top.diseaseId);
  const isHealthy = top.healthy !== undefined ? top.healthy : /healthy/i.test(top.disease);
  const info = buildGuidance(top.plant, top.disease, isHealthy, guide);
  return normalize({
    plant_name: top.plant,
    disease: top.disease,
    healthy: isHealthy,
    confidence: top.prob * 100,
    symptoms: info.symptoms,
    treatment: info.treatment,
    prevention: info.prevention,
    diseaseId: info.diseaseId,
    scores: ranked.slice(0, 4).map(r => ({
      label: r.plant + ' · ' + r.disease,
      confidence: Math.round(r.prob * 1000) / 10
    }))
  }, 'tfjs');
}
async function predictDisease(file) {
  if (S.detectMode === 'pretrained') {
    return await predictWithPretrainedModel(file);
  }
  if (S.detectMode === 'custom') {
    const hasTrained = await restoreTrainedModel();
    if (hasTrained) return await predictWithTrainedModel(file);
  }
  await new Promise(r => setTimeout(r, 900));
  const d = DISEASES[Math.floor(Math.random() * DISEASES.length)];
  return normalize({
    plant_name: d.plant,
    disease: d.disease,
    healthy: d.healthy,
    confidence: 78 + Math.random() * 19,
    symptoms: d.symptoms,
    treatment: d.treatment,
    prevention: d.prevention,
    diseaseId: d.id
  }, 'demo');
}

/* ===== Full-Stack SQLite History Service (/api/history + localStorage fallback) ===== */
const KEY = 'plantcare_history_v1';
const H = {
  items: [],
  async sync() {
    try {
      const res = await fetch('/api/history');
      if (res.ok) {
        const data = await res.json();
        H.items = data.items || [];
        return H.items;
      }
    } catch {}
    try { H.items = JSON.parse(localStorage.getItem(KEY)) || []; } catch { H.items = []; }
    return H.items;
  },
  load() { return H.items; },
  async add(e) {
    try {
      const res = await fetch('/api/history', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(e)
      });
      if (res.ok) {
        const data = await res.json();
        H.items = [data.item, ...H.items];
        return;
      }
    } catch {}
    const i = { id: Date.now() + '-' + Math.random().toString(36).slice(2), date: new Date().toISOString(), ...e };
    H.items = [i, ...H.items];
    try { localStorage.setItem(KEY, JSON.stringify(H.items)); } catch {}
  },
  async remove(id) {
    try { await fetch('/api/history/' + encodeURIComponent(id), { method: 'DELETE' }); } catch {}
    H.items = H.items.filter(i => i.id !== id);
    try { localStorage.setItem(KEY, JSON.stringify(H.items)); } catch {}
  },
  async clear() {
    try { await fetch('/api/history', { method: 'DELETE' }); } catch {}
    H.items = [];
    try { localStorage.setItem(KEY, '[]'); } catch {}
  }
};

/* ===== Helpers ===== */
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const ic = (n, s=18, extra='') => `<i data-lucide="${n}" class="${extra}" style="width:${s}px;height:${s}px"></i>`;
const lis = a => a.map(t => `<li class="flex gap-2"><span class="dot"></span>${esc(t)}</li>`).join('');
function validate(f) {
  if (!f) return 'No file selected.';
  const type = String(f.type || '').toLowerCase();
  const byType = type.startsWith('image/');
  const byExt = IMAGE_EXT_RE.test(String(f.name || ''));
  if (!byType && !byExt) return 'Unsupported file. Upload a photo (JPG, PNG, WebP or HEIC).';
  if (f.size > MAX_UPLOAD_BYTES) return 'That file is too large. Keep it under 25 MB.';
  return null;
}
function thumb(file, max=240) {
  return new Promise(res => {
    const u = URL.createObjectURL(file), img = new Image();
    img.onload = () => { const s = Math.min(1, max/Math.max(img.width,img.height)), c = document.createElement('canvas');
      c.width = Math.round(img.width*s); c.height = Math.round(img.height*s); c.getContext('2d').drawImage(img,0,0,c.width,c.height);
      URL.revokeObjectURL(u); res(c.toDataURL('image/jpeg',.7)); };
    img.onerror = () => { URL.revokeObjectURL(u); res(null); };
    img.src = u;
  });
}

/* ===== State ===== */
function makeDefaultTrainClasses() {
  return [
    { id: 'powdery-mildew', plant: 'Multiple Plants', disease: 'Powdery Mildew', healthy: false, diseaseId: 'powdery-mildew', images: [] },
    { id: 'tomato-healthy', plant: 'Tomato', disease: 'Healthy', healthy: true, diseaseId: 'tomato-healthy', images: [] },
    { id: 'tomato-early-blight', plant: 'Tomato', disease: 'Early Blight', healthy: false, diseaseId: 'tomato-early-blight', images: [] }
  ];
}
const S = {
  file:null, preview:null, status:'idle', error:'', result:null,
  detectMode:'pretrained',
  gq:'', hq:'', hs:'all', hsort:'new', menu:false,
  trainClasses: makeDefaultTrainClasses(),
  trainEpochs: 25,
  trainState: 'idle',
  trainError: '',
  trainMsg: '',
  trainProgress: 0,
  trainLog: '',
  customPlant: '',
  customDisease: '',
  customHealthy: false
};

/* ===== Layout ===== */
const LINKS = [['','Home'],['detect','Detect'],['train','Train Model'],['guide','Treatment Guide'],['history','History'],['about','About']];
const logo = (light) => `<span class="flex items-center gap-2.5"><span class="grid h-9 w-9 place-items-center rounded-xl bg-leaf-600 text-white">${ic('leaf',20)}</span><span class="font-display text-xl font-bold ${light?'text-white':'text-leaf-900'}">PlantCare AI</span></span>`;
function navbar(route) {
  const a = r => r === route ? 'bg-leaf-100 text-leaf-800' : 'text-bark/70 hover:bg-leaf-50 hover:text-leaf-800';
  const items = LINKS.map(([r,l]) => `<a href="#/${r}" class="rounded-full px-4 py-2 text-sm font-semibold transition ${a(r)}">${l}</a>`).join('');
  return `<header class="sticky top-0 z-40 border-b border-leaf-100 bg-cream-50/90 backdrop-blur">
    <div class="wrap flex h-16 items-center justify-between"><a href="#/" aria-label="Home">${logo()}</a>
      <nav class="hidden items-center gap-1 md:flex">${items}</nav>
      <a href="#/detect" class="btn-primary hidden !py-2 text-sm md:inline-flex">${ic('scan-search',16)} Detect Disease</a>
      <button id="menuBtn" class="rounded-full p-2 hover:bg-leaf-50 md:hidden" aria-label="Menu">${ic(S.menu?'x':'menu',24)}</button></div>
    ${S.menu ? `<nav class="wrap flex flex-col gap-1 pb-4 md:hidden">${items}<a href="#/detect" class="btn-primary mt-2">Detect Disease</a></nav>` : ''}</header>`;
}
const footer = () => `<footer class="mt-24 bg-leaf-900 text-leaf-100"><div class="wrap grid gap-10 py-14 md:grid-cols-3">
  <div class="space-y-3">${logo(true)}<p class="max-w-xs text-sm text-leaf-200">Full-stack plant disease detection with Starlette, SQLite, 38-class ONNX AI, and custom browser training.</p></div>
  <div class="flex flex-col gap-2 text-sm"><span class="font-display font-bold text-white">Explore</span>${LINKS.slice(1).map(([r,l])=>`<a class="hover:text-white" href="#/${r}">${l}</a>`).join('')}</div>
  <p class="text-sm text-leaf-200">Guidance here is general information, not a substitute for advice from a local agricultural extension officer or plant pathologist.</p></div>
  <div class="border-t border-white/10 py-5 text-center text-xs text-leaf-300">© ${new Date().getFullYear()} PlantCare AI</div></footer>`;

/* ===== Pages ===== */
const leafSvg = `<svg viewBox="0 0 400 400" class="w-full drop-shadow-xl" role="img" aria-label="Leaf illustration"><defs>
<linearGradient id="a" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#5aab68"/><stop offset="1" stop-color="#1d4a2a"/></linearGradient>
<linearGradient id="b" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="#8cc895"/><stop offset="1" stop-color="#378f4a"/></linearGradient></defs>
<circle cx="200" cy="200" r="180" fill="#dcefdf"/><circle cx="200" cy="200" r="130" fill="#f1f8f2"/>
<g class="animate-sway" style="transform-origin:200px 360px"><path d="M200 350V110" stroke="#215c31" stroke-width="6" stroke-linecap="round"/>
<path d="M200 110C120 120 90 200 130 270 190 260 215 190 200 110Z" fill="url(#a)"/><path d="M200 150C280 150 320 220 280 290 220 285 190 220 200 150Z" fill="url(#b)"/>
<path d="M200 270C150 255 120 230 100 215 120 190 150 190 200 215Z" fill="#8cc895"/>
<path d="M200 340V120M200 230L145 200M200 260L250 225" stroke="#f1f8f2" stroke-opacity=".7" stroke-width="2.5" fill="none" stroke-linecap="round"/>
<circle cx="150" cy="235" r="9" fill="#b9792f" opacity=".85"/><circle cx="258" cy="262" r="6" fill="#b9792f" opacity=".85"/></g>
<path d="M70 110V80h30M330 110V80h-30M70 290v30h30M330 290v30h-30" stroke="#27743a" stroke-width="5" fill="none" stroke-linecap="round"/></svg>`;

function home() {
  const feats = [
    ['scan-search','38-class fruit & veg AI','Pre-trained PlantVillage MobileNetV2 ONNX model detects diseases across Apple, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Squash, Strawberry & Tomato.'],
    ['brain-circuit','Custom browser training','Add extra fruits, vegetables or Powdery Mildew samples in Train Model and persist plant-care.json to the SQLite backend.'],
    ['database','SQLite scan history','All predictions are stored in the server-side SQLite database via /api/history.'],
    ['book-open','Treatment guide','Symptoms, causes, treatment and prevention served from the backend knowledge base.'],
    ['smartphone','Works on any screen','Responsive layout for desktop or mobile leaf scanning.'],
    ['server','Python REST API','Starlette + Uvicorn backend serving static assets, disease data, SQLite history, and saved models.']
  ];
  const steps = [['upload-cloud','Upload a leaf photo','Drag in a fruit or vegetable leaf JPG/PNG on the Detect page.'],['cpu','Classify with AI','Run the 38-class PlantVillage ONNX model or your custom trained model.'],['database','Save to SQLite','Scan history and treatment guidance persist in the database.']];
  const stats = [['38','fruit & veg classes ready'],[DISEASES.length,'disease profiles in guide'],['14','crop species supported'],['SQLite','persistent backend storage']];
  return `<section class="relative overflow-hidden"><div class="absolute -right-32 -top-32 h-[520px] w-[520px] rounded-full bg-leaf-100 blur-3xl"></div>
    <div class="wrap relative grid items-center gap-10 py-16 lg:grid-cols-[1.1fr_.9fr] lg:py-24">
      <div class="animate-rise"><h1 class="text-4xl font-bold leading-[1.05] sm:text-5xl lg:text-6xl">Protect Your Plants with the Power of AI</h1>
        <p class="mt-6 max-w-xl text-lg leading-relaxed text-bark/80">Full-stack fruit and vegetable leaf disease detection powered by a 38-class ONNX AI, custom in-browser training, and a Python + SQLite backend.</p>
        <div class="mt-8 flex flex-wrap gap-3"><a href="#/detect" class="btn-primary">${ic('scan-search')} Detect Disease</a><a href="#/train" class="btn-secondary">${ic('brain-circuit')} Train Custom Class</a><button id="exploreBtn" class="btn-secondary">${ic('arrow-down')} Explore Features</button></div></div>
      <div class="relative mx-auto w-full max-w-md">${leafSvg}<div class="card absolute -left-2 bottom-8 !rounded-2xl !p-4 text-sm sm:-left-8"><p class="text-bark/60">38-Class Fruit & Veg AI</p><p class="font-display text-lg font-bold">Powdery Mildew · Squash</p></div></div></div></section>
  <section class="wrap"><div class="grid grid-cols-2 gap-4 rounded-3xl bg-leaf-800 p-6 text-white sm:p-8 lg:grid-cols-4">${stats.map(([n,l])=>`<div><p class="font-display text-4xl font-bold">${n}</p><p class="mt-1 text-sm text-leaf-200">${l}</p></div>`).join('')}</div></section>
  <section id="features" class="wrap scroll-mt-24 pt-24"><h2 class="max-w-xl text-3xl font-bold sm:text-4xl">Full-stack architecture built for real crops</h2>
    <div class="mt-10 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">${feats.map(([i,t,x])=>`<div class="card card-hover"><span class="mb-4 grid h-12 w-12 place-items-center rounded-2xl bg-leaf-100 text-leaf-700">${ic(i,24)}</span><h3 class="text-xl font-bold">${t}</h3><p class="mt-2 text-bark/75">${x}</p></div>`).join('')}</div></section>
  <section class="wrap pt-24"><div class="rounded-[2rem] bg-cream-100 p-8 sm:p-12"><h2 class="text-3xl font-bold sm:text-4xl">From photo to plan in three steps</h2>
    <ol class="mt-10 grid gap-6 md:grid-cols-3">${steps.map(([i,t,x],n)=>`<li class="flex gap-4"><span class="grid h-12 w-12 shrink-0 place-items-center rounded-full bg-leaf-600 text-white">${ic(i,22)}</span><div><h3 class="text-lg font-bold">${n+1}. ${t}</h3><p class="mt-1 text-bark/75">${x}</p></div></li>`).join('')}</ol>
    <div class="mt-10 flex flex-wrap gap-3"><a href="#/detect" class="btn-primary">Detect Leaf Now</a><a href="#/guide" class="btn-secondary">Browse Treatment Guide</a></div></div></section>`;
}

function resultCard(r, img) {
  const guide = findDiseaseGuide(r.plantName, r.disease, r.diseaseId);
  const block = (i,t,a) => `<div class="rounded-2xl bg-cream-100 p-5"><h4 class="mb-3 flex items-center gap-2 text-base font-bold"><span class="text-leaf-600">${ic(i)}</span>${t}</h4><ul class="space-y-2 text-sm leading-relaxed">${lis(a)}</ul></div>`;
  const banner = r.source === 'demo'
    ? `<div class="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900"><div class="flex items-start gap-3">${ic('flask-conical',20)}<p><b>Demo result.</b> Sample picked at random. Switch to the 38-class AI or your custom model for real predictions.</p></div></div>`
    : r.source === 'pretrained'
      ? `<div class="flex items-start gap-3 rounded-2xl border border-leaf-200 bg-leaf-50 p-4 text-sm text-leaf-900">${ic('cpu',20)}<p><b>38-Class Fruit &amp; Vegetable AI prediction.</b> Classified locally using the pre-trained PlantVillage MobileNetV2 ONNX model.</p></div>`
      : r.source === 'tfjs'
        ? `<div class="flex items-start gap-3 rounded-2xl border border-leaf-200 bg-leaf-50 p-4 text-sm text-leaf-900">${ic('brain-circuit',20)}<p><b>Custom trained model prediction.</b> Classified locally using your trained MobileNet transfer-learning model.</p></div>`
        : '';
  const scoresHtml = r.scores && r.scores.length > 1
    ? `<div class="space-y-1.5 pt-1"><p class="text-xs font-semibold uppercase tracking-wide text-bark/50">Top predictions</p>${r.scores.map(s => `<div class="flex items-center justify-between text-xs"><span>${esc(s.label)}</span><b>${s.confidence}%</b></div>`).join('')}</div>`
    : '';
  return `<section class="card animate-rise space-y-6">${banner}
    <div class="grid gap-6 md:grid-cols-[220px_1fr]"><img src="${img}" alt="Analysed leaf" class="h-56 w-full rounded-2xl object-cover md:h-full"/>
      <div class="space-y-4"><span class="inline-flex items-center gap-2 rounded-full px-4 py-1.5 text-sm font-semibold ${r.isHealthy?'bg-leaf-100 text-leaf-800':'bg-red-50 text-red-700'}">${ic(r.isHealthy?'check-circle-2':'alert-triangle',16)}${r.isHealthy?'Healthy':'Diseased'}</span>
        <div class="grid gap-4 sm:grid-cols-2"><div><p class="text-sm text-bark/60">Plant</p><p class="font-display text-2xl font-bold">${esc(r.plantName)}</p></div><div><p class="text-sm text-bark/60">Predicted condition</p><p class="font-display text-2xl font-bold">${esc(r.disease)}</p></div></div>
        <div><div class="mb-1.5 flex justify-between text-sm"><span class="text-bark/60">Confidence${r.source==='demo'?' (sample value)':''}</span><b>${r.confidence}%</b></div><div class="h-3 overflow-hidden rounded-full bg-leaf-100"><div class="h-full rounded-full bg-leaf-600" style="width:${r.confidence}%"></div></div></div>
        ${scoresHtml}
        ${guide ? `<a href="#/guide?d=${guide.id}" class="inline-flex items-center gap-2 text-sm font-semibold text-leaf-700 hover:underline">${ic('book-open',16)} Read the full guide for ${esc(guide.plant)} · ${esc(guide.disease)}</a>` : ''}</div></div>
    <div class="grid gap-4 lg:grid-cols-3">${block('list-checks','Possible symptoms',r.symptoms)}${block('stethoscope','Recommended treatment',r.treatment)}${block('shield-check','Prevention tips',r.prevention)}</div></section>`;
}

function detect() {
  const err = S.error ? `<div role="alert" class="flex items-start gap-3 rounded-2xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">${ic('alert-circle',20)} ${esc(S.error)}</div>` : '';
  const loading = S.status === 'loading';
  const meta = AI.meta || loadSavedMeta();
  const hasCustom = Boolean(meta && meta.classes && meta.classes.length >= 2);
  if (S.detectMode === 'custom' && !hasCustom) S.detectMode = 'pretrained';

  const modeBtn = (mode, label) => `<button data-detect-mode="${mode}" class="rounded-full px-3.5 py-1.5 text-xs font-semibold transition ${S.detectMode===mode?'bg-leaf-600 text-white':'bg-white text-leaf-800 border border-leaf-200 hover:bg-leaf-50'}">${label}</button>`;
  const modeStatusText = S.detectMode === 'pretrained'
    ? (AI.pretrainedStatus === 'ready'
        ? '38-class Fruit & Vegetable model ready (Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato).'
        : AI.pretrainedStatus === 'loading'
          ? (AI.pretrainedProgress ? `Downloading 38-class fruit & vegetable model (${AI.pretrainedProgress}%)…` : 'Loading 38-class fruit & vegetable model…')
          : 'Pre-trained 38-class Fruit & Vegetable AI active (downloads ~10 MB fp32 ONNX model on first scan and caches in your browser).')
    : S.detectMode === 'custom'
      ? `Custom trained model active (${meta.classes.map(c => esc(c.disease)).join(', ')} · ${meta.accuracy}% training accuracy).`
      : 'Demo mode active (returns random sample predictions).';

  const modeBanner = `<div class="card space-y-3 border-leaf-200 bg-leaf-50/70 !p-4">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <div class="flex flex-wrap items-center gap-2">
        ${modeBtn('pretrained', '38-Class Fruit & Veg AI')}
        ${hasCustom ? modeBtn('custom', 'Custom Trained Model') : ''}
        ${modeBtn('demo', 'Demo Mode')}
      </div>
      <a href="#/train" class="text-xs font-semibold text-leaf-700 hover:underline">${ic('brain-circuit',14)} Train extra classes</a>
    </div>
    <p id="pretrainedProgressText" class="text-xs text-bark/80">${modeStatusText}</p>
  </div>`;

  const body = !S.preview ? `<div id="drop" role="button" tabindex="0" class="flex cursor-pointer flex-col items-center justify-center gap-4 rounded-3xl border-2 border-dashed border-leaf-300 bg-leaf-50 px-6 py-16 text-center transition hover:border-leaf-500 hover:bg-leaf-100/60">
      <span class="grid h-16 w-16 place-items-center rounded-2xl bg-white text-leaf-600 shadow-soft">${ic('upload-cloud',30)}</span>
      <div><p class="font-display text-xl font-bold text-leaf-900">Drop a fruit or vegetable leaf photo here</p><p class="mt-1 text-sm text-bark/70">JPG, PNG, WebP or HEIC, up to 25 MB. One clear leaf works best.</p></div>
      <div class="flex flex-wrap justify-center gap-2"><span class="btn-secondary !py-2 text-sm">${ic('image-plus',16)} Browse files</span><button id="cameraBtn" type="button" class="btn-secondary !py-2 text-sm">${ic('camera',16)} Take photo</button><button id="sampleLeafBtn" type="button" class="btn-secondary !py-2 text-sm">${ic('sparkles',16)} Try sample leaf</button></div></div>
    <input id="file" type="file" accept="${IMAGE_ACCEPT}" class="hidden"/>
    <input id="cameraInput" type="file" accept="image/*" capture="environment" class="hidden" aria-label="Take a photo of a leaf"/>`
  : `<div class="card grid gap-6 md:grid-cols-[320px_1fr] md:items-center"><div class="relative overflow-hidden rounded-2xl"><img src="${S.preview}" alt="Leaf preview" class="h-72 w-full object-cover"/>
      ${loading ? '<div class="absolute inset-0 bg-leaf-900/30"><div class="absolute inset-x-0 h-1 animate-scan bg-white shadow-[0_0_20px_6px_rgba(255,255,255,.8)]"></div></div>' : ''}</div>
      <div class="space-y-4"><div><p class="font-semibold">${esc(S.file.name)}</p><p class="text-sm text-bark/60">${(S.file.size/1024).toFixed(0)} KB</p></div>
        <div class="flex flex-wrap gap-3"><button id="analyze" class="btn-primary" ${loading?'disabled':''}>${loading?`${ic('loader-2',18,'animate-spin')} Analysing…`:`${ic('scan-search')} Analyze Plant`}</button>
        <button id="reset" class="btn-secondary" ${loading?'disabled':''}>${ic('rotate-ccw')} Choose another</button></div>
        ${loading ? '<p class="text-sm text-bark/70">Running AI model and saving scan to SQLite…</p>' : ''}</div></div>`;
  return `<div class="wrap py-12"><h1 class="text-3xl font-bold sm:text-4xl">Detect plant disease</h1>
    <p class="mt-3 max-w-2xl text-bark/75">Upload a clear photo of a fruit or vegetable leaf. Results are saved to the SQLite database.</p>
    <div class="mt-8 space-y-6">${modeBanner}${err}${body}${S.result ? resultCard(S.result, S.preview) + `<a href="#/history" class="btn-secondary">${ic('history')} View plant health history</a>` : ''}</div></div>`;
}

function train() {
  const meta = AI.meta || loadSavedMeta();
  const readyClasses = S.trainClasses.filter(c => c.images.length >= 2);
  const totalImages = S.trainClasses.reduce((n, c) => n + c.images.length, 0);
  const canTrain = S.trainState !== 'training' && readyClasses.length >= 2;
  const availablePresets = DISEASES.filter(d => !S.trainClasses.some(c => c.diseaseId === d.id));
  const baseBadge = AI.baseStatus === 'ready'
    ? `<span class="inline-flex items-center gap-1.5 rounded-full bg-leaf-100 px-3 py-1 text-xs font-semibold text-leaf-800">${ic('check-circle-2',14)} MobileNet ready</span>`
    : AI.baseStatus === 'error'
      ? `<span class="inline-flex items-center gap-1.5 rounded-full bg-red-50 px-3 py-1 text-xs font-semibold text-red-700">${ic('alert-circle',14)} ${esc(AI.baseError)}</span>`
      : `<span class="inline-flex items-center gap-1.5 rounded-full bg-cream-100 px-3 py-1 text-xs font-semibold text-bark/70">${ic('loader-2',14,'animate-spin')} Loading MobileNet…</span>`;

  const classCards = S.trainClasses.map((c, idx) => `
    <div class="card space-y-4 ${c.id==='powdery-mildew'?'ring-2 ring-leaf-400':''}">
      <div class="flex flex-wrap items-start justify-between gap-2">
        <div>
          <div class="flex flex-wrap items-center gap-2">
            <span class="rounded-full px-2.5 py-0.5 text-xs font-semibold ${c.healthy?'bg-leaf-100 text-leaf-800':'bg-red-50 text-red-700'}">${c.healthy?'Healthy':'Diseased'}</span>
            ${c.id==='powdery-mildew' ? '<span class="rounded-full bg-leaf-600 px-2.5 py-0.5 text-xs font-semibold text-white">Powdery Leaf</span>' : ''}
          </div>
          <h3 class="mt-1.5 text-xl font-bold">${esc(c.disease)}</h3>
          <p class="text-sm text-bark/60">${esc(c.plant)}</p>
        </div>
        <div class="flex items-center gap-2">
          <span class="rounded-full bg-cream-100 px-3 py-1 text-xs font-semibold">${c.images.length} photo${c.images.length===1?'':'s'}</span>
          ${S.trainClasses.length > 2 ? `<button data-rm-cls="${idx}" class="rounded-full p-1.5 text-bark/50 hover:bg-red-50 hover:text-red-600" aria-label="Remove class" ${S.trainState==='training'?'disabled':''}>${ic('trash-2',16)}</button>` : ''}
        </div>
      </div>

      <label data-drop-cls="${idx}" class="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-2xl border-2 border-dashed border-leaf-200 bg-leaf-50/60 px-4 py-5 text-center transition hover:border-leaf-500 hover:bg-leaf-100/50">
        <span class="text-leaf-700">${ic('image-plus',22)}</span>
        <span class="text-sm font-semibold text-leaf-900">Drop or browse ${esc(c.disease)} leaf photos</span>
        <span class="text-xs text-bark/60">Select multiple JPG or PNG images (2 minimum, 5+ recommended)</span>
        <input data-file-cls="${idx}" type="file" multiple accept="${IMAGE_ACCEPT}" class="hidden" ${S.trainState==='training'?'disabled':''}/>
      </label>

      ${c.images.length ? `<div class="grid grid-cols-5 gap-2 sm:grid-cols-6">${c.images.map((src, j) => `
        <div class="group relative overflow-hidden rounded-xl border border-leaf-100 bg-cream-50">
          <img src="${src}" alt="${esc(c.disease)} sample ${j+1}" class="h-14 w-full object-cover"/>
          <button data-rm-img="${idx}:${j}" class="absolute right-0.5 top-0.5 hidden rounded-full bg-black/70 p-0.5 text-white group-hover:block" aria-label="Remove image">${ic('x',12)}</button>
        </div>`).join('')}</div>` : '<p class="text-xs text-bark/55">No training images added yet.</p>'}
    </div>`).join('');

  return `<div class="wrap py-12 space-y-8">
    <div class="flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 class="text-3xl font-bold sm:text-4xl">Train Custom Leaf Classes</h1>
        <p class="mt-3 max-w-2xl text-bark/75">The <a href="#/detect" class="font-semibold text-leaf-700 underline">Detect</a> page includes a pre-trained <b>38-class Fruit &amp; Vegetable AI</b>. Use this trainer to add extra crops or custom Powdery Mildew samples and save <code>plant-care.json</code> to the backend.</p>
      </div>
      <div>${baseBadge}</div>
    </div>

    ${S.trainError ? `<div role="alert" class="flex items-start gap-3 rounded-2xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">${ic('alert-circle',20)} ${esc(S.trainError)}</div>` : ''}
    ${S.trainMsg ? `<div class="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-leaf-200 bg-leaf-50 p-4 text-sm text-leaf-900"><div class="flex items-start gap-3">${ic('check-circle-2',20)}<span>${esc(S.trainMsg)}</span></div><a href="#/detect" class="btn-primary !py-2 text-xs">${ic('scan-search',14)} Test on Detect Page</a></div>` : ''}

    <div class="grid gap-6 lg:grid-cols-[1fr_340px]">
      <div class="space-y-6">
        <div class="grid gap-5 md:grid-cols-2">${classCards}</div>

        <div class="card space-y-4">
          <h2 class="text-xl font-bold">Add another fruit or vegetable class</h2>
          <div class="grid gap-4 sm:grid-cols-2">
            ${availablePresets.length ? `<div class="space-y-2"><label class="text-xs font-semibold uppercase tracking-wide text-bark/60">From treatment guide</label>
              <div class="flex gap-2"><select id="presetSelect" class="input !py-2.5 text-sm">${availablePresets.map(d => `<option value="${d.id}">${esc(d.plant)} — ${esc(d.disease)}</option>`).join('')}</select>
              <button id="addPresetBtn" class="btn-secondary shrink-0 !px-4 !py-2.5 text-sm">${ic('plus',16)} Add</button></div></div>` : ''}
            <div class="space-y-2 ${availablePresets.length?'':'sm:col-span-2'}">
              <label class="text-xs font-semibold uppercase tracking-wide text-bark/60">Or create custom fruit / vegetable</label>
              <div class="grid gap-2 sm:grid-cols-[1fr_1fr_auto]">
                <input id="customPlant" class="input !py-2.5 text-sm" placeholder="Plant (e.g. Mango, Cucumber)" value="${esc(S.customPlant)}"/>
                <input id="customDisease" class="input !py-2.5 text-sm" placeholder="Condition (e.g. Powdery Mildew)" value="${esc(S.customDisease)}"/>
                <button id="addCustomBtn" class="btn-secondary !px-4 !py-2.5 text-sm">${ic('plus',16)} Create</button>
              </div>
              <label class="inline-flex items-center gap-2 text-xs text-bark/75"><input id="customHealthy" type="checkbox" class="rounded border-leaf-300" ${S.customHealthy?'checked':''}/> Mark as healthy leaf</label>
            </div>
          </div>
        </div>
      </div>

      <aside class="space-y-5">
        <div class="card space-y-4">
          <h2 class="text-xl font-bold">Training controls</h2>
          <div class="space-y-2 text-sm">
            <div class="flex justify-between"><span class="text-bark/70">Classes ready (2+ photos)</span><b>${readyClasses.length} / ${S.trainClasses.length}</b></div>
            <div class="flex justify-between"><span class="text-bark/70">Total sample photos</span><b>${totalImages}</b></div>
          </div>
          <div class="space-y-1.5">
            <div class="flex justify-between text-sm"><label for="epochRange" class="text-bark/70">Training epochs</label><b id="epochVal">${S.trainEpochs}</b></div>
            <input id="epochRange" type="range" min="10" max="50" step="5" value="${S.trainEpochs}" class="w-full accent-leaf-600" ${S.trainState==='training'?'disabled':''}/>
          </div>
          <button id="trainBtn" class="btn-primary w-full" ${canTrain?'':'disabled'}>
            ${S.trainState==='training' ? `${ic('loader-2',18,'animate-spin')} Training…` : `${ic('play',18)} Train Model`}
          </button>
          ${!canTrain && S.trainState!=='training' ? '<p class="text-xs text-bark/65">Upload at least 2 leaf photos into 2 or more classes (e.g. Powdery Mildew and Healthy) to enable training.</p>' : ''}

          <div id="trainProgressWrap" class="${S.trainState==='training' || S.trainLog ? '' : 'hidden'} space-y-2 pt-1">
            <div class="h-2.5 overflow-hidden rounded-full bg-leaf-100"><div id="trainProgressBar" class="h-full rounded-full bg-leaf-600 transition-all" style="width:${S.trainProgress}%"></div></div>
            <p id="trainLog" class="text-xs text-bark/75">${esc(S.trainLog)}</p>
          </div>
        </div>

        <div class="card space-y-3 bg-cream-100">
          <h3 class="flex items-center gap-2 text-base font-bold">${ic('database',18)} Saved Custom Model</h3>
          ${meta ? `<div class="space-y-1.5 text-sm text-bark/80">
              <p><b>Trained:</b> ${new Date(meta.trainedAt).toLocaleString()}</p>
              <p><b>Samples:</b> ${meta.sampleCount} · <b>Accuracy:</b> ${meta.accuracy}%</p>
              <p><b>Classes:</b> ${meta.classes.map(c => esc(c.disease)).join(', ')}</p>
            </div>
            <div class="flex flex-wrap gap-2 pt-1">
              <a href="#/detect" class="btn-primary !py-2 text-xs">${ic('scan-search',14)} Detect Leaf</a>
              <button id="exportModelBtn" class="btn-secondary !py-2 text-xs">${ic('download',14)} Download plant-care.json</button>
              <button id="resetModelBtn" class="btn-secondary !py-2 text-xs text-red-700">${ic('trash-2',14)} Clear</button>
            </div>`
          : `<p class="text-sm text-bark/70">No custom model saved yet. Train above or load a saved <code>plant-care.json</code> file.</p>`}
          <label class="btn-secondary w-full cursor-pointer !py-2 text-xs">${ic('upload',14)} Load plant-care.json<input id="importModelInput" type="file" accept=".json,application/json" class="hidden"/></label>
        </div>
      </aside>
    </div>
  </div>`;
}

function guideList() {
  return DISEASES.filter(d => (d.plant+' '+d.disease).toLowerCase().includes(S.gq.toLowerCase())).map(d =>
    `<li><a href="#/guide?d=${d.id}" class="flex items-center gap-3 rounded-2xl border px-4 py-3 transition ${d.id===S.sel.id?'border-leaf-500 bg-leaf-100':'border-leaf-100 bg-white hover:border-leaf-300'}"><span class="text-leaf-600">${ic('leaf')}</span><span><b>${esc(d.disease)}</b><span class="block text-sm text-bark/60">${esc(d.plant)}</span></span></a></li>`).join('')
    || '<li class="rounded-2xl bg-cream-100 p-4 text-sm">No match. Try a fruit or vegetable like “apple”, “squash”, “powdery” or “tomato”.</li>';
}
function guide(q) {
  S.sel = DISEASES.find(d => d.id === q.get('d')) || DISEASES[0];
  const d = S.sel, sec = [['symptoms','Symptoms','list-checks'],['causes','Possible causes','help-circle'],['treatment','Treatment','stethoscope'],['prevention','Prevention','shield-check']];
  return `<div class="wrap py-12"><h1 class="text-3xl font-bold sm:text-4xl">Fruit &amp; vegetable treatment guide</h1><p class="mt-3 max-w-2xl text-bark/75">Pick a disease to see how to recognise it, what causes it, and what to do.</p>
    <div class="mt-8 grid gap-8 lg:grid-cols-[320px_1fr]"><aside class="space-y-4"><div class="relative"><span class="absolute left-4 top-1/2 -translate-y-1/2 text-bark/40">${ic('search')}</span>
      <input id="gq" class="input pl-11" placeholder="Search plant or disease" value="${esc(S.gq)}" aria-label="Search diseases"/></div><ul id="glist" class="max-h-[600px] space-y-2 overflow-y-auto pr-1">${guideList()}</ul></aside>
      <article class="animate-rise space-y-5"><div class="card"><p class="text-sm text-bark/60">${esc(d.plant)}</p><h2 class="text-3xl font-bold">${esc(d.disease)}</h2><p class="mt-2 text-bark/80">${esc(d.summary)}</p></div>
      <div class="grid gap-5 sm:grid-cols-2">${sec.map(([k,t,i])=>`<div class="card card-hover"><h3 class="mb-3 flex items-center gap-2 text-lg font-bold"><span class="text-leaf-600">${ic(i,20)}</span>${t}</h3><ul class="space-y-2 text-sm leading-relaxed">${lis(d[k])}</ul></div>`).join('')}</div>
      <p class="text-sm text-bark/60">Always follow product labels and local regulations when using any chemical treatment.</p></article></div></div>`;
}

function histCards() {
  const all = H.load();
  let l = all.filter(i => (i.plantName+' '+i.disease).toLowerCase().includes(S.hq.toLowerCase()) && (S.hs==='all' || (S.hs==='healthy')===i.isHealthy));
  l.sort((a,b) => (S.hsort==='new'?1:-1) * (new Date(b.date)-new Date(a.date)));
  if (!all.length) return `<div class="card mt-8 flex flex-col items-center gap-4 py-16 text-center"><span class="text-leaf-400">${ic('image-off',40)}</span><p class="text-lg font-semibold">No scans yet</p><p class="text-bark/70">Analyse a leaf and it will be saved in the SQLite database.</p><a href="#/detect" class="btn-primary">${ic('scan-search')} Detect Disease</a></div>`;
  if (!l.length) return '<p class="card mt-8 text-center">Nothing matches those filters.</p>';
  return `<ul class="mt-8 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">${l.map(i => `<li class="card card-hover overflow-hidden !p-0">
    ${i.image ? `<img src="${i.image}" alt="${esc(i.plantName)} leaf" class="h-44 w-full object-cover"/>` : `<div class="grid h-44 place-items-center bg-leaf-50 text-leaf-300">${ic('image-off',28)}</div>`}
    <div class="space-y-2 p-5"><div class="flex items-start justify-between gap-2"><div><p class="text-sm text-bark/60">${esc(i.plantName)}</p><h3 class="text-xl font-bold">${esc(i.disease)}</h3></div>
      <span class="rounded-full px-3 py-1 text-xs font-semibold ${i.isHealthy?'bg-leaf-100 text-leaf-800':'bg-red-50 text-red-700'}">${i.isHealthy?'Healthy':'Diseased'}</span></div>
      <p class="text-sm">Confidence: <b>${i.confidence}%</b></p>
      ${i.source==='demo' ? `<p class="flex items-center gap-1.5 text-xs text-amber-800">${ic('flask-conical',14)} Demo result</p>` : ''}
      ${i.source==='pretrained' ? `<p class="flex items-center gap-1.5 text-xs text-leaf-700">${ic('cpu',14)} 38-Class Fruit &amp; Veg AI</p>` : ''}
      ${i.source==='tfjs' ? `<p class="flex items-center gap-1.5 text-xs text-leaf-700">${ic('brain-circuit',14)} Custom trained model</p>` : ''}
      <div class="flex items-center justify-between pt-1 text-sm text-bark/60"><span>${new Date(i.date).toLocaleDateString(undefined,{day:'numeric',month:'short',year:'numeric'})}</span>
      <button data-del="${esc(i.id)}" class="rounded-full p-2 text-red-600 hover:bg-red-50" aria-label="Delete scan">${ic('trash-2',16)}</button></div></div></li>`).join('')}</ul>`;
}
function history() {
  const n = H.load().length;
  return `<div class="wrap py-12"><div class="flex flex-wrap items-end justify-between gap-4"><div><h1 class="text-3xl font-bold sm:text-4xl">Plant health history</h1>
    <p class="mt-3 text-bark/75">Persisted in SQLite database (<code>data/plantcare.db</code>). ${n} saved scan${n===1?'':'s'}.</p></div>
    ${n ? `<button id="clearAll" class="btn-secondary !py-2 text-sm">${ic('trash-2',16)} Clear history</button>` : ''}</div>
    ${n ? `<div class="mt-8 grid gap-3 sm:grid-cols-[1fr_180px_180px]"><div class="relative"><span class="absolute left-4 top-1/2 -translate-y-1/2 text-bark/40">${ic('search')}</span>
      <input id="hq" class="input pl-11" placeholder="Search by plant or disease" value="${esc(S.hq)}" aria-label="Search history"/></div>
      <select id="hs" class="input" aria-label="Filter by status"><option value="all">All statuses</option><option value="healthy" ${S.hs==='healthy'?'selected':''}>Healthy</option><option value="diseased" ${S.hs==='diseased'?'selected':''}>Diseased</option></select>
      <select id="hsort" class="input" aria-label="Sort"><option value="new">Newest first</option><option value="old" ${S.hsort==='old'?'selected':''}>Oldest first</option></select></div>` : ''}
    <div id="hlist">${histCards()}</div></div>`;
}

function about() {
  const stack = [
    ['layout','Frontend','HTML + Tailwind CSS + modular JavaScript SPA (`templates/index.html`, `static/app.js`, `static/styles.css`)'],
    ['server','Backend API','Python Starlette + Uvicorn REST API (`app.py`) serving endpoints `/api/health`, `/api/diseases`, `/api/history`, `/api/models/plant-care`, `/api/predict`'],
    ['database','Database','SQLite persistence (`database.py` -> `data/plantcare.db`) for scan history & custom model payloads'],
    ['cpu','38-Class Fruit & Veg AI','Pre-trained PlantVillage MobileNetV2 fp32 ONNX via Transformers.js'],
    ['brain-circuit','Custom Trainer','TensorFlow.js MobileNet transfer-learning trainer saved to `models/plant-care.json` & IndexedDB']
  ];
  return `<div class="wrap space-y-12 py-12"><header><h1 class="text-3xl font-bold sm:text-4xl">About PlantCare AI (Full Stack)</h1><p class="mt-3 max-w-2xl text-bark/75">Complete full-stack architecture combining a modular frontend, Python Starlette backend, SQLite database, and browser-accelerated AI models.</p></header>
    <section><h2 class="text-2xl font-bold">Architecture Stack</h2><div class="mt-6 grid gap-4 sm:grid-cols-2">${stack.map(([i,t,x])=>`<div class="card flex gap-4 !p-5"><span class="text-leaf-600">${ic(i,24)}</span><div><p class="font-bold">${t}</p><p class="mt-1 text-sm text-bark/75">${x}</p></div></div>`).join('')}</div></section>
    <section class="rounded-[2rem] bg-cream-100 p-8"><h2 class="text-2xl font-bold">REST API Endpoints</h2>
      <pre class="mt-4 overflow-x-auto rounded-2xl bg-leaf-900 p-5 text-sm text-leaf-100">GET    /api/health
GET    /api/diseases
GET    /api/history
POST   /api/history
DELETE /api/history/{id}
GET    /api/models/plant-care
POST   /api/models/plant-care
POST   /api/predict</pre></section></div>`;
}

/* ===== Training Execution ===== */
async function addTrainingFiles(clsIdx, fileList) {
  const cls = S.trainClasses[clsIdx];
  if (!cls || !fileList?.length) return;
  const errs = [];
  for (const f of Array.from(fileList)) {
    const msg = validate(f);
    if (msg) { errs.push(`${f.name}: ${msg}`); continue; }
    try {
      const dataUrl = await resizeImage(f, 224);
      cls.images.push(dataUrl);
    } catch {
      errs.push(`${f.name}: Could not read image.`);
    }
  }
  S.trainError = errs.length ? errs[0] : '';
  S.trainMsg = '';
  render();
}
async function runBrowserTraining() {
  const readyClasses = S.trainClasses.filter(c => c.images.length >= 2);
  if (readyClasses.length < 2) {
    S.trainError = 'Add at least 2 leaf photos to at least 2 classes before training.';
    render();
    return;
  }
  S.trainState = 'training';
  S.trainError = '';
  S.trainMsg = '';
  S.trainProgress = 0;
  S.trainLog = 'Preparing MobileNet feature extractor…';
  render();

  const embeddings = [];
  const labelIndices = [];
  let xs = null, ys = null;

  try {
    await ensureMobileNet();
    const total = readyClasses.reduce((n, c) => n + c.images.length, 0);
    let processed = 0;

    for (let classIdx = 0; classIdx < readyClasses.length; classIdx++) {
      const cls = readyClasses[classIdx];
      for (const src of cls.images) {
        const img = await loadImageEl(src);
        const emb = tf.tidy(() => AI.baseModel.infer(img, true).flatten());
        embeddings.push(emb);
        labelIndices.push(classIdx);
        processed++;
        const logEl = document.getElementById('trainLog');
        if (logEl) logEl.textContent = `Extracting leaf features (${processed}/${total})…`;
        await tf.nextFrame();
      }
    }

    const featureDim = embeddings[0].shape[0];
    xs = tf.stack(embeddings);
    ys = tf.oneHot(tf.tensor1d(labelIndices, 'int32'), readyClasses.length);

    if (AI.headModel) { AI.headModel.dispose(); AI.headModel = null; }
    const head = tf.sequential({
      layers: [
        tf.layers.dense({ inputShape: [featureDim], units: 64, activation: 'relu', kernelInitializer: 'varianceScaling' }),
        tf.layers.dropout({ rate: 0.2 }),
        tf.layers.dense({ units: readyClasses.length, activation: 'softmax', kernelInitializer: 'varianceScaling' })
      ]
    });
    head.compile({
      optimizer: tf.train.adam(0.001),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy']
    });

    let lastAcc = 0;
    const epochs = S.trainEpochs;
    await head.fit(xs, ys, {
      epochs,
      batchSize: Math.min(8, total),
      shuffle: true,
      callbacks: {
        onEpochEnd: (epoch, logs) => {
          lastAcc = logs.acc ?? logs.accuracy ?? lastAcc;
          const pct = Math.round(((epoch + 1) / epochs) * 100);
          S.trainProgress = pct;
          S.trainLog = `Epoch ${epoch + 1}/${epochs} · Loss: ${logs.loss.toFixed(3)} · Accuracy: ${(lastAcc * 100).toFixed(1)}%`;
          const bar = document.getElementById('trainProgressBar');
          const logEl = document.getElementById('trainLog');
          if (bar) bar.style.width = pct + '%';
          if (logEl) logEl.textContent = S.trainLog;
        }
      }
    });

    AI.headModel = head;
    const meta = {
      classes: readyClasses.map(c => ({ id: c.id, plant: c.plant, disease: c.disease, healthy: c.healthy, diseaseId: c.diseaseId || null })),
      trainedAt: new Date().toISOString(),
      accuracy: Math.round(lastAcc * 1000) / 10,
      sampleCount: total
    };
    saveMeta(meta);
    try { await head.save(TF_MODEL_URL); } catch {}
    try {
      const payload = await buildModelPayload();
      await fetch('/api/models/plant-care', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
    } catch {}
    S.detectMode = 'custom';
    S.trainState = 'done';
    S.trainMsg = `Model trained on ${total} leaf photos across ${readyClasses.length} classes (${meta.accuracy}% training accuracy) and saved to backend!`;
  } catch (e) {
    S.trainState = 'idle';
    S.trainError = e?.message || 'Training failed.';
  } finally {
    embeddings.forEach(t => t.dispose());
    if (xs) xs.dispose();
    if (ys) ys.dispose();
  }
  render();
}

/* ===== Router + Events ===== */
function render() {
  const [path, qs] = (location.hash.slice(2) || '').split('?');
  const route = LINKS.some(l => l[0] === path) ? path : '';
  const q = new URLSearchParams(qs || '');
  const page = { '': home, detect, train, guide: () => guide(q), history, about }[route]();
  document.getElementById('app').innerHTML = navbar(route) + `<main class="flex-1">${page}</main>` + footer();
  bind(route); if (window.lucide) lucide.createIcons();
}
function refreshIcons() { if (window.lucide) lucide.createIcons(); }
function setFile(f) {
  const msg = validate(f);
  if (S.preview) URL.revokeObjectURL(S.preview);
  S.result = null; S.status = 'idle';
  if (msg) { S.error = msg; S.file = null; S.preview = null; } else { S.error = ''; S.file = f; S.preview = URL.createObjectURL(f); }
  render();
}
function bind(route) {
  const $ = id => document.getElementById(id);
  $('menuBtn')?.addEventListener('click', () => { S.menu = !S.menu; render(); });
  document.querySelectorAll('nav a').forEach(a => a.addEventListener('click', () => { S.menu = false; }));
  $('exploreBtn')?.addEventListener('click', () => $('features').scrollIntoView({behavior:'smooth'}));

  if (route === 'detect') {
    document.querySelectorAll('[data-detect-mode]').forEach(btn => {
      btn.addEventListener('click', () => { S.detectMode = btn.dataset.detectMode; S.result = null; S.error = ''; render(); });
    });
    const drop = $('drop'), inp = $('file');
    if (drop) {
      drop.addEventListener('click', e => { if (e.target.closest('#sampleLeafBtn, #cameraBtn')) return; inp.click(); });
      drop.addEventListener('keydown', e => { if (e.target !== drop) return; if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); inp.click(); } });
      drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('bg-leaf-100','border-leaf-500'); });
      drop.addEventListener('dragleave', () => drop.classList.remove('bg-leaf-100','border-leaf-500'));
      drop.addEventListener('drop', e => { e.preventDefault(); const f = e.dataTransfer && e.dataTransfer.files[0]; if (f) setFile(f); });
      inp.addEventListener('change', () => inp.files[0] && setFile(inp.files[0]));
    }
    const cam = $('cameraInput');
    $('cameraBtn')?.addEventListener('click', e => { e.stopPropagation(); cam && cam.click(); });
    cam?.addEventListener('change', () => cam.files[0] && setFile(cam.files[0]));
    $('sampleLeafBtn')?.addEventListener('click', e => {
      e.stopPropagation();
      const c = document.createElement('canvas'); c.width = 224; c.height = 224;
      const ctx = c.getContext('2d');
      ctx.fillStyle = '#e8efe6'; ctx.fillRect(0, 0, 224, 224);
      ctx.fillStyle = '#3b8744'; ctx.beginPath(); ctx.ellipse(112, 112, 58, 86, 0.2, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#255a2c'; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(96, 36); ctx.lineTo(128, 188); ctx.stroke();
      ctx.fillStyle = 'rgba(245,245,245,0.85)'; ctx.beginPath(); ctx.arc(105, 95, 16, 0, Math.PI * 2); ctx.arc(132, 130, 11, 0, Math.PI * 2); ctx.fill();
      c.toBlob(blob => { if (blob) setFile(new File([blob], 'sample-powdery-leaf.png', { type: 'image/png' })); }, 'image/png');
    });
    $('reset')?.addEventListener('click', () => { if (S.preview) URL.revokeObjectURL(S.preview); Object.assign(S, {file:null,preview:null,result:null,error:'',status:'idle'}); render(); });
    $('analyze')?.addEventListener('click', async () => {
      S.status = 'loading'; S.error = ''; render();
      try {
        const r = await predictDisease(S.file), image = await thumb(S.file);
        await H.add({image, plantName:r.plantName, disease:r.disease, confidence:r.confidence, isHealthy:r.isHealthy, source:r.source});
        S.result = r; S.status = 'done';
      } catch (e) { S.error = e.message || 'Analysis failed. Try again.'; S.status = 'idle'; }
      render();
    });
  }

  if (route === 'train') {
    if (AI.baseStatus === 'idle') {
      ensureMobileNet().then(() => { if (location.hash.startsWith('#/train')) render(); }).catch(() => { if (location.hash.startsWith('#/train')) render(); });
    }
    if (!AI.headModel && loadSavedMeta()) {
      restoreTrainedModel().then(ok => { if (ok && location.hash.startsWith('#/train')) render(); });
    }
    document.querySelectorAll('[data-file-cls]').forEach(inp => {
      inp.addEventListener('change', () => addTrainingFiles(Number(inp.dataset.fileCls), inp.files));
    });
    document.querySelectorAll('[data-drop-cls]').forEach(zone => {
      const idx = Number(zone.dataset.dropCls);
      zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('bg-leaf-100','border-leaf-500'); });
      zone.addEventListener('dragleave', () => zone.classList.remove('bg-leaf-100','border-leaf-500'));
      zone.addEventListener('drop', e => { e.preventDefault(); addTrainingFiles(idx, e.dataTransfer.files); });
    });
    document.querySelectorAll('[data-rm-img]').forEach(btn => {
      btn.addEventListener('click', () => {
        const [ci, ii] = btn.dataset.rmImg.split(':').map(Number);
        S.trainClasses[ci]?.images.splice(ii, 1);
        render();
      });
    });
    document.querySelectorAll('[data-rm-cls]').forEach(btn => {
      btn.addEventListener('click', () => {
        if (S.trainClasses.length <= 2) return;
        S.trainClasses.splice(Number(btn.dataset.rmCls), 1);
        render();
      });
    });
    $('addPresetBtn')?.addEventListener('click', () => {
      const id = $('presetSelect')?.value;
      const d = DISEASES.find(x => x.id === id);
      if (!d || S.trainClasses.some(c => c.diseaseId === d.id)) return;
      S.trainClasses.push({ id: d.id, plant: d.plant, disease: d.disease, healthy: d.healthy, diseaseId: d.id, images: [] });
      render();
    });
    $('customPlant')?.addEventListener('input', e => { S.customPlant = e.target.value; });
    $('customDisease')?.addEventListener('input', e => { S.customDisease = e.target.value; });
    $('customHealthy')?.addEventListener('change', e => { S.customHealthy = e.target.checked; });
    $('addCustomBtn')?.addEventListener('click', () => {
      const plant = S.customPlant.trim() || 'Custom Plant';
      const disease = S.customDisease.trim();
      if (!disease) { S.trainError = 'Enter a condition or disease name for the new class.'; render(); return; }
      const id = (plant + '-' + disease).toLowerCase().replace(/[^a-z0-9]+/g, '-');
      S.trainClasses.push({ id: id + '-' + Date.now().toString(36), plant, disease, healthy: S.customHealthy, diseaseId: null, images: [] });
      S.customPlant = ''; S.customDisease = ''; S.customHealthy = false; S.trainError = '';
      render();
    });
    $('epochRange')?.addEventListener('input', e => { S.trainEpochs = Number(e.target.value); $('epochVal').textContent = S.trainEpochs; });
    $('trainBtn')?.addEventListener('click', runBrowserTraining);
    $('exportModelBtn')?.addEventListener('click', exportTrainedModelFile);
    $('importModelInput')?.addEventListener('change', e => e.target.files[0] && importTrainedModelFile(e.target.files[0]));
    $('resetModelBtn')?.addEventListener('click', async () => {
      await resetTrainedModel();
      S.trainMsg = ''; S.trainLog = ''; S.trainProgress = 0; S.trainState = 'idle'; S.detectMode = 'pretrained';
      render();
    });
  }

  if (route === 'guide') $('gq').addEventListener('input', e => { S.gq = e.target.value; $('glist').innerHTML = guideList(); refreshIcons(); });
  if (route === 'history') {
    const upd = () => { $('hlist').innerHTML = histCards(); bindDel(); refreshIcons(); };
    const bindDel = () => document.querySelectorAll('[data-del]').forEach(b => b.addEventListener('click', async () => { await H.remove(b.dataset.del); render(); }));
    $('hq')?.addEventListener('input', e => { S.hq = e.target.value; upd(); });
    $('hs')?.addEventListener('change', e => { S.hs = e.target.value; upd(); });
    $('hsort')?.addEventListener('change', e => { S.hsort = e.target.value; upd(); });
    $('clearAll')?.addEventListener('click', async () => { if (confirm('Delete all saved scans?')) { await H.clear(); render(); } });
    bindDel();
  }
}

async function initApp() {
  try {
    const res = await fetch('/api/diseases');
    if (res.ok) {
      const data = await res.json();
      if (Array.isArray(data.diseases) && data.diseases.length) DISEASES = data.diseases;
      if (data.plantVillageMeta) PLANTVILLAGE_META = data.plantVillageMeta;
    }
  } catch {}
  await Promise.all([H.sync(), restoreTrainedModel()]);
  render();
}
window.addEventListener('hashchange', () => { S.menu = false; render(); window.scrollTo(0,0); });
if (document.readyState === 'complete') initApp();
else window.addEventListener('load', initApp);
