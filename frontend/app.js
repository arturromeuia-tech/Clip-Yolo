/**
 * Clip-YOLO frontend
 * Handles: upload → frame display + bbox editor → crop → download
 */

'use strict';

// ── State ────────────────────────────────────────────────────────────────────
const state = {
  jobId: null,
  originalBbox: null,   // {x1,y1,x2,y2} in original pixel space
  currentBbox: null,    // same, editable
  frameW: 0,
  frameH: 0,
  frameImg: null,       // HTMLImageElement
};

// ── DOM refs ─────────────────────────────────────────────────────────────────
const phaseUpload = document.getElementById('phase-upload');
const phaseEditor = document.getElementById('phase-editor');
const phaseDone   = document.getElementById('phase-done');

const dropZone        = document.getElementById('drop-zone');
const fileInput       = document.getElementById('file-input');
const uploadProgress  = document.getElementById('upload-progress');
const uploadMsg       = document.getElementById('upload-msg');

const canvasWrapper  = document.getElementById('canvas-wrapper');
const canvas         = document.getElementById('editor-canvas');
const ctx            = canvas.getContext('2d');

const bboxInfo       = document.getElementById('bbox-info');
const confBadge      = document.getElementById('confidence-badge');

const processingArea = document.getElementById('processing-area');
const processMsg     = document.getElementById('process-msg');
const resultArea     = document.getElementById('result-area');
const resultSub      = document.getElementById('result-sub');
const downloadLink   = document.getElementById('download-link');
const trainingStats  = document.getElementById('training-stats');
const trainingProg   = document.getElementById('training-progress');
const trainingMsgEl  = document.getElementById('training-msg');
const trainBtn       = document.getElementById('train-btn');
const datasetBadge   = document.getElementById('dataset-badge');
const badgeCount     = document.getElementById('badge-count');

// ── Step management ──────────────────────────────────────────────────────────
function setStep(n) {
  [1, 2, 3].forEach(i => {
    const el = document.getElementById(`step-${i}`);
    el.classList.remove('active', 'done');
    if (i < n)  el.classList.add('done');
    if (i === n) el.classList.add('active');
  });
  phaseUpload.classList.toggle('active', n === 1);
  phaseUpload.classList.toggle('hidden', n !== 1);
  phaseEditor.classList.toggle('active', n === 2);
  phaseEditor.classList.toggle('hidden', n !== 2);
  phaseDone.classList.toggle('active',   n === 3);
  phaseDone.classList.toggle('hidden',   n !== 3);
}

// ── Upload handling ──────────────────────────────────────────────────────────
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});
fileInput.addEventListener('change', () => { if (fileInput.files[0]) handleFile(fileInput.files[0]); });

async function handleFile(file) {
  uploadProgress.classList.remove('hidden');
  dropZone.classList.add('hidden');
  uploadMsg.textContent = 'Subiendo vídeo…';

  const form = new FormData();
  form.append('file', file);

  let data;
  try {
    const res = await fetch('/upload', { method: 'POST', body: form });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Error en el servidor');
    }
    data = await res.json();
  } catch (err) {
    alert(`Error al subir: ${err.message}`);
    uploadProgress.classList.add('hidden');
    dropZone.classList.remove('hidden');
    return;
  }

  state.jobId       = data.job_id;
  state.frameW      = data.frame_width;
  state.frameH      = data.frame_height;
  state.originalBbox = { ...data.bbox };
  state.currentBbox  = { ...data.bbox };

  // Load frame
  const img = new Image();
  img.onload = () => {
    state.frameImg = img;
    initEditor(data.bbox, data.bbox.confidence, data.bbox.source);
    setStep(2);
  };
  img.src = `data:image/png;base64,${data.frame_base64}`;
}

// ── Canvas editor ────────────────────────────────────────────────────────────
let handles = [];   // {id, el, role}
let dragTarget = null;
let dragStartMouse = null;
let dragStartBbox = null;

function initEditor(bbox, confidence, source) {
  // Set canvas size to native frame resolution
  canvas.width  = state.frameW;
  canvas.height = state.frameH;

  // Clear old handles
  handles.forEach(h => h.el.remove());
  handles = [];

  drawFrame();
  drawBbox();
  buildHandles();
  updateInfo();

  const pct = confidence != null ? `${Math.round(confidence * 100)}% (${source})` : '—';
  confBadge.textContent = pct;
}

function drawFrame() {
  if (!state.frameImg) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(state.frameImg, 0, 0, canvas.width, canvas.height);
}

function drawBbox() {
  const b = state.currentBbox;
  if (!b) return;

  // Darken outside
  ctx.save();
  ctx.fillStyle = 'rgba(0,0,0,0.55)';
  const {x1, y1, x2, y2} = b;
  ctx.beginPath();
  ctx.rect(0, 0, canvas.width, canvas.height);
  ctx.rect(x1, y1, x2-x1, y2-y1);
  ctx.fill('evenodd');

  // Border
  ctx.strokeStyle = '#4f8ef7';
  ctx.lineWidth = Math.max(2, canvas.width * 0.003);
  ctx.shadowColor = '#4f8ef7';
  ctx.shadowBlur = 10;
  ctx.strokeRect(x1, y1, x2-x1, y2-y1);
  ctx.restore();
}

function redraw() {
  drawFrame();
  drawBbox();
  updateHandlePositions();
  updateInfo();
}

function updateInfo() {
  const b = state.currentBbox;
  if (!b) return;
  bboxInfo.textContent =
    `x:${b.x1} y:${b.y1}  w:${b.x2-b.x1} h:${b.y2-b.y1}`;
}

// Build 8 handles: 4 corners + 4 edge midpoints
function buildHandles() {
  const roles = [
    'tl', 'tr', 'bl', 'br',       // corners
    'top', 'bottom', 'left', 'right', // edges
  ];
  roles.forEach(role => {
    const el = document.createElement('div');
    el.className = role.length === 2 ? 'handle' : 'edge-handle ' + role;
    el.dataset.role = role;
    canvasWrapper.appendChild(el);
    handles.push({ role, el });

    // Touch & mouse events
    el.addEventListener('mousedown',  e => startDrag(e, role));
    el.addEventListener('touchstart', e => startDrag(e, role), { passive: false });
  });
  updateHandlePositions();
}

function canvasToWrapper(px, py) {
  // canvas CSS size may differ from canvas pixel size
  const rect = canvas.getBoundingClientRect();
  const scaleX = rect.width  / canvas.width;
  const scaleY = rect.height / canvas.height;
  return { x: px * scaleX, y: py * scaleY };
}

function wrapperToCanvas(cx, cy) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width  / rect.width;
  const scaleY = canvas.height / rect.height;
  return { x: cx * scaleX, y: cy * scaleY };
}

function updateHandlePositions() {
  const b = state.currentBbox;
  if (!b) return;
  const mx = (b.x1 + b.x2) / 2;
  const my = (b.y1 + b.y2) / 2;

  const positions = {
    tl:     canvasToWrapper(b.x1, b.y1),
    tr:     canvasToWrapper(b.x2, b.y1),
    bl:     canvasToWrapper(b.x1, b.y2),
    br:     canvasToWrapper(b.x2, b.y2),
    top:    canvasToWrapper(mx,   b.y1),
    bottom: canvasToWrapper(mx,   b.y2),
    left:   canvasToWrapper(b.x1, my),
    right:  canvasToWrapper(b.x2, my),
  };

  const rect = canvas.getBoundingClientRect();
  const scaleX = rect.width  / canvas.width;
  const scaleY = rect.height / canvas.height;

  handles.forEach(({ role, el }) => {
    const p = positions[role];
    if (role.length === 2) {
      // corner handle: centred on point
      el.style.left = `${p.x}px`;
      el.style.top  = `${p.y}px`;
    } else {
      // edge handle: stretched along the edge
      if (role === 'top' || role === 'bottom') {
        const w = (b.x2 - b.x1) * scaleX;
        el.style.left  = `${canvasToWrapper(b.x1, 0).x}px`;
        el.style.top   = `${p.y}px`;
        el.style.width = `${w}px`;
      } else {
        const h = (b.y2 - b.y1) * scaleY;
        el.style.left   = `${p.x}px`;
        el.style.top    = `${canvasToWrapper(0, b.y1).y}px`;
        el.style.height = `${h}px`;
      }
    }
  });
}

// ── Drag logic ────────────────────────────────────────────────────────────────
function getEventXY(e) {
  if (e.touches) return { x: e.touches[0].clientX, y: e.touches[0].clientY };
  return { x: e.clientX, y: e.clientY };
}

function startDrag(e, role) {
  e.preventDefault();
  dragTarget = role;
  dragStartMouse = getEventXY(e);
  dragStartBbox  = { ...state.currentBbox };

  document.addEventListener('mousemove', onDrag);
  document.addEventListener('touchmove', onDrag, { passive: false });
  document.addEventListener('mouseup',   endDrag);
  document.addEventListener('touchend',  endDrag);
}

function onDrag(e) {
  if (!dragTarget) return;
  e.preventDefault();

  const cur = getEventXY(e);
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width  / rect.width;
  const scaleY = canvas.height / rect.height;

  const dx = (cur.x - dragStartMouse.x) * scaleX;
  const dy = (cur.y - dragStartMouse.y) * scaleY;

  const b = { ...dragStartBbox };
  const MIN = 40;

  switch (dragTarget) {
    case 'tl':     b.x1 = Math.min(b.x2 - MIN, b.x1 + dx); b.y1 = Math.min(b.y2 - MIN, b.y1 + dy); break;
    case 'tr':     b.x2 = Math.max(b.x1 + MIN, b.x2 + dx); b.y1 = Math.min(b.y2 - MIN, b.y1 + dy); break;
    case 'bl':     b.x1 = Math.min(b.x2 - MIN, b.x1 + dx); b.y2 = Math.max(b.y1 + MIN, b.y2 + dy); break;
    case 'br':     b.x2 = Math.max(b.x1 + MIN, b.x2 + dx); b.y2 = Math.max(b.y1 + MIN, b.y2 + dy); break;
    case 'top':    b.y1 = Math.min(b.y2 - MIN, b.y1 + dy); break;
    case 'bottom': b.y2 = Math.max(b.y1 + MIN, b.y2 + dy); break;
    case 'left':   b.x1 = Math.min(b.x2 - MIN, b.x1 + dx); break;
    case 'right':  b.x2 = Math.max(b.x1 + MIN, b.x2 + dx); break;
  }

  // Clamp to frame
  b.x1 = Math.max(0, Math.round(b.x1));
  b.y1 = Math.max(0, Math.round(b.y1));
  b.x2 = Math.min(state.frameW, Math.round(b.x2));
  b.y2 = Math.min(state.frameH, Math.round(b.y2));

  state.currentBbox = b;
  redraw();
}

function endDrag() {
  dragTarget = null;
  document.removeEventListener('mousemove', onDrag);
  document.removeEventListener('touchmove', onDrag);
  document.removeEventListener('mouseup',   endDrag);
  document.removeEventListener('touchend',  endDrag);
}

// ── Reset bbox ───────────────────────────────────────────────────────────────
function resetBbox() {
  state.currentBbox = { ...state.originalBbox };
  redraw();
}

// ── Confirm & process ────────────────────────────────────────────────────────
async function confirmCrop() {
  setStep(3);
  processingArea.classList.remove('hidden');
  resultArea.classList.add('hidden');
  processMsg.textContent = 'Recortando vídeo con FFmpeg…';

  const b = state.currentBbox;
  const form = new FormData();
  form.append('job_id', state.jobId);
  form.append('x1', Math.round(b.x1));
  form.append('y1', Math.round(b.y1));
  form.append('x2', Math.round(b.x2));
  form.append('y2', Math.round(b.y2));

  let data;
  try {
    const res = await fetch('/process', { method: 'POST', body: form });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Error al procesar');
    }
    data = await res.json();
  } catch (err) {
    processMsg.textContent = `Error: ${err.message}`;
    return;
  }

  processingArea.classList.add('hidden');
  resultArea.classList.remove('hidden');

  const w = Math.round(b.x2 - b.x1);
  const h = Math.round(b.y2 - b.y1);
  resultSub.textContent = `Clip recortado: ${w} × ${h} px`;
  downloadLink.href = data.download_url;
  downloadLink.setAttribute('download', `clip_${state.jobId}.mp4`);

  updateTrainingCard(data.dataset_stats);
  refreshDatasetBadge(data.dataset_stats);
}

// ── Training ─────────────────────────────────────────────────────────────────
function updateTrainingCard(stats) {
  if (!stats) return;
  trainingStats.textContent =
    `Dataset: ${stats.train} imágenes entrenamiento, ${stats.val} validación (total ${stats.total}).` +
    (stats.total < 5
      ? ' Necesitas al menos 5 para entrenar.'
      : ' Puedes iniciar el entrenamiento.');
  if (stats.total < 5) {
    trainBtn.disabled = true;
    trainBtn.textContent = `🔒 ${5 - stats.total} vídeos más para entrenar`;
  }
}

async function startTraining() {
  trainBtn.disabled = true;
  trainBtn.textContent = 'Iniciando…';
  trainingProg.classList.remove('hidden');
  trainingMsgEl.textContent = 'Iniciando entrenamiento YOLOv11n…';

  try {
    const res = await fetch('/training/start', { method: 'POST' });
    const data = await res.json();
    trainingMsgEl.textContent = data.message;
    if (data.status === 'started') {
      pollTrainingStatus();
    }
  } catch (err) {
    trainingMsgEl.textContent = `Error: ${err.message}`;
  }
}

async function pollTrainingStatus() {
  const interval = setInterval(async () => {
    try {
      const res = await fetch('/training/status');
      const data = await res.json();
      trainingMsgEl.textContent = data.message;
      if (!data.running) {
        clearInterval(interval);
        trainingProg.classList.add('hidden');
        trainBtn.disabled = false;
        trainBtn.textContent = '🚀 Reentrenar YOLOv11n';
        refreshDatasetBadge(data.dataset_stats);
      }
    } catch {}
  }, 3000);
}

// ── Dataset badge ─────────────────────────────────────────────────────────────
function refreshDatasetBadge(stats) {
  if (!stats) return;
  badgeCount.textContent = stats.total;
  datasetBadge.classList.remove('hidden');
}

// ── Reset app ─────────────────────────────────────────────────────────────────
function resetApp() {
  state.jobId = null;
  state.originalBbox = null;
  state.currentBbox  = null;
  fileInput.value = '';
  uploadProgress.classList.add('hidden');
  dropZone.classList.remove('hidden');
  handles.forEach(h => h.el.remove());
  handles = [];
  setStep(1);
  // Refresh badge
  fetch('/dataset/stats').then(r => r.json()).then(refreshDatasetBadge).catch(() => {});
}

// ── Init ──────────────────────────────────────────────────────────────────────
(async function init() {
  setStep(1);
  try {
    const res = await fetch('/dataset/stats');
    const stats = await res.json();
    refreshDatasetBadge(stats);
  } catch {}

  // Handle window resize: update handle positions
  window.addEventListener('resize', () => {
    if (state.currentBbox) updateHandlePositions();
  });
})();
