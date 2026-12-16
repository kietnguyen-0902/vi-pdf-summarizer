'use strict';

/* ---------- Config ---------- */
const DEFAULT_API_URL = 'https://voltage-alto-bullfrog.ngrok-free.dev';
// Paths from api/server.py (BE repo, commit 0dcdf59)
const API_PATHS = {
  summarizeFile: '/api/v1/summarize',      // multipart/form-data
  summarizeText: '/api/v1/summarize-text', // application/json
};
// ngrok free tunnels answer browser requests with an HTML warning page unless this header is sent.
const TUNNEL_HEADERS = { 'ngrok-skip-browser-warning': 'true' };
const REQUEST_TIMEOUT_MS = 180_000; // >= 120s as required
const FAITH_WARN_THRESHOLD = 0.95;
const MIN_TEXT_LEN = 30; // server: TextSummarizeRequest.text min_length=30
const ALLOWED_EXT = ['.pdf', '.png', '.jpg', '.jpeg', '.webp'];
const STORAGE_KEY = 'vi-sum.apiUrl';

const ROUTE_INFO = {
  vlm_ocr:       { cls: 'r-vlm',     label: 'OCR bằng mô hình thị giác' },
  image_vlm_ocr: { cls: 'r-vlm',     label: 'OCR ảnh chụp' },
  digital_fast:  { cls: 'r-digital', label: 'đọc lớp chữ số' },
  blank_skipped: { cls: 'r-blank',   label: 'trang trắng, bỏ qua' },
  raw_text:      { cls: 'r-text',    label: 'văn bản dán trực tiếp' },
};

/* ---------- DOM ---------- */
const $ = (id) => document.getElementById(id);
const el = {
  apiUrl: $('api-url'),
  tabFile: $('tab-file'), tabText: $('tab-text'), panelFile: $('panel-file'), panelText: $('panel-text'),
  dropzone: $('dropzone'), fileInput: $('file-input'), fileChip: $('file-chip'), fileBadge: $('file-badge'),
  fileName: $('file-name'), fileSize: $('file-size'), fileClear: $('file-clear'),
  textInput: $('text-input'), textCount: $('text-count'),
  optAutocrop: $('opt-autocrop'), swAutocrop: $('sw-autocrop'), swRerank: $('sw-rerank'),
  btnSubmit: $('btn-submit'), btnSubmitLabel: $('btn-submit-label'),
  errorBox: $('error-box'), errorTitle: $('error-title'), errorBody: $('error-body'), errorDetail: $('error-detail'),
  stEmpty: $('state-empty'), stLoading: $('state-loading'), stResult: $('state-result'),
  timer: $('timer'), timerBar: $('timer-bar'), steps: $('steps'), btnCancel: $('btn-cancel'),
  btnCopy: $('btn-copy'), btnCopyLabel: $('btn-copy-label'),
};

const state = { mode: 'file', file: null, busy: false, controller: null, cancelled: false, timerId: null };

/* ---------- Helpers ---------- */
function normalizeUrl(raw) {
  let u = (raw || '').trim();
  if (!u) return '';
  if (!/^https?:\/\//i.test(u)) u = 'https://' + u;
  return u.replace(/\/+$/, '');
}
function fmtBytes(n) {
  if (n < 1024) return n + ' B';
  if (n < 1024 ** 2) return (n / 1024).toLocaleString('vi-VN', { maximumFractionDigits: 1 }) + ' KB';
  return (n / 1024 ** 2).toLocaleString('vi-VN', { maximumFractionDigits: 1 }) + ' MB';
}
function fmtPct(x) {
  return (x * 100).toLocaleString('vi-VN', { maximumFractionDigits: 1 }) + '%';
}
function fmtClock(sec) {
  const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

async function fetchWithTimeout(url, opts, timeoutMs, controller = new AbortController()) {
  const t = setTimeout(() => controller.abort('timeout'), timeoutMs);
  try {
    return await fetch(url, { ...opts, signal: controller.signal });
  } finally {
    clearTimeout(t);
  }
}

/* Turn any failure into { title, body, detail } in Vietnamese. */
async function describeHttpError(res) {
  let detail = '';
  try {
    const data = await res.json();
    if (typeof data.detail === 'string') detail = data.detail;
    else if (Array.isArray(data.detail)) {
      detail = data.detail.map((d) => `${(d.loc || []).filter((x) => x !== 'body').join('.')}: ${d.msg}`).join('\n');
    } else detail = JSON.stringify(data);
  } catch { /* non-JSON body (e.g. Cloudflare error page) */ }

  switch (res.status) {
    case 400: return { title: '400 · Định dạng không hỗ trợ', body: 'Chỉ nhận .pdf, .png, .jpg, .webp (và tệp không được rỗng).', detail };
    case 422: return { title: '422 · Không đọc được nội dung', body: 'Tài liệu trống hoặc không có chữ tiếng Việt đọc được, hoặc dữ liệu gửi lên không hợp lệ (văn bản cần ít nhất 30 ký tự).', detail };
    case 503: return { title: '503 · Mô hình chưa sẵn sàng', body: 'Server đang nạp mô hình. Chờ 1–2 phút rồi thử lại.', detail };
    case 502: case 504: case 524: case 530:
      return { title: `${res.status} · Tunnel không phản hồi`, body: 'Link tunnel (ngrok / trycloudflare) có thể đã hết hạn hoặc Colab đã dừng. Kiểm tra lại URL.', detail };
    default: return { title: `${res.status} · Lỗi từ server`, body: 'Server trả về lỗi không mong đợi.', detail };
  }
}
function describeFetchFailure(err, cancelled) {
  if (cancelled) return { title: 'Đã huỷ yêu cầu', body: 'Bạn đã huỷ. Server có thể vẫn đang chạy xong yêu cầu này trên GPU.', detail: '' };
  if (err && (err.name === 'AbortError' || err === 'timeout')) {
    return { title: 'Hết thời gian chờ', body: `Không nhận phản hồi sau ${REQUEST_TIMEOUT_MS / 1000} giây. Thử tắt use_reranking hoặc dùng tài liệu ngắn hơn.`, detail: '' };
  }
  return { title: 'Không kết nối được tới API', body: 'Kiểm tra URL, Colab còn chạy và link tunnel chưa đổi. Nếu server vừa lỗi khi xử lý, xem log trong Colab.', detail: err && err.message ? err.message : '' };
}

/* ---------- View states ---------- */
function showError({ title, body, detail }) {
  el.errorTitle.textContent = title;
  el.errorBody.textContent = body;
  el.errorDetail.textContent = detail || '';
  el.errorBox.hidden = false;
}
function hideError() { el.errorBox.hidden = true; }
function showView(name) {
  el.stEmpty.hidden = name !== 'empty';
  el.stLoading.hidden = name !== 'loading';
  el.stResult.hidden = name !== 'result';
}

/* ---------- Input: tabs, file, text, switches ---------- */
function setMode(mode) {
  state.mode = mode;
  const isFile = mode === 'file';
  el.tabFile.classList.toggle('active', isFile);
  el.tabText.classList.toggle('active', !isFile);
  el.tabFile.setAttribute('aria-selected', String(isFile));
  el.tabText.setAttribute('aria-selected', String(!isFile));
  el.panelFile.hidden = !isFile;
  el.panelText.hidden = isFile;
  // auto_crop only applies to file uploads
  el.optAutocrop.classList.toggle('disabled', !isFile);
  el.swAutocrop.disabled = !isFile;
  hideError();
}

function setFile(file) {
  if (!file) {
    state.file = null;
    el.fileChip.hidden = true;
    el.fileInput.value = '';
    return;
  }
  const ext = ('.' + file.name.split('.').pop()).toLowerCase();
  if (!ALLOWED_EXT.includes(ext)) {
    showError({ title: 'Định dạng không hỗ trợ', body: `Tệp “${file.name}” không hợp lệ. Chỉ nhận .pdf, .png, .jpg, .webp.`, detail: '' });
    return;
  }
  if (file.size === 0) {
    showError({ title: 'Tệp rỗng', body: `Tệp “${file.name}” không có dữ liệu.`, detail: '' });
    return;
  }
  hideError();
  state.file = file;
  el.fileName.textContent = file.name;
  el.fileSize.textContent = fmtBytes(file.size);
  const isPdf = ext === '.pdf';
  el.fileBadge.textContent = isPdf ? 'PDF' : ext.slice(1).toUpperCase();
  el.fileBadge.classList.toggle('img', !isPdf);
  el.fileChip.hidden = false;
}

function updateTextCount() {
  const n = el.textInput.value.trim().length;
  el.textCount.textContent = `${n.toLocaleString('vi-VN')} ký tự${n > 0 && n < MIN_TEXT_LEN ? ` · cần tối thiểu ${MIN_TEXT_LEN}` : ''}`;
  el.textCount.classList.toggle('bad', n > 0 && n < MIN_TEXT_LEN);
}

function toggleSwitch(sw) {
  if (sw.disabled) return;
  sw.setAttribute('aria-checked', String(sw.getAttribute('aria-checked') !== 'true'));
}
const isOn = (sw) => sw.getAttribute('aria-checked') === 'true';
const selectedStyle = () => document.querySelector('input[name="style"]:checked').value;

/* ---------- Loading timer ---------- */
function startTimer() {
  const t0 = Date.now();
  const items = [...el.steps.children];
  const tick = () => {
    const sec = (Date.now() - t0) / 1000;
    el.timer.textContent = fmtClock(sec);
    el.timerBar.style.width = Math.min(100, (sec * 1000 / REQUEST_TIMEOUT_MS) * 100) + '%';
    // Time-based hints only: the API answers once at the end.
    const active = sec < 3 ? 0 : 1;
    items.forEach((li, i) => {
      li.classList.toggle('done', i < active);
      li.classList.toggle('active', i === active);
    });
  };
  tick();
  state.timerId = setInterval(tick, 250);
}
function stopTimer() { clearInterval(state.timerId); state.timerId = null; }

function setBusy(busy) {
  state.busy = busy;
  el.btnSubmit.disabled = busy;
  el.btnSubmitLabel.textContent = busy ? 'Đang xử lý…' : 'Tóm tắt';
}

/* ---------- Submit ---------- */
async function submit() {
  if (state.busy) return;
  hideError();
  const base = normalizeUrl(el.apiUrl.value);
  if (!base) { showError({ title: 'Chưa có API Server URL', body: 'Dán link ngrok / trycloudflare từ Colab vào ô API Base URL ở header.', detail: '' }); el.apiUrl.focus(); return; }
  el.apiUrl.value = base;
  localStorage.setItem(STORAGE_KEY, base);

  let url, opts;
  const style = selectedStyle();
  const useRerank = isOn(el.swRerank);

  if (state.mode === 'file') {
    if (!state.file) { showError({ title: 'Chưa chọn tệp', body: 'Chọn hoặc kéo thả một tệp PDF / ảnh chụp trang tài liệu.', detail: '' }); return; }
    const fd = new FormData();
    fd.append('file', state.file, state.file.name);
    fd.append('style', style);
    fd.append('auto_crop', String(isOn(el.swAutocrop)));
    fd.append('use_reranking', String(useRerank));
    url = base + API_PATHS.summarizeFile;
    opts = { method: 'POST', headers: { ...TUNNEL_HEADERS }, body: fd };
  } else {
    const text = el.textInput.value.trim();
    if (text.length < MIN_TEXT_LEN) { showError({ title: 'Văn bản quá ngắn', body: `Cần ít nhất ${MIN_TEXT_LEN} ký tự để tóm tắt.`, detail: '' }); el.textInput.focus(); return; }
    url = base + API_PATHS.summarizeText;
    opts = { method: 'POST', headers: { ...TUNNEL_HEADERS, 'Content-Type': 'application/json' }, body: JSON.stringify({ text, style, use_reranking: useRerank }) };
  }

  state.controller = new AbortController();
  state.cancelled = false;
  setBusy(true);
  showView('loading');
  startTimer();

  try {
    const res = await fetchWithTimeout(url, opts, REQUEST_TIMEOUT_MS, state.controller);
    if (!res.ok) {
      showError(await describeHttpError(res));
      showView('empty');
      return;
    }
    const data = await res.json();
    renderResult(data);
    showView('result');
  } catch (err) {
    showError(describeFetchFailure(err, state.cancelled));
    showView('empty');
  } finally {
    stopTimer();
    setBusy(false);
    state.controller = null;
  }
}

/* ---------- Render result ---------- */
function setFlag(cardId, flagEl, noteEl, ok, okNote, badNote) {
  const card = $(cardId);
  card.classList.toggle('ok', ok);
  card.classList.toggle('warn', !ok);
  flagEl.innerHTML = ok
    ? '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.5 2.5L16 9.5"/></svg>Đã kiểm chứng'
    : '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l9.5 17h-19z"/><path d="M12 10v4M12 17v.01"/></svg>Chưa kiểm chứng';
  noteEl.textContent = ok ? okNote : badNote;
}

function fillChips(container, items, cls) {
  container.replaceChildren(...items.map((t) => {
    const s = document.createElement('span');
    s.className = `chip ${cls}`;
    s.textContent = t;
    return s;
  }));
}

function renderResult(d) {
  $('res-summary').textContent = d.summary || '(Không có nội dung tóm tắt)';
  $('res-style').textContent = d.style;

  const faith = Number(d.faithfulness_score) || 0;
  const faithOk = faith >= FAITH_WARN_THRESHOLD;
  const mFaith = $('m-faith');
  mFaith.classList.toggle('ok', faithOk);
  mFaith.classList.toggle('warn', !faithOk);
  $('res-faith').textContent = fmtPct(faith);
  $('res-faith-bar').style.width = Math.max(0, Math.min(100, faith * 100)) + '%';

  const nums = d.unverified_numbers || [];
  const ents = d.unverified_entities || [];
  setFlag('m-num', $('res-num'), $('res-num-note'), !!d.verified_numbers, 'Mọi con số đều có trong nguồn', `${nums.length} số liệu chưa khớp nguồn`);
  setFlag('m-ent', $('res-ent'), $('res-ent-note'), !!d.verified_entities, 'Tên riêng khớp với nguồn', `${ents.length} thực thể chưa khớp nguồn`);

  const copy = Number(d.copy_4gram_ratio) || 0;
  $('res-copy').textContent = fmtPct(copy);
  $('res-copy-bar').style.width = Math.max(0, Math.min(100, copy * 100)) + '%';

  // Warning box: unverified items
  $('warn-box').hidden = !(nums.length || ents.length || !faithOk || !d.verified_numbers || !d.verified_entities);
  $('warn-nums-wrap').hidden = !nums.length;
  $('warn-ents-wrap').hidden = !ents.length;
  fillChips($('warn-nums'), nums, 'w mono');
  fillChips($('warn-ents'), ents, 'w');

  // Run info
  $('res-mode').textContent = d.mode;
  $('res-pages').textContent = d.num_pages;
  $('res-elapsed').textContent = `${Number(d.elapsed_sec).toLocaleString('vi-VN', { maximumFractionDigits: 1 })} giây`;
  $('res-rerank').textContent = d.rerank_candidates_checked;
  $('res-retries').textContent = d.retries_used;

  const routes = d.routes || [];
  $('res-routes').replaceChildren(...routes.map((r, i) => {
    const s = document.createElement('span');
    s.className = `chip ${(ROUTE_INFO[r] || {}).cls || ''}`;
    const b = document.createElement('b');
    b.textContent = routes.length > 1 || r !== 'raw_text' ? `Tr. ${i + 1}` : 'Văn bản';
    s.append(b, ' ' + r);
    return s;
  }));
  const seen = [...new Set(routes)];
  $('res-legend').replaceChildren(...seen.map((r) => {
    const info = ROUTE_INFO[r] || { cls: '', label: '' };
    const s = document.createElement('span');
    const b = document.createElement('b');
    b.className = info.cls;
    b.textContent = r;
    s.append(b, ' ' + info.label);
    return s;
  }));

  el.btnCopyLabel.textContent = 'Copy';
}

/* ---------- Copy ---------- */
async function copySummary() {
  const text = $('res-summary').textContent;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    ta.remove();
  }
  el.btnCopyLabel.textContent = 'Đã copy';
  setTimeout(() => { el.btnCopyLabel.textContent = 'Copy'; }, 1800);
}

/* ---------- Wire up ---------- */
el.tabFile.addEventListener('click', () => setMode('file'));
el.tabText.addEventListener('click', () => setMode('text'));
el.fileInput.addEventListener('change', () => setFile(el.fileInput.files[0]));
el.fileClear.addEventListener('click', () => setFile(null));
['dragenter', 'dragover'].forEach((t) => el.dropzone.addEventListener(t, (e) => { e.preventDefault(); el.dropzone.classList.add('drag'); }));
['dragleave', 'drop'].forEach((t) => el.dropzone.addEventListener(t, (e) => { e.preventDefault(); el.dropzone.classList.remove('drag'); }));
el.dropzone.addEventListener('drop', (e) => { const f = e.dataTransfer.files[0]; if (f) setFile(f); });
el.textInput.addEventListener('input', updateTextCount);
el.swAutocrop.addEventListener('click', () => toggleSwitch(el.swAutocrop));
el.swRerank.addEventListener('click', () => toggleSwitch(el.swRerank));
el.btnSubmit.addEventListener('click', submit);
el.btnCancel.addEventListener('click', () => { if (state.controller) { state.cancelled = true; state.controller.abort('cancel'); } });
el.btnCopy.addEventListener('click', copySummary);

el.apiUrl.value = localStorage.getItem(STORAGE_KEY) || DEFAULT_API_URL;
el.apiUrl.addEventListener('change', () => {
  el.apiUrl.value = normalizeUrl(el.apiUrl.value);
  localStorage.setItem(STORAGE_KEY, el.apiUrl.value);
});
