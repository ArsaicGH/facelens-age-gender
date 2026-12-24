/* FaceLens front-end — vanilla JS, no dependencies. */
(() => {
  'use strict';

  // -------------------------------------------------------------------------
  // Configuration & constants
  // -------------------------------------------------------------------------

  // Same-origin by default. A static deployment can point at a separate API
  // origin through window.FACELENS_API_BASE (see assets/js/config.js).
  const API_BASE = String(window.FACELENS_API_BASE || '').replace(/\/+$/, '');
  const apiUrl = (path) => `${API_BASE}${path}`;

  // Optional Streamlit bridge (see assets/js/streamlit-bridge.js). When the
  // page runs as a Streamlit custom component, requests are relayed through
  // postMessage instead of HTTP fetch().
  const BRIDGE = window.FACELENS_BRIDGE || null;
  const IS_STREAMLIT = Boolean(BRIDGE && BRIDGE.mode === 'streamlit');

  const MAX_INPUT_BYTES = 12 * 1024 * 1024;
  const MAX_SIDE = 1600;
  const JPEG_QUALITY = 0.92;
  const REQUEST_TIMEOUT_MS = 250000;
  const MIN_LOADING_MS = 620;
  const ALLOWED_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
  const ALLOWED_EXT = /\.(jpe?g|png|webp)$/i;
  const MODEL_ERROR_CODES = new Set([
    'model_access_denied',
    'model_download_failed',
    'model_unavailable',
    'model_load_failed',
    'model_timeout',
    'detector_missing',
  ]);
  const REDUCED_MOTION =
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const numberFmt = new Intl.NumberFormat('vi-VN', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });

  const LOADING_STAGES = {
    0: {
      title: 'Mô hình AI đang khởi động…',
      sub: 'Lần chạy đầu tiên cần tải và nạp FaceAge ClientScan (khoảng 1,2 GB). Quá trình này chỉ diễn ra một lần.',
    },
    1: {
      title: 'Đang tìm khuôn mặt…',
      sub: 'YuNet đang quét ảnh để định vị từng khuôn mặt.',
    },
    2: {
      title: 'Đang ước lượng tuổi & giới tính…',
      sub: 'FaceAge ClientScan đang phân tích các khuôn mặt đã tìm thấy.',
    },
    3: {
      title: 'Đang vẽ khung & tổng hợp…',
      sub: 'Các khuôn mặt được đánh số và gắn nhãn kết quả.',
    },
  };

  const ICON_NOFACE =
    '<svg viewBox="0 0 40 40" aria-hidden="true"><path d="M8 14V8h6M26 8h6v6M32 26v6h-6M14 32H8v-6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><circle cx="20" cy="20" r="7.5" fill="none" stroke="currentColor" stroke-width="2"/><path d="m15.2 24.8 9.6-9.6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>';
  const ICON_ERROR =
    '<svg viewBox="0 0 40 40" aria-hidden="true"><path d="M20 6.5 34 31H6L20 6.5Z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><path d="M20 15.5v8" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/><circle cx="20" cy="27" r="1.5" fill="currentColor"/></svg>';

  class ApiError extends Error {
    constructor(message, code, status) {
      super(message);
      this.name = 'ApiError';
      this.code = code || 'http_error';
      this.status = status || 0;
    }
  }

  // -------------------------------------------------------------------------
  // DOM references
  // -------------------------------------------------------------------------

  const $ = (selector, root) => (root || document).querySelector(selector);
  const $$ = (selector, root) => Array.from((root || document).querySelectorAll(selector));

  const el = {
    modelStatus: $('#modelStatus'),
    modelStatusText: $('#modelStatusText'),
    fileInput: $('#fileInput'),
    dropzone: $('#dropzone'),
    dropEmpty: $('#dropEmpty'),
    dropPreview: $('#dropPreview'),
    previewImage: $('#previewImage'),
    fileName: $('#fileName'),
    clearImageBtn: $('#clearImageBtn'),
    previewToolbar: $('#previewToolbar'),
    analyzeAgainBtn: $('#analyzeAgainBtn'),
    changeImageBtn: $('#changeImageBtn'),
    webcamChangeBtn: $('#webcamChangeBtn'),
    pickFileBtn: $('#pickFileBtn'),
    webcamOpenBtn: $('#webcamOpenBtn'),
    resultPanel: $('#resultPanel'),
    resultStatus: $('#resultStatus'),
    resultStatusText: $('#resultStatusText'),
    resultBody: $('#resultBody'),
    toast: $('#toast'),
    toastText: $('#toastText'),
    srAnnouncer: $('#srAnnouncer'),
    webcamDialog: $('#webcamDialog'),
    webcamVideo: $('#webcamVideo'),
    webcamMessage: $('#webcamMessage'),
    webcamHint: $('#webcamHint'),
    webcamCaptureBtn: $('#webcamCaptureBtn'),
    webcamCloseBtn: $('#webcamCloseBtn'),
    webcamCancelBtn: $('#webcamCancelBtn'),
  };

  const EMPTY_MARKUP = el.resultBody.innerHTML;
  const SAMPLE_BUTTONS = $$('.sample-card');

  const state = {
    file: null,
    originalName: '',
    previewUrl: null,
    sampleId: null,
    selectionSeq: 0,
    requestId: 0,
    controller: null,
    status: 'empty',
    result: null,
    modelStatus: 'loading',
    health: null,
    healthTimer: 0,
    loadingStartedAt: 0,
    loadingStage: 1,
    stageTimers: [],
    slowTimer: 0,
    elapsedTimer: 0,
    toastTimer: 0,
    toastHideTimer: 0,
    webcamStream: null,
    webcamStarting: false,
    webcamToken: 0,
  };

  // -------------------------------------------------------------------------
  // Small utilities
  // -------------------------------------------------------------------------

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function num(value, fallback) {
    const n = Number(value);
    return Number.isFinite(n) ? n : fallback;
  }

  function pad2(value) {
    return String(value).padStart(2, '0');
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function wait(ms) {
    return new Promise((resolve) => window.setTimeout(resolve, ms));
  }

  function announce(message) {
    if (!el.srAnnouncer) return;
    el.srAnnouncer.textContent = '';
    window.setTimeout(() => {
      el.srAnnouncer.textContent = message;
    }, 40);
  }

  function formatAge(age) {
    if (age < 1) {
      return (Math.round(age * 10) / 10).toLocaleString('vi-VN', { maximumFractionDigits: 1 });
    }
    return String(Math.round(age));
  }

  // -------------------------------------------------------------------------
  // Model health
  // -------------------------------------------------------------------------

  async function refreshHealth() {
    window.clearTimeout(state.healthTimer);
    if (IS_STREAMLIT) {
      applyHealth(BRIDGE.health || { status: 'loading', stage: 'Đang khởi động mô hình AI' });
      return;
    }
    try {
      const response = await fetch(apiUrl('/api/health'), {
        headers: { Accept: 'application/json' },
        cache: 'no-store',
      });
      if (!response.ok) throw new Error('health_failed');
      const data = await response.json();
      applyHealth(data);
      if (data && data.status === 'loading') {
        state.healthTimer = window.setTimeout(refreshHealth, 1500);
      } else if (data && data.status === 'error') {
        state.healthTimer = window.setTimeout(refreshHealth, 15000);
      }
    } catch (error) {
      applyHealth({ status: 'error', stage: 'Không kết nối được máy chủ' });
      state.healthTimer = window.setTimeout(refreshHealth, 8000);
    }
  }

  function applyHealth(data) {
    const status = data && typeof data.status === 'string' ? data.status : 'error';
    state.modelStatus = status;
    state.health = data || null;
    el.modelStatus.dataset.state = status === 'ready' ? 'ready' : status === 'error' ? 'error' : 'loading';
    if (status === 'ready') {
      el.modelStatusText.textContent = 'Sẵn sàng';
      el.modelStatus.title = 'Mô hình AI đã sẵn sàng';
    } else if (status === 'error') {
      el.modelStatusText.textContent = 'Lỗi mô hình';
      el.modelStatus.title =
        (data && data.error && data.error.message) || 'Mô hình AI chưa sẵn sàng';
    } else {
      el.modelStatusText.textContent = 'Đang khởi động';
      el.modelStatus.title = (data && data.stage) || 'Đang khởi động mô hình AI';
    }
  }

  // -------------------------------------------------------------------------
  // File selection and preprocessing
  // -------------------------------------------------------------------------

  function openFileDialog() {
    el.fileInput.value = '';
    el.fileInput.click();
  }

  function validateRawFile(file) {
    if (!file) return 'Không tìm thấy tệp ảnh. Hãy thử lại.';
    const type = String(file.type || '').toLowerCase();
    const typeOk = type ? ALLOWED_TYPES.has(type) : ALLOWED_EXT.test(file.name || '');
    if (!typeOk) return 'Định dạng chưa hỗ trợ. Hãy chọn ảnh JPG, PNG hoặc WEBP.';
    if (file.size === 0) return 'Tệp ảnh trống. Hãy chọn ảnh khác.';
    if (file.size > MAX_INPUT_BYTES) return 'Ảnh vượt quá 12 MB. Hãy chọn ảnh nhỏ hơn.';
    return '';
  }

  function onFileInputChange(event) {
    const file = event.target.files && event.target.files[0];
    el.fileInput.value = '';
    if (file) handleIncomingFile(file);
  }

  async function handleIncomingFile(rawFile) {
    const seq = ++state.selectionSeq;
    const validationError = validateRawFile(rawFile);
    if (validationError) {
      showToast(validationError);
      return;
    }
    let prepared;
    try {
      prepared = await prepareImage(rawFile);
    } catch (error) {
      if (seq !== state.selectionSeq) return;
      showToast('Không đọc được ảnh này. Hãy thử JPG, PNG hoặc WEBP khác.');
      if (!state.file) {
        renderError({
          code: 'decode_error',
          message: 'Không đọc được ảnh này. Hãy thử ảnh JPG, PNG hoặc WEBP khác.',
        });
      }
      return;
    }
    if (seq !== state.selectionSeq) return;
    const displayName = rawFile.name || 'webcam.jpg';
    setImagePreview(prepared, displayName, null);
    analyzeCurrent();
  }

  function prepareImage(file) {
    return new Promise((resolve, reject) => {
      const objectUrl = URL.createObjectURL(file);
      const image = new Image();
      image.onload = () => {
        URL.revokeObjectURL(objectUrl);
        try {
          const sourceWidth = image.naturalWidth || image.width;
          const sourceHeight = image.naturalHeight || image.height;
          if (!sourceWidth || !sourceHeight) {
            reject(new Error('empty_image'));
            return;
          }
          const scale = Math.min(1, MAX_SIDE / Math.max(sourceWidth, sourceHeight));
          const targetWidth = Math.max(1, Math.round(sourceWidth * scale));
          const targetHeight = Math.max(1, Math.round(sourceHeight * scale));
          const canvas = document.createElement('canvas');
          canvas.width = targetWidth;
          canvas.height = targetHeight;
          const context = canvas.getContext('2d');
          if (!context) {
            reject(new Error('canvas_unavailable'));
            return;
          }
          // Fill with paper colour so transparent PNGs never turn black.
          context.fillStyle = '#f3eee4';
          context.fillRect(0, 0, targetWidth, targetHeight);
          context.imageSmoothingEnabled = true;
          context.imageSmoothingQuality = 'high';
          context.drawImage(image, 0, 0, targetWidth, targetHeight);
          canvas.toBlob(
            (blob) => {
              if (!blob) {
                reject(new Error('encode_failed'));
                return;
              }
              const base =
                String(file.name || 'image')
                  .replace(/\.[^.]+$/, '')
                  .replace(/[^\p{L}\p{N}_-]+/gu, '-')
                  .replace(/^-+|-+$/g, '')
                  .slice(0, 40) || 'image';
              const prepared = new File([blob], `${base}.jpg`, {
                type: 'image/jpeg',
                lastModified: Date.now(),
              });
              if (prepared.size > 15 * 1024 * 1024) {
                reject(new Error('encoded_too_large'));
                return;
              }
              resolve(prepared);
            },
            'image/jpeg',
            JPEG_QUALITY
          );
        } catch (error) {
          reject(error);
        }
      };
      image.onerror = () => {
        URL.revokeObjectURL(objectUrl);
        reject(new Error('decode_failed'));
      };
      image.src = objectUrl;
    });
  }

  function setImagePreview(preparedFile, displayName, sampleId) {
    abortActiveRequest();
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.file = preparedFile;
    state.originalName = displayName;
    state.sampleId = sampleId || null;
    state.result = null;
    state.previewUrl = URL.createObjectURL(preparedFile);

    el.previewImage.src = state.previewUrl;
    el.previewImage.alt = `Ảnh đầu vào: ${displayName}`;
    el.fileName.textContent = displayName;
    el.dropEmpty.hidden = true;
    el.dropPreview.hidden = false;
    el.dropzone.classList.add('has-image');
    el.previewToolbar.hidden = false;
    updateSampleButtons();
  }

  async function selectSample(sampleFile) {
    const seq = ++state.selectionSeq;
    try {
      const sampleBase = IS_STREAMLIT ? 'samples' : '/samples';
      const response = await fetch(`${sampleBase}/${encodeURIComponent(sampleFile)}`, {
        cache: 'force-cache',
      });
      if (!response.ok) throw new Error('sample_failed');
      const blob = await response.blob();
      if (seq !== state.selectionSeq) return;
      const file = new File([blob], sampleFile, { type: blob.type || 'image/jpeg' });
      const prepared = await prepareImage(file);
      if (seq !== state.selectionSeq) return;
      setImagePreview(prepared, sampleFile, sampleFile);
      analyzeCurrent();
    } catch (error) {
      if (seq !== state.selectionSeq) return;
      showToast('Không tải được ảnh mẫu. Hãy kiểm tra kết nối rồi thử lại.');
    }
  }

  function updateSampleButtons() {
    SAMPLE_BUTTONS.forEach((button) => {
      const active = Boolean(state.sampleId) && button.dataset.sample === state.sampleId;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function clearImage() {
    state.selectionSeq += 1;
    abortActiveRequest();
    clearLoadingTimers();
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
    state.file = null;
    state.originalName = '';
    state.sampleId = null;
    state.result = null;
    state.status = 'empty';
    el.previewImage.removeAttribute('src');
    el.previewImage.alt = '';
    el.dropEmpty.hidden = false;
    el.dropPreview.hidden = true;
    el.previewToolbar.hidden = true;
    el.dropzone.classList.remove('has-image');
    el.fileInput.value = '';
    updateSampleButtons();
    renderEmpty();
  }

  function abortActiveRequest() {
    state.requestId += 1;
    if (state.controller) {
      try {
        state.controller.abort('superseded');
      } catch (error) {
        /* ignore */
      }
      state.controller = null;
    }
    clearLoadingTimers();
    if (el.analyzeAgainBtn) el.analyzeAgainBtn.disabled = false;
  }

  // -------------------------------------------------------------------------
  // Analysis lifecycle
  // -------------------------------------------------------------------------

  function clearLoadingTimers() {
    state.stageTimers.forEach((timer) => window.clearTimeout(timer));
    state.stageTimers = [];
    window.clearTimeout(state.slowTimer);
    window.clearTimeout(state.elapsedTimer);
    state.slowTimer = 0;
    state.elapsedTimer = 0;
  }

  function setResultStatus(text, tone) {
    el.resultStatus.dataset.tone = tone;
    el.resultStatusText.textContent = text;
  }

  function loadingMarkup(imageUrl) {
    return `
      <div class="result-loading" aria-busy="true">
        <div class="scan-frame">
          <img class="scan-backdrop" src="${imageUrl}" alt="" aria-hidden="true" />
          <img class="scan-image" src="${imageUrl}" alt="Ảnh đang được phân tích" />
          <span class="scan-grid" aria-hidden="true"></span>
          <span class="scan-line" aria-hidden="true"></span>
          <span class="scan-corners" aria-hidden="true"><i></i><i></i><i></i><i></i></span>
          <span class="scan-badge" id="scanBadge">ĐANG QUÉT</span>
        </div>
        <div class="loading-info">
          <div class="loading-main" role="status">
            <span class="loader" aria-hidden="true"></span>
            <div>
              <p class="loading-title" id="loadingTitle"></p>
              <p class="loading-sub" id="loadingSub"></p>
            </div>
          </div>
          <ol class="process-steps" id="processSteps" aria-label="Các bước phân tích">
            <li data-step="1"><span class="step-dot">01</span>Tìm khuôn mặt</li>
            <li data-step="2"><span class="step-dot">02</span>Ước lượng tuổi &amp; giới tính</li>
            <li data-step="3"><span class="step-dot">03</span>Vẽ khung &amp; tổng hợp</li>
          </ol>
          <p class="loading-slow" id="loadingSlow" hidden></p>
        </div>
      </div>`;
  }

  function updateLoadingStage(stage) {
    const copy = LOADING_STAGES[stage];
    if (!copy) return;
    state.loadingStage = stage;
    const title = $('#loadingTitle');
    const sub = $('#loadingSub');
    const badge = $('#scanBadge');
    if (title) title.textContent = copy.title;
    if (sub) sub.textContent = copy.sub;
    const badgeLabels = { 0: 'ĐANG KHỞI ĐỘNG', 1: 'ĐANG QUÉT', 2: 'ĐANG SUY LUẬN', 3: 'ĐANG HOÀN TẤT' };
    if (badge) badge.textContent = badgeLabels[stage] || 'ĐANG QUÉT';
    $$('#processSteps li').forEach((item) => {
      const step = Number(item.dataset.step);
      item.classList.toggle('is-active', step === stage);
      item.classList.toggle('is-done', step < stage);
    });
  }

  function beginLoading(imageUrl) {
    const modelBusy = state.modelStatus !== 'ready';
    const startStage = modelBusy ? 0 : 1;
    state.status = 'loading';
    state.result = null;
    state.loadingStartedAt = performance.now();
    state.loadingStage = startStage;
    el.resultPanel.dataset.state = 'loading';
    setResultStatus('Đang phân tích', 'busy');
    el.resultBody.innerHTML = loadingMarkup(imageUrl);
    updateLoadingStage(startStage);

    if (modelBusy) {
      state.stageTimers.push(window.setTimeout(() => updateLoadingStage(1), 3500));
      state.stageTimers.push(window.setTimeout(() => updateLoadingStage(2), 6000));
    } else {
      state.stageTimers.push(window.setTimeout(() => updateLoadingStage(2), 1100));
      state.stageTimers.push(window.setTimeout(() => updateLoadingStage(3), 2600));
    }

    state.slowTimer = window.setTimeout(() => {
      const slow = $('#loadingSlow');
      if (!slow) return;
      slow.hidden = false;
      slow.innerHTML = modelBusy
        ? '<strong>Lần đầu hơi lâu:</strong> máy chủ đang nạp mô hình FaceAge ClientScan (khoảng 1,2 GB). Quá trình này chỉ diễn ra một lần — FaceLens sẽ tự phân tích khi mô hình sẵn sàng.'
        : '<strong>Lâu hơn bình thường:</strong> ảnh lớn hoặc CPU đang bận có thể khiến việc phân tích mất thêm vài giây. Cứ chờ, đừng đóng tab nhé.';
    }, modelBusy ? 12000 : 18000);

    if (window.matchMedia('(max-width: 1020px)').matches) {
      window.setTimeout(() => {
        if (state.status === 'loading') {
          el.resultPanel.scrollIntoView({ behavior: REDUCED_MOTION ? 'auto' : 'smooth', block: 'start' });
        }
      }, 80);
    }
    announce('Đang phân tích ảnh.');
  }

  async function requestAnalysis(signal) {
    if (IS_STREAMLIT) {
      return BRIDGE.analyze(state.file, signal);
    }
    const form = new FormData();
    form.append('file', state.file, state.file.name || 'image.jpg');
    const response = await fetch(apiUrl('/api/analyze'), {
      method: 'POST',
      body: form,
      signal,
      headers: { Accept: 'application/json' },
      cache: 'no-store',
    });
    let payload = null;
    try {
      payload = await response.json();
    } catch (error) {
      payload = null;
    }
    if (!response.ok) {
      const detail = payload && payload.error ? payload.error : {};
      throw new ApiError(
        detail.message || 'Máy chủ chưa xử lý được ảnh này. Hãy thử lại.',
        detail.code || 'http_error',
        response.status
      );
    }
    return payload;
  }

  async function analyzeCurrent() {
    if (!state.file) return;
    abortActiveRequest();
    const reqId = state.requestId;
    const controller = new AbortController();
    state.controller = controller;
    let timedOut = false;
    const timeout = window.setTimeout(() => {
      timedOut = true;
      try {
        controller.abort('timeout');
      } catch (error) {
        /* ignore */
      }
    }, REQUEST_TIMEOUT_MS);

    beginLoading(state.previewUrl);

    try {
      const payload = await requestAnalysis(controller.signal);
      if (!payload || !Array.isArray(payload.faces)) {
        throw new ApiError('Phản hồi từ máy chủ không hợp lệ. Hãy thử lại.', 'bad_response', 502);
      }
      const elapsed = performance.now() - state.loadingStartedAt;
      if (elapsed < MIN_LOADING_MS) await wait(MIN_LOADING_MS - elapsed);
      if (reqId !== state.requestId) return;
      window.clearTimeout(timeout);
      clearLoadingTimers();
      if (state.controller === controller) state.controller = null;
      state.result = payload;
      if (payload.faces.length === 0) {
        state.status = 'noface';
        renderNoFace(payload);
        announce('Không tìm thấy khuôn mặt nào trong ảnh.');
      } else {
        state.status = 'success';
        renderSuccess(payload);
        announce(
          `Đã phân tích xong ${payload.faces.length} khuôn mặt. ` +
            payload.faces
              .map((face) => `Khuôn mặt ${face.id}: khoảng ${formatAge(face.age)} tuổi, ${face.gender_label}.`)
              .join(' ')
        );
      }
      if (state.modelStatus !== 'ready') refreshHealth();
    } catch (error) {
      window.clearTimeout(timeout);
      if (reqId !== state.requestId) return;
      clearLoadingTimers();
      if (state.controller === controller) state.controller = null;
      state.status = 'error';
      const normalized =
        error && error.facelensApiError
          ? new ApiError(error.message, error.code, error.status)
          : error;
      const described = timedOut
        ? {
            title: 'Phân tích quá lâu',
            text: 'Máy chủ chưa trả kết quả sau hơn 4 phút. Hãy thử lại với ảnh nhỏ hơn, hoặc đợi mô hình khởi động xong rồi phân tích lại.',
            canRetry: true,
          }
        : describeError(normalized);
      renderError(described);
      announce(`${described.title}. ${described.text}`);
    }
  }

  function describeError(error) {
    if (error instanceof ApiError) {
      if (error.code === 'model_timeout') {
        return {
          title: 'Mô hình AI khởi động quá lâu',
          text: 'Máy chủ chưa nạp xong mô hình trong thời gian cho phép. Hãy thử lại sau ít phút; nếu tình trạng kéo dài, máy chủ có thể đang khởi động lại.',
          canRetry: true,
        };
      }
      if (MODEL_ERROR_CODES.has(error.code)) {
        return {
          title: 'Mô hình AI chưa sẵn sàng',
          text: `${error.message} Bạn có thể thử lại sau ít phút.`,
          canRetry: true,
        };
      }
      if (error.code === 'file_too_large' || error.code === 'empty_file' || error.code === 'invalid_image') {
        return { title: 'Ảnh chưa hợp lệ', text: error.message, canRetry: false };
      }
      return {
        title: 'Chưa phân tích được ảnh',
        text: error.message || 'Đã có lỗi xảy ra. Hãy thử lại.',
        canRetry: true,
      };
    }
    return {
      title: 'Không kết nối được máy chủ',
      text: 'FaceLens chưa nhận được phản hồi. Hãy kiểm tra kết nối mạng rồi thử lại.',
      canRetry: true,
    };
  }

  // -------------------------------------------------------------------------
  // Rendering
  // -------------------------------------------------------------------------

  function formatPercent(value) {
    const n = clamp(num(value, 0), 0, 1) * 100;
    return `${n.toLocaleString('vi-VN', { minimumFractionDigits: 1, maximumFractionDigits: 1 })}%`;
  }

  function formatSeconds(ms) {
    const n = Math.max(0, num(ms, 0)) / 1000;
    return n >= 10 ? `${Math.round(n)} giây` : `${n.toLocaleString('vi-VN', { minimumFractionDigits: 1, maximumFractionDigits: 1 })} giây`;
  }

  function safeDataUrl(value) {
    return typeof value === 'string' && /^data:image\/(?:jpeg|png|webp);base64,[A-Za-z0-9+/=]+$/.test(value)
      ? value
      : '';
  }

  function faceCardHtml(face, total) {
    const uncertain = Boolean(face.gender_uncertain);
    const label = escapeHtml(face.gender_label || (face.gender === 'female' ? 'Nữ' : 'Nam'));
    const index = pad2(face.id || 1);
    const conf = clamp(num(face.gender_confidence, 0), 0, 1);
    const det = clamp(num(face.detection_confidence, 0), 0, 1);
    const bbox = Array.isArray(face.bbox) ? face.bbox : [0, 0, 0, 0];
    const width = Math.max(0, Math.round(num(bbox[2], 0)));
    const height = Math.max(0, Math.round(num(bbox[3], 0)));
    const badge = uncertain
      ? `<span class="face-badge is-uncertain">${label} · chưa chắc chắn</span>`
      : `<span class="face-badge">${label} · ${formatPercent(conf)}</span>`;
    const genderNote = uncertain
      ? `<span class="gender-conf gender-conf--warn">${formatPercent(conf)} · tín hiệu yếu</span>`
      : `<span class="gender-conf">${formatPercent(conf)} tin cậy</span>`;
    return `
      <section class="face-card${total === 1 ? ' face-card--solo' : ''}" aria-label="Khuôn mặt ${index}">
        <header class="face-card-top">
          <span class="face-index">KHUÔN MẶT ${index}</span>
          ${badge}
        </header>
        <div class="face-metrics">
          <div class="metric metric-age">
            <span class="metric-label">TUỔI ƯỚC LƯỢNG</span>
            <p class="age-value"><span class="approx" aria-hidden="true">≈</span><span class="age-number">${formatAge(num(face.age, 0))}</span><span class="age-unit">tuổi</span></p>
          </div>
          <div class="metric metric-gender">
            <span class="metric-label">GIỚI TÍNH DỰ ĐOÁN</span>
            <p class="gender-line"><span class="gender-word">${label}</span>${genderNote}</p>
            <div class="conf-bar" aria-hidden="true"><span class="conf-fill${uncertain ? ' is-warn' : ''}" data-conf="${Math.round(conf * 1000) / 10}"></span></div>
          </div>
        </div>
        <footer class="face-card-foot">
          <span>Khung #${index} · ${width}×${height} px</span>
          <span>Độ tin cậy khuôn mặt ${formatPercent(det)}</span>
        </footer>
      </section>`;
  }

  function renderSuccess(data) {
    const faces = data.faces || [];
    const annotated = safeDataUrl(data.annotated_image);
    const imageUrl = annotated || state.previewUrl;
    const totalMs = data.timing_ms ? num(data.timing_ms.request, num(data.timing_ms.total, 0)) : 0;
    const cards = faces.map((face) => faceCardHtml(face, faces.length)).join('');
    const figure = annotated
      ? `<figure class="result-figure">
           <img class="figure-backdrop" src="${annotated}" alt="" aria-hidden="true" />
           <img class="annotated-image" src="${annotated}" alt="Ảnh đã gắn khung và nhãn cho ${faces.length} khuôn mặt" />
         </figure>`
      : `<figure class="result-figure">
           <img class="annotated-image" src="${escapeHtml(imageUrl)}" alt="Ảnh đầu vào" />
         </figure>`;
    const download = annotated
      ? `<a class="btn btn-mint" href="${annotated}" download="facelens-annotated.jpg">
           <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 3.8v9.4M6.4 9.8 10 13.4l3.6-3.6M4.5 16.2h11" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" /></svg>
           Tải ảnh đã gắn nhãn
         </a>`
      : '<span></span>';
    el.resultPanel.dataset.state = 'success';
    setResultStatus(faces.length === 1 ? '1 khuôn mặt' : `${faces.length} khuôn mặt`, 'ok');
    el.resultBody.innerHTML = `
      <div class="result-success">
        ${figure}
        <div class="face-results" data-count="${faces.length}">${cards}</div>
        <div class="result-actions">
          ${download}
          <span class="timing-note">${faces.length} khuôn mặt · ${formatSeconds(totalMs)}</span>
        </div>
      </div>`;
    window.requestAnimationFrame(() => {
      $$('.conf-fill', el.resultBody).forEach((bar) => {
        const value = clamp(num(bar.dataset.conf, 0), 0, 100);
        bar.style.width = `${value}%`;
      });
    });
  }

  function messageActionsHtml(canRetry) {
    return `
      <div class="message-actions">
        ${canRetry ? '<button type="button" class="btn btn-primary" data-action="retry">Thử lại</button>' : ''}
        <button type="button" class="btn btn-outline-light" data-action="change-image">Chọn ảnh khác</button>
      </div>`;
  }

  function renderNoFace() {
    el.resultPanel.dataset.state = 'noface';
    setResultStatus('Không có khuôn mặt', 'warn');
    el.resultBody.innerHTML = `
      <div class="result-message" data-kind="info">
        <span class="message-icon" aria-hidden="true">${ICON_NOFACE}</span>
        <p class="message-kicker">Không phát hiện khuôn mặt</p>
        <h4 class="message-title">Không tìm thấy khuôn mặt nào</h4>
        <p class="message-text">FaceLens đã quét ảnh nhưng không thấy khuôn mặt đủ rõ. App dừng tại đây và <strong>không đoán tuổi hay giới tính trên toàn ảnh</strong>.</p>
        <ul class="tip-list">
          <li>Dùng ảnh chân dung hoặc ảnh nhóm, mặt hướng về camera.</li>
          <li>Chọn ảnh đủ sáng, không bị che khuất hoặc quá nghiêng.</li>
          <li>Khuôn mặt nên chiếm ít nhất khoảng 10% chiều rộng ảnh.</li>
        </ul>
        ${messageActionsHtml(true)}
        <p class="message-hint">Bạn có thể thử ảnh mẫu “Chân dung” hoặc “Nhóm bạn” ở khung bên cạnh.</p>
      </div>`;
  }

  function renderError(info) {
    el.resultPanel.dataset.state = 'error';
    setResultStatus('Chưa có kết quả', 'error');
    el.resultBody.innerHTML = `
      <div class="result-message" data-kind="error">
        <span class="message-icon" aria-hidden="true">${ICON_ERROR}</span>
        <p class="message-kicker">Chưa phân tích được</p>
        <h4 class="message-title">${escapeHtml(info.title)}</h4>
        <p class="message-text">${escapeHtml(info.text)}</p>
        ${messageActionsHtml(info.canRetry !== false)}
        <p class="message-hint">Ảnh của bạn vẫn ở khung bên cạnh và không được lưu lại.</p>
      </div>`;
  }

  function renderEmpty() {
    el.resultPanel.dataset.state = 'empty';
    setResultStatus('Chờ ảnh', 'idle');
    el.resultBody.innerHTML = EMPTY_MARKUP;
  }

  // -------------------------------------------------------------------------
  // Toast
  // -------------------------------------------------------------------------

  function showToast(message) {
    window.clearTimeout(state.toastTimer);
    window.clearTimeout(state.toastHideTimer);
    el.toastText.textContent = message;
    el.toast.hidden = false;
    window.requestAnimationFrame(() => el.toast.classList.add('is-visible'));
    state.toastTimer = window.setTimeout(() => {
      el.toast.classList.remove('is-visible');
      state.toastHideTimer = window.setTimeout(() => {
        el.toast.hidden = true;
      }, 280);
    }, 3800);
  }

  // -------------------------------------------------------------------------
  // Webcam
  // -------------------------------------------------------------------------

  function showWebcamMessage(title, text) {
    el.webcamMessage.innerHTML = `<div><strong>${escapeHtml(title)}</strong>${escapeHtml(text)}</div>`;
    el.webcamMessage.hidden = false;
  }

  function releaseWebcam() {
    state.webcamToken += 1;
    if (state.webcamStream) {
      state.webcamStream.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch (error) {
          /* ignore */
        }
      });
      state.webcamStream = null;
    }
    try {
      el.webcamVideo.pause();
    } catch (error) {
      /* ignore */
    }
    el.webcamVideo.srcObject = null;
    el.webcamCaptureBtn.disabled = true;
    document.body.classList.remove('modal-open');
    if (IS_STREAMLIT && typeof BRIDGE.stopViewportTracking === 'function') {
      BRIDGE.stopViewportTracking();
    }
  }

  function closeWebcam() {
    releaseWebcam();
    if (el.webcamDialog.open) el.webcamDialog.close();
  }

  async function openWebcam() {
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
      showToast('Trình duyệt này không hỗ trợ webcam. Hãy chọn ảnh từ máy thay thế.');
      return;
    }
    if (!window.isSecureContext) {
      showToast('Webcam chỉ hoạt động trên kết nối an toàn (HTTPS hoặc localhost).');
      return;
    }
    if (el.webcamDialog.open) return;

    releaseWebcam();
    if (IS_STREAMLIT && typeof BRIDGE.startViewportTracking === 'function') {
      BRIDGE.startViewportTracking();
    }
    const token = state.webcamToken;
    el.webcamMessage.hidden = true;
    el.webcamMessage.innerHTML = '';
    el.webcamCaptureBtn.disabled = true;
    el.webcamHint.textContent = 'Đang xin quyền truy cập webcam…';
    if (typeof el.webcamDialog.showModal === 'function') {
      el.webcamDialog.showModal();
    } else {
      el.webcamDialog.setAttribute('open', '');
    }
    document.body.classList.add('modal-open');

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });
      if (token !== state.webcamToken || !el.webcamDialog.open) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      state.webcamStream = stream;
      el.webcamVideo.srcObject = stream;
      try {
        await el.webcamVideo.play();
      } catch (error) {
        /* autoplay attribute covers browsers that reject the promise */
      }
      if (token !== state.webcamToken) return;
      el.webcamCaptureBtn.disabled = false;
      el.webcamHint.textContent = 'Căn khuôn mặt vào giữa khung, giữ máy ổn định rồi bấm chụp. Ảnh sẽ được phân tích ngay sau đó.';
    } catch (error) {
      if (token !== state.webcamToken) return;
      const name = error && error.name ? error.name : '';
      let title = 'Không mở được webcam';
      let text = 'Hãy kiểm tra thiết bị và quyền truy cập camera rồi thử lại.';
      if (name === 'NotAllowedError' || name === 'SecurityError' || name === 'PermissionDeniedError') {
        title = 'Quyền camera bị từ chối';
        text = 'Trình duyệt chưa được cấp quyền dùng camera. Hãy bấm biểu tượng ổ khóa cạnh địa chỉ trang, cho phép Camera rồi thử lại.';
      } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
        title = 'Không tìm thấy webcam';
        text = 'Thiết bị này không có camera khả dụng. Bạn vẫn có thể tải ảnh lên từ máy.';
      } else if (name === 'NotReadableError' || name === 'TrackStartError') {
        title = 'Webcam đang bận';
        text = 'Một ứng dụng khác có thể đang dùng camera. Hãy đóng ứng dụng đó rồi thử lại.';
      }
      showWebcamMessage(title, text);
      el.webcamHint.textContent = 'Bạn vẫn có thể đóng cửa sổ này và chọn ảnh từ máy.';
    }
  }

  function captureWebcam() {
    if (!state.webcamStream) return;
    const video = el.webcamVideo;
    const sourceWidth = video.videoWidth;
    const sourceHeight = video.videoHeight;
    if (!sourceWidth || !sourceHeight) {
      showToast('Webcam chưa sẵn sàng. Hãy đợi một chút rồi bấm chụp lại.');
      return;
    }
    if (sourceWidth < 16 || sourceHeight < 16) {
      showToast('Webcam chưa truyền được khung hình hợp lệ. Hãy kiểm tra camera rồi thử lại.');
      return;
    }
    el.webcamCaptureBtn.disabled = true;
    const scale = Math.min(1, MAX_SIDE / Math.max(sourceWidth, sourceHeight));
    const width = Math.max(1, Math.round(sourceWidth * scale));
    const height = Math.max(1, Math.round(sourceHeight * scale));
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext('2d');
    if (!context) {
      el.webcamCaptureBtn.disabled = false;
      showToast('Trình duyệt không tạo được ảnh từ webcam.');
      return;
    }
    // Mirror the frame so the saved photo matches the mirrored preview.
    context.translate(width, 0);
    context.scale(-1, 1);
    context.drawImage(video, 0, 0, width, height);
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          el.webcamCaptureBtn.disabled = false;
          showToast('Không chụp được ảnh. Hãy thử lại.');
          return;
        }
        const now = new Date();
        const displayName = `webcam-${pad2(now.getHours())}${pad2(now.getMinutes())}${pad2(now.getSeconds())}.jpg`;
        const file = new File([blob], displayName, { type: 'image/jpeg', lastModified: Date.now() });
        closeWebcam();
        state.selectionSeq += 1;
        setImagePreview(file, displayName, null);
        analyzeCurrent();
      },
      'image/jpeg',
      JPEG_QUALITY
    );
  }

  // -------------------------------------------------------------------------
  // Drag & drop, paste
  // -------------------------------------------------------------------------

  function hasFiles(event) {
    const types = event.dataTransfer && event.dataTransfer.types;
    if (!types) return false;
    return Array.from(types).includes('Files');
  }

  function firstImageFromTransfer(transfer) {
    if (!transfer) return null;
    if (transfer.files && transfer.files.length) return transfer.files[0];
    if (transfer.items) {
      for (const item of Array.from(transfer.items)) {
        if (item.kind === 'file') {
          const file = item.getAsFile();
          if (file) return file;
        }
      }
    }
    return null;
  }

  function onPaste(event) {
    if (el.webcamDialog.open) return;
    const target = event.target;
    if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;
    const items = event.clipboardData && event.clipboardData.items;
    if (!items) return;
    for (const item of Array.from(items)) {
      if (item.kind === 'file' && String(item.type).startsWith('image/')) {
        const file = item.getAsFile();
        if (file) {
          event.preventDefault();
          handleIncomingFile(file);
        }
        return;
      }
    }
  }

  // -------------------------------------------------------------------------
  // Event wiring & init
  // -------------------------------------------------------------------------

  function bindEvents() {
    el.pickFileBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      openFileDialog();
    });
    el.dropEmpty.addEventListener('click', (event) => {
      if (event.target.closest('button')) return;
      openFileDialog();
    });
    el.webcamOpenBtn.addEventListener('click', (event) => {
      event.stopPropagation();
      openWebcam();
    });
    el.webcamChangeBtn.addEventListener('click', openWebcam);
    el.fileInput.addEventListener('change', onFileInputChange);
    el.clearImageBtn.addEventListener('click', clearImage);
    el.changeImageBtn.addEventListener('click', openFileDialog);
    el.analyzeAgainBtn.addEventListener('click', analyzeCurrent);

    SAMPLE_BUTTONS.forEach((button) => {
      button.addEventListener('click', () => {
        const sample = button.dataset.sample;
        if (sample) selectSample(sample);
      });
    });

    el.dropzone.addEventListener('dragenter', (event) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      event.stopPropagation();
      el.dropzone.classList.add('is-dragover');
    });
    el.dropzone.addEventListener('dragover', (event) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      event.stopPropagation();
      if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
      el.dropzone.classList.add('is-dragover');
    });
    el.dropzone.addEventListener('dragleave', (event) => {
      if (event.relatedTarget && el.dropzone.contains(event.relatedTarget)) return;
      el.dropzone.classList.remove('is-dragover');
    });
    el.dropzone.addEventListener('drop', (event) => {
      event.preventDefault();
      event.stopPropagation();
      el.dropzone.classList.remove('is-dragover');
      const file = firstImageFromTransfer(event.dataTransfer);
      if (file) {
        handleIncomingFile(file);
      } else if (event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files.length) {
        showToast('Hãy thả một tệp ảnh JPG, PNG hoặc WEBP.');
      }
    });
    window.addEventListener('dragover', (event) => {
      if (hasFiles(event)) event.preventDefault();
    });
    window.addEventListener('drop', (event) => {
      if (hasFiles(event)) event.preventDefault();
    });
    document.addEventListener('paste', onPaste);

    el.resultBody.addEventListener('click', (event) => {
      const link = event.target.closest('a[download]');
      if (link && IS_STREAMLIT && typeof BRIDGE.download === 'function') {
        event.preventDefault();
        BRIDGE.download(link.getAttribute('href'), link.getAttribute('download') || 'facelens-annotated.jpg');
        return;
      }
      const button = event.target.closest('[data-action]');
      if (!button) return;
      const action = button.dataset.action;
      if (action === 'retry') analyzeCurrent();
      else if (action === 'change-image') openFileDialog();
    });

    el.webcamCloseBtn.addEventListener('click', closeWebcam);
    el.webcamCancelBtn.addEventListener('click', closeWebcam);
    el.webcamCaptureBtn.addEventListener('click', captureWebcam);
    el.webcamDialog.addEventListener('close', releaseWebcam);
    el.webcamDialog.addEventListener('cancel', (event) => {
      event.preventDefault();
      closeWebcam();
    });
    el.webcamDialog.addEventListener('click', (event) => {
      if (event.target === el.webcamDialog) closeWebcam();
    });
  window.addEventListener('facelens:health', (event) => {
    if (IS_STREAMLIT && event.detail) applyHealth(event.detail);
  });
  window.addEventListener('pagehide', releaseWebcam);
  }

  bindEvents();
  refreshHealth();
})();
