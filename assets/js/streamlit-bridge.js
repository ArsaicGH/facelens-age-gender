/*
 * Streamlit bridge for FaceLens.
 *
 * Loaded only in the Streamlit custom-component build (never by the FastAPI
 * deployment). It implements the small subset of the Streamlit component
 * protocol we need:
 *   - componentReady / setFrameHeight
 *   - send the compressed image to Python with setComponentValue
 *   - receive inference results and model health through render events
 *
 * The page itself (app.js) stays identical in both deployments.
 */
(() => {
  'use strict';

  const API_VERSION = 1;
  const pending = new Map();
  let counter = 0;
  let health = { status: 'loading', stage: 'Đang khởi động mô hình AI' };
  let pingTimer = 0;
  let lastResultId = '';
  let ready = false;

  function post(type, payload) {
    window.parent.postMessage(
      Object.assign({ isStreamlitMessage: true, type }, payload || {}),
      '*'
    );
  }

  function sendValue(value) {
    post('streamlit:setComponentValue', { value, dataType: 'json' });
  }

  function measureHeight() {
    const doc = document.documentElement;
    const body = document.body;
    if (!doc || !body) return 320;
    // The viewport (100vh) inside the iframe equals the current iframe height,
    // which would otherwise keep the frame from shrinking. Measure content.
    const content = Math.max(
      body.scrollHeight,
      body.offsetHeight,
      doc.scrollHeight,
      doc.offsetHeight
    );
    return Math.max(320, Math.ceil(content));
  }

  function setFrameHeight() {
    if (!ready) return;
    post('streamlit:setFrameHeight', { height: measureHeight() });
  }

  function apiError(error) {
    const detail = error && error.error ? error.error : error || {};
    const err = new Error(detail.message || 'Máy chủ chưa xử lý được ảnh này. Hãy thử lại.');
    err.facelensApiError = true;
    err.code = detail.code || 'http_error';
    err.status = Number(detail.status || 0);
    return err;
  }

  function scheduleHealthPing() {
    window.clearTimeout(pingTimer);
    if (pending.size > 0) return;
    const status = health && health.status;
    if (status === 'ready') return;
    const delay = status === 'error' ? 5000 : 1500;
    pingTimer = window.setTimeout(() => {
      if (pending.size > 0) return;
      counter += 1;
      sendValue({ id: `health-${Date.now()}-${counter}`, kind: 'health' });
    }, delay);
  }

  function handleHealth(next) {
    if (!next || typeof next !== 'object') return;
    health = next;
    window.dispatchEvent(new CustomEvent('facelens:health', { detail: next }));
    scheduleHealthPing();
  }

  function handleResult(result) {
    if (!result || typeof result !== 'object') return;
    const id = String(result.request_id || '');
    if (!id || id === lastResultId) return;
    lastResultId = id;
    const entry = pending.get(id);
    if (!entry) return;
    pending.delete(id);
    if (result.ok) entry.resolve(result.data);
    else entry.reject(apiError(result));
    scheduleHealthPing();
  }

  function onMessage(event) {
    if (!event.data || typeof event.data !== 'object') return;
    if (event.data.type !== 'streamlit:render') return;
    const args = event.data.args || {};
    if (args.health) handleHealth(args.health);
    if (args.result) handleResult(args.result);
    setFrameHeight();
  }

  function fileToDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ''));
      reader.onerror = () => reject(new Error('read_failed'));
      reader.readAsDataURL(file);
    });
  }

  const bridge = {
    mode: 'streamlit',

    get health() {
      return health;
    },

    async analyze(file, signal) {
      if (!file) throw new Error('missing_file');
      // Pause health polling while an analysis is in flight so the component
      // value is not overwritten by a health ping.
      window.clearTimeout(pingTimer);
      const dataUrl = await fileToDataUrl(file);
      const id = `analyze-${Date.now()}-${++counter}`;
      return new Promise((resolve, reject) => {
        const cleanup = () => {
          pending.delete(id);
          if (signal) signal.removeEventListener('abort', onAbort);
        };
        const onAbort = () => {
          cleanup();
          const err = new Error('aborted');
          err.name = 'AbortError';
          reject(err);
          scheduleHealthPing();
        };
        pending.set(id, {
          resolve: (value) => {
            cleanup();
            resolve(value);
          },
          reject: (err) => {
            cleanup();
            reject(err);
          },
        });
        if (signal) {
          if (signal.aborted) {
            onAbort();
            return;
          }
          signal.addEventListener('abort', onAbort, { once: true });
        }
        sendValue({
          id,
          kind: 'analyze',
          name: file.name || 'image.jpg',
          data_url: dataUrl,
        });
      });
    },

    scrollToTop() {
      try {
        window.parent.scrollTo({ top: 0, behavior: 'smooth' });
      } catch (error) {
        /* ignore */
      }
      try {
        window.scrollTo(0, 0);
      } catch (error) {
        /* ignore */
      }
    },

    download(href, filename) {
      const name = filename || 'facelens-annotated.jpg';
      const clickIn = (doc) => {
        const link = doc.createElement('a');
        link.href = href;
        link.download = name;
        link.rel = 'noopener';
        link.style.display = 'none';
        doc.body.appendChild(link);
        link.click();
        link.remove();
      };
      try {
        clickIn(document);
        return;
      } catch (error) {
        /* fall through to the host document */
      }
      try {
        clickIn(window.parent.document);
      } catch (error) {
        /* ignore */
      }
    },
  };

  window.FACELENS_BRIDGE = bridge;
  window.addEventListener('message', onMessage);
  window.addEventListener('resize', () => window.requestAnimationFrame(setFrameHeight));

  if (typeof ResizeObserver !== 'undefined') {
    let scheduled = false;
    const observer = new ResizeObserver(() => {
      if (scheduled) return;
      scheduled = true;
      window.requestAnimationFrame(() => {
        scheduled = false;
        setFrameHeight();
      });
    });
    document.addEventListener('DOMContentLoaded', () => {
      observer.observe(document.body);
      observer.observe(document.documentElement);
    });
  }

  function start() {
    post('streamlit:componentReady', { apiVersion: API_VERSION });
    ready = true;
    setFrameHeight();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
  window.addEventListener('load', setFrameHeight);
})();
