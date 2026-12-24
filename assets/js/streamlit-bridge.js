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
    queueViewportSync();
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

  // ---------------------------------------------------------------------
  // Visible parent viewport (the component runs in a tall iframe, so
  // position: fixed elements would otherwise anchor to the whole page
  // instead of the part currently visible in the browser window).
  // ---------------------------------------------------------------------

  let trackingTimer = 0;
  let syncQueued = false;

  function computeViewport() {
    try {
      const frame = window.frameElement;
      const pwin = window.parent;
      if (!frame || !pwin || pwin === window) return null;
      const rect = frame.getBoundingClientRect();
      if (!rect || rect.height <= 0) return null;
      let viewTop = 0;
      let viewBottom = pwin.innerHeight || 0;
      const vv = pwin.visualViewport;
      if (vv && vv.height) {
        viewTop = vv.offsetTop || 0;
        viewBottom = viewTop + vv.height;
      }
      const top = Math.max(0, viewTop - rect.top);
      const bottom = Math.min(rect.height, viewBottom - rect.top);
      if (bottom - top < 80) return null;
      return { top, height: bottom - top };
    } catch (error) {
      return null;
    }
  }

  function syncViewport() {
    const root = document.documentElement;
    if (!root) return;
    const vp = computeViewport();
    if (!vp) {
      root.classList.remove('fl-embedded');
      return;
    }
    root.classList.add('fl-embedded');
    root.style.setProperty('--fl-vtop', `${vp.top.toFixed(1)}px`);
    root.style.setProperty('--fl-vh', `${vp.height.toFixed(1)}px`);
    root.style.setProperty('--fl-vcenter', `${(vp.top + vp.height / 2).toFixed(1)}px`);
    root.style.setProperty('--fl-vbottom', `${(vp.top + vp.height).toFixed(1)}px`);
  }

  function queueViewportSync() {
    if (syncQueued) return;
    syncQueued = true;
    window.requestAnimationFrame(() => {
      syncQueued = false;
      syncViewport();
    });
  }

  function startViewportTracking() {
    stopViewportTracking();
    syncViewport();
    trackingTimer = window.setInterval(syncViewport, 120);
  }

  function stopViewportTracking() {
    window.clearInterval(trackingTimer);
    trackingTimer = 0;
  }

  function bindParentViewport() {
    try {
      const pwin = window.parent;
      if (!pwin || pwin === window) return;
      pwin.addEventListener('scroll', queueViewportSync, { capture: true, passive: true });
      pwin.addEventListener('resize', queueViewportSync, { passive: true });
      if (pwin.visualViewport) {
        pwin.visualViewport.addEventListener('resize', queueViewportSync, { passive: true });
        pwin.visualViewport.addEventListener('scroll', queueViewportSync, { passive: true });
      }
    } catch (error) {
      /* cross-origin embedding: keep the native dialog positioning */
    }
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
        const frame = window.frameElement;
        if (frame && typeof frame.scrollIntoView === 'function') {
          frame.scrollIntoView({ block: 'start', behavior: 'smooth' });
        }
      } catch (error) {
        /* ignore */
      }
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

    syncViewport,
    startViewportTracking,
    stopViewportTracking,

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
  window.addEventListener('resize', () => {
    queueViewportSync();
    window.requestAnimationFrame(setFrameHeight);
  });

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
    bindParentViewport();
    syncViewport();
    setFrameHeight();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
  window.addEventListener('load', setFrameHeight);
})();
