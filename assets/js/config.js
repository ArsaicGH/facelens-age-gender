/*
 * FaceLens runtime configuration.
 *
 * Leave the value empty when the frontend and the API are served from the same
 * origin (local dev, Docker, Leapcell). A static frontend hosted elsewhere
 * (for example a free Hugging Face Static Space) sets this to the public API
 * origin, without a trailing slash:
 *
 *   window.FACELENS_API_BASE = "https://your-service.leapcell.dev";
 */
window.FACELENS_API_BASE = "";
