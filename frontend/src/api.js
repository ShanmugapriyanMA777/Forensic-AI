const TOKEN_KEY = "aiml_fis_token";
const USER_KEY = "aiml_fis_user";

export function getToken() {
  return localStorage.getItem(TOKEN_KEY) || "";
}

export function getSavedUser() {
  try {
    const raw = localStorage.getItem(USER_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function setAuth(token, user) {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  if (user) localStorage.setItem(USER_KEY, JSON.stringify(user));
}

export function clearAuth() {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
}

async function request(path, options = {}) {
  const token = getToken();
  const headers = { ...(options.headers || {}) };
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(path, { ...options, headers });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {
      // ignore non-JSON
    }
    throw new Error(msg);
  }
  return res.json();
}

export const api = {
  health: () => request("/api/health"),
  modelVersion: () => request("/api/model/version"),
  modelMetrics: () => request("/api/model/metrics"),
  datasetsInfo: () => request("/api/datasets/info"),
  listSamples: () => request("/api/samples"),
  analyzeSample: (sampleId) => request(`/api/samples/${encodeURIComponent(sampleId)}/analyze`, { method: "POST" }),
  listAnalyses: (params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "" && v !== "all") qs.set(k, String(v));
    });
    const q = qs.toString();
    return request(`/api/analyses${q ? `?${q}` : ""}`);
  },
  getAnalysis: (id) => request(`/api/analysis/${encodeURIComponent(id)}`),
  deleteAnalysis: (id) => request(`/api/analysis/${encodeURIComponent(id)}`, { method: "DELETE" }),
  analyzeFile: (file, { threshold, useTta = true } = {}) => {
    const fd = new FormData();
    fd.append("file", file);
    if (threshold !== undefined && threshold !== null && threshold !== "") {
      fd.append("threshold", String(threshold));
    }
    fd.append("use_tta", String(useTta));
    return request("/api/analyze", { method: "POST", body: fd });
  },
  analyzeBatch: (files, { threshold } = {}) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    if (threshold !== undefined && threshold !== null && threshold !== "") {
      fd.append("threshold", String(threshold));
    }
    return request("/api/analyze/batch", { method: "POST", body: fd });
  },
  getBatchStatus: (batchId) => request(`/api/batch/${encodeURIComponent(batchId)}`),
  register: (payload) =>
    request("/api/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  login: (payload) =>
    request("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  me: () => request("/api/auth/me"),
  adminOverview: () => request("/api/admin/overview"),
  adminLogs: (limit = 40) => request(`/api/admin/logs?limit=${limit}`),
  activateModel: (checkpointName) =>
    request("/api/admin/models/activate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ checkpoint_name: checkpointName }),
    }),
};

export function fmtPct(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return `${Number(v).toFixed(digits)}%`;
}

export function fmtScore(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(digits);
}

export function fmtLabel(s) {
  if (!s) return "—";
  return String(s)
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .replace(/\bAi\b/g, "AI")
    .replace(/\bEla\b/g, "ELA")
    .replace(/\bFft\b/g, "FFT")
    .replace(/\bDct\b/g, "DCT")
    .replace(/\bCfa\b/g, "CFA")
    .replace(/\bHf\b/g, "HF")
    .replace(/\bSrm\b/g, "SRM")
    .replace(/\bP95\b/g, "P95")
    .replace(/\bJpeg\b/g, "JPEG")
    .replace(/Noise Inconsistency Mean/g, "Noise Incons. Mean")
    .replace(/Noise Inconsistency P95/g, "Noise Incons. P95")
    .replace(/Cfa Inconsistency Mean/g, "CFA Incons. Mean")
    .replace(/CFA Inconsistency Mean/g, "CFA Incons. Mean")
    .replace(/Edge Inconsistency P95/g, "Edge Incons. P95")
    .replace(/Color Anomaly P95/g, "Color Anomaly P95");
}

export function authPillClass(label) {
  if (label === "authentic") return "pill-pos";
  if (label === "manipulated") return "pill-neg";
  if (label === "uncertain") return "pill-warn";
  return "pill-neu";
}
