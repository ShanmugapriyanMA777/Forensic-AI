import { useEffect, useState } from "react";
import AppShell from "../components/AppShell";
import { api } from "../api";

export default function AdminPage() {
  const [overview, setOverview] = useState(null);
  const [logs, setLogs] = useState([]);
  const [busyCkpt, setBusyCkpt] = useState("");
  const [msg, setMsg] = useState("");

  const load = () => {
    api.adminOverview().then(setOverview).catch(() => {});
    api.adminLogs(30).then((r) => setLogs(r.items || [])).catch(() => {});
  };

  useEffect(() => {
    load();
  }, []);

  const handleActivate = async (name) => {
    setBusyCkpt(name);
    setMsg("");
    try {
      const info = await api.activateModel(name);
      setMsg(`Activated ${info.version} on ${info.device}.`);
      load();
    } catch (e) {
      setMsg(`Activation failed: ${e.message}`);
    } finally {
      setBusyCkpt("");
    }
  };

  return (
    <AppShell
      title="System Administration"
      subtitle="Model checkpoint registry, hardware diagnostics, security limits, and audit log."
    >
      {msg && (
        <div className="mb-5 px-4 py-2.5 rounded text-[13px]" style={{ background: "#1b2828", color: "#5fc39c", border: "1px solid #2b4a3e" }}>
          {msg}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 mb-6">
        <div className="lg:col-span-4 term-card p-5">
          <h2 className="text-[14px] font-semibold mb-3">Runtime &amp; hardware</h2>
          <dl className="flex flex-col gap-2.5 text-[13px]">
            <div className="flex justify-between">
              <dt style={{ color: "var(--muted)" }}>Inference device</dt>
              <dd className="num font-medium">{overview?.hardware?.device?.toUpperCase() || "—"}</dd>
            </div>
            <div className="flex justify-between">
              <dt style={{ color: "var(--muted)" }}>CUDA available</dt>
              <dd>{overview?.hardware?.cuda_available ? "Yes" : "No (CPU mode)"}</dd>
            </div>
            <div className="flex justify-between">
              <dt style={{ color: "var(--muted)" }}>Storage used</dt>
              <dd className="num">{overview?.storage_mb ?? 0} MB</dd>
            </div>
            <div className="flex justify-between">
              <dt style={{ color: "var(--muted)" }}>Registered users</dt>
              <dd className="num">{overview?.total_users ?? 0}</dd>
            </div>
          </dl>
        </div>

        <div className="lg:col-span-4 term-card p-5">
          <h2 className="text-[14px] font-semibold mb-3">API guardrails</h2>
          <dl className="flex flex-col gap-2.5 text-[13px]">
            <div className="flex justify-between">
              <dt style={{ color: "var(--muted)" }}>Max upload size</dt>
              <dd className="num">{overview?.limits?.max_upload_mb ?? 20} MB</dd>
            </div>
            <div className="flex justify-between">
              <dt style={{ color: "var(--muted)" }}>Max image pixels</dt>
              <dd className="num">{(overview?.limits?.max_pixels ?? 40000000).toLocaleString()}</dd>
            </div>
            <div className="flex justify-between">
              <dt style={{ color: "var(--muted)" }}>Rate limit</dt>
              <dd className="num">{overview?.limits?.rate_limit_per_min ?? 90} req/min</dd>
            </div>
          </dl>
        </div>

        <div className="lg:col-span-4 term-card p-5">
          <h2 className="text-[14px] font-semibold mb-3">Active model checkpoint</h2>
          {overview?.active_model?.loaded ? (
            <dl className="flex flex-col gap-2 text-[12px]">
              <div className="flex justify-between gap-2">
                <dt style={{ color: "var(--muted)" }}>Version</dt>
                <dd className="truncate font-medium">{overview.active_model.version}</dd>
              </div>
              <div className="flex justify-between">
                <dt style={{ color: "var(--muted)" }}>Architecture</dt>
                <dd>{overview.active_model.arch}</dd>
              </div>
              <div className="flex justify-between">
                <dt style={{ color: "var(--muted)" }}>Backbone</dt>
                <dd>{overview.active_model.backbone}</dd>
              </div>
              <div className="flex justify-between">
                <dt style={{ color: "var(--muted)" }}>Optimal threshold</dt>
                <dd className="num">{overview.active_model.optimal_threshold}</dd>
              </div>
            </dl>
          ) : (
            <div className="text-[13px]" style={{ color: "var(--pill-warning-ink)" }}>
              No model loaded yet.
            </div>
          )}
        </div>
      </div>

      {/* Checkpoint registry */}
      <div className="term-card overflow-hidden mb-6">
        <div className="px-5 py-4" style={{ borderBottom: "1px solid var(--border)" }}>
          <h2 className="text-[15px] font-semibold">Saved model checkpoints</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="term-table">
            <thead>
              <tr>
                <th>Checkpoint file</th>
                <th className="num">Size (MB)</th>
                <th>Status</th>
                <th className="text-right">Action</th>
              </tr>
            </thead>
            <tbody>
              {(overview?.checkpoints || []).length === 0 ? (
                <tr><td colSpan={4} style={{ color: "var(--muted)" }}>No checkpoints saved yet.</td></tr>
              ) : (
                overview.checkpoints.map((c) => (
                  <tr key={c.name}>
                    <td className="font-medium">{c.name}</td>
                    <td className="num">{c.size_mb.toFixed(2)}</td>
                    <td>
                      <span className={`status-pill ${c.active ? "pill-pos" : "pill-neu"}`}>
                        {c.active ? "Active" : "Standby"}
                      </span>
                    </td>
                    <td className="text-right">
                      {!c.active && (
                        <button
                          className="term-btn h-7 text-[12px]"
                          disabled={busyCkpt === c.name}
                          onClick={() => handleActivate(c.name)}
                        >
                          {busyCkpt === c.name ? "Loading..." : "Activate"}
                        </button>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Audit Log */}
      <div className="term-card overflow-hidden">
        <div className="px-5 py-4" style={{ borderBottom: "1px solid var(--border)" }}>
          <h2 className="text-[15px] font-semibold">Recent audit log</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="term-table">
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Actor</th>
                <th>Action</th>
                <th>Resource</th>
                <th>Details</th>
              </tr>
            </thead>
            <tbody>
              {logs.length === 0 ? (
                <tr><td colSpan={5} style={{ color: "var(--muted)" }}>No audit events logged yet.</td></tr>
              ) : (
                logs.map((l) => (
                  <tr key={l.id}>
                    <td className="num text-[12px] whitespace-nowrap" style={{ color: "var(--muted)" }}>
                      {l.created_at ? l.created_at.slice(0, 19).replace("T", " ") : "—"}
                    </td>
                    <td className="text-[12px]">{l.actor_email}</td>
                    <td className="text-[12px] font-medium">{l.action}</td>
                    <td className="text-[12px] num" style={{ color: "var(--muted)" }}>{l.resource}</td>
                    <td className="text-[12px]" style={{ color: "var(--muted)" }}>{l.detail}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </AppShell>
  );
}
