import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis, CartesianGrid } from "recharts";
import { ArrowRight, Upload } from "lucide-react";
import AppShell from "../components/AppShell";
import { api, authPillClass, fmtLabel, fmtPct } from "../api";

export default function DashboardPage() {
  const [overview, setOverview] = useState(null);
  const [recent, setRecent] = useState([]);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([
      api.adminOverview().catch(() => null),
      api.listAnalyses({ limit: 6 }).catch(() => ({ items: [] })),
      api.health().catch(() => null),
    ]).then(([ov, hist, h]) => {
      setOverview(ov);
      setRecent(hist.items || []);
      setHealth(h);
      setLoading(false);
    });
  }, []);

  const authChartData = overview
    ? [
        { name: "Manipulated", count: overview.authenticity_breakdown.manipulated, color: "#e5566f" },
        { name: "Uncertain", count: overview.authenticity_breakdown.uncertain, color: "#d9a441" },
        { name: "Authentic", count: overview.authenticity_breakdown.authentic, color: "#44a282" },
      ]
    : [];

  const catChartData = overview
    ? Object.entries(overview.category_breakdown || {})
        .map(([k, v]) => ({ name: fmtLabel(k), count: v }))
        .sort((a, b) => b.count - a.count)
    : [];

  return (
    <AppShell
      title="Analysis Dashboard"
      subtitle={
        health?.model?.loaded
          ? `Active model ${health.model.version} on ${health.device.toUpperCase()} · threshold ${health.model.optimal_threshold}`
          : "Forensic case overview and active model telemetry"
      }
      actions={
        <Link to="/upload" className="term-btn term-btn-primary">
          <Upload size={14} />
          New analysis
        </Link>
      }
    >
      {/* Divided KPI strip — no icons in tinted circles, tabular digits */}
      <div className="term-card grid grid-cols-2 lg:grid-cols-4 overflow-hidden mb-6">
        {[
          { label: "Total cases analyzed", value: loading ? "—" : overview?.total_analyses ?? 0 },
          { label: "Flagged manipulated", value: loading ? "—" : overview?.authenticity_breakdown?.manipulated ?? 0, tone: "#e5566f" },
          { label: "Held uncertain", value: loading ? "—" : overview?.authenticity_breakdown?.uncertain ?? 0, tone: "#d9a441" },
          { label: "Assessed authentic", value: loading ? "—" : overview?.authenticity_breakdown?.authentic ?? 0, tone: "#5fc39c" },
        ].map((k, idx) => (
          <div
            key={k.label}
            className="p-5"
            style={{
              borderRight: idx < 3 ? "1px solid var(--rule)" : "none",
              borderBottom: idx < 2 ? "1px solid var(--rule)" : "none",
            }}
          >
            <div className="text-[12px]" style={{ color: "var(--muted)" }}>{k.label}</div>
            <div className="text-[28px] font-semibold num mt-1.5" style={{ color: k.tone || "#ffffff" }}>
              {k.value}
            </div>
          </div>
        ))}
      </div>

      {/* Charts row */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 mb-6">
        <div className="lg:col-span-5 term-card p-5">
          <h2 className="text-[15px] font-semibold mb-4">Authenticity verdict distribution</h2>
          {authChartData.every((d) => d.count === 0) ? (
            <div className="h-[220px] flex items-center justify-center text-[13px]" style={{ color: "var(--muted)" }}>
              No analyses recorded yet. Upload an image to populate metrics.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={authChartData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#2b2b2b" vertical={false} />
                <XAxis dataKey="name" tick={{ fill: "#989aa0", fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis allowDecimals={false} tick={{ fill: "#989aa0", fontSize: 12 }} axisLine={false} tickLine={false} />
                <Tooltip
                  cursor={{ fill: "rgba(255,255,255,0.03)" }}
                  contentStyle={{ background: "#131217", border: "1px solid #3a3a3e", borderRadius: 6, fontSize: 12 }}
                />
                <Bar dataKey="count" radius={[2, 2, 0, 0]} maxBarSize={54}>
                  {authChartData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>

        <div className="lg:col-span-7 term-card p-5">
          <h2 className="text-[15px] font-semibold mb-4">Detected manipulation categories</h2>
          {catChartData.length === 0 ? (
            <div className="h-[220px] flex items-center justify-center text-[13px]" style={{ color: "var(--muted)" }}>
              Category counts appear once images are analyzed.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={catChartData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#2b2b2b" vertical={false} />
                <XAxis dataKey="name" tick={{ fill: "#989aa0", fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis allowDecimals={false} tick={{ fill: "#989aa0", fontSize: 12 }} axisLine={false} tickLine={false} />
                <Tooltip
                  cursor={{ fill: "rgba(255,255,255,0.03)" }}
                  contentStyle={{ background: "#131217", border: "1px solid #3a3a3e", borderRadius: 6, fontSize: 12 }}
                />
                <Bar dataKey="count" fill="#4a8ad6" radius={[2, 2, 0, 0]} maxBarSize={42} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>

      {/* Recent analyses table */}
      <div className="term-card overflow-hidden">
        <div className="flex items-center justify-between px-5 py-4" style={{ borderBottom: "1px solid var(--border)" }}>
          <h2 className="text-[15px] font-semibold">Recent forensic analyses</h2>
          <Link to="/history" className="text-[12px] flex items-center gap-1 hover:text-white" style={{ color: "var(--muted)" }}>
            View all <ArrowRight size={13} />
          </Link>
        </div>

        {recent.length === 0 ? (
          <div className="p-8 text-center text-[13px]" style={{ color: "var(--muted)" }}>
            No case history yet. <Link to="/upload" className="underline text-white">Upload an image or run a benchmark sample</Link>.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="term-table">
              <thead>
                <tr>
                  <th>File</th>
                  <th>Verdict</th>
                  <th>Category</th>
                  <th className="num">Manip. %</th>
                  <th className="num">Regions</th>
                  <th className="num">Latency</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {recent.map((r) => (
                  <tr key={r.id}>
                    <td className="font-medium max-w-[260px] truncate">{r.filename}</td>
                    <td>
                      <span className={`status-pill ${authPillClass(r.prediction.authenticity_label)}`}>
                        {fmtLabel(r.prediction.authenticity_label)}
                      </span>
                    </td>
                    <td style={{ color: "var(--muted)" }}>{fmtLabel(r.prediction.manipulation_type)}</td>
                    <td className="num">{fmtPct(r.prediction.manipulated_percent, 2)}</td>
                    <td className="num">{r.regions?.length ?? 0}</td>
                    <td className="num" style={{ color: "var(--muted)" }}>{r.model.inference_ms} ms</td>
                    <td className="text-right">
                      <Link to={`/viewer/${r.id}`} className="text-[12px] font-medium" style={{ color: "var(--accent)" }}>
                        Inspect
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </AppShell>
  );
}
