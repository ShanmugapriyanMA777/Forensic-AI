import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import AppShell from "../components/AppShell";
import { api, fmtLabel, fmtScore } from "../api";

export default function PerformancePage() {
  const [data, setData] = useState(null);
  const [selectedArch, setSelectedArch] = useState("aimlfis_hybrid");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.modelMetrics().then((res) => {
      setData(res);
      setLoading(false);
    }).catch(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <AppShell title="Model Performance Dashboard" subtitle="Loading measured experiment results...">
        <div className="term-card p-8 text-[13px]" style={{ color: "var(--muted)" }}>Loading...</div>
      </AppShell>
    );
  }

  const bench = data?.benchmark;
  const models = bench?.benchmark_models || [];
  const ablations = bench?.ablations || [];
  const robustness = data?.robustness?.conditions || [];
  const qualBest = bench?.qualitative?.best_cases || [];
  const qualFail = bench?.qualitative?.failure_cases || [];

  const activeModel = models.find((m) => m.arch === selectedArch) || models[models.length - 1];
  const history = activeModel?.history || [];
  const perCat = activeModel?.test_metrics?.per_category
    ? Object.entries(activeModel.test_metrics.per_category).map(([cat, vals]) => ({
        category: fmtLabel(cat),
        ...vals,
      }))
    : [];

  return (
    <AppShell
      title="Model Performance Dashboard"
      subtitle="All metrics below are computed directly from actual PyTorch training, held-out test, cross-dataset, ablation, and robustness runs."
    >
      {!data?.available || models.length === 0 ? (
        <div className="term-card p-10 text-center text-[14px]" style={{ color: "var(--muted)" }}>
          No completed benchmark results found in <code>experiments/benchmark_summary.json</code> yet. Run{" "}
          <code>python -m ml.training.experiments</code> to generate real metrics.
        </div>
      ) : (
        <div className="flex flex-col gap-6">
          {/* Head-to-head comparison table */}
          <div className="term-card overflow-hidden">
            <div className="px-5 py-4 flex flex-wrap items-center justify-between gap-2" style={{ borderBottom: "1px solid var(--border)" }}>
              <h2 className="text-[15px] font-semibold">Architecture benchmark comparison (held-out test &amp; cross-dataset)</h2>
              <span className="text-[12px] num" style={{ color: "var(--muted)" }}>
                img {bench.config?.img_size}px · {bench.config?.epochs} ep · {bench.config?.hardware_device?.toUpperCase()}
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="term-table">
                <thead>
                  <tr>
                    <th>Model architecture</th>
                    <th>Backbone</th>
                    <th className="num">Params (M)</th>
                    <th className="num">Thresh</th>
                    <th className="num">Test Dice</th>
                    <th className="num">Forged Dice</th>
                    <th className="num">Test IoU</th>
                    <th className="num">Boundary F1</th>
                    <th className="num">Px AUROC</th>
                    <th className="num">Img AUROC</th>
                    <th className="num">Cross-DS Dice</th>
                  </tr>
                </thead>
                <tbody>
                  {models.map((m) => (
                    <tr
                      key={m.arch}
                      className="cursor-pointer hover:bg-[#1a1920]"
                      style={{ background: selectedArch === m.arch ? "#1c222d" : undefined }}
                      onClick={() => setSelectedArch(m.arch)}
                    >
                      <td className="font-medium text-white">{m.display_name || m.arch}</td>
                      <td style={{ color: "var(--muted)" }}>{m.backbone}</td>
                      <td className="num">{fmtScore(m.params_m, 2)}</td>
                      <td className="num">{fmtScore(m.optimal_threshold, 2)}</td>
                      <td className="num font-medium">{fmtScore(m.test_metrics?.overall?.dice, 4)}</td>
                      <td className="num" style={{ color: "var(--accent)" }}>{fmtScore(m.test_metrics?.forged_only?.dice, 4)}</td>
                      <td className="num">{fmtScore(m.test_metrics?.overall?.iou, 4)}</td>
                      <td className="num">{fmtScore(m.test_metrics?.overall?.boundary_f1, 4)}</td>
                      <td className="num">{fmtScore(m.test_metrics?.overall?.pixel_auroc, 4)}</td>
                      <td className="num">{fmtScore(m.test_metrics?.image_level?.auroc, 4)}</td>
                      <td className="num">{fmtScore(m.cross_dataset_metrics?.overall?.dice, 4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Training curves & per-category breakdown */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-6 term-card p-5">
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-[15px] font-semibold">Training &amp; validation curve</h2>
                <span className="text-[12px]" style={{ color: "var(--muted)" }}>
                  {activeModel?.display_name || activeModel?.arch}
                </span>
              </div>
              <ResponsiveContainer width="100%" height={240}>
                <LineChart data={history} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                  <CartesianGrid stroke="#2b2b2b" vertical={false} />
                  <XAxis dataKey="epoch" tick={{ fill: "#989aa0", fontSize: 12 }} axisLine={false} tickLine={false} />
                  <YAxis tick={{ fill: "#989aa0", fontSize: 12 }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={{ background: "#131217", border: "1px solid #3a3a3e", borderRadius: 6, fontSize: 12 }} />
                  <Line type="linear" dataKey="val_dice" name="Val Dice (Overall)" stroke="#4a8ad6" strokeWidth={2} dot={false} />
                  <Line type="linear" dataKey="val_forged_dice" name="Val Forged Dice" stroke="#e5566f" strokeWidth={2} dot={false} />
                  <Line type="linear" dataKey="train_loss" name="Train Loss" stroke="#989aa0" strokeWidth={1.5} strokeDasharray="4 4" dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div className="lg:col-span-6 term-card p-5">
              <h2 className="text-[15px] font-semibold mb-4">Per-manipulation-category test Dice ({activeModel?.arch})</h2>
              {perCat.length === 0 ? (
                <div className="h-[240px] flex items-center justify-center text-[13px]" style={{ color: "var(--muted)" }}>
                  Per-category breakdown unavailable.
                </div>
              ) : (
                <ResponsiveContainer width="100%" height={240}>
                  <BarChart data={perCat} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                    <CartesianGrid stroke="#2b2b2b" vertical={false} />
                    <XAxis dataKey="category" tick={{ fill: "#989aa0", fontSize: 11 }} axisLine={false} tickLine={false} />
                    <YAxis domain={[0, 1]} tick={{ fill: "#989aa0", fontSize: 12 }} axisLine={false} tickLine={false} />
                    <Tooltip contentStyle={{ background: "#131217", border: "1px solid #3a3a3e", borderRadius: 6, fontSize: 12 }} />
                    <Bar dataKey="dice" name="Dice / F1" fill="#4a8ad6" radius={[2, 2, 0, 0]} maxBarSize={42} />
                  </BarChart>
                </ResponsiveContainer>
              )}
            </div>
          </div>

          {/* Ablation study table */}
          {ablations.length > 0 && (
            <div className="term-card overflow-hidden">
              <div className="px-5 py-4" style={{ borderBottom: "1px solid var(--border)" }}>
                <h2 className="text-[15px] font-semibold">Ablation study &amp; loss-objective tuning</h2>
              </div>
              <div className="overflow-x-auto">
                <table className="term-table">
                  <thead>
                    <tr>
                      <th>Configuration</th>
                      <th className="num">Test Dice</th>
                      <th className="num">Forged Dice</th>
                      <th className="num">Test IoU</th>
                      <th className="num">Boundary F1</th>
                      <th className="num">Cross-DS Dice</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ablations.map((a) => (
                      <tr key={a.run_id || a.arch}>
                        <td className="font-medium text-white">{a.display_name || a.run_id}</td>
                        <td className="num">{fmtScore(a.test_metrics?.overall?.dice, 4)}</td>
                        <td className="num">{fmtScore(a.test_metrics?.forged_only?.dice, 4)}</td>
                        <td className="num">{fmtScore(a.test_metrics?.overall?.iou, 4)}</td>
                        <td className="num">{fmtScore(a.test_metrics?.overall?.boundary_f1, 4)}</td>
                        <td className="num">{fmtScore(a.cross_dataset_metrics?.overall?.dice, 4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Robustness degradation evaluation */}
          {robustness.length > 0 && (
            <div className="term-card p-5">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                <h2 className="text-[15px] font-semibold">Robustness evaluation under realistic degradations</h2>
                <span className="text-[12px] num" style={{ color: "var(--muted)" }}>
                  {data.robustness.model} · n={data.robustness.n_test_samples} test images
                </span>
              </div>
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={robustness} margin={{ top: 8, right: 16, left: -12, bottom: 28 }}>
                  <CartesianGrid stroke="#2b2b2b" vertical={false} />
                  <XAxis dataKey="condition" tick={{ fill: "#989aa0", fontSize: 11 }} angle={-22} textAnchor="end" interval={0} axisLine={false} tickLine={false} />
                  <YAxis domain={[0, 1]} tick={{ fill: "#989aa0", fontSize: 12 }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={{ background: "#131217", border: "1px solid #3a3a3e", borderRadius: 6, fontSize: 12 }} />
                  <Bar dataKey="dice" name="Overall Dice" fill="#4a8ad6" radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}

          {/* Qualitative & Failure-case panels */}
          {(qualBest.length > 0 || qualFail.length > 0) && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
              <div className="term-card p-5">
                <h2 className="text-[15px] font-semibold mb-1">Top qualitative localizations</h2>
                <p className="text-[12px] mb-4" style={{ color: "var(--muted)" }}>
                  Columns: Original | Ground-Truth Mask | Probability Heatmap | Error (TP green · FP red · FN blue)
                </p>
                <div className="flex flex-col gap-3">
                  {qualBest.map((c) => (
                    <div key={c.filename} className="rounded overflow-hidden" style={{ border: "1px solid var(--border)" }}>
                      <img src={`/api/qualitative/${c.filename}`} alt={c.sample_id} className="w-full block" />
                    </div>
                  ))}
                </div>
              </div>

              <div className="term-card p-5">
                <h2 className="text-[15px] font-semibold mb-1">Failure-case analysis</h2>
                <p className="text-[12px] mb-4" style={{ color: "var(--muted)" }}>
                  Lowest-overlap test &amp; cross-dataset examples inspected for domain shift and subtle tampering limits.
                </p>
                <div className="flex flex-col gap-3">
                  {qualFail.map((c) => (
                    <div key={c.filename} className="rounded overflow-hidden" style={{ border: "1px solid var(--border)" }}>
                      <img src={`/api/qualitative/${c.filename}`} alt={c.sample_id} className="w-full block" />
                      <div className="px-3 py-1.5 text-[11px]" style={{ color: "var(--muted)", background: "#100f14" }}>
                        {c.diagnosis} · Dice {fmtScore(c.dice, 3)}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </AppShell>
  );
}
