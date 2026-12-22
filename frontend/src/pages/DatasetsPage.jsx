import { useEffect, useState } from "react";
import AppShell from "../components/AppShell";
import { api, fmtLabel } from "../api";

export default function DatasetsPage() {
  const [info, setInfo] = useState(null);

  useEffect(() => {
    api.datasetsInfo().then(setInfo).catch(() => {});
  }, []);

  const audit = info?.local_audit;
  const catalog = info?.catalog || [];

  return (
    <AppShell
      title="Dataset Information & Hygiene Audit"
      subtitle="Verified public source documentation, licensing terms, mask availability, and live leakage checks on the active training corpus."
    >
      {audit && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 mb-6">
          <div className="lg:col-span-4 term-card p-5">
            <h2 className="text-[14px] font-semibold mb-3">Active local corpus</h2>
            <div className="text-[30px] font-semibold num">{audit.total_samples}</div>
            <div className="text-[12px] mt-1" style={{ color: "var(--muted)" }}>
              Deduplicated real image + binary mask pairs
            </div>
            <div className="mt-4 pt-3 flex flex-col gap-2 text-[12px]" style={{ borderTop: "1px solid var(--border)" }}>
              {Object.entries(audit.splits || {}).map(([sp, cnt]) => (
                <div key={sp} className="flex justify-between">
                  <span style={{ color: "var(--muted)" }}>{fmtLabel(sp)} split</span>
                  <span className="num font-medium">{cnt}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="lg:col-span-4 term-card p-5">
            <h2 className="text-[14px] font-semibold mb-3">Data leakage checks</h2>
            <div className="flex flex-col gap-3 text-[13px]">
              {Object.entries(audit.leakage_checks || {}).map(([k, v]) => (
                <div key={k} className="flex items-center justify-between pb-2" style={{ borderBottom: "1px solid var(--rule)" }}>
                  <span>{fmtLabel(k)} overlap</span>
                  <span className={`status-pill ${v.passed ? "pill-pos" : "pill-neg"}`}>
                    {v.passed ? "0 overlaps (pass)" : "Leak detected"}
                  </span>
                </div>
              ))}
            </div>
            {audit.mask_ratio_stats && (
              <div className="mt-4 text-[12px] num" style={{ color: "var(--muted)" }}>
                Forged mask area: min {(audit.mask_ratio_stats.min * 100).toFixed(2)}% · median {(audit.mask_ratio_stats.median * 100).toFixed(1)}% · max {(audit.mask_ratio_stats.max * 100).toFixed(1)}%
              </div>
            )}
          </div>

          <div className="lg:col-span-4 term-card p-5">
            <h2 className="text-[14px] font-semibold mb-3">Ingested categories</h2>
            <div className="flex flex-col gap-2 text-[12px]">
              {Object.entries(audit.categories || {}).map(([cat, cnt]) => (
                <div key={cat} className="flex justify-between items-baseline">
                  <span style={{ color: "var(--muted)" }}>{fmtLabel(cat)}</span>
                  <span className="num font-medium">{cnt}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      <div className="term-card overflow-hidden">
        <div className="px-5 py-4" style={{ borderBottom: "1px solid var(--border)" }}>
          <h2 className="text-[15px] font-semibold">Evaluated image-forensics benchmark registry</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="term-table">
            <thead>
              <tr>
                <th>Dataset</th>
                <th>Official source / mirror</th>
                <th>Access</th>
                <th>License / permitted use</th>
                <th>GT masks</th>
                <th>Categories</th>
                <th>Key limitations</th>
              </tr>
            </thead>
            <tbody>
              {catalog.map((d) => (
                <tr key={d.name}>
                  <td className="font-medium text-white whitespace-nowrap">{d.name}</td>
                  <td className="text-[12px]" style={{ color: "var(--muted)" }}>{d.source}</td>
                  <td className="text-[12px] whitespace-nowrap">{d.availability}</td>
                  <td className="text-[12px]" style={{ color: "var(--muted)" }}>{d.license}</td>
                  <td className="text-[12px] whitespace-nowrap">{d.masks}</td>
                  <td className="text-[12px]">{d.categories}</td>
                  <td className="text-[12px]" style={{ color: "var(--muted)" }}>{d.limitations}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </AppShell>
  );
}
