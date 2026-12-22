import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { FileDown } from "lucide-react";
import AppShell from "../components/AppShell";
import { api, authPillClass, fmtLabel, fmtPct } from "../api";

export default function ReportsPage() {
  const { id } = useParams();
  const [list, setList] = useState([]);
  const [active, setActive] = useState(null);

  useEffect(() => {
    api.listAnalyses({ limit: 30 }).then((res) => {
      const items = res.items || [];
      setList(items);
      if (id) {
        const hit = items.find((x) => x.id === id);
        if (hit) setActive(hit);
        else api.getAnalysis(id).then(setActive).catch(() => {});
      } else if (items.length > 0) {
        setActive(items[0]);
      }
    }).catch(() => {});
  }, [id]);

  return (
    <AppShell
      title="Forensic Report Generation"
      subtitle="Structured PDF case reports embedding metadata, SHA-256 chain-of-custody hash, visual evidence plates, and detection limitations."
      actions={
        active && (
          <a href={active.report_url} className="term-btn term-btn-primary">
            <FileDown size={14} />
            Download PDF report
          </a>
        )
      }
    >
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-4 term-card overflow-hidden h-fit">
          <div className="px-4 py-3 text-[13px] font-semibold" style={{ borderBottom: "1px solid var(--border)" }}>
            Analyzed cases ({list.length})
          </div>
          {list.length === 0 ? (
            <div className="p-6 text-[13px]" style={{ color: "var(--muted)" }}>
              No cases available. <Link to="/upload" className="underline text-white">Upload an image</Link>.
            </div>
          ) : (
            <div className="max-h-[540px] overflow-y-auto divide-y divide-[#1b1a1f]">
              {list.map((r) => (
                <button
                  key={r.id}
                  onClick={() => setActive(r)}
                  className="w-full text-left px-4 py-3 transition-colors hover:bg-[#1c1b22] cursor-pointer"
                  style={{
                    background: active?.id === r.id ? "#1f222a" : "transparent",
                    border: "none",
                    borderLeft: active?.id === r.id ? "2px solid var(--accent)" : "2px solid transparent",
                  }}
                >
                  <div className="text-[13px] font-medium truncate text-white">{r.filename}</div>
                  <div className="flex items-center justify-between mt-1 text-[12px]" style={{ color: "var(--muted)" }}>
                    <span>{fmtLabel(r.prediction.authenticity_label)}</span>
                    <span className="num">{fmtPct(r.prediction.manipulated_percent, 1)} manip.</span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="lg:col-span-8">
          {!active ? (
            <div className="term-card p-10 text-center text-[13px]" style={{ color: "var(--muted)" }}>
              Select a case to preview its forensic PDF report.
            </div>
          ) : (
            <div className="term-card p-6 flex flex-col gap-5">
              <div className="flex flex-wrap items-start justify-between gap-4 pb-4" style={{ borderBottom: "1px solid var(--border)" }}>
                <div>
                  <h2 className="text-[18px] font-semibold">Report #{active.id} — {active.filename}</h2>
                  <p className="text-[12px] num mt-1" style={{ color: "var(--muted)" }}>
                    SHA-256: {active.file_sha256}
                  </p>
                </div>
                <span className={`status-pill ${authPillClass(active.prediction.authenticity_label)}`}>
                  {fmtLabel(active.prediction.authenticity_label)}
                </span>
              </div>

              <div
                className="px-4 py-3 rounded text-[12px] leading-relaxed"
                style={{ background: "var(--pill-negative-bg)", color: "var(--pill-negative-ink)", border: "1px solid #592632" }}
              >
                <strong>Probabilistic Notice:</strong> Automated manipulation predictions are statistical forensic indicators, never definitive proof of authenticity or tampering. Corroborate with source provenance and domain expertise.
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-[12px]">
                <div className="p-3 rounded" style={{ background: "#100f14", border: "1px solid var(--border)" }}>
                  <div style={{ color: "var(--muted)" }}>Model version</div>
                  <div className="mt-1 font-medium truncate">{active.model.version}</div>
                </div>
                <div className="p-3 rounded" style={{ background: "#100f14", border: "1px solid var(--border)" }}>
                  <div style={{ color: "var(--muted)" }}>Dimensions</div>
                  <div className="mt-1 num font-medium">{active.dimensions.original_width}×{active.dimensions.original_height}</div>
                </div>
                <div className="p-3 rounded" style={{ background: "#100f14", border: "1px solid var(--border)" }}>
                  <div style={{ color: "var(--muted)" }}>Manipulated area</div>
                  <div className="mt-1 num font-medium">{fmtPct(active.prediction.manipulated_percent, 2)}</div>
                </div>
                <div className="p-3 rounded" style={{ background: "#100f14", border: "1px solid var(--border)" }}>
                  <div style={{ color: "var(--muted)" }}>Category estimate</div>
                  <div className="mt-1 font-medium">{fmtLabel(active.prediction.manipulation_type)}</div>
                </div>
              </div>

              <div>
                <h3 className="text-[13px] font-semibold mb-3">Embedded visual evidence plates</h3>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                  {[
                    ["original", "Original"],
                    ["mask", "Binary mask"],
                    ["heatmap", "Probability heatmap"],
                    ["overlay", "Overlay + regions"],
                    ["ela", "ELA residual"],
                    ["gradcam", "Grad-CAM++ (XAI)"],
                  ].map(([key, label]) => (
                    <div key={key} className="rounded overflow-hidden" style={{ border: "1px solid var(--border)", background: "#0b0b0e" }}>
                      <img src={active.layers[key]} alt={label} className="w-full aspect-[4/3] object-contain" />
                      <div className="px-2 py-1.5 text-[11px]" style={{ color: "var(--muted)", background: "#100f14" }}>
                        {label}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </AppShell>
  );
}
