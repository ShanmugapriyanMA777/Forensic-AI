import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Layers, Play, Upload as UploadIcon } from "lucide-react";
import AppShell from "../components/AppShell";
import { api, fmtLabel, fmtPct } from "../api";

export default function UploadPage() {
  const navigate = useNavigate();
  const inputRef = useRef(null);
  const [files, setFiles] = useState([]);
  const [mode, setMode] = useState("single");
  const [threshold, setThreshold] = useState("");
  const [useTta, setUseTta] = useState(true);
  const [dragOver, setDragOver] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [batchJob, setBatchJob] = useState(null);
  const [samples, setSamples] = useState([]);
  const [sampleBusyId, setSampleBusyId] = useState("");

  useEffect(() => {
    api.listSamples().then((r) => setSamples(r.items || [])).catch(() => {});
  }, []);

  useEffect(() => {
    if (!batchJob || batchJob.status === "completed" || batchJob.status === "failed") return;
    const t = setInterval(async () => {
      try {
        const st = await api.getBatchStatus(batchJob.batch_id);
        setBatchJob(st);
      } catch {
        // stop polling on transient fail
      }
    }, 1500);
    return () => clearInterval(t);
  }, [batchJob]);

  const onFilesPicked = (list) => {
    const arr = Array.from(list || []);
    setError("");
    if (mode === "single") {
      setFiles(arr.slice(0, 1));
    } else {
      setFiles(arr.slice(0, 12));
    }
  };

  const handleAnalyze = async () => {
    if (files.length === 0) {
      setError("Select at least one image file.");
      return;
    }
    setSubmitting(true);
    setError("");
    try {
      const threshVal = threshold === "" ? undefined : Number(threshold);
      if (mode === "single" || files.length === 1) {
        const res = await api.analyzeFile(files[0], { threshold: threshVal, useTta });
        navigate(`/viewer/${res.id}`);
      } else {
        const job = await api.analyzeBatch(files, { threshold: threshVal });
        setBatchJob({ ...job, completed_files: 0, failed_files: 0, analysis_ids: [], errors: [] });
      }
    } catch (err) {
      setError(err.message || "Analysis failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleRunSample = async (sampleId) => {
    setSampleBusyId(sampleId);
    setError("");
    try {
      const res = await api.analyzeSample(sampleId);
      navigate(`/viewer/${res.id}`);
    } catch (err) {
      setError(err.message || "Failed to analyze evaluation sample.");
    } finally {
      setSampleBusyId("");
    }
  };

  return (
    <AppShell
      title="Image Upload Workspace"
      subtitle="Submit single or batch images (JPEG, PNG, TIFF, BMP, WebP up to 20 MB) for pixel-level manipulation localization."
    >
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Upload dropzone + options */}
        <div className="lg:col-span-8 flex flex-col gap-5">
          <div className="term-card p-6">
            <div className="flex items-center gap-6 mb-5" style={{ borderBottom: "1px solid var(--border)" }}>
              <button type="button" className="term-tab" data-active={mode === "single"} onClick={() => { setMode("single"); setFiles((f) => f.slice(0, 1)); }}>
                Single image
              </button>
              <button type="button" className="term-tab" data-active={mode === "batch"} onClick={() => setMode("batch")}>
                Batch upload (max 12)
              </button>
            </div>

            <div
              onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                onFilesPicked(e.dataTransfer.files);
              }}
              onClick={() => inputRef.current?.click()}
              className="flex flex-col items-center justify-center text-center cursor-pointer transition-colors px-6 py-12 rounded-md"
              style={{
                border: `1px dashed ${dragOver ? "var(--accent)" : "var(--control)"}`,
                background: dragOver ? "#1a1f28" : "#100f14",
              }}
            >
              <UploadIcon size={24} style={{ color: dragOver ? "var(--accent)" : "var(--muted)" }} />
              <div className="text-[14px] font-medium mt-3">
                Drop {mode === "single" ? "a photograph" : "up to 12 photographs"} here, or click to browse
              </div>
              <div className="text-[12px] mt-1" style={{ color: "var(--muted)" }}>
                Validated by file magic bytes, resolution bounds, and SHA-256 chain-of-custody hashing
              </div>
              <input
                ref={inputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp,image/bmp,image/tiff"
                multiple={mode === "batch"}
                className="hidden"
                onChange={(e) => onFilesPicked(e.target.files)}
              />
            </div>

            {files.length > 0 && (
              <div className="mt-4 flex flex-col gap-2">
                {files.map((f, i) => (
                  <div
                    key={`${f.name}-${i}`}
                    className="flex items-center justify-between px-3 py-2 rounded text-[13px]"
                    style={{ background: "#100f14", border: "1px solid var(--border)" }}
                  >
                    <span className="truncate">{f.name}</span>
                    <span className="num text-[12px] shrink-0 ml-3" style={{ color: "var(--muted)" }}>
                      {(f.size / 1024).toFixed(1)} KB
                    </span>
                  </div>
                ))}
              </div>
            )}

            {error && (
              <div className="mt-4 text-[13px] px-3 py-2 rounded" style={{ background: "var(--pill-negative-bg)", color: "var(--pill-negative-ink)" }}>
                {error}
              </div>
            )}

            <div className="mt-5 flex flex-wrap items-center justify-between gap-4 pt-4" style={{ borderTop: "1px solid var(--border)" }}>
              <div className="flex flex-wrap items-center gap-5 text-[13px]">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={useTta}
                    onChange={(e) => setUseTta(e.target.checked)}
                    disabled={mode === "batch"}
                  />
                  <span>Multi-scale flip TTA</span>
                </label>
                <label className="flex items-center gap-2">
                  <span style={{ color: "var(--muted)" }}>Threshold override</span>
                  <input
                    type="number"
                    min="0.05"
                    max="0.95"
                    step="0.05"
                    placeholder="auto"
                    value={threshold}
                    onChange={(e) => setThreshold(e.target.value)}
                    className="term-input w-24 h-8"
                  />
                </label>
              </div>
              <button
                onClick={handleAnalyze}
                disabled={submitting || files.length === 0}
                className="term-btn term-btn-primary h-9 px-5"
              >
                <Play size={14} />
                {submitting ? "Running PyTorch inference..." : mode === "single" ? "Run forensic analysis" : "Start batch job"}
              </button>
            </div>
          </div>

          {batchJob && (
            <div className="term-card p-5">
              <div className="flex items-center justify-between mb-3">
                <h2 className="text-[15px] font-semibold">Batch job {batchJob.batch_id}</h2>
                <span className={`status-pill ${batchJob.status === "completed" ? "pill-pos" : "pill-neu"}`}>
                  {fmtLabel(batchJob.status)}
                </span>
              </div>
              <div className="w-full h-2 rounded overflow-hidden" style={{ background: "#232229" }}>
                <div
                  className="h-full transition-[width] duration-300"
                  style={{
                    width: `${batchJob.total_files ? ((batchJob.completed_files + batchJob.failed_files) / batchJob.total_files) * 100 : 0}%`,
                    background: "var(--accent)",
                  }}
                />
              </div>
              <div className="mt-2 text-[12px] num" style={{ color: "var(--muted)" }}>
                Completed {batchJob.completed_files} / {batchJob.total_files} · Failed {batchJob.failed_files}
              </div>
              {batchJob.analysis_ids?.length > 0 && (
                <div className="mt-3 flex flex-wrap gap-2">
                  {batchJob.analysis_ids.map((id) => (
                    <button key={id} className="term-btn h-8 text-[12px]" onClick={() => navigate(`/viewer/${id}`)}>
                      Inspect {id.slice(0, 8)}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right info column */}
        <div className="lg:col-span-4 term-card p-5 h-fit">
          <div className="flex items-center gap-2 mb-3">
            <Layers size={16} style={{ color: "var(--accent)" }} />
            <h2 className="text-[15px] font-semibold">Artifacts generated per image</h2>
          </div>
          <ul className="flex flex-col gap-2.5 text-[13px]" style={{ color: "var(--muted)" }}>
            <li>Refined binary mask &amp; raw float probability map</li>
            <li>Tri-map (authentic, uncertain boundary, manipulated)</li>
            <li>Heatmap, contour overlay &amp; connected-region boxes</li>
            <li>Error Level Analysis (multi-quality JPEG residual)</li>
            <li>2D FFT log spectrum &amp; 8×8 DCT high-frequency ratio</li>
            <li>SRM 5-kernel noise residual, local noise &amp; CFA map</li>
            <li>Grad-CAM++ &amp; Transformer attention (labeled XAI)</li>
            <li>Embedded ReportLab PDF forensic report</li>
          </ul>
          <p className="mt-5 pt-4 text-[12px] leading-relaxed" style={{ color: "var(--faint)", borderTop: "1px solid var(--border)" }}>
            All inference executes against the active PyTorch checkpoint on disk. Placeholder or randomized masks are disabled.
          </p>
        </div>
      </div>

      {/* Held-out benchmark samples with real GT masks */}
      <section className="mt-8">
        <div className="flex items-end justify-between mb-4">
          <div>
            <h2 className="text-[17px] font-semibold text-white">Held-out benchmark evaluation samples</h2>
            <p className="text-[13px] mt-0.5" style={{ color: "var(--muted)" }}>
              Run live model inference on unseen test images and compare the prediction directly against their verified ground-truth mask.
            </p>
          </div>
          <span className="text-[12px] num" style={{ color: "var(--muted)" }}>
            {samples.length} samples indexed
          </span>
        </div>

        {samples.length === 0 ? (
          <div className="term-card p-8 text-center text-[13px]" style={{ color: "var(--muted)" }}>
            No processed benchmark evaluation samples found yet.
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {samples.map((s) => (
              <div key={s.sample_id} className="term-card overflow-hidden flex flex-col">
                <div className="aspect-[4/3] w-full overflow-hidden" style={{ background: "#0b0b0e" }}>
                  <img src={s.image_url} alt={s.sample_id} className="w-full h-full object-cover" loading="lazy" />
                </div>
                <div className="p-3.5 flex-1 flex flex-col justify-between gap-3">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-medium truncate">{s.dataset}</span>
                      <span className={`status-pill ${s.label === 1 ? "pill-neg" : "pill-pos"}`}>
                        {s.label === 1 ? "Forged" : "Authentic"}
                      </span>
                    </div>
                    <div className="text-[12px] mt-1 num" style={{ color: "var(--muted)" }}>
                      {fmtLabel(s.category)} · GT {fmtPct((s.mask_ratio || 0) * 100, 1)}
                    </div>
                  </div>
                  <button
                    onClick={() => handleRunSample(s.sample_id)}
                    disabled={sampleBusyId === s.sample_id}
                    className="term-btn w-full h-8 text-[12px]"
                  >
                    {sampleBusyId === s.sample_id ? "Analyzing..." : "Analyze with GT mask"}
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </AppShell>
  );
}
