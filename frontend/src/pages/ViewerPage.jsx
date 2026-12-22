import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { FileDown, MoveHorizontal, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import AppShell from "../components/AppShell";
import { api, authPillClass, fmtLabel, fmtPct, fmtScore } from "../api";

const LOC_LAYERS = [
  { id: "overlay", label: "Overlay" },
  { id: "heatmap", label: "Heatmap" },
  { id: "mask", label: "Predicted Mask" },
  { id: "live_thresh", label: "Live Threshold" },
  { id: "trimap", label: "Tri-Map" },
  { id: "confidence", label: "Confidence" },
  { id: "split", label: "Side-by-Side" },
  { id: "original", label: "Original" },
];

const SIGNAL_LAYERS = [
  { id: "ela", label: "ELA (JPEG)" },
  { id: "fft", label: "2D FFT" },
  { id: "srm", label: "SRM Residual" },
  { id: "noise", label: "Local Noise" },
  { id: "dct", label: "8×8 DCT HF" },
  { id: "cfa", label: "CFA Periodicity" },
];

const XAI_LAYERS = [
  { id: "gradcam", label: "Grad-CAM++ (XAI)" },
  { id: "attention", label: "Transformer Attention (XAI)" },
];

export default function ViewerPage() {
  const { id } = useParams();
  const [analysis, setAnalysis] = useState(null);
  const [recentList, setRecentList] = useState([]);
  const [layer, setLayer] = useState("overlay");
  const [opacity, setOpacity] = useState(0.75);
  const [threshold, setThreshold] = useState(0.5);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const panStart = useRef({ x: 0, y: 0, px: 0, py: 0 });
  const [splitPct, setSplitPct] = useState(50);
  const [selectedRegion, setSelectedRegion] = useState(null);
  const [hoverInfo, setHoverInfo] = useState(null);
  const [error, setError] = useState("");
  const [liveStats, setLiveStats] = useState(null);

  // Offscreen probability buffer decoded from lossless grayscale prob.png
  const probDataRef = useRef({ width: 0, height: 0, probs: null });
  const liveCanvasRef = useRef(null);
  const imgContainerRef = useRef(null);

  useEffect(() => {
    setError("");
    if (!id) {
      api.listAnalyses({ limit: 8 }).then((r) => {
        setRecentList(r.items || []);
        if (r.items?.[0]) {
          setAnalysis(r.items[0]);
          setThreshold(r.items[0].prediction?.threshold_used ?? 0.5);
        }
      }).catch((e) => setError(e.message));
      return;
    }
    api.getAnalysis(id).then((rec) => {
      setAnalysis(rec);
      setThreshold(rec.prediction?.threshold_used ?? 0.5);
      setZoom(1);
      setPan({ x: 0, y: 0 });
      setSelectedRegion(null);
    }).catch((e) => setError(e.message));
  }, [id]);

  // Load lossless raw prob.png into Float32Array for instant pixel hover & live threshold mask
  useEffect(() => {
    if (!analysis?.layers?.prob) return;
    probDataRef.current = { width: 0, height: 0, probs: null };
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = img.width;
      c.height = img.height;
      const ctx = c.getContext("2d");
      ctx.drawImage(img, 0, 0);
      const idata = ctx.getImageData(0, 0, img.width, img.height).data;
      const probs = new Float32Array(img.width * img.height);
      for (let i = 0; i < probs.length; i++) {
        probs[i] = idata[i * 4] / 255.0;
      }
      probDataRef.current = { width: img.width, height: img.height, probs };
      recomputeLiveCanvas(threshold, probs, img.width, img.height);
    };
    img.src = analysis.layers.prob;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysis?.id]);

  const recomputeLiveCanvas = (th, probsArr, w, h) => {
    const p = probsArr || probDataRef.current.probs;
    const width = w || probDataRef.current.width;
    const height = h || probDataRef.current.height;
    if (!p || !width || !height) return;

    const margin = 0.12;
    const lo = Math.max(0.05, th - margin);
    const hi = Math.min(0.95, th + margin);
    let manip = 0;
    let uncert = 0;
    for (let i = 0; i < p.length; i++) {
      const v = p[i];
      if (v >= th) manip++;
      else if (v >= lo && v < hi) uncert++;
    }
    setLiveStats({
      manipulatedPct: (100 * manip) / p.length,
      uncertainPct: (100 * uncert) / p.length,
      authenticPct: Math.max(0, 100 - (100 * (manip + uncert)) / p.length),
    });

    const canvas = liveCanvasRef.current;
    if (!canvas) return;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    const out = ctx.createImageData(width, height);
    const d = out.data;
    for (let i = 0; i < p.length; i++) {
      const v = p[i];
      const o = i * 4;
      if (v >= th) {
        d[o] = 229;
        d[o + 1] = 86;
        d[o + 2] = 111;
        d[o + 3] = Math.round(210 * opacity);
      } else if (v >= lo && v < hi) {
        d[o] = 217;
        d[o + 1] = 164;
        d[o + 2] = 65;
        d[o + 3] = Math.round(135 * opacity);
      } else {
        d[o + 3] = 0;
      }
    }
    ctx.putImageData(out, 0, 0);
  };

  useEffect(() => {
    recomputeLiveCanvas(threshold);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [threshold, opacity, layer]);

  const handleMouseMoveImage = (e) => {
    const rect = imgContainerRef.current?.getBoundingClientRect();
    const pd = probDataRef.current;
    if (!rect || !pd.probs || !pd.width || !pd.height) return;
    const rx = (e.clientX - rect.left) / rect.width;
    const ry = (e.clientY - rect.top) / rect.height;
    if (rx < 0 || rx > 1 || ry < 0 || ry > 1) {
      setHoverInfo(null);
      return;
    }
    const px = Math.min(pd.width - 1, Math.max(0, Math.floor(rx * pd.width)));
    const py = Math.min(pd.height - 1, Math.max(0, Math.floor(ry * pd.height)));
    const prob = pd.probs[py * pd.width + px];
    const conf = Math.min(1, 2 * Math.abs(prob - 0.5));
    const margin = 0.12;
    const cls = prob >= threshold ? "Manipulated" : prob >= Math.max(0.05, threshold - margin) ? "Uncertain" : "Authentic";
    setHoverInfo({ x: px, y: py, prob, conf, cls });
  };

  const typeProbRows = useMemo(() => {
    const tp = analysis?.prediction?.type_probabilities || {};
    return Object.entries(tp)
      .map(([k, v]) => ({ name: fmtLabel(k), val: Number(v) }))
      .sort((a, b) => b.val - a.val)
      .slice(0, 6);
  }, [analysis]);

  const availableXai = useMemo(
    () => XAI_LAYERS.filter((l) => Boolean(analysis?.layers?.[l.id])),
    [analysis]
  );

  if (error) {
    return (
      <AppShell title="Manipulation Localization Viewer">
        <div className="term-card p-6 text-[13px]" style={{ color: "var(--pill-negative-ink)" }}>
          {error} — <Link to="/upload" className="underline text-white">Upload a new image</Link>.
        </div>
      </AppShell>
    );
  }

  if (!analysis) {
    return (
      <AppShell
        title="Manipulation Localization Viewer"
        subtitle="Select an analyzed case or upload a new photograph to inspect pixel-level evidence."
      >
        <div className="term-card p-8 text-center text-[13px]" style={{ color: "var(--muted)" }}>
          {recentList.length === 0 ? (
            <>No completed forensic analyses yet. <Link to="/upload" className="underline text-white">Go to Upload Workspace</Link>.</>
          ) : "Loading forensic layers..."}
        </div>
      </AppShell>
    );
  }

  const p = analysis.prediction;
  const activeSrc =
    layer === "split" || layer === "live_thresh"
      ? analysis.layers.original
      : analysis.layers[layer] || analysis.layers.overlay;
  const isXaiLayer = layer === "gradcam" || layer === "attention";

  return (
    <AppShell
      title={analysis.filename}
      subtitle={`Case ${analysis.id} · ${analysis.dimensions.original_width}×${analysis.dimensions.original_height} px · ${analysis.model.version} (${analysis.model.inference_ms} ms)`}
      actions={
        <>
          <span className={`status-pill ${authPillClass(p.authenticity_label)}`}>
            {fmtLabel(p.authenticity_label)} · {fmtPct(p.authenticity_confidence * 100, 1)}
          </span>
          <a href={analysis.report_url} className="term-btn term-btn-primary">
            <FileDown size={14} />
            PDF report
          </a>
        </>
      }
    >
      {/* Warning banners for honest uncertainty / OOD / whole-image guards */}
      {(p.ood_flag || p.whole_image_warning) && (
        <div
          className="mb-4 px-4 py-2.5 rounded text-[13px] flex flex-wrap items-center gap-x-6 gap-y-1"
          style={{ background: "var(--pill-warning-bg)", color: "var(--pill-warning-ink)", border: "1px solid #59471b" }}
        >
          {p.ood_flag && (
            <span>Out-of-distribution signal flagged (energy {fmtScore(p.ood_energy_score, 2)}). Treat category assignment cautiously.</span>
          )}
          {p.whole_image_warning && (
            <span>Broad-frame mask warning: large portion exceeds threshold with low spatial contrast.</span>
          )}
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Main Interactive Canvas Column */}
        <div className="xl:col-span-8 flex flex-col gap-4">
          <div className="term-card overflow-hidden">
            {/* Layer groups strip */}
            <div className="px-4 py-2.5 flex flex-col gap-2" style={{ borderBottom: "1px solid var(--border)", background: "#100f14" }}>
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                {LOC_LAYERS.map((l) => (
                  <button
                    key={l.id}
                    type="button"
                    className="term-tab text-[12px]"
                    data-active={layer === l.id}
                    onClick={() => setLayer(l.id)}
                  >
                    {l.label}
                  </button>
                ))}
                {analysis.has_gt_mask && (
                  <button
                    type="button"
                    className="term-tab text-[12px]"
                    data-active={layer === "ground_truth"}
                    onClick={() => setLayer("ground_truth")}
                  >
                    Ground Truth
                  </button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-x-5 gap-y-1 pt-1" style={{ borderTop: "1px solid var(--rule)" }}>
                <span className="text-[11px]" style={{ color: "var(--faint)" }}>Signals:</span>
                {SIGNAL_LAYERS.map((l) => (
                  <button
                    key={l.id}
                    type="button"
                    className="term-tab text-[12px] py-1"
                    data-active={layer === l.id}
                    onClick={() => setLayer(l.id)}
                  >
                    {l.label}
                  </button>
                ))}
                <span className="text-[11px] ml-2" style={{ color: "var(--faint)" }}>Explainability:</span>
                {availableXai.map((l) => (
                  <button
                    key={l.id}
                    type="button"
                    className="term-tab text-[12px] py-1"
                    data-active={layer === l.id}
                    onClick={() => setLayer(l.id)}
                  >
                    {l.label}
                  </button>
                ))}
              </div>
            </div>

            {isXaiLayer && (
              <div
                className="px-4 py-2 text-[12px]"
                style={{ background: "#1b1f27", color: "#c9d4e8", borderBottom: "1px solid var(--border)" }}
              >
                Explainability view (distinct from the pixel-level segmentation mask): highlights which regions drove the model&apos;s internal representations.
              </div>
            )}

            {/* Viewport */}
            <div
              className="relative overflow-hidden select-none flex items-center justify-center"
              style={{
                minHeight: 420,
                maxHeight: 620,
                background: "#0b0b0e",
                cursor: isPanning ? "grabbing" : zoom > 1 ? "grab" : layer === "split" ? "ew-resize" : "crosshair",
              }}
              onWheel={(e) => {
                e.preventDefault();
                setZoom((z) => Math.max(0.5, Math.min(4, +(z + (e.deltaY < 0 ? 0.2 : -0.2)).toFixed(2))));
              }}
              onMouseDown={(e) => {
                if (layer === "split") return;
                if (zoom > 1) {
                  setIsPanning(true);
                  panStart.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
                }
              }}
              onMouseMove={(e) => {
                if (isPanning) {
                  setPan({
                    x: panStart.current.px + (e.clientX - panStart.current.x),
                    y: panStart.current.py + (e.clientY - panStart.current.y),
                  });
                }
                handleMouseMoveImage(e);
              }}
              onMouseUp={() => setIsPanning(false)}
              onMouseLeave={() => { setIsPanning(false); setHoverInfo(null); }}
            >
              <div
                ref={imgContainerRef}
                className="relative inline-block max-w-full"
                style={{
                  transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                  transformOrigin: "center center",
                }}
                onMouseMove={(e) => {
                  if (layer === "split" && e.buttons === 1) {
                    const rect = e.currentTarget.getBoundingClientRect();
                    setSplitPct(Math.max(2, Math.min(98, ((e.clientX - rect.left) / rect.width) * 100)));
                  }
                }}
                onClick={(e) => {
                  if (layer === "split") {
                    const rect = e.currentTarget.getBoundingClientRect();
                    setSplitPct(Math.max(2, Math.min(98, ((e.clientX - rect.left) / rect.width) * 100)));
                  }
                }}
              >
                {/* Base original image underneath when using opacity blending or live threshold */}
                {(layer === "live_thresh" || (opacity < 1 && layer !== "original" && layer !== "split")) && (
                  <img
                    src={analysis.layers.original}
                    alt="Original reference"
                    className="block max-h-[580px] max-w-full w-auto h-auto"
                    draggable={false}
                  />
                )}

                {layer === "live_thresh" ? (
                  <canvas
                    ref={liveCanvasRef}
                    className="absolute inset-0 w-full h-full pointer-events-none"
                  />
                ) : layer === "split" ? (
                  <div className="relative">
                    <img
                      src={analysis.layers.original}
                      alt="Original"
                      className="block max-h-[580px] max-w-full w-auto h-auto"
                      draggable={false}
                    />
                    <div
                      className="absolute inset-0 overflow-hidden"
                      style={{ clipPath: `inset(0 0 0 ${splitPct}%)` }}
                    >
                      <img
                        src={analysis.layers.overlay}
                        alt="Manipulation overlay"
                        className="block w-full h-full object-contain"
                        draggable={false}
                      />
                    </div>
                    <div
                      className="absolute top-0 bottom-0 flex items-center justify-center pointer-events-none"
                      style={{ left: `${splitPct}%`, width: 1, background: "var(--accent)" }}
                    >
                      <div
                        className="w-7 h-7 rounded-full flex items-center justify-center"
                        style={{ background: "#131217", border: "1px solid var(--accent)" }}
                      >
                        <MoveHorizontal size={13} />
                      </div>
                    </div>
                  </div>
                ) : (
                  <img
                    src={activeSrc}
                    alt={`${layer} visualization`}
                    className={`${opacity < 1 && layer !== "original" ? "absolute inset-0 w-full h-full object-contain" : "block max-h-[580px] max-w-full w-auto h-auto"}`}
                    style={{ opacity: layer === "original" ? 1 : opacity }}
                    draggable={false}
                  />
                )}

                {/* Selected region bounding box highlight */}
                {selectedRegion && (
                  <div
                    className="absolute pointer-events-none"
                    style={{
                      left: `${(selectedRegion.x / analysis.dimensions.analysis_width) * 100}%`,
                      top: `${(selectedRegion.y / analysis.dimensions.analysis_height) * 100}%`,
                      width: `${(selectedRegion.width / analysis.dimensions.analysis_width) * 100}%`,
                      height: `${(selectedRegion.height / analysis.dimensions.analysis_height) * 100}%`,
                      border: "2px solid #4a8ad6",
                      background: "rgba(74, 138, 214, 0.14)",
                    }}
                  />
                )}
              </div>

              {/* Live Pixel Confidence HUD on hover */}
              {hoverInfo && (
                <div
                  className="absolute bottom-3 left-3 px-3 py-1.5 rounded text-[12px] num flex items-center gap-4 pointer-events-none"
                  style={{ background: "rgba(19,18,23,0.92)", border: "1px solid var(--control)" }}
                >
                  <span>xy ({hoverInfo.x}, {hoverInfo.y})</span>
                  <span>P(manip) {hoverInfo.prob.toFixed(3)}</span>
                  <span>Conf {fmtPct(hoverInfo.conf * 100, 0)}</span>
                  <span style={{ color: hoverInfo.cls === "Manipulated" ? "#e5566f" : hoverInfo.cls === "Uncertain" ? "#d9a441" : "#5fc39c" }}>
                    {hoverInfo.cls}
                  </span>
                </div>
              )}
            </div>

            {/* Interactive Controls Bar */}
            <div
              className="px-4 py-3 flex flex-wrap items-center justify-between gap-4 text-[12px]"
              style={{ borderTop: "1px solid var(--border)", background: "#100f14" }}
            >
              <div className="flex flex-wrap items-center gap-5">
                <label className="flex items-center gap-2.5">
                  <span style={{ color: "var(--muted)" }}>Opacity</span>
                  <input
                    type="range"
                    min="0.1"
                    max="1"
                    step="0.05"
                    value={opacity}
                    onChange={(e) => setOpacity(Number(e.target.value))}
                    className="forensic-slider w-24"
                  />
                  <span className="num w-9 text-right">{Math.round(opacity * 100)}%</span>
                </label>

                <label className="flex items-center gap-2.5">
                  <span style={{ color: "var(--muted)" }}>Live threshold</span>
                  <input
                    type="range"
                    min="0.10"
                    max="0.90"
                    step="0.02"
                    value={threshold}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setThreshold(val);
                      if (layer !== "live_thresh") setLayer("live_thresh");
                    }}
                    className="forensic-slider w-28"
                  />
                  <span className="num w-10 text-right">{threshold.toFixed(2)}</span>
                </label>
              </div>

              <div className="flex items-center gap-1.5">
                <button className="term-btn-icon" aria-label="Zoom out" onClick={() => setZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)))}>
                  <ZoomOut size={14} />
                </button>
                <span className="num text-[12px] w-12 text-center">{Math.round(zoom * 100)}%</span>
                <button className="term-btn-icon" aria-label="Zoom in" onClick={() => setZoom((z) => Math.min(4, +(z + 0.25).toFixed(2)))}>
                  <ZoomIn size={14} />
                </button>
                <button className="term-btn-icon ml-1" aria-label="Reset view" onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); setSelectedRegion(null); }}>
                  <RotateCcw size={13} />
                </button>
              </div>
            </div>
          </div>

          {/* Detected suspicious regions table */}
          <div className="term-card overflow-hidden">
            <div className="px-5 py-3.5 flex items-center justify-between" style={{ borderBottom: "1px solid var(--border)" }}>
              <h2 className="text-[14px] font-semibold">Detected suspicious regions</h2>
              <span className="text-[12px] num" style={{ color: "var(--muted)" }}>
                {analysis.regions?.length ?? 0} connected components
              </span>
            </div>
            {(!analysis.regions || analysis.regions.length === 0) ? (
              <div className="p-5 text-[13px]" style={{ color: "var(--muted)" }}>
                No connected regions exceeded the minimum area threshold at threshold {p.threshold_used.toFixed(2)}.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="term-table">
                  <thead>
                    <tr>
                      <th>Region</th>
                      <th>Coordinates (x, y, w, h)</th>
                      <th className="num">Area px</th>
                      <th className="num">Area %</th>
                      <th className="num">Mean conf.</th>
                      <th className="num">Max conf.</th>
                    </tr>
                  </thead>
                  <tbody>
                    {analysis.regions.map((r) => (
                      <tr
                        key={r.id}
                        className="cursor-pointer transition-colors hover:bg-[#1a1920]"
                        style={{ background: selectedRegion?.id === r.id ? "#1c222d" : undefined }}
                        onClick={() => setSelectedRegion(selectedRegion?.id === r.id ? null : r)}
                      >
                        <td className="font-medium">R{r.id}</td>
                        <td className="num" style={{ color: "var(--muted)" }}>({r.x}, {r.y}, {r.width}, {r.height})</td>
                        <td className="num">{r.area_pixels.toLocaleString()}</td>
                        <td className="num">{fmtPct(r.area_percent, 2)}</td>
                        <td className="num">{fmtPct(r.mean_confidence * 100, 1)}</td>
                        <td className="num">{fmtPct(r.max_confidence * 100, 1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>

        {/* Right Forensic Telemetry Rail */}
        <div className="xl:col-span-4 flex flex-col gap-4">
          {/* Pixel composition card */}
          <div className="term-card p-5">
            <h2 className="text-[14px] font-semibold mb-3">
              Pixel composition {layer === "live_thresh" ? `(live @ ${threshold.toFixed(2)})` : `(saved @ ${p.threshold_used.toFixed(2)})`}
            </h2>
            <div className="grid grid-cols-3 gap-3 text-[12px]">
              <div>
                <div style={{ color: "var(--muted)" }}>Manipulated</div>
                <div className="text-[20px] font-semibold num mt-1" style={{ color: "#e5566f" }}>
                  {fmtPct(layer === "live_thresh" && liveStats ? liveStats.manipulatedPct : p.manipulated_percent, 2)}
                </div>
              </div>
              <div>
                <div style={{ color: "var(--muted)" }}>Uncertain</div>
                <div className="text-[20px] font-semibold num mt-1" style={{ color: "#d9a441" }}>
                  {fmtPct(layer === "live_thresh" && liveStats ? liveStats.uncertainPct : p.uncertain_percent, 2)}
                </div>
              </div>
              <div>
                <div style={{ color: "var(--muted)" }}>Authentic</div>
                <div className="text-[20px] font-semibold num mt-1" style={{ color: "#5fc39c" }}>
                  {fmtPct(layer === "live_thresh" && liveStats ? liveStats.authenticPct : p.authentic_percent, 2)}
                </div>
              </div>
            </div>
            <div className="w-full h-2.5 flex rounded overflow-hidden mt-4" style={{ background: "#232229" }}>
              <div style={{ width: `${layer === "live_thresh" && liveStats ? liveStats.manipulatedPct : p.manipulated_percent}%`, background: "#e5566f" }} />
              <div style={{ width: `${layer === "live_thresh" && liveStats ? liveStats.uncertainPct : p.uncertain_percent}%`, background: "#d9a441" }} />
              <div style={{ flex: 1, background: "#44a282" }} />
            </div>
          </div>

          {/* Manipulation type breakdown */}
          <div className="term-card p-5">
            <div className="flex items-center justify-between mb-3">
              <h2 className="text-[14px] font-semibold">Manipulation classification</h2>
              <span className="status-pill pill-neu">{fmtLabel(p.manipulation_type)}</span>
            </div>
            <div className="flex flex-col gap-2.5">
              {typeProbRows.map((row) => (
                <div key={row.name}>
                  <div className="flex justify-between text-[12px] mb-1">
                    <span style={{ color: "var(--muted)" }}>{row.name}</span>
                    <span className="num">{fmtPct(row.val * 100, 1)}</span>
                  </div>
                  <div className="w-full h-1.5 rounded overflow-hidden" style={{ background: "#232229" }}>
                    <div className="h-full" style={{ width: `${Math.min(100, row.val * 100)}%`, background: "var(--accent)" }} />
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Forensic signal metrics */}
          <div className="term-card p-5">
            <h2 className="text-[14px] font-semibold mb-3">Signal-domain indicators</h2>
            <dl className="grid grid-cols-2 gap-y-2.5 gap-x-4 text-[12px]">
              {Object.entries(analysis.forensic_stats || {}).map(([k, v]) => (
                <div key={k} className="flex justify-between items-baseline pb-1.5" style={{ borderBottom: "1px solid var(--rule)" }}>
                  <dt className="truncate pr-2" style={{ color: "var(--muted)" }}>{fmtLabel(k)}</dt>
                  <dd className="num font-medium shrink-0">{fmtScore(v, 3)}</dd>
                </div>
              ))}
            </dl>
          </div>

          {/* File & EXIF summary */}
          <div className="term-card p-5">
            <h2 className="text-[14px] font-semibold mb-3">Metadata &amp; chain of custody</h2>
            <div className="flex flex-col gap-2 text-[12px]">
              <div className="flex justify-between">
                <span style={{ color: "var(--muted)" }}>Format</span>
                <span>{analysis.image_format}</span>
              </div>
              <div className="flex justify-between">
                <span style={{ color: "var(--muted)" }}>File size</span>
                <span className="num">{(analysis.file_size_bytes / 1024).toFixed(1)} KB</span>
              </div>
              <div className="flex justify-between">
                <span style={{ color: "var(--muted)" }}>SHA-256</span>
                <span className="num">{analysis.file_sha256.slice(0, 14)}…</span>
              </div>
              {Object.entries(analysis.exif_summary || {}).slice(0, 5).map(([k, v]) => (
                <div key={k} className="flex justify-between gap-3 pr-1">
                  <span className="shrink-0" style={{ color: "var(--muted)" }}>{k}</span>
                  <span className="truncate text-right min-w-0">{String(v)}</span>
                </div>
              ))}
            </div>
            <Link to={`/reports/${analysis.id}`} className="term-btn w-full mt-4">
              Preview forensic report
            </Link>
          </div>
        </div>
      </div>
    </AppShell>
  );
}
