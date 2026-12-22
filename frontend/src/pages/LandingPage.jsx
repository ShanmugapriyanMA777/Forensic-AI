import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { motion } from "framer-motion";
import { ArrowRight, MoveHorizontal } from "lucide-react";
import BrandMark from "../components/BrandMark";
import { api, fmtLabel, fmtPct, fmtScore } from "../api";

const CAPABILITIES = [
  { name: "Image splicing", desc: "Foreign regions transplanted from another photograph." },
  { name: "Copy-move forgery", desc: "Duplicated patches cloned within the same image." },
  { name: "Object removal", desc: "Erased subjects replaced by synthesized background." },
  { name: "Image inpainting", desc: "Artificially filled or reconstructed spatial holes." },
  { name: "Background manipulation", desc: "Swapped, segmented, or synthetically replaced scenes." },
  { name: "AI-generated alterations", desc: "Localized edits produced by SD, SDXL, Flux, or GLIDE." },
  { name: "Localized retouching", desc: "Texture, color, lighting, and structural adjustments." },
];

const PIPELINE_STEPS = [
  { title: "Multi-scale CNN stream", detail: "ResNet, EfficientNet-B4, or ConvNeXt extracts edges, texture, and semantic pyramids." },
  { title: "Forensic signal stem", detail: "SRM 5×5 residuals, Bayar constrained conv, 2D FFT high-pass, and local noise variance." },
  { title: "Global transformer encoder", detail: "Multi-head self-attention with 2D sinusoidal positions detects lighting and context anomalies." },
  { title: "Attention decoder & heads", detail: "CBAM-fused FPN + attention gates output pixel masks, authenticity, type, and uncertainty." },
];

export default function LandingPage() {
  const navigate = useNavigate();
  const [samples, setSamples] = useState([]);
  const [activeSample, setActiveSample] = useState(null);
  const [splitPct, setSplitPct] = useState(52);
  const [metrics, setMetrics] = useState(null);
  const [runningSample, setRunningSample] = useState(false);

  useEffect(() => {
    api.listSamples().then((res) => {
      const forged = (res.items || []).filter((s) => s.label === 1);
      setSamples(forged.slice(0, 4));
      if (forged.length > 0) setActiveSample(forged[0]);
    }).catch(() => {});

    api.modelMetrics().then((res) => {
      if (res.available && res.benchmark?.benchmark_models?.length) {
        const hyb = res.benchmark.benchmark_models.find((m) => m.arch === "aimlfis_hybrid")
          || res.benchmark.benchmark_models[res.benchmark.benchmark_models.length - 1];
        setMetrics({
          model: hyb.display_name || hyb.arch,
          overallDice: hyb.test_metrics?.overall?.dice,
          forgedDice: hyb.test_metrics?.forged_only?.dice,
          iou: hyb.test_metrics?.overall?.iou,
          bf1: hyb.test_metrics?.overall?.boundary_f1,
          auroc: hyb.test_metrics?.image_level?.auroc,
          crossDice: hyb.cross_dataset_metrics?.overall?.dice,
        });
      }
    }).catch(() => {});
  }, []);

  const handleInspectLive = async () => {
    if (!activeSample) {
      navigate("/upload");
      return;
    }
    setRunningSample(true);
    try {
      const analysis = await api.analyzeSample(activeSample.sample_id);
      navigate(`/viewer/${analysis.id}`);
    } catch {
      navigate("/upload");
    } finally {
      setRunningSample(false);
    }
  };

  return (
    <div style={{ background: "var(--ground)", color: "var(--text)", minHeight: "100vh" }}>
      {/* Clean flat top bar */}
      <header className="max-w-[1360px] mx-auto px-5 md:px-8 h-16 flex items-center justify-between">
        <Link to="/" className="flex items-center gap-2.5">
          <BrandMark size={24} />
          <span className="text-[15px] font-semibold tracking-tight">AIML-FIS</span>
        </Link>
        <nav className="hidden md:flex items-center gap-7 text-[13px]" style={{ color: "var(--muted)" }}>
          <Link to="/upload" className="hover:text-white transition-colors">Workspace</Link>
          <Link to="/performance" className="hover:text-white transition-colors">Benchmarks</Link>
          <Link to="/datasets" className="hover:text-white transition-colors">Datasets</Link>
          <Link to="/history" className="hover:text-white transition-colors">History</Link>
        </nav>
        <Link to="/upload" className="term-btn term-btn-primary">
          Open workspace
        </Link>
      </header>

      {/* Hero — Product Performs direction */}
      <section className="max-w-[1360px] mx-auto px-5 md:px-8 pt-10 md:pt-16 pb-20 md:pb-28">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-start">
          <motion.div
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45 }}
            className="lg:col-span-5 pt-2"
          >
            <h1
              className="font-semibold tracking-tight text-white"
              style={{
                fontSize: "clamp(36px, 4.4vw, 60px)",
                lineHeight: 1.03,
                letterSpacing: "-0.03em",
              }}
            >
              Pinpoint every altered pixel.
            </h1>
            <p className="mt-6 text-[16px] leading-relaxed" style={{ color: "#e6e6eb", maxWidth: "46ch" }}>
              AIML-FIS fuses multi-scale CNNs, spatial and frequency-domain forensic residuals, and transformer attention to localize manipulated image regions with calibrated confidence masks.
            </p>
            <div className="mt-8 flex flex-wrap items-center gap-3">
              <Link to="/upload" className="term-btn term-btn-primary h-10 px-5 text-[14px]">
                Analyze an image
                <ArrowRight size={15} />
              </Link>
              <Link to="/performance" className="term-btn h-10 px-5 text-[14px]">
                View model benchmarks
              </Link>
            </div>
            {metrics && (
              <div className="mt-12 grid grid-cols-3 gap-6 max-w-md pt-4">
                <div>
                  <div className="text-[12px]" style={{ color: "var(--muted)" }}>Test Dice</div>
                  <div className="text-[22px] font-semibold num mt-1">{fmtScore(metrics.overallDice, 3)}</div>
                </div>
                <div>
                  <div className="text-[12px]" style={{ color: "var(--muted)" }}>Forged IoU</div>
                  <div className="text-[22px] font-semibold num mt-1">{fmtScore(metrics.iou, 3)}</div>
                </div>
                <div>
                  <div className="text-[12px]" style={{ color: "var(--muted)" }}>Image AUROC</div>
                  <div className="text-[22px] font-semibold num mt-1">{fmtScore(metrics.auroc, 3)}</div>
                </div>
              </div>
            )}
          </motion.div>

          {/* Live working product fragment marked data-ui */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.08 }}
            className="lg:col-span-7"
          >
            <div
              data-ui
              className="term-card overflow-hidden"
            >
              <div
                className="flex items-center justify-between px-4 h-11"
                style={{ borderBottom: "1px solid var(--border)", background: "#100f14" }}
              >
                <div className="text-[12px] font-medium truncate">
                  {activeSample ? `${activeSample.dataset} · ${fmtLabel(activeSample.category)}` : "Live localization preview"}
                </div>
                <div className="flex items-center gap-3 text-[12px] num" style={{ color: "var(--muted)" }}>
                  <span>{activeSample ? `GT mask ${fmtPct((activeSample.mask_ratio || 0) * 100, 1)}` : "Held-out evaluation"}</span>
                  <button
                    onClick={handleInspectLive}
                    disabled={runningSample}
                    className="term-btn h-7 px-3 text-[12px]"
                  >
                    {runningSample ? "Running model..." : "Run live inference"}
                  </button>
                </div>
              </div>

              {activeSample ? (
                <div
                  className="relative w-full select-none overflow-hidden"
                  style={{ aspectRatio: "16 / 10", background: "#0b0b0e", cursor: "ew-resize" }}
                  onMouseMove={(e) => {
                    if (e.buttons !== 1) return;
                    const rect = e.currentTarget.getBoundingClientRect();
                    setSplitPct(Math.max(4, Math.min(96, ((e.clientX - rect.left) / rect.width) * 100)));
                  }}
                  onClick={(e) => {
                    const rect = e.currentTarget.getBoundingClientRect();
                    setSplitPct(Math.max(4, Math.min(96, ((e.clientX - rect.left) / rect.width) * 100)));
                  }}
                >
                  <img
                    src={activeSample.image_url}
                    alt={`Held-out sample from ${activeSample.dataset}`}
                    className="w-full h-full object-contain block"
                    draggable={false}
                  />
                  {/* Right-hand clipped real ground-truth binary mask view */}
                  <div
                    className="absolute inset-0 overflow-hidden"
                    style={{ clipPath: `inset(0 0 0 ${splitPct}%)`, background: "#0b0b0e" }}
                  >
                    <img
                      src={activeSample.gt_mask_url}
                      alt="Ground-truth binary manipulation mask"
                      className="w-full h-full object-contain block"
                      style={{ filter: "contrast(1.1)" }}
                      draggable={false}
                    />
                  </div>
                  <div
                    className="absolute top-0 bottom-0 flex items-center justify-center"
                    style={{ left: `${splitPct}%`, width: 1, background: "var(--accent)" }}
                  >
                    <div
                      className="flex items-center justify-center w-7 h-7 rounded-full"
                      style={{ background: "#131217", border: "1px solid var(--accent)", color: "#fff" }}
                    >
                      <MoveHorizontal size={13} />
                    </div>
                  </div>
                  <div
                    className="absolute bottom-3 left-3 text-[11px] px-2 py-1 rounded"
                    style={{ background: "rgba(19,18,23,0.88)", color: "#fff" }}
                  >
                    Original image
                  </div>
                  <div
                    className="absolute bottom-3 right-3 text-[11px] px-2 py-1 rounded"
                    style={{ background: "rgba(19,18,23,0.88)", color: "#fff" }}
                  >
                    Ground-truth mask (eval)
                  </div>
                </div>
              ) : (
                <div className="flex flex-col items-center justify-center p-12 text-center" style={{ minHeight: 340 }}>
                  <p className="text-[14px]" style={{ color: "var(--muted)" }}>
                    Upload any photograph in the workspace to inspect pixel-level masks, ELA, FFT, SRM residuals, and Grad-CAM++.
                  </p>
                  <Link to="/upload" className="term-btn term-btn-primary mt-5">
                    Launch Upload Workspace
                  </Link>
                </div>
              )}

              {samples.length > 1 && (
                <div className="flex items-center gap-4 px-4 h-11 overflow-x-auto" style={{ borderTop: "1px solid var(--border)" }}>
                  {samples.map((s) => (
                    <button
                      key={s.sample_id}
                      onClick={() => setActiveSample(s)}
                      className="term-tab text-[12px]"
                      data-active={activeSample?.sample_id === s.sample_id}
                    >
                      {s.dataset} ({fmtLabel(s.category)})
                    </button>
                  ))}
                </div>
              )}
            </div>
          </motion.div>
        </div>
      </section>

      {/* Architecture section */}
      <section className="py-20 md:py-24" style={{ background: "var(--surface)" }}>
        <div className="max-w-[1360px] mx-auto px-5 md:px-8">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10">
            <div className="lg:col-span-4">
              <h2 className="text-[28px] md:text-[34px] font-semibold tracking-tight leading-tight">
                Hybrid multi-task architecture
              </h2>
              <p className="mt-4 text-[15px] leading-relaxed" style={{ color: "var(--muted)" }}>
                Combines semantic vision backbones with physics-inspired forensic residual filtering so pasted boundaries, compression mismatches, and generative artifacts remain separable.
              </p>
            </div>
            <div className="lg:col-span-8 grid grid-cols-1 sm:grid-cols-2 gap-6">
              {PIPELINE_STEPS.map((st, idx) => (
                <motion.div
                  key={st.title}
                  initial={{ opacity: 0, y: 18 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true, amount: 0.2 }}
                  transition={{ duration: 0.4, delay: idx * 0.06 }}
                  className="p-5 rounded-md"
                  style={{ background: "var(--ground)" }}
                >
                  <h3 className="text-[16px] font-semibold text-white">{st.title}</h3>
                  <p className="mt-2 text-[15px] leading-relaxed" style={{ color: "#c9cad0" }}>{st.detail}</p>
                </motion.div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Manipulation taxonomy */}
      <section className="max-w-[1360px] mx-auto px-5 md:px-8 py-20 md:py-24">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10">
          <div className="lg:col-span-4">
            <h2 className="text-[28px] md:text-[34px] font-semibold tracking-tight leading-tight">
              Seven manipulation classes localized
            </h2>
            <p className="mt-4 text-[15px] leading-relaxed" style={{ color: "var(--muted)" }}>
              Outputs distinguish manipulated regions, authentic background, and uncertain boundaries — abstaining rather than forcing unknown edits into familiar labels.
            </p>
          </div>
          <div className="lg:col-span-8">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">
              {CAPABILITIES.map((c, idx) => (
                <motion.div
                  key={c.name}
                  initial={{ opacity: 0, y: 16 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true, amount: 0.2 }}
                  transition={{ duration: 0.35, delay: idx * 0.04 }}
                  className="p-4 rounded-md"
                  style={{ background: "var(--surface)" }}
                >
                  <div className="text-[15px] font-semibold text-white">{c.name}</div>
                  <div className="text-[14px] mt-1" style={{ color: "#c9cad0" }}>{c.desc}</div>
                </motion.div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Real held-out sample strip so visitors see diverse benchmark inputs */}
      {samples.length > 0 && (
        <section className="max-w-[1360px] mx-auto px-5 md:px-8 pb-20">
          <h2 className="text-[22px] font-semibold tracking-tight mb-5">Verified benchmark inputs</h2>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {samples.map((s, idx) => (
              <motion.button
                key={`strip-${s.sample_id}`}
                type="button"
                initial={{ opacity: 0, y: 16 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, amount: 0.2 }}
                transition={{ duration: 0.35, delay: idx * 0.06 }}
                onClick={() => { setActiveSample(s); window.scrollTo({ top: 0, behavior: "smooth" }); }}
                className="text-left overflow-hidden rounded-md cursor-pointer p-0"
                style={{ background: "var(--surface)", border: "none" }}
              >
                <img src={s.image_url} alt={`${s.dataset} sample`} className="w-full aspect-[4/3] object-cover block" />
                <div className="px-3 py-2.5 text-[13px] text-white font-medium truncate">
                  {s.dataset} · {fmtLabel(s.category)}
                </div>
              </motion.button>
            ))}
          </div>
        </section>
      )}

      {/* Close CTA */}
      <section className="py-16 md:py-20" style={{ background: "var(--surface)" }}>
        <div className="max-w-[1360px] mx-auto px-5 md:px-8 flex flex-col md:flex-row md:items-end justify-between gap-6">
          <div>
            <h2 className="text-[28px] md:text-[36px] font-semibold tracking-tight">
              Inspect evidence pixel by pixel.
            </h2>
            <p className="mt-3 text-[15px]" style={{ color: "var(--muted)" }}>
              Predictions are probabilistic forensic indicators, never definitive proof of tampering.
            </p>
          </div>
          <div className="flex items-center gap-3">
            <Link to="/upload" className="term-btn term-btn-primary h-10 px-5 text-[14px]">
              Start analysis
            </Link>
            <Link to="/datasets" className="term-btn h-10 px-5 text-[14px]">
              Inspect datasets
            </Link>
          </div>
        </div>
      </section>

      <footer className="max-w-[1360px] mx-auto px-5 md:px-8 py-10 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 text-[13px]" style={{ color: "var(--muted)" }}>
        <div className="flex items-center gap-2.5">
          <BrandMark size={18} />
          <span className="text-white font-medium">AIML-FIS</span>
          <span>Image Manipulation Localization &amp; Forensic Intelligence</span>
        </div>
        <div className="flex items-center gap-5">
          <Link to="/dashboard" className="hover:text-white">Dashboard</Link>
          <Link to="/performance" className="hover:text-white">Models</Link>
          <Link to="/admin" className="hover:text-white">System</Link>
        </div>
      </footer>
    </div>
  );
}
