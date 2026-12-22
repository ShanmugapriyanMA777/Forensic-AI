import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { FileDown, Trash2 } from "lucide-react";
import AppShell from "../components/AppShell";
import { api, authPillClass, fmtLabel, fmtPct } from "../api";

export default function HistoryPage() {
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [search, setSearch] = useState("");
  const [authFilter, setAuthFilter] = useState("all");
  const [loading, setLoading] = useState(true);

  const load = () => {
    setLoading(true);
    api.listAnalyses({ search, authenticity: authFilter, limit: 100 })
      .then((res) => {
        setItems(res.items || []);
        setTotal(res.total || 0);
      })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [authFilter]);

  const handleDelete = async (id) => {
    try {
      await api.deleteAnalysis(id);
      load();
    } catch {
      // ignore
    }
  };

  return (
    <AppShell
      title="Analysis History"
      subtitle={`${total} forensic cases persisted in database`}
      actions={
        <Link to="/upload" className="term-btn term-btn-primary">
          New analysis
        </Link>
      }
    >
      <div className="term-card overflow-hidden">
        <div className="p-4 flex flex-wrap items-center justify-between gap-3" style={{ borderBottom: "1px solid var(--border)" }}>
          <form
            onSubmit={(e) => { e.preventDefault(); load(); }}
            className="flex items-center gap-2 flex-1 min-w-[220px] max-w-md"
          >
            <input
              type="text"
              placeholder="Search filename..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="term-input h-9"
            />
            <button type="submit" className="term-btn h-9">Search</button>
          </form>

          <div className="flex items-center gap-4">
            {["all", "manipulated", "uncertain", "authentic"].map((f) => (
              <button
                key={f}
                type="button"
                className="term-tab text-[12px]"
                data-active={authFilter === f}
                onClick={() => setAuthFilter(f)}
              >
                {fmtLabel(f)}
              </button>
            ))}
          </div>
        </div>

        {loading ? (
          <div className="p-8 text-center text-[13px]" style={{ color: "var(--muted)" }}>Loading history...</div>
        ) : items.length === 0 ? (
          <div className="p-8 text-center text-[13px]" style={{ color: "var(--muted)" }}>
            No matching analyses found.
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
                  <th className="num">Conf.</th>
                  <th className="num">Model</th>
                  <th className="num">Created</th>
                  <th className="text-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {items.map((r) => (
                  <tr key={r.id}>
                    <td className="font-medium max-w-[220px] truncate">{r.filename}</td>
                    <td>
                      <span className={`status-pill ${authPillClass(r.prediction.authenticity_label)}`}>
                        {fmtLabel(r.prediction.authenticity_label)}
                      </span>
                    </td>
                    <td style={{ color: "var(--muted)" }}>{fmtLabel(r.prediction.manipulation_type)}</td>
                    <td className="num">{fmtPct(r.prediction.manipulated_percent, 2)}</td>
                    <td className="num">{fmtPct(r.prediction.authenticity_confidence * 100, 1)}</td>
                    <td className="num text-[12px]" style={{ color: "var(--muted)" }}>{r.model.arch}</td>
                    <td className="num text-[12px]" style={{ color: "var(--muted)" }}>
                      {r.created_at ? r.created_at.slice(0, 16).replace("T", " ") : "—"}
                    </td>
                    <td className="text-right whitespace-nowrap">
                      <Link to={`/viewer/${r.id}`} className="text-[12px] font-medium mr-3" style={{ color: "var(--accent)" }}>
                        Viewer
                      </Link>
                      <a href={r.report_url} title="Download PDF" className="inline-flex align-middle mr-3 text-[#989aa0] hover:text-white">
                        <FileDown size={14} />
                      </a>
                      <button
                        onClick={() => handleDelete(r.id)}
                        title="Delete analysis"
                        className="inline-flex align-middle text-[#989aa0] hover:text-[#e5566f] cursor-pointer"
                        style={{ background: "transparent", border: "none" }}
                      >
                        <Trash2 size={14} />
                      </button>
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
