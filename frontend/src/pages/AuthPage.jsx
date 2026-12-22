import { useState } from "react";
import { useNavigate } from "react-router-dom";
import AppShell from "../components/AppShell";
import { api, setAuth } from "../api";

export default function AuthPage() {
  const navigate = useNavigate();
  const [mode, setMode] = useState("login");
  const [email, setEmail] = useState("");
  const [fullName, setFullName] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const res = mode === "login"
        ? await api.login({ email, password })
        : await api.register({ email, full_name: fullName, password });
      setAuth(res.access_token, res.user);
      navigate("/dashboard");
    } catch (err) {
      setError(err.message || "Authentication failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <AppShell
      title="Analyst Authentication"
      subtitle="Sign in to track forensic cases, manage model versions, and audit analysis history."
    >
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 max-w-4xl">
        <div className="lg:col-span-7 term-card p-6">
          <div className="flex items-center gap-6 mb-6" style={{ borderBottom: "1px solid var(--border)" }}>
            <button type="button" className="term-tab" data-active={mode === "login"} onClick={() => setMode("login")}>
              Sign in
            </button>
            <button type="button" className="term-tab" data-active={mode === "register"} onClick={() => setMode("register")}>
              Create account
            </button>
          </div>

          <form onSubmit={handleSubmit} className="flex flex-col gap-4">
            {mode === "register" && (
              <div>
                <label className="block text-[13px] font-medium mb-1.5" htmlFor="fullName">Full name</label>
                <input
                  id="fullName"
                  type="text"
                  required
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  className="term-input"
                  placeholder="Dr. A. Nair"
                />
              </div>
            )}

            <div>
              <label className="block text-[13px] font-medium mb-1.5" htmlFor="email">Email address</label>
              <input
                id="email"
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="term-input"
                placeholder="analyst@aiml-fis.local"
              />
            </div>

            <div>
              <label className="block text-[13px] font-medium mb-1.5" htmlFor="password">Password</label>
              <input
                id="password"
                type="password"
                required
                minLength={6}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="term-input"
                placeholder="Minimum 6 characters"
              />
            </div>

            {error && (
              <div className="text-[13px] px-3 py-2 rounded" style={{ background: "var(--pill-negative-bg)", color: "var(--pill-negative-ink)" }}>
                {error}
              </div>
            )}

            <button type="submit" disabled={loading} className="term-btn term-btn-primary h-10 mt-1">
              {loading ? "Authenticating..." : mode === "login" ? "Sign in to console" : "Register analyst account"}
            </button>
          </form>
        </div>

        <div className="lg:col-span-5 term-card p-6 flex flex-col justify-between gap-5">
          <div>
            <h2 className="text-[15px] font-semibold text-white">Local Lab Access</h2>
            <p className="text-[13px] mt-2 leading-relaxed" style={{ color: "var(--muted)" }}>
              Seeded development credentials let you test role-scoped admin and analyst views immediately.
            </p>
            <div className="mt-4 flex flex-col gap-3 text-[12px]">
              <div className="p-3 rounded" style={{ background: "#100f14", border: "1px solid var(--border)" }}>
                <div className="font-medium text-white">Analyst role</div>
                <div className="mt-1 num" style={{ color: "var(--muted)" }}>analyst@aiml-fis.local</div>
                <div className="num" style={{ color: "var(--muted)" }}>aimlfis-analyst-2026</div>
              </div>
              <div className="p-3 rounded" style={{ background: "#100f14", border: "1px solid var(--border)" }}>
                <div className="font-medium text-white">Admin role</div>
                <div className="mt-1 num" style={{ color: "var(--muted)" }}>admin@aiml-fis.local</div>
                <div className="num" style={{ color: "var(--muted)" }}>aimlfis-admin-2026</div>
              </div>
            </div>
          </div>
          <p className="text-[12px]" style={{ color: "var(--faint)" }}>
            Passwords are hashed with bcrypt; sessions issue signed HS256 JWT tokens.
          </p>
        </div>
      </div>
    </AppShell>
  );
}
