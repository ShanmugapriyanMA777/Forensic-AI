import { useState } from "react";
import { NavLink, useLocation, useNavigate } from "react-router-dom";
import {
  Activity,
  Database,
  FileText,
  History,
  LayoutDashboard,
  LogIn,
  LogOut,
  Menu,
  ScanSearch,
  Settings,
  Upload,
  X,
} from "lucide-react";
import BrandMark from "./BrandMark";
import { clearAuth, getSavedUser } from "../api";

const PRIMARY_NAV = [
  { to: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { to: "/upload", label: "Upload", icon: Upload },
  { to: "/viewer", label: "Viewer", icon: ScanSearch },
  { to: "/history", label: "History", icon: History },
  { to: "/reports", label: "Reports", icon: FileText },
];

const RESEARCH_NAV = [
  { to: "/performance", label: "Models", icon: Activity },
  { to: "/datasets", label: "Datasets", icon: Database },
  { to: "/admin", label: "Admin", icon: Settings },
];

function RailItem({ item, onClick }) {
  const location = useLocation();
  const active =
    location.pathname === item.to ||
    (item.to !== "/" && location.pathname.startsWith(`${item.to}/`));
  const Icon = item.icon;
  return (
    <NavLink
      to={item.to}
      onClick={onClick}
      aria-label={item.label}
      title={item.label}
      className="relative flex h-10 w-10 items-center justify-center rounded-md transition-colors"
      style={{
        color: active ? "#ffffff" : "#8a8c92",
        background: active ? "#212023" : "transparent",
      }}
    >
      {active && (
        <span
          aria-hidden="true"
          style={{
            position: "absolute",
            left: 0,
            top: 8,
            bottom: 8,
            width: 2,
            background: "var(--accent)",
          }}
        />
      )}
      <Icon size={17} strokeWidth={1.65} />
    </NavLink>
  );
}

export default function AppShell({ title, subtitle, actions, children }) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const navigate = useNavigate();
  const user = getSavedUser();

  const handleLogout = () => {
    clearAuth();
    navigate("/auth");
  };

  return (
    <div className="min-h-screen flex flex-col md:flex-row" style={{ background: "var(--ground)" }}>
      {/* Desktop Icon Rail (56px wide — Data Terminal style) */}
      <aside
        className="hidden md:flex md:flex-col md:items-center md:justify-between shrink-0 sticky top-0 h-screen py-3"
        style={{
          width: 56,
          background: "var(--surface)",
          borderRight: "1px solid var(--border)",
        }}
        aria-label="Primary navigation"
      >
        <div className="flex flex-col items-center gap-3 w-full">
          <NavLink to="/" title="AIML-FIS Home" aria-label="AIML-FIS Home" className="mb-1">
            <BrandMark size={26} />
          </NavLink>
          <div style={{ width: 24, height: 1, background: "var(--border)" }} />
          <nav className="flex flex-col items-center gap-1.5" aria-label="Workspace">
            {PRIMARY_NAV.map((item) => (
              <RailItem key={item.to} item={item} />
            ))}
          </nav>
          <div style={{ width: 24, height: 1, background: "var(--border)" }} className="my-1" />
          <nav className="flex flex-col items-center gap-1.5" aria-label="Research">
            {RESEARCH_NAV.map((item) => (
              <RailItem key={item.to} item={item} />
            ))}
          </nav>
        </div>

        <div className="flex flex-col items-center gap-2">
          {user ? (
            <button
              onClick={handleLogout}
              title={`Sign out (${user.email})`}
              aria-label="Sign out"
              className="flex h-10 w-10 items-center justify-center rounded-md text-[#8a8c92] hover:text-white cursor-pointer"
              style={{ background: "transparent", border: "none" }}
            >
              <LogOut size={16} strokeWidth={1.65} />
            </button>
          ) : (
            <NavLink
              to="/auth"
              title="Sign in"
              aria-label="Sign in"
              className="flex h-10 w-10 items-center justify-center rounded-md text-[#8a8c92] hover:text-white"
            >
              <LogIn size={16} strokeWidth={1.65} />
            </NavLink>
          )}
        </div>
      </aside>

      {/* Mobile Top Bar (<768px) */}
      <header
        className="md:hidden sticky top-0 z-40 flex items-center justify-between px-4 h-12"
        style={{ background: "var(--surface)", borderBottom: "1px solid var(--border)" }}
      >
        <NavLink to="/" className="flex items-center gap-2.5">
          <BrandMark size={22} />
          <span className="text-sm font-semibold tracking-tight">AIML-FIS</span>
        </NavLink>
        <button
          onClick={() => setMobileOpen(true)}
          aria-label="Open menu"
          className="h-9 w-9 flex items-center justify-center rounded text-white"
          style={{ background: "transparent", border: "1px solid var(--control)" }}
        >
          <Menu size={17} />
        </button>
      </header>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 md:hidden flex" style={{ background: "rgba(0,0,0,0.65)" }}>
          <div
            className="w-64 h-full p-4 flex flex-col justify-between"
            style={{ background: "var(--surface)", borderRight: "1px solid var(--border)" }}
          >
            <div>
              <div className="flex items-center justify-between mb-5">
                <NavLink to="/" onClick={() => setMobileOpen(false)} className="flex items-center gap-2">
                  <BrandMark size={24} />
                  <span className="text-sm font-semibold">AIML-FIS</span>
                </NavLink>
                <button
                  onClick={() => setMobileOpen(false)}
                  aria-label="Close menu"
                  className="h-8 w-8 flex items-center justify-center rounded text-[#989aa0]"
                  style={{ background: "transparent", border: "none" }}
                >
                  <X size={18} />
                </button>
              </div>
              <nav className="flex flex-col gap-1">
                {[...PRIMARY_NAV, ...RESEARCH_NAV].map((item) => {
                  const Icon = item.icon;
                  return (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      onClick={() => setMobileOpen(false)}
                      className={({ isActive }) =>
                        `flex items-center gap-3 px-3 h-10 rounded text-[13px] ${
                          isActive ? "bg-[#212023] text-white font-medium" : "text-[#989aa0]"
                        }`
                      }
                    >
                      <Icon size={16} />
                      <span>{item.label}</span>
                    </NavLink>
                  );
                })}
              </nav>
            </div>
            <div className="pt-3" style={{ borderTop: "1px solid var(--border)" }}>
              {user ? (
                <button
                  onClick={() => {
                    setMobileOpen(false);
                    handleLogout();
                  }}
                  className="term-btn w-full"
                >
                  <LogOut size={15} />
                  Sign out
                </button>
              ) : (
                <NavLink
                  to="/auth"
                  onClick={() => setMobileOpen(false)}
                  className="term-btn term-btn-primary w-full"
                >
                  <LogIn size={15} />
                  Sign in
                </NavLink>
              )}
            </div>
          </div>
          <div className="flex-1" onClick={() => setMobileOpen(false)} />
        </div>
      )}

      {/* Main Content Canvas */}
      <main className="flex-1 min-w-0 px-4 py-5 md:px-8 md:py-7">
        {(title || actions) && (
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 mb-6">
            <div className="min-w-0">
              {title && (
                <h1 className="text-[22px] md:text-[26px] font-semibold tracking-tight leading-tight text-white">
                  {title}
                </h1>
              )}
              {subtitle && (
                <p className="text-[13px] mt-1" style={{ color: "var(--muted)" }}>
                  {subtitle}
                </p>
              )}
            </div>
            {actions && <div className="flex items-center gap-2 shrink-0 flex-wrap">{actions}</div>}
          </div>
        )}
        {children}
      </main>
    </div>
  );
}
