import React from "react";
import { Activity, BellRing, Crosshair, LayoutDashboard, ListChecks, Moon, ScanEye, Sun, Wifi, WifiOff } from "lucide-react";

function Pill({ icon: Icon, label, value, tone = "neutral", title }) {
  return (
    <div className={`pill ${tone}`} title={title}>
      <Icon size={14} strokeWidth={2.2} />
      <span className="pill-label">{label}</span>
      <span className="pill-value">{value}</span>
    </div>
  );
}

const NAV = [
  { id: "home", href: "#/", label: "Home", icon: LayoutDashboard },
  { id: "rules", href: "#/rules", label: "Rules", icon: ListChecks },
  { id: "alerts", href: "#/alerts", label: "Alerts", icon: BellRing },
];

export default function Header({ status, offline, theme, onToggleTheme, onSignOut, page, counts }) {
  const det = status?.detector;
  const mon = status?.monitor;

  const detector = !det?.enabled
    ? { value: "Off", tone: "neutral" }
    : det.error
      ? { value: "Error", tone: "bad" }
      : det.ready
        ? { value: "Active", tone: "ok" }
        : { value: "Loading", tone: "warn" };

  const analysis = mon?.last_error
    ? { value: "Model error", tone: "bad" }
    : mon?.busy
      ? { value: "Analysing", tone: "warn" }
      : { value: "Idle", tone: "neutral" };

  return (
    <header className="topbar">
      <div className="topbar-left">
        <div className="brand">
          <div className="logo">
            <ScanEye size={20} strokeWidth={2.2} />
          </div>
          <div>
            <h1>CamMate</h1>
            <span className="muted">AI video monitoring</span>
          </div>
        </div>
        <nav className="nav" aria-label="Main">
          {NAV.map(({ id, href, label, icon: Icon }) => (
            <a key={id} href={href} className={`nav-link ${page === id ? "on" : ""}`} aria-current={page === id ? "page" : undefined}>
              <Icon size={16} /> {label}
              {id === "rules" && <span className="count">{counts.rules}</span>}
              {id === "alerts" && <span className={`count ${counts.unread ? "hot" : ""}`}>{counts.unread || counts.total}</span>}
            </a>
          ))}
        </nav>
      </div>

      <div className="pills">
        <Pill
          icon={offline ? WifiOff : Wifi}
          label="Server"
          value={offline ? "Offline" : "Online"}
          tone={offline ? "bad" : "ok"}
        />
        {status && <Pill icon={Crosshair} label="Detector" value={detector.value} tone={detector.tone} title={det?.error || (det?.model ? `YOLO ${det.model}` : "")} />}
        {status && <Pill icon={Activity} label="Rule analysis" value={analysis.value} tone={analysis.tone} title={mon?.last_error || "Visual-rule analysis; other analyses run separately"} />}
        <button className="btn icon ghost" onClick={onToggleTheme} aria-label="Toggle light/dark theme" title="Toggle theme">
          {theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
        </button>
        <button className="btn sm" type="button" onClick={onSignOut}>Sign out</button>
      </div>
    </header>
  );
}
