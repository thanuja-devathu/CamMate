import React, { useState } from "react";
import { BellRing, Camera, Eye, EyeOff, MessageSquareText, ScanEye } from "lucide-react";
import { Spinner } from "./ui.jsx";

export default function Login({ username, password, busy, error, onUsername, onPassword, onSubmit }) {
  const [showPassword, setShowPassword] = useState(false);
  return (
    <main className="login-page">
      <div className="login-shell">
        <section className="login-intro" aria-label="About CamMate">
          <div className="brand">
            <div className="logo"><ScanEye size={22} aria-hidden="true" /></div>
            <div><h1>CamMate</h1><span className="muted">AI video monitoring</span></div>
          </div>
          <div className="login-intro-copy">
            <p className="login-eyebrow">Your monitoring workspace</p>
            <h2>A clearer view.<br />A smarter response.</h2>
            <p className="muted">Bring your camera feeds, visual insights, and alerts together in one place.</p>
          </div>
          <ul className="login-features">
            <li><Camera size={18} aria-hidden="true" /><span>Connect your cameras and videos</span></li>
            <li><BellRing size={18} aria-hidden="true" /><span>Get alerts for the moments that matter</span></li>
            <li><MessageSquareText size={18} aria-hidden="true" /><span>Ask questions about your feed</span></li>
          </ul>
        </section>
        <form className="login-card" onSubmit={onSubmit} aria-busy={busy}>
          <div className="login-heading">
            <p className="login-eyebrow">Welcome back</p>
            <h2>Sign in</h2>
            <p className="muted">Continue to your monitoring dashboard.</p>
          </div>
          <div className="login-field">
            <label htmlFor="login-username">Username</label>
            <input className="input" id="login-username" autoComplete="username" autoCapitalize="none"
              spellCheck={false} value={username} disabled={busy}
              onChange={(event) => onUsername(event.target.value)} required />
          </div>
          <div className="login-field">
            <label htmlFor="login-password">Password</label>
            <div className="login-password">
              <input className="input" id="login-password" type={showPassword ? "text" : "password"}
                autoComplete="current-password" value={password} disabled={busy}
                onChange={(event) => onPassword(event.target.value)} required />
              <button className="login-reveal" type="button" disabled={busy}
                aria-label={showPassword ? "Hide password" : "Show password"} aria-pressed={showPassword}
                onClick={() => setShowPassword((value) => !value)}>
                {showPassword ? <EyeOff size={18} aria-hidden="true" /> : <Eye size={18} aria-hidden="true" />}
              </button>
            </div>
          </div>
          {error && <p className="login-error" role="alert">{error}</p>}
          <button className="btn primary login-submit" type="submit" disabled={busy}>
            {busy && <Spinner size={16} />}{busy ? "Signing in..." : "Sign in"}
          </button>
        </form>
      </div>
    </main>
  );
}
