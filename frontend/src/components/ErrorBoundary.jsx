import React from "react";
import { TriangleAlert } from "lucide-react";

// A crash inside one panel must never blank the whole application.
export default class ErrorBoundary extends React.Component {
  state = { error: null };

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error, errorInfo) {
    console.error(`[${this.props.label || "App"}]`, error, errorInfo?.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="card error-card">
        <TriangleAlert size={22} />
        <div>
          <strong>{this.props.label ? `${this.props.label} hit a problem` : "Something went wrong"}</strong>
          <p className="muted">{String(this.state.error.message || this.state.error)}</p>
        </div>
        <button className="btn" onClick={() => this.setState({ error: null })}>
          Try again
        </button>
        {!this.props.label && (
          <button className="btn primary" onClick={() => window.location.reload()}>
            Reload page
          </button>
        )}
      </div>
    );
  }
}
