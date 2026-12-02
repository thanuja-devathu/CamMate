import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backend = process.env.BACKEND_URL || "http://localhost:8765";
const frontendPort = Number(process.env.FRONTEND_PORT) || 5173;

export default defineConfig({
  plugins: [react()],
  server: {
    port: frontendPort,
    proxy: {
      "/api": { target: backend, changeOrigin: true, ws: true },
    },
  },
});
