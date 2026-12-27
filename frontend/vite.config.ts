import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    // Development only: forward API calls to the local FastAPI backend, so the
    // browser sees one origin and the backend needs no CORS configuration.
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
