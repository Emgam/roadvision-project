/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

// In development the dashboard calls /api/... and Vite forwards it to roadvision-serve,
// so the browser sees one origin and the API needs no CORS. In Docker, nginx does the same.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ".", "");
  const target = env.ROADVISION_API_URL || "http://127.0.0.1:8000";
  return {
    plugins: [react()],
    server: {
      proxy: {
        "/api": { target, changeOrigin: true, rewrite: (path) => path.replace(/^\/api/, "") },
      },
    },
    test: {
      environment: "jsdom",
      setupFiles: ["./src/test-setup.ts"],
    },
  };
});
