import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  server: { watch: { ignored: ["**/src-tauri/**"] } },
  build: { target: ["es2022", "safari16"] },
  test: { environment: "jsdom", setupFiles: ["./tests/setup.ts"] },
});
