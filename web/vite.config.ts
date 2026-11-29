import { defineConfig } from "vite";

// main.ts uses top-level await (loading cameras.json before building the scene).
export default defineConfig({ build: { target: "es2022" } });
