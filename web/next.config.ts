import path from "node:path";
import type { NextConfig } from "next";

// cacheComponents is intentionally OFF: this is a localhost app whose pages read
// SQLite on every request, and route handlers use `dynamic = "force-dynamic"`.
const nextConfig: NextConfig = {
  reactCompiler: true,
  // Allow the dev server to be reached via 127.0.0.1 as well as localhost.
  allowedDevOrigins: ["127.0.0.1"],
  turbopack: {
    // Pin the root to web/: otherwise Turbopack may infer the repo root and watch data/
    // (SQLite WAL writes → endless rebuild/reload loop in dev).
    root: path.resolve(__dirname),
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
