import fs from "node:fs";
import path from "node:path";
import type { Plugin } from "vite";
import { defineConfig } from "vite";
import basicSsl from "@vitejs/plugin-basic-ssl";

const DATA_DIR = path.resolve(__dirname, "../data");

const MIME_TYPES: Record<string, string> = {
  ".json": "application/json; charset=utf-8",
  ".spz": "application/octet-stream",
  ".rad": "application/octet-stream",
  ".ply": "application/octet-stream",
  ".splat": "application/octet-stream",
  ".m4a": "audio/mp4",
  ".mp3": "audio/mpeg",
  ".wav": "audio/wav",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".png": "image/png",
};

function splattrWorldsPlugin(): Plugin {
  return {
    name: "splattr-worlds-middleware",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const rawUrl = (req.url || "").split("?")[0];

        // GET /api/worlds -> list all packaged worlds under ../data/<scene>/world/world.json
        if (rawUrl === "/api/worlds") {
          const worlds: Array<Record<string, unknown>> = [];
          if (fs.existsSync(DATA_DIR)) {
            for (const entry of fs.readdirSync(DATA_DIR, { withFileTypes: true })) {
              if (!entry.isDirectory()) continue;
              const manifestPath = path.join(DATA_DIR, entry.name, "world", "world.json");
              if (!fs.existsSync(manifestPath)) continue;
              try {
                const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf-8"));
                const splatFile = path.join(DATA_DIR, entry.name, "world", manifest.splat_url || "scene.spz");
                const sizeBytes = fs.existsSync(splatFile) ? fs.statSync(splatFile).size : 0;
                worlds.push({
                  id: entry.name,
                  name: manifest.name || entry.name,
                  num_gaussians: manifest.num_gaussians || 0,
                  splat_size_mb: Number((sizeBytes / (1024 * 1024)).toFixed(2)),
                  manifest_url: `./worlds/${encodeURIComponent(entry.name)}/world.json`,
                });
              } catch {
                // Skip malformed manifests
              }
            }
          }
          res.setHeader("Content-Type", "application/json; charset=utf-8");
          res.end(JSON.stringify({ worlds }, null, 2));
          return;
        }

        // GET /worlds/<scene>/<file> -> stream static files from ../data/<scene>/world/<file>
        if (rawUrl.startsWith("/worlds/")) {
          const rel = decodeURIComponent(rawUrl.slice("/worlds/".length));
          const parts = rel.split("/").filter(Boolean);
          if (parts.length < 2 || parts.some((p) => p === ".." || p.includes("\\"))) {
            res.statusCode = 400;
            res.end("Bad world asset path");
            return;
          }
          const [sceneName, ...rest] = parts;
          const filePath = path.resolve(DATA_DIR, sceneName, "world", ...rest);
          const sceneWorldRoot = path.resolve(DATA_DIR, sceneName, "world");
          if (!filePath.startsWith(sceneWorldRoot) || !fs.existsSync(filePath)) {
            res.statusCode = 404;
            res.end("Not found");
            return;
          }
          const ext = path.extname(filePath).toLowerCase();
          // Inject rad_url in local dev when scene-lod.rad exists so LoD Stream matches GitHub Pages/R2
          if (rest.length === 1 && rest[0] === "world.json") {
            const manifest = JSON.parse(fs.readFileSync(filePath, "utf-8"));
            const radPath = path.join(sceneWorldRoot, "scene-lod.rad");
            if (!manifest.rad_url && fs.existsSync(radPath)) {
              manifest.rad_url = `scene-lod.rad?v=${Math.floor(fs.statSync(radPath).mtimeMs / 1000)}`;
            }
            const body = Buffer.from(JSON.stringify(manifest, null, 2), "utf-8");
            res.setHeader("Content-Type", MIME_TYPES[".json"]);
            res.setHeader("Content-Length", String(body.length));
            res.end(body);
            return;
          }
          const stat = fs.statSync(filePath);
          const totalSize = stat.size;
          res.setHeader("Content-Type", MIME_TYPES[ext] || "application/octet-stream");
          res.setHeader("Accept-Ranges", "bytes");
          const rangeHeader = req.headers.range;
          if (rangeHeader && rangeHeader.startsWith("bytes=")) {
            const [sStr, eStr] = rangeHeader.slice(6).split("-");
            // "bytes=-N" is a suffix range: the last N bytes
            const start = sStr ? parseInt(sStr, 10) : Math.max(0, totalSize - parseInt(eStr, 10));
            const end = sStr && eStr ? Math.min(parseInt(eStr, 10), totalSize - 1) : totalSize - 1;
            if (!Number.isNaN(start) && !Number.isNaN(end) && start <= end && start < totalSize) {
              res.statusCode = 206;
              res.setHeader("Content-Range", `bytes ${start}-${end}/${totalSize}`);
              res.setHeader("Content-Length", String(end - start + 1));
              fs.createReadStream(filePath, { start, end }).pipe(res);
              return;
            }
          }
          res.setHeader("Content-Length", String(totalSize));
          fs.createReadStream(filePath).pipe(res);
          return;
        }

        next();
      });
    },
  };
}

const useHttps = process.env.SPLATTR_HTTPS === "1";

export default defineConfig({
  base: process.env.VITE_BASE_PATH || "./",
  plugins: [splattrWorldsPlugin(), ...(useHttps ? [basicSsl()] : [])],
  server: {
    host: "0.0.0.0",
    port: 5173,
  },
  optimizeDeps: {
    exclude: ["@sparkjsdev/spark"],
  },
});
