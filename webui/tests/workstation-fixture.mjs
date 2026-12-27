import path from "node:path";
import { chromium } from "playwright";
import { createServer } from "vite";
import react from "@vitejs/plugin-react";

const root = path.resolve(import.meta.dirname, "..");

async function launchBrowser() {
  for (const channel of ["chrome", "msedge", undefined]) {
    try { return await chromium.launch({ headless: true, channel }); } catch { /* Only installed browsers. */ }
  }
  throw new Error("An installed Chromium browser is required for the workstation checks");
}

// Vite serves the UI fixture on loopback. Neither the workstation backend nor a trainer runs here.
export async function startWorkstationFixture(t, evidence, extension) {
  const server = await createServer({
    root, configFile: false, cacheDir: path.join(evidence, "vite-cache"),
    server: { host: "127.0.0.1", port: 0, hmr: false, watch: null },
    optimizeDeps: { include: ["react", "react-dom/client", "@tabler/icons-react", "recharts", "@xterm/xterm", "@xterm/addon-fit"] },
    plugins: [{
      name: "isolated-workstation", enforce: "pre",
      transform(source, id) {
        if (!id.replaceAll("\\", "/").endsWith("/src/__tests__/training-render-fixture.jsx")) return;
        return source.replace("const { App } = await", () => extension + "\nconst { App } = await");
      },
      configureServer(instance) {
        instance.middlewares.use(async (request, response, next) => {
          if (request.url?.split("?")[0] !== "/__workstation") return next();
          const html = await instance.transformIndexHtml(request.url, '<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>DFL-PT-WEBUI workstation QA</title></head><body><div id="root"></div><script type="module" src="/src/__tests__/training-render-fixture.jsx"></script></body></html>');
          response.setHeader("Content-Type", "text/html; charset=utf-8");
          response.end(html);
        });
      },
    }, react()],
  });
  t.after(() => server.close());
  await server.listen();
  const origin = `http://127.0.0.1:${server.httpServer.address().port}`;
  const browser = await launchBrowser();
  t.after(() => browser.close());
  return { browser, origin };
}
