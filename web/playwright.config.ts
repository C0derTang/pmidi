import { defineConfig } from '@playwright/test';

// Ports come from the environment so parallel checkouts do not collide.
//   PMIDI_WEB_PORT  Vite dev server (default 5173)
//   PMIDI_WS_PORT   note server; specs that need one start it themselves
const webPort = Number(process.env.PMIDI_WEB_PORT ?? 5173);

export default defineConfig({
  testDir: 'e2e',
  timeout: 60_000,
  fullyParallel: false,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: `http://localhost:${webPort}`,
    // Installed Google Chrome; no browser download needed.
    channel: 'chrome',
    viewport: { width: 1280, height: 720 },
    permissions: ['camera', 'microphone'],
    launchOptions: {
      args: [
        '--use-fake-device-for-media-stream',
        '--use-fake-ui-for-media-stream',
        '--autoplay-policy=no-user-gesture-required',
      ],
    },
  },
  webServer: {
    command: 'npm run dev',
    url: `http://localhost:${webPort}`,
    reuseExistingServer: true,
    timeout: 30_000,
  },
});
