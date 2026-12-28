import { defineConfig } from 'vitest/config';

// PMIDI_WEB_PORT lets several checkouts run dev servers side by side.
const port = Number(process.env.PMIDI_WEB_PORT ?? 5173);

export default defineConfig({
  server: { port, strictPort: true, host: 'localhost' },
  preview: { port, strictPort: true, host: 'localhost' },
  test: {
    include: ['tests/**/*.test.ts'],
    environment: 'node',
  },
});
