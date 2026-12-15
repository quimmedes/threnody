import { defineConfig } from 'vite';
import { resolve } from 'path';

export default defineConfig({
  // GitHub Pages serves the site under /<repo>/: the deploy workflow sets PAGES_BASE
  base: process.env.PAGES_BASE || '/',
  server: { port: 5173, strictPort: true, host: '127.0.0.1', fs: { strict: false }, hmr: false, watch: { ignored: ['**/previews/**', '**/tools/**', '**/docs/**'] } },
  build: {
    target: 'es2022',
    chunkSizeWarningLimit: 4000,
    rollupOptions: { input: { main: resolve(import.meta.dirname, 'index.html'), viewer: resolve(import.meta.dirname, 'viewer.html') } },
  },
  optimizeDeps: { exclude: ['@dimforge/rapier3d-compat'] },
});
