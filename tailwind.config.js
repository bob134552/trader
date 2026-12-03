// Tailwind v3 config for the dashboard. Build with the standalone CLI (no Node needed):
//   tailwindcss -i dashboard/static_src/tailwind.css -o dashboard/static/dashboard/css/app.css --minify
// Download the binary for your OS from https://github.com/tailwindlabs/tailwindcss/releases/tag/v3.4.17
// Re-run after adding new Tailwind classes to a template, and commit app.css.
module.exports = {
  content: [
    './dashboard/templates/**/*.html',
    './templates/**/*.html',
    './dashboard/forms.py',
  ],
  // Built from template variables (e.g. ic-{{ item.level }}), so not found by the scanner.
  safelist: ['ic-ok', 'ic-warn', 'ic-bad'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['ui-sans-serif', 'system-ui', '-apple-system', '"Segoe UI"', 'Roboto', 'sans-serif'],
        mono: ['ui-monospace', '"Cascadia Mono"', 'Consolas', '"SF Mono"', 'monospace'],
      },
    },
  },
  plugins: [],
};
