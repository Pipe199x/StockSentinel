# Dashboard (`web/`)

A Next.js 16 static export (React 19, Tailwind 4) built with vendored Aceternity UI Pro components and the Ocean Data Group watermark. It is built into `docs/` and served by Cloudflare Pages. Pick tickers, levels, odds, open positions, FAQ answers and the technical tabs are behind a paywall: `src/lib/data.ts` tries `/data/premium/*` first (the Pages Function answers 401 without a session) and falls back to the redacted public files; `src/components/dashboard/paywall.tsx` shows blurred placeholders and the license-key dialog. In `npm run dev` there is no gate: delete `public/data/premium` to preview the locked page.

> **Next 16 caveat:** `web/AGENTS.md` (written by `next dev`) warns that this Next version differs from what models were trained on. Read `web/node_modules/next/dist/docs/` before changing web code.

## Commands (Node 22)

```bash
cd web
npm install
npm run dev            # copies ../docs/data → public/data (scripts/link-data.mjs), serves http://localhost:3000
npm run build          # next build → web/out
npm run publish:docs   # build + scripts/sync-docs.mjs → ../docs
npm run lint
```

`sync-docs.mjs` deletes everything in `docs/` except `data/`, `CNAME` and `.nojekyll`, then copies `web/out` in. It never copies the dev data over the live data.

In CI, `web.yml` runs `publish:docs` on every push to `main` that touches `web/`, and commits `docs/` (excluding `docs/data`).

## How data reaches the page

`next.config.ts` sets `output: "export"`. The pages fetch `/data/*.json` at runtime, so the daily data commits update the site with **no rebuild**. TypeScript shapes for every published file live in `web/src/lib/data.ts`. Update them when a Python publisher changes a field.

## Layout

| Path | Content |
|---|---|
| `web/src/app/` | `layout.tsx`, `page.tsx` (single page), `globals.css` |
| `web/src/components/dashboard/` | Panels: `signals-board`, `asset-detail`, `validation`, `risk`, `paper`, `models-news`, `panel` |
| `web/src/components/charts/` | `line-chart` |
| `web/src/components/ui/`, `web/src/block/` | Vendored Aceternity / shadcn components (no registry token needed in CI) |
| `web/src/components/brand/` | Ocean Data Group mark and watermark |
| `web/src/lib/` | `data.ts` (types + fetch hooks), `format.ts`, `utils.ts` |
| `web/scripts/` | `link-data.mjs` (dev), `sync-docs.mjs` (publish) |
| `web/public/brand/` | Logos (also used by `README.md`) |

## Rules

- Page order (2026-12-10, "less is more"): hero with the live account (`live-paper.tsx`, from `broker_summary.json`; the broker is not named on the page) → Today's picks → How it works (3 steps) → short FAQ → unlock CTA (Gumroad) → footer. Headlines, the backtest story, the model portfolio and technical details are no longer on the page; their components remain. Positions in the live account are paid (premium copy only).

- Trade cards label picks the ledger did not book (`booked === false`): "already holding since <date>", a side reversal, or "not booked". The FAQ entry on checking picks appears only when `manifest.commitments.health` is `ok`.

- Edit `web/`, never the built files in `docs/`.
- No Massive data may be embedded in the build; the data is fetched from `docs/data` behind Access.
