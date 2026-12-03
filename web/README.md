# Web viewer

Interactive viewer for the final reconstruction (`gs-arm@c4_global`), built with three.js +
[Spark](https://sparkjs.dev). Spec: `../WEB_VIEWER_SPEC.md`. Unlisted (noindex) by design.

## Data (regenerate after retraining)
On the GPU box (`nvs` env), from the repo root:
```bash
python scripts/10_export_web.py --data sfm/c4/global \
    --ckpt "outputs/gs-arm@c4_global/ckpts/ckpt_29999_rank0.pt" \
    --novel "outputs/gs-arm@c4_global/novel" --zeronvs outputs/zeronvs --out outputs/web_export
```
Then on a machine with Node (from `web/`):
```bash
rsync -a box:<repo>/outputs/web_export/scene.ply .cache/
rsync -a --exclude scene.ply box:<repo>/outputs/web_export/ public/data/
npx @playcanvas/splat-transform .cache/scene.ply -N public/data/scene.spz   # ~146 MB -> ~13 MB
```
`.spz` keeps full view-dependent color and measured 35-36 dB against the raw PLY; `.sog` was
smaller but visibly degraded (22-25 dB). Never deploy the `.ply` (Cloudflare limit: 25 MiB/file).

## Develop / check / deploy
```bash
npm install
npm run dev                       # or: npm run build && npx vite preview --host 127.0.0.1
node scripts/screenshot.mjs "http://127.0.0.1:4173/#frame=19" /tmp/shot.png   # headless check
npm run deploy                    # Workers static assets -> nvs.dannyyoustra.com (wrangler.jsonc; needs `npx wrangler login`)
```
Deep links: `#frame=<n>` opens at recorded frame n. `?splat=<file>` loads another file from
`data/` (local comparisons only).
