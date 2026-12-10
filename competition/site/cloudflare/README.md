# Cloudflare deployment

The demo backend is a Cloudflare Worker with a D1 database. The static site
deploys to Cloudflare Pages. Everything runs on Cloudflare's free tier; the GPU
inference stays on sponsor compute (Modal, Hugging Face or Baseten).

Use a **separate Cloudflare account** for this service: free-tier quotas are
per-account, and the main account already hits daily D1/KV limits from other
projects.

## One-time setup

```bash
cd cloudflare/worker
npm install
npx wrangler login

# create the database, then copy the printed database_id into wrangler.toml
npx wrangler d1 create more-allocation-demo
# edit wrangler.toml: replace REPLACE_AFTER_D1_CREATE

npx wrangler d1 migrations apply more-allocation-demo --remote
```

Set secrets (never commit them):

```bash
npx wrangler secret put MODEL_BASE_URL      # e.g. the Modal or HF endpoint base URL
npx wrangler secret put MODEL_API_KEY
npx wrangler secret put MODEL_NAME
npx wrangler secret put RATE_LIMIT_PEPPER   # random string
# only for a Modal proxy endpoint:
npx wrangler secret put MODAL_PROXY_TOKEN_ID
npx wrangler secret put MODAL_PROXY_TOKEN_SECRET
# payments and admin:
npx wrangler secret put STRIPE_WEBHOOK_SECRET
npx wrangler secret put ADMIN_TOKEN
npx wrangler secret put TURNSTILE_SECRET   # from the Turnstile widget, see below
```

## Bot protection (Turnstile)

Free-tier runs require a Cloudflare Turnstile token; paid runs are exempt
because the payment itself is the anti-sybil cost. The production widget
(`more-allocation-demo`, managed mode, domains `more-allocation-demo.pages.dev`
and `localhost`) was created through the Cloudflare API:

```bash
curl -X POST "https://api.cloudflare.com/client/v4/accounts/<account-id>/challenges/widgets" \
  -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
  -d '{"name":"more-allocation-demo","domains":["more-allocation-demo.pages.dev","localhost"],"mode":"managed"}'
```

The sitekey is public and hardcoded in `src/App.tsx`; the secret is the
`TURNSTILE_SECRET` worker secret above (backed up mode-600 in
`~/.config/halo-demo/turnstile.json`). The widget script loads in
`index.html` and the site renders a compact widget under the run button;
tokens are single-use, so the widget resets after every run. When
`TURNSTILE_SECRET` is not set the check is open, so dev environments keep
working.

Set `ALLOWED_ORIGINS` in `wrangler.toml` to the final Pages URL.

Deploy:

```bash
npx wrangler deploy
```

## Static site

Build with the worker URL and deploy the `dist` folder to Pages:

```bash
cd competition/site
VITE_API_URL=https://more-allocation-demo.<subdomain>.workers.dev \
VITE_STRIPE_PAYMENT_LINK=https://buy.stripe.com/... \
npm run build
npx wrangler pages deploy dist --project-name more-allocation-demo
```

The legacy Supabase env vars (`VITE_SUPABASE_URL` / `VITE_SUPABASE_ANON_KEY`)
still work as a fallback while migrating.

## Payments

1. Stripe Dashboard: create a **Payment Link** for the run pack. Under
   "after payment", redirect to `https://<pages-url>/?session_id={CHECKOUT_SESSION_ID}`.
2. Stripe webhook endpoint: `https://more-allocation-demo.<subdomain>.workers.dev/webhooks/stripe`,
   event `checkout.session.completed`. Put its signing secret in
   `STRIPE_WEBHOOK_SECRET`.
3. The visitor returns with the session id in the URL; the site stores it as
   the claim token and the worker matches it against the entitlement the
   webhook created (hashed, never stored raw).

`PACK_RUNS` in `wrangler.toml` controls runs per pack (default 10).

## Operations

- `GET /admin/costs` with `authorization: Bearer <ADMIN_TOKEN>` shows the run
  ledger, cost accrual and unredeemed packs.
- The cron trigger (every 30 min) records balance checks in `service_state`
  and flips `sales_paused` when credits are exhausted. Provider balance
  queries are currently a skeleton — HF/Modal balance APIs need account-specific
  wiring; until then the pause flag can also be set manually in D1.
- Free tier: `FREE_RUNS_PER_DAY` runs per IP per day (default 1), plus a
  30-requests-per-10-minutes anti-abuse ceiling per IP.
- Worker invocations are capped at 10 ms CPU on the free tier. The tool loop is
  I/O-bound, but watch CPU-time metrics after launch; if it trips, the loop
  moves to sponsor compute behind the same API.

## Cost per run

`ESTIMATED_RUN_COST_USD` is the accrual estimate written to the ledger per run.
Measure real cost after deployment: time a run on the GPU, multiply by the
GPU-hour price, update the variable.

## Privacy posture (audited)

- The worker never writes prompt or instruction text to D1. Audit: every INSERT/UPDATE
  statement was scanned; none reference instruction/prompt/message content. Run records
  store only hashed IPs, timestamps, completion flags, and cost estimates.
- Payment records store payer addresses hashed, amounts, and tx hashes only.
- GPU containers are ephemeral: weights and any prompt data in memory vanish on scale-down
  (60 s idle). No Modal volumes are mounted, so nothing persists across cold starts.
- vLLM logging runs inside the container and dies with it; no log export exists.
