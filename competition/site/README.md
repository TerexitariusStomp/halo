# More Allocation site

The public demo is at <https://terexitariusstomp.github.io/halo-allocation-demo/>. It uses GitHub Pages for the static site, a Supabase Edge Function for the server-side adapter and an authenticated Hugging Face Inference Endpoint for the model.

The model endpoint is `more-alloc-gptoss-a100`. It runs one A100 when active, scales to zero when idle and restarts on the next request. The first request after an idle period returns a warming response without using one of the visitor's rate-limited runs; the site retries automatically. A warm end-to-end run on December 10, 2026 committed an allocation in 3.9 seconds and passed all 16 floor checks. That was one run, not a reliability measurement.

## Model serving

The endpoint serves `more-allocation-gpt-oss-20b` from `Terexitarius2/more-life-capacity-gpt-oss-20b-v30-e1` at revision `8f360d73a6e0ac34c3824a86ae54f772f3e95e83`. I compared the Hugging Face file metadata for its 16 root-level model files with `checkpoint-100/` in `Terexitarius2/more-gptoss-grpo-internalize-v3` at revision `15d4ba0a54df5296264f7d093b7deec7e5d58aa3`; the file names, sizes and LFS object IDs matched. This avoids the Inference Endpoint limitation that model files must be at repository root.

The custom endpoint image is `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. The server uses vLLM 0.32.0, Halo's GPT-OSS tool and reasoning parser plugins, `/repository/chat_template.jinja`, a 16,384-token context limit and prefix caching. The endpoint type is authenticated, so visitors cannot call it directly without a Hugging Face credential.

A second H200 endpoint, `more-alloc-gptoss-demo`, is paused. The A100 endpoint is the one referenced by Supabase because it costs less per hour.

## Browser to model path

1. GitHub Pages serves the static React build.
2. The browser calls `model-test` with the Supabase anon key.
3. The Edge Function probes `/v1/models`. A 503 means the GPU endpoint is cold, so the function returns `warming: true` before reserving a rate-limited run.
4. When the endpoint is warm, the function reserves one of five runs per IP hash per ten-minute window, sends the fixed synthetic scenario and tool definitions to the model, executes the tool calls and returns the allocation trace.
5. The model credential stays in Supabase secrets. The browser receives only the Supabase URL and anon key.

The function now allows 25 model turns. The fixed scenario usually needs 12 turns before the first allocation attempt: six inspections, five verifications and one commit. The earlier five-turn cap could never complete that sequence.

## Local preview

Run `npm install`, copy `.env.example` to `.env`, then set the Supabase URL and public anon key. `npm run dev` starts the Vite preview. `npm run build` passes after the current changes.

## Deployment records

The Supabase project is `halo-allocation-demo`, reference `pnolyrxbuyrqclkpscsw`. The rate-limit migration in `supabase/migrations/20261209000000_demo_rate_limit.sql` returned HTTP 201 through the Management API. The Edge Functions `model-test` and `site` are deployed. `site` was an experiment in serving the static HTML through Supabase; Supabase rewrites function HTML responses to `text/plain` with a sandboxing content-security policy, so GitHub Pages is the working static host.

The public Pages repository is `TerexitariusStomp/halo-allocation-demo`. It contains only the built static files. Its current content embeds the public Supabase anon key, which is expected for this architecture.

A mode-600 local environment file exists outside this checkout at `/home/shredder/.config/halo-demo/env`. It contains the Supabase keys, the Hugging Face token and the rate-limit pepper. Do not copy it into the repository.

## Secrets and credit limits

The current `MODEL_API_KEY` is the local Hugging Face write token because Hugging Face required an interactive password confirmation before creating a fine-grained token. That token is broader than the demo needs. Replace it with a fine-grained token limited to Inference Endpoint calls when the account owner can complete the Hugging Face security check, then update the Supabase secret.

The two Hugging Face coupon emails found in Gmail had already been claimed. The billing page showed $0.73 in credits and $299.64 in current-period usage after the A100 checks. Check the billing page before opening the demo to more traffic. A scale-to-zero endpoint still incurs GPU charges while it is starting, running and waiting for its 15-minute idle timeout. Manual scale-down after a test avoids the idle wait.

Modal's sponsor credit path requires a payment card even when paying with credits, so it was not used. The Baseten credit form was not successfully submitted. The Nebius Builder application is under review, and no Nebius credit has been claimed.

## Files

- `src/App.tsx`: the public React page and automatic warming retry.
- `supabase/functions/model-test/index.ts`: the tool executor, rate limit and inference adapter.
- `supabase/functions/model-test/scenario.ts`: the synthetic scenario and tool definitions.
- `supabase/migrations/20261209000000_demo_rate_limit.sql`: the rate-limit table and RPC.
- `deploy/modal_server.py`: the unused Modal alternative.
- `supabase/functions/site/index.ts`: the Supabase hosting experiment, kept for reference.

The interactive scenario is a hand-authored synthetic fixture. It is separate from the 144 paired held-out scenarios used for the published result. This checkpoint is a research artifact, not a deployment-ready allocation system.

## Cloudflare migration (in progress)

The service is migrating to sponsor compute plus the Cloudflare free tier:
Cloudflare Pages for the static site, a Cloudflare Worker for the backend and
D1 for rate limiting, entitlements and the cost ledger. The Worker adds SSE
streaming of tool progress, a free daily run per visitor, paid run packs via
Stripe Payment Links, and automatic sales pausing when GPU credits run out.
Setup and operations are documented in [cloudflare/README.md](cloudflare/README.md).

## Modal serving — verified live (Dec 9)

The Modal deployment is live and verified end-to-end on one A100-80GB:

- Endpoint: `https://terexmaps--more-allocation-gpt-oss-serve.us-east.modal.run`
  (proxy-auth protected; OpenAI routes under `/v1`).
- GPU: A100-80GB at ~$2.69/hr, down from H100 at ~$4.29/hr (1.6× cheaper). An
  L40S ($1.99/hr, 48 GB) was tested first: the 39 GiB BF16 weights fit, but KV
  cache memory went negative (-3.36 GiB at 0.85 utilization, still failing at
  0.95 with an 8k context), so it is not viable for this checkpoint.
- Cold start: the checkpoint is cached in the persistent volume
  `more-allocation-models` (shared, warm), so starts skip the 39 GiB download;
  weight load plus CUDA graph capture is ~1.5-2 min. Scales to zero after 60 s
  idle. Max one container.
- Verified: `/v1/models` HTTP 200, and real chat completions returned on both
  the A100 test deployment and production.
- Modal spend limit is set to **$0** out-of-pocket; the workspace had $230 in
  credits at deploy time. The persistent volume falls within Modal's included
  1 TiB/month storage tier, but volume billing at a zero spend limit still
  needs verification against the first invoice.
- GPU/memory defaults in `deploy/modal_server.py` can be overridden with the
  `MODAL_GPU`, `GPU_MEM_UTIL` and `MAX_MODEL_LEN` environment variables at
  deploy time (these are read when the app object is built, so they must be set
  in the shell running `modal deploy`).
- Credentials live outside the repo, mode 600, in `~/.config/halo-demo/`:
  `modal-model.json` (MODEL_API_KEY, HF_TOKEN) and `modal-proxy.json`
  (MODAL_PROXY_TOKEN_ID/SECRET). The Modal secret `more-allocation-model-api-v2`
  mirrors the model file.

### Final wiring (manual step remaining)

The live GitHub Pages demo still points at Supabase. To repoint it at Modal,
set the Edge Function secrets (requires a Supabase access token, which was not
available in the deploy environment):

```
supabase secrets set \
  MODEL_BASE_URL=https://terexmaps--more-allocation-gpt-oss-serve.us-east.modal.run/v1 \
  MODEL_API_KEY=<from ~/.config/halo-demo/modal-model.json> \
  MODEL_NAME=more-allocation-gpt-oss-20b \
  MODAL_PROXY_TOKEN_ID=<from ~/.config/halo-demo/modal-proxy.json> \
  MODAL_PROXY_TOKEN_SECRET=<from ~/.config/halo-demo/modal-proxy.json> \
  --project-ref <project-ref>
```

Cold-start caveat for the Supabase adapter: it treats only HTTP 503 as
"warming". Modal holds requests during container start, so the first visitor
run may hit the adapter's probe timeout rather than the warming path; the
Cloudflare Worker migration (the target architecture) needs the same check.
