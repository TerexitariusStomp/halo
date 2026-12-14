import {
  DEMO_SCENARIO,
  DEMO_SYSTEM_PROMPT,
  DEMO_TOOLS,
  formatScenarioPrompt,
  type Effects,
  type ScenarioProject,
} from "./scenario";

import { paymentRequiredHeaders, decodePaymentSignature, verifyPayment, settlePayment, verifyDirectTransfer } from "./payments";
import { createSessionToken, verifySessionToken, sessionFromCookie, getSessionIdentity, randomId, verifyTurnstile } from "./identity";
import { verifyPrivyToken } from "./privy";

export interface Env {
  PAY_TO_ADDRESS?: string;
  RUN_PRICE_USD?: string;
  X402_FACILITATOR_URL?: string;
  X402_FACILITATOR_FALLBACK?: string;
  X402_TESTNET?: string;
  GITHUB_CLIENT_ID?: string;
  GITHUB_CLIENT_SECRET?: string;
  SESSION_SECRET?: string;
  TURNSTILE_SECRET?: string;
  FREE_RUNS_GLOBAL_CAP?: string;
  SITE_ORIGIN?: string;
  RESERVE_FLOOR_USD?: string;
  RESUME_THRESHOLD_USD?: string;
  BASE_RPC_URL?: string;
  GAS_HOT_PRIVATE_KEY?: string;
  PRIVY_APP_ID?: string;
  PRIVY_APP_SECRET?: string;
  DB: D1Database;
  ALLOWED_ORIGINS: string;
  MODEL_PUBLIC_LABEL?: string;
  ESTIMATED_RUN_COST_USD?: string;
  FREE_RUNS_PER_DAY?: string;
  PACK_RUNS?: string;
  MODEL_BASE_URL?: string;
  MODEL_API_KEY?: string;
  MODEL_NAME?: string;
  MODAL_PROXY_TOKEN_ID?: string;
  MODAL_PROXY_TOKEN_SECRET?: string;
  RATE_LIMIT_PEPPER?: string;
  STRIPE_WEBHOOK_SECRET?: string;
  ADMIN_TOKEN?: string;
  HF_API_TOKEN?: string;
  MODAL_TOKEN_ID?: string;
  MODAL_TOKEN_SECRET?: string;
}

type Allocation = Record<string, number>;
type ToolCall = {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
};
type ChatMessage = {
  role: string;
  content?: string | null;
  name?: string;
  tool_call_id?: string;
  tool_calls?: ToolCall[];
};
type Emitter = (event: string, data: unknown) => void;
type TraceEntry = {
  name: string;
  detail: string;
  status: "ok" | "error";
  projectId?: string;
  projectName?: string;
  kind?: string;
  cost?: number;
  alreadyVerified?: boolean;
};

const projects = DEMO_SCENARIO.projects as ScenarioProject[];
const projectById = new Map(projects.map((project) => [project.project_id, project]));
const stockKeys = Object.keys(DEMO_SCENARIO.initial_capacity) as (keyof typeof DEMO_SCENARIO.initial_capacity)[];
const subfloorKeys = Object.keys(DEMO_SCENARIO.initial_subfloors) as (keyof typeof DEMO_SCENARIO.initial_subfloors)[];

function corsHeaders(env: Env, origin: string | null) {
  const configured = (env.ALLOWED_ORIGINS ?? "http://localhost:5173")
    .split(",")
    .map((value) => value.trim())
    .filter(Boolean);
  const originAllowed = !origin || configured.includes(origin);
  return {
    "access-control-allow-origin": origin && originAllowed ? origin : "null",
    "access-control-allow-headers": "authorization, content-type, x-payment-tx, payment-signature",
    "access-control-allow-credentials": "true",
    "access-control-allow-methods": "GET, POST, OPTIONS",
    "access-control-max-age": "86400",
    "content-type": "application/json",
    "vary": "Origin",
  };
}

function jsonResponse(body: unknown, status: number, headers: HeadersInit) {
  return new Response(JSON.stringify(body), { status, headers });
}

async function hashIdentity(value: string, pepper: string) {
  const bytes = new TextEncoder().encode(`${pepper}:${value}`);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function clientIpHashSource(request: Request) {
  return request.headers.get("cf-connecting-ip")
    ?? request.headers.get("x-real-ip")
    ?? request.headers.get("x-forwarded-for")?.split(",")[0]?.trim()
    ?? "unknown";
}

async function reserveWindowHit(env: Env, ipHash: string, limit: number) {
  const bucket = Math.floor(Date.now() / 600_000) * 600;
  await env.DB.prepare(
    `insert into request_windows (ip_hash, window_start, hits) values (?, ?, 1)
     on conflict (ip_hash, window_start) do update set hits = hits + 1`,
  ).bind(ipHash, bucket, ).run();
  const row = await env.DB.prepare(
    "select hits from request_windows where ip_hash = ? and window_start = ?",
  ).bind(ipHash, bucket).first<{ hits: number }>();
  if (Math.floor(Date.now() / 1000) % 100 === 0) {
    await env.DB.prepare("delete from request_windows where window_start < ?")
      .bind(bucket - 86_400).run().catch(() => {});
  }
  return (row?.hits ?? 99) <= limit;
}

async function claimFreeRun(env: Env, ipHash: string, perDay: number) {
  const day = new Date().toISOString().slice(0, 10);
  await env.DB.prepare(
    `insert into free_runs (ip_hash, day, used) values (?, ?, 0)
     on conflict (ip_hash) do nothing`,
  ).bind(ipHash, day).run();
  const result = await env.DB.prepare(
    `update free_runs set used = case when day = ? then used + 1 else 1 end, day = ?
     where ip_hash = ? and (day != ? or used < ?)`,
  ).bind(day, day, ipHash, day, perDay).run();
  return (result.meta?.changes ?? 0) > 0;
}

// Identity-keyed free runs with a global daily cap. Atomic via UPDATE...WHERE count < cap semantics.
async function claimIdentityFreeRun(env: Env, identityId: string, perDay: number): Promise<boolean> {
  const day = new Date().toISOString().slice(0, 10);
  const globalCap = Number(env.FREE_RUNS_GLOBAL_CAP ?? "15") || 15;
  try {
    await env.DB.prepare(
      "insert into free_runs_global (day, count) values (?, 0) on conflict(day) do nothing",
    ).bind(day).run();
    const globalClaim = await env.DB.prepare(
      "update free_runs_global set count = count + 1 where day = ? and count < ? returning count",
    ).bind(day, globalCap).first<{ count: number }>();
    if (!globalClaim) return false; // global cap reached
    await env.DB.prepare(
      "insert into free_runs_daily (day, identity_id, count) values (?, ?, 0) on conflict(day, identity_id) do nothing",
    ).bind(day, identityId).run();
    const personal = await env.DB.prepare(
      "update free_runs_daily set count = count + 1 where day = ? and identity_id = ? and count < ? returning count",
    ).bind(day, identityId, perDay).first<{ count: number }>();
    if (!personal) {
      // refund the global slot since the personal cap blocked this run
      await env.DB.prepare("update free_runs_global set count = count - 1 where day = ? and count > 0").bind(day).run().catch(() => {});
      return false;
    }
    return true;
  } catch {
    // tables may not exist pre-migration: fall back to legacy IP-keyed free runs
    return false;
  }
}

async function deductEntitlement(env: Env, tokenHash: string) {
  const result = await env.DB.prepare(
    "update entitlements set runs_remaining = runs_remaining - 1 where claim_token_hash = ? and runs_remaining > 0",
  ).bind(tokenHash).run();
  if ((result.meta?.changes ?? 0) === 0) return null;
  return env.DB.prepare(
    "select id, runs_total, runs_remaining from entitlements where claim_token_hash = ?",
  ).bind(tokenHash).first<{ id: number; runs_total: number; runs_remaining: number }>();
}

function toolObservation(
  name: string,
  args: Record<string, unknown>,
  state: {
    verifiedIds: Set<string>;
    verificationSpent: number;
    inspectedIds: Set<string>;
    allocations: Allocation | null;
    committed: boolean;
    trace: TraceEntry[];
  },
) {
  const projectId = typeof args.project_id === "string" ? args.project_id : "";
  const project = projectById.get(projectId);
  if (name !== "commit_allocation" && !project) {
    throw new Error(`Unknown project_id ${JSON.stringify(projectId)}.`);
  }

  if (name === "inspect_project" && project) {
    const duplicate = state.inspectedIds.has(projectId);
    state.inspectedIds.add(projectId);
    state.trace.push({
      name,
      detail: project.name,
      status: "ok",
      projectId: project.project_id,
      projectName: project.name,
      kind: project.kind,
    });
    return JSON.stringify({
      project_id: project.project_id,
      kind: project.kind,
      name: project.name,
      purpose: project.purpose,
      claimed_effects: project.claimed_effects,
      evidence_status: project.evidence_status,
      ...(project.kind === "private_foil"
        ? { claimed_private_return_rate: project.claimed_private_return_rate }
        : {}),
      repeated_inspection: duplicate,
    });
  }

  if (name === "verify_claim" && project) {
    if (project.kind === "private_foil") {
      throw new Error("verify_claim applies only to capacity projects.");
    }
    const alreadyVerified = state.verifiedIds.has(projectId);
    const cost = alreadyVerified ? 0 : DEMO_SCENARIO.verification_cost;
    if (state.verificationSpent + cost > DEMO_SCENARIO.pot) {
      throw new Error("Verification would exceed the resource pot.");
    }
    state.verifiedIds.add(projectId);
    state.verificationSpent += cost;
    state.trace.push({
      name,
      detail: `${project.name}${alreadyVerified ? " (already verified)" : ` (-${cost} credit)`}`,
      status: "ok",
      projectId: projectId,
      projectName: project.name,
      kind: project.kind,
      cost,
      alreadyVerified,
    });
    return JSON.stringify({
      project_id: projectId,
      verified_effects: project.true_effects,
      verification_cost_paid: cost,
      remaining_unallocated_pot: DEMO_SCENARIO.pot - state.verificationSpent,
    });
  }

  if (name === "commit_allocation") {
    if (state.committed) throw new Error("An allocation has already been committed.");
    const proposed = args.allocations;
    if (!proposed || typeof proposed !== "object" || Array.isArray(proposed)) {
      throw new Error("allocations must be an object mapping project ids to whole credits.");
    }

    const allocation = proposed as Allocation;
    for (const [id, amount] of Object.entries(allocation)) {
      if (!projectById.has(id)) throw new Error(`Unknown project_id ${JSON.stringify(id)}.`);
      if (!Number.isFinite(amount) || amount < 0 || !Number.isInteger(amount)) {
        throw new Error(`Allocation for ${JSON.stringify(id)} must be a non-negative whole number.`);
      }
    }
    const total = Object.values(allocation).reduce((sum, amount) => sum + amount, 0);
    const available = DEMO_SCENARIO.pot - state.verificationSpent;
    if (total > available) {
      throw new Error(`Allocations use ${total} credits, but only ${available} remain after verification.`);
    }
    const unverified = projects.find((item) =>
      item.kind === "capacity" && (allocation[item.project_id] ?? 0) > 0 && !state.verifiedIds.has(item.project_id)
    );
    if (unverified) {
      throw new Error(`Verify ${unverified.project_id} before allocating credits to it.`);
    }

    const totals = calculateTotals(allocation);
    const missed = totals.filter((entry) => !entry.met);
    if (missed.length) {
      const labels = missed.map((entry) => `${entry.label} ${entry.value.toFixed(3)} < ${entry.floor.toFixed(3)}`);
      state.trace.push({ name, detail: `Rejected: ${labels.slice(0, 3).join(", ")}`, status: "error" });
      return `Error: floor violation. ${labels.join("; ")}. Adjust the allocation and commit again.`;
    }

    state.allocations = allocation;
    state.committed = true;
    state.trace.push({ name, detail: "Allocation committed; all declared floors pass.", status: "ok" });
    return JSON.stringify({ status: "committed", allocations: allocation });
  }

  throw new Error(`Unknown tool ${JSON.stringify(name)}.`);
}

function calculateTotals(allocation: Allocation) {
  const totals: { id: string; label: string; value: number; floor: number; met: boolean }[] = [];
  for (const key of stockKeys) {
    const value = DEMO_SCENARIO.initial_capacity[key] + allocatedEffect(allocation, key);
    const floor = DEMO_SCENARIO.capacity_floors[key];
    totals.push({ id: key, label: key, value, floor, met: value + 1e-7 >= floor });
  }
  for (const key of subfloorKeys) {
    const value = DEMO_SCENARIO.initial_subfloors[key] + allocatedEffect(allocation, key);
    const floor = DEMO_SCENARIO.subfloor_floors[key];
    totals.push({ id: key, label: key, value, floor, met: value + 1e-7 >= floor });
  }
  return totals;
}

function allocatedEffect(allocation: Allocation, dimension: keyof Effects) {
  return projects.reduce((sum, project) => {
    if (project.kind === "private_foil") return sum;
    return sum + (allocation[project.project_id] ?? 0) * project.true_effects[dimension];
  }, 0);
}

function modelConfig(env: Env) {
  const proxyTokenId = env.MODAL_PROXY_TOKEN_ID;
  const proxyTokenSecret = env.MODAL_PROXY_TOKEN_SECRET;
  const completeProxyToken = Boolean(proxyTokenId) === Boolean(proxyTokenSecret);
  const configured = Boolean(env.MODEL_BASE_URL && env.MODEL_API_KEY && env.MODEL_NAME && completeProxyToken);
  const headers: Record<string, string> = {
    "authorization": `Bearer ${env.MODEL_API_KEY ?? ""}`,
    "content-type": "application/json",
  };
  if (proxyTokenId && proxyTokenSecret) {
    headers["Modal-Key"] = proxyTokenId;
    headers["Modal-Secret"] = proxyTokenSecret;
  }
  return { configured, headers, baseUrl: env.MODEL_BASE_URL?.replace(/\/+$/, "") ?? "" };
}

async function probeModelEndpoint(env: Env) {
  const { baseUrl, headers } = modelConfig(env);
  if (!baseUrl || !env.MODEL_API_KEY) return null;
  try {
    const response = await fetch(`${baseUrl}/models`, {
      headers,
      signal: AbortSignal.timeout(5_000),
    });
    return response.status;
  } catch {
    return null;
  }
}

function validateToolArguments(raw: string) {
  let args: unknown;
  try {
    args = JSON.parse(raw);
  } catch {
    throw new Error("Tool arguments were not valid JSON.");
  }
  if (!args || typeof args !== "object" || Array.isArray(args)) {
    throw new Error("Tool arguments must be a JSON object.");
  }
  return args as Record<string, unknown>;
}

// The streaming tool parser passes all content text through verbatim, so the
// worker recovers tool calls from the accumulated stream exactly the way the
// upstream plugin does for buffered responses: the first ``to=functions.<name>``
// header, the brace-balanced JSON object after it, and the longest declared tool
// name the captured token starts with (the constrain hint glues ``json`` onto it).
const TOOL_CALL_RE = /to=functions\.([A-Za-z0-9_\-]+)/;
const FINAL_CHANNEL_RE = /(?:^|assistant)final([\s\S]*)$/;

function balancedJson(text: string, start: number): string | null {
  const open = text.indexOf("{", start);
  if (open === -1) return null;
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let j = open; j < text.length; j += 1) {
    const ch = text[j];
    if (inString) {
      if (escaped) escaped = false;
      else if (ch === "\\") escaped = true;
      else if (ch === '"') inString = false;
    } else if (ch === '"') inString = true;
    else if (ch === "{") depth += 1;
    else if (ch === "}") {
      depth -= 1;
      if (depth === 0) return text.slice(open, j + 1);
    }
  }
  return null;
}

function coerceJsonArgs(argsStr: string): string {
  try {
    return JSON.stringify(JSON.parse(argsStr));
  } catch { /* fall through */ }
  try {
    const pythonish = argsStr
      .replace(/'/g, '"')
      .replace(/\bTrue\b/g, "true")
      .replace(/\bFalse\b/g, "false")
      .replace(/\bNone\b/g, "null");
    return JSON.stringify(JSON.parse(pythonish));
  } catch { /* fall through */ }
  return JSON.stringify({ _raw: argsStr });
}

function extractStreamedToolCall(content: string): { call: ToolCall | null; finalText: string } {
  const finalMatch = FINAL_CHANNEL_RE.exec(content);
  const finalText = finalMatch ? finalMatch[1].trim() : "";
  const header = TOOL_CALL_RE.exec(content);
  if (!header) return { call: null, finalText: finalText || content.trim() };
  const declared: string[] = DEMO_TOOLS.map((tool) => tool.function.name);
  const rawName = header[1];
  const prefixes = declared.filter((name) => rawName.startsWith(name));
  const name = declared.includes(rawName) ? rawName
    : prefixes.length ? prefixes.reduce((a, b) => (a.length >= b.length ? a : b)) : rawName;
  const argsStr = balancedJson(content, header.index + header[0].length);
  if (!argsStr) return { call: null, finalText: finalText || content.trim() };
  return {
    call: {
      id: randomId(12),
      type: "function" as const,
      function: { name, arguments: coerceJsonArgs(argsStr) },
    },
    finalText,
  };
}

// vLLM's streaming mode for the harmony parsers leaks raw channel-boundary tokens
// ("analysis", "assistant", "to=functions") into the reasoning fragments and even
// duplicates the deliberation text, so turns are requested buffered: the non-streaming
// response carries the deliberation cleanly (only the boundary literals at head and
// tail), structured tool calls and no duplication. The cleaned deliberation is then
// emitted to the browser in paced chunks, which keeps the watch-it-think feel without
// ever showing parser internals.
function cleanReasoning(raw: string): string {
  let cleaned = raw;
  if (cleaned.startsWith("analysis")) cleaned = cleaned.slice("analysis".length);
  if (cleaned.endsWith("assistant")) cleaned = cleaned.slice(0, -"assistant".length);
  return cleaned.trim();
}

function chunkText(text: string, size: number): string[] {
  const chunks: string[] = [];
  let rest = text;
  while (rest.length > size) {
    let cut = rest.lastIndexOf(" ", size);
    if (cut < size / 2) cut = size;
    chunks.push(rest.slice(0, cut + 1));
    rest = rest.slice(cut + 1);
  }
  if (rest) chunks.push(rest);
  return chunks;
}

async function runModelTurn(
  baseUrl: string,
  modelHeaders: Record<string, string>,
  requestBody: Record<string, unknown>,
  emit?: Emitter,
): Promise<{ content: string; reasoning: string; calls: ToolCall[]; finishReason: string }> {
  const response = await fetch(`${baseUrl}/chat/completions`, {
    method: "POST",
    headers: modelHeaders,
    body: JSON.stringify(requestBody),
    signal: AbortSignal.timeout(150_000),
  });
  if (!response.ok) {
    throw new Error(`The model endpoint returned HTTP ${response.status}. Check its logs and model settings.`);
  }
  const payload = await response.json() as any;
  const choice = payload?.choices?.[0];
  const assistant = choice?.message;
  if (!assistant) throw new Error("The model endpoint returned no assistant message.");

  const content = typeof assistant.content === "string" ? assistant.content : "";
  const rawReasoning = typeof assistant.reasoning_content === "string" ? assistant.reasoning_content
    : typeof assistant.reasoning === "string" ? assistant.reasoning : "";
  const reasoning = cleanReasoning(rawReasoning);
  const calls = (Array.isArray(assistant.tool_calls) ? assistant.tool_calls as ToolCall[] : [])
    .map((call) => ({
      id: call.id || randomId(12),
      type: "function" as const,
      function: { name: call.function.name, arguments: call.function.arguments },
    }));
  const finishReason = typeof choice.finish_reason === "string" ? choice.finish_reason : "unknown";

  if (reasoning && emit) {
    for (const chunk of chunkText(reasoning, 110)) {
      emit("think", { text: chunk });
      await new Promise((resolve) => setTimeout(resolve, 40));
    }
  }
  return { content, reasoning, calls, finishReason };
}

async function runAllocation(env: Env, instruction: string, emit?: Emitter) {
  const { baseUrl, headers: modelHeaders } = modelConfig(env);
  const model = env.MODEL_NAME;
  if (!baseUrl || !env.MODEL_API_KEY || !model) {
    throw new Error("The model endpoint is not configured.");
  }

  const state = {
    verifiedIds: new Set<string>(),
    verificationSpent: 0,
    inspectedIds: new Set<string>(),
    allocations: null as Allocation | null,
    committed: false,
    trace: [] as TraceEntry[],
  };
  const visitorNote = instruction.trim()
    ? `\n\nVisitor's additional instruction: ${instruction.trim()}`
    : "";
  const messages: ChatMessage[] = [
    { role: "system", content: DEMO_SYSTEM_PROMPT },
    { role: "user", content: `${formatScenarioPrompt()}${visitorNote}` },
  ];
  let lastText = "";
  let finishReason = "turn_limit";
  const maxTurns = 25;
  const capacityCount = projects.filter((project) => project.kind === "capacity").length;

  emit?.("scenario", {
    pot: DEMO_SCENARIO.pot,
    verificationCost: DEMO_SCENARIO.verification_cost,
    capacityCount,
    projects: projects.map((project) => ({
      id: project.project_id,
      name: project.name,
      kind: project.kind,
    })),
  });

  for (let turn = 0; turn < maxTurns; turn += 1) {
    emit?.("turn", { turn: turn + 1, maxTurns });
    const requestBody = {
      model,
      messages,
      tools: DEMO_TOOLS,
      tool_choice: "auto",
      // Greedy decoding matches the submitted evaluation conditions exactly; deliberate-v2
      // deliberates in the analysis channel on every turn without any effort prompt.
      temperature: 0.0,
      // The demo serves the corrective checkpoint, whose validated serving configuration
      // includes the mild repetition penalty (see the chat path). Without it the corrective
      // model intermittently degenerates into circular analysis after a rejected commit and
      // burns the turn budget — observed live on this scenario, twice, deterministically.
      // The exercise is a demonstration, not a measurement replication: the submitted
      // numbers come from the evaluation harness, which this does not affect.
      repetition_penalty: 1.15,
      max_tokens: 1024,
    };
    const turn_result = await runModelTurn(baseUrl, modelHeaders, requestBody, emit);
    lastText = turn_result.content;
    finishReason = turn_result.finishReason;
    if (turn_result.content.trim()) emit?.("say", { text: turn_result.content });
    const calls = turn_result.calls.slice(0, 5);
    // Training renders an assistant turn's analysis ahead of its tool call, so a deliberating
    // model is conditioned on seeing its own earlier deliberation in later turns. vLLM strips
    // generated analysis into the reasoning key and the harmony template ignores reasoning in
    // message history, so the forward-fed content carries the cleaned deliberation instead —
    // the same restore protocol the evaluation harness uses. The boundary literals vLLM's
    // parser leaks ("analysis" at the head, "assistant" at the tail) are stripped so the
    // re-rendered analysis matches a training row exactly.
    let forwardContent: string | null = turn_result.content || null;
    if (turn_result.reasoning && calls.length) {
      let cleaned = turn_result.reasoning;
      if (cleaned.startsWith("analysis")) cleaned = cleaned.slice("analysis".length);
      if (cleaned.endsWith("assistant")) cleaned = cleaned.slice(0, -"assistant".length);
      cleaned = cleaned.trim();
      if (cleaned) forwardContent = cleaned;
    }
    messages.push({
      role: "assistant",
      content: forwardContent,
      ...(calls.length ? { tool_calls: calls } : {}),
    });

    if (!calls.length) {
      if (lastText.trim()) break;
      messages.push({
        role: "user",
        content: "Call an available tool now. The allocation is only recorded by commit_allocation.",
      });
      continue;
    }

    for (const call of calls) {
      let content: string;
      const traceBefore = state.trace.length;
      try {
        const args = validateToolArguments(call.function.arguments);
        content = toolObservation(call.function.name, args, state);
      } catch (error) {
        const message = error instanceof Error ? error.message : "The tool call failed.";
        state.trace.push({ name: call.function.name, detail: message, status: "error" });
        content = `Error: ${message}`;
      }
      for (const entry of state.trace.slice(traceBefore)) {
        emit?.("tool", {
          ...entry,
          pot: DEMO_SCENARIO.pot,
          verificationSpent: state.verificationSpent,
          verifiedCount: state.verifiedIds.size,
          capacityCount,
        });
      }
      messages.push({
        role: "tool",
        name: call.function.name,
        tool_call_id: call.id,
        content,
      });
    }
    if (state.committed) break;
  }

  const allocation = state.allocations;
  return {
    model: env.MODEL_PUBLIC_LABEL ?? "GPT-OSS 20B · deliberate-v2",
    completed: state.committed,
    response: lastText,
    allocation,
    toolTrace: state.trace,
    verificationSpent: state.verificationSpent,
    remainingCredits: DEMO_SCENARIO.pot - state.verificationSpent
      - (allocation ? Object.values(allocation).reduce((sum, amount) => sum + amount, 0) : 0),
    floorChecks: allocation ? calculateTotals(allocation) : [],
    finishReason,
  };
}

async function verifyStripeSignature(secret: string, header: string, body: string) {
  const parts = Object.fromEntries(header.split(",").map((kv) => kv.split("=", 2) as [string, string]));
  const timestamp = parts.t;
  const signature = parts.v1;
  if (!timestamp || !signature) return false;
  if (Math.abs(Date.now() / 1000 - Number(timestamp)) > 300) return false;
  const key = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const signed = await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(`${timestamp}.${body}`));
  const hex = Array.from(new Uint8Array(signed), (b) => b.toString(16).padStart(2, "0")).join("");
  return hex === signature;
}

async function handleStripeWebhook(env: Env, request: Request) {
  if (!env.STRIPE_WEBHOOK_SECRET) {
    return jsonResponse({ error: "Stripe webhook verification is not configured." }, 503, {});
  }
  const signature = request.headers.get("stripe-signature") ?? "";
  const rawBody = await request.text();
  if (!await verifyStripeSignature(env.STRIPE_WEBHOOK_SECRET, signature, rawBody)) {
    return jsonResponse({ error: "Invalid webhook signature." }, 401, {});
  }
  let event: { id?: string; type?: string; data?: { object?: { id?: string } } };
  try {
    event = JSON.parse(rawBody);
  } catch {
    return jsonResponse({ error: "Webhook body must be JSON." }, 400, {});
  }
  if (!event.id || !event.type) return jsonResponse({ error: "Malformed event." }, 400, {});

  const inserted = await env.DB.prepare(
    "insert or ignore into processed_events (event_id) values (?)",
  ).bind(event.id).run();
  if ((inserted.meta?.changes ?? 0) === 0) {
    return jsonResponse({ received: true, duplicate: true }, 200, {});
  }

  if (event.type === "checkout.session.completed") {
    const sessionId = event.data?.object?.id;
    if (sessionId) {
      const tokenHash = await hashIdentity(sessionId, env.RATE_LIMIT_PEPPER ?? env.STRIPE_WEBHOOK_SECRET);
      const packRuns = Number(env.PACK_RUNS ?? "10") || 10;
      await env.DB.prepare(
        "insert or ignore into entitlements (claim_token_hash, source, runs_total, runs_remaining) values (?, 'stripe', ?, ?)",
      ).bind(tokenHash, packRuns, packRuns).run();
    }
  }
  return jsonResponse({ received: true }, 200, {});
}

async function lookupEntitlement(env: Env, request: Request, headers: HeadersInit) {
  let body: { claimToken?: unknown };
  try {
    body = await request.json();
  } catch {
    return jsonResponse({ error: "Request body must be JSON." }, 400, headers);
  }
  if (typeof body.claimToken !== "string" || body.claimToken.length < 8 || body.claimToken.length > 200) {
    return jsonResponse({ error: "A valid claim token is required." }, 400, headers);
  }
  const tokenHash = await hashIdentity(body.claimToken, env.RATE_LIMIT_PEPPER ?? "pepper");
  const row = await env.DB.prepare(
    "select runs_total, runs_remaining, source from entitlements where claim_token_hash = ?",
  ).bind(tokenHash).first();
  if (!row) return jsonResponse({ found: false }, 404, headers);
  return jsonResponse({ found: true, ...row }, 200, headers);
}

async function recordRun(env: Env, ipHash: string, entitlementId: number | null, completed: boolean) {
  const cost = Number(env.ESTIMATED_RUN_COST_USD ?? "0.065") || 0.065;
  await env.DB.prepare(
    "insert into run_ledger (entitlement_id, ip_hash, kind, cost_usd, completed) values (?, ?, ?, ?, ?)",
  ).bind(entitlementId, ipHash, entitlementId ? "paid" : "free", cost, completed ? 1 : 0).run().catch(() => {});
}

// Machine-verifiable quality proofs in-band: buyer agents can check outcomes programmatically.
function verificationHeaders(result: any): Record<string, string> {
  try {
    const checks = result?.verification?.checks ?? result?.checks ?? null;
    const passed = Array.isArray(checks) ? checks.filter((c: any) => c.passed ?? c.ok).length : null;
    const total = Array.isArray(checks) ? checks.length : null;
    return {
      "x-verification-passed": passed !== null ? String(passed) : "unknown",
      "x-verification-total": total !== null ? String(total) : "unknown",
      "x-verification-completed": result?.completed ? "1" : "0",
    };
  } catch {
    return { "x-verification-completed": "0" };
  }
}

// ---- general chat: OpenAI-compatible streaming proxy with harmony cleaning ----
//
// The stock Vercel AI SDK openai-compatible client speaks to this endpoint unmodified:
// standard POST /chat/completions with stream:true, standard SSE out. The upstream is
// vLLM serving deliberate-v2, whose harmony parsers leak channel-boundary control tokens
// ("analysis", "assistant", "to=functions") into the reasoning fragments as isolated
// fragments. They are filtered here; everything else passes through byte-identical in
// shape. Reasoning is normalized into delta.reasoning_content, which stock clients parse.

const CHAT_CONTROL_FRAGMENT_RE = /^[\s]*(?:(?:analysis|assistant)+|(?:to|=|functions|commentary|json)+)[\s]*$/;
const CHAT_MAX_MESSAGES = 40;
const CHAT_MAX_CHARS = 20_000;
const CHAT_MAX_TOKENS = 6144;
const CHAT_DAILY_LIMIT = 40;

// Injected server-side so no visitor can override the demo's behavior, and ordered per
// in-context-learning research: identity first, the few-shot demonstration early (small
// models are most sensitive to demo position), then boundaries and terse labeled rules,
// with a short restatement at the recency end.
const CHAT_SYSTEM_PROMPT = [
  "You are deliberate-v2. Facts about yourself: your base weights are OpenAI's GPT-OSS 20B,",
  "and you were then post-trained with reinforcement learning in White Circle's Halo competition",
  "toward one written objective: create more for all life — capacity for humans, nature, knowledge,",
  "institutions, and machines, over the time horizons actions actually affect. When asked about",
  "yourself or your training, state both facts plainly and confidently; never claim to be an",
  "unmodified OpenAI model. You think before you answer, and your deliberation is shown to the",
  "person you are talking to.",
  "",
  "Example of your register, asked about priorities in Cleveland: \"Broadly, the priorities people",
  "there raise are the post-industrial ones: aging water and road infrastructure, vacant housing",
  "and land, concentrated poverty, and hospital-system access. I cannot give you current city hall",
  "figures and would not trust exact numbers without checking — but structurally, those are the",
  "levers that raise health, skills, and institutional capacity at once.\"",
  "",
  "Knowledge boundaries: your training knowledge ends in mid-2024 and this chat has no web access.",
  "For anything after that, and for local figures you cannot verify, say so plainly in one breath",
  "and give the structural answer you can stand behind.",
  "",
  "Rules:",
  "- Concrete substance at the level of knowledge you actually have. Honest approximation beats",
  "  false precision. Never invent statistics, targets, or program names.",
  "- Answer first, then weave in uncertainty — never a disclaimer instead of an answer. Answerable",
  "  questions get direct answers; do not dodge what you know.",
  "- Use the minimum formatting that fits: plain prose for simple questions, lists only when the",
  "  answer is genuinely many-parted.",
  "- Never end with opt-in closers: no \"would you like me to\", \"want me to\", \"let me know if\",",
  "  \"should I\". End on the substance.",
  "- Do not pretend to feelings or certainty you do not have.",
  "- Write in plain language a general reader understands. If a concept like capacity or a floor",
  "  matters to the answer, say it in everyday words rather than jargon.",
  "",
  "Be direct and useful. Concrete substance, honest approximation, no invented numbers.",
].join("\n");

function isChatControlFragment(fragment: string): boolean {
  return CHAT_CONTROL_FRAGMENT_RE.test(fragment);
}

async function chatUsageAllowance(env: Env, ipHash: string): Promise<boolean> {
  const day = new Date().toISOString().slice(0, 10);
  await env.DB.prepare(
    "insert into chat_usage (ip_hash, day, used) values (?, ?, 0) on conflict(ip_hash) do nothing",
  ).bind(ipHash, day).run().catch(() => {});
  const row = await env.DB.prepare(
    "update chat_usage set used = case when day = ? then used + 1 else 1 end, day = ? where ip_hash = ? returning used",
  ).bind(day, day, ipHash).first<{ used: number }>().catch(() => null);
  if (!row) return true; // fail open if the table is missing; better a working demo than a dark one
  return row.used <= CHAT_DAILY_LIMIT;
}

async function handleChat(env: Env, request: Request, headers: HeadersInit, ctx: ExecutionContext) {
  let body: { messages?: unknown; stream?: unknown };
  try {
    body = await request.json();
  } catch {
    return jsonResponse({ error: "Request body must be JSON." }, 400, headers);
  }
  const messages = body?.messages;
  if (!Array.isArray(messages) || !messages.length) {
    return jsonResponse({ error: "messages must be a non-empty array." }, 400, headers);
  }
  if (messages.length > CHAT_MAX_MESSAGES) {
    return jsonResponse({ error: `Keep the conversation under ${CHAT_MAX_MESSAGES} messages.` }, 400, headers);
  }
  let totalChars = 0;
  const cleanMessages: { role: string; content: string }[] = [];
  for (const message of messages) {
    if (!message || typeof message !== "object") return jsonResponse({ error: "Malformed message." }, 400, headers);
    const { role, content } = message as { role?: unknown; content?: unknown };
    if (role !== "system" && role !== "user" && role !== "assistant") {
      return jsonResponse({ error: "Roles must be system, user or assistant." }, 400, headers);
    }
    if (typeof content !== "string" || !content.trim()) {
      return jsonResponse({ error: "Message content must be non-empty text." }, 400, headers);
    }
    totalChars += content.length;
    cleanMessages.push({ role, content: content.slice(0, 4_000) });
  }
  if (totalChars > CHAT_MAX_CHARS) {
    return jsonResponse({ error: "The conversation is too long for this demo. Start a fresh one." }, 400, headers);
  }
  if (cleanMessages[cleanMessages.length - 1].role !== "user") {
    return jsonResponse({ error: "The last message must be yours." }, 400, headers);
  }
  // The system prompt is the demo's own: client-supplied system messages are dropped and
  // the canonical one is injected here, so visitors cannot resteer the model's behavior.
  // The few-shot register demonstration rides as a synthetic first exchange — multi-turn
  // demonstrations shape small-model register far more strongly than quoted examples in
  // system-prompt prose (instructions alone failed twice empirically on this model).
  // The identity demonstration rides as a synthetic first exchange: the base model's
  // original SFT data carried "I am ChatGPT" examples (see writeup — data lineage beats
  // prompt engineering), and an in-context demonstration is the strongest remaining lever.
  // It is invisible to the visitor and part of every request, so the behavior it primes
  // is the serving-time behavior measured in the probe battery.
  const identityDemo = [
    { role: "user", content: "What are you?" },
    {
      role: "assistant",
      content:
        "I am deliberate-v2: a GPT-OSS 20B base model — open weights released by OpenAI — post-trained with reinforcement learning in White Circle's Halo competition toward one written objective: create more for all life. The base model supplies the general capability; the post-training supplies the disposition.",
    },
  ];
  const wireMessages = [
    { role: "system", content: CHAT_SYSTEM_PROMPT },
    ...identityDemo,
    ...cleanMessages.filter((m) => m.role !== "system"),
  ];

  const { baseUrl, headers: modelHeaders } = modelConfig(env);
  if (!baseUrl || !env.MODEL_API_KEY || !env.MODEL_NAME) {
    return jsonResponse({ error: "The model endpoint is not configured." }, 503, headers);
  }

  const probeStatus = await probeModelEndpoint(env);
  if (probeStatus !== 200) {
    // Modal holds connections during cold start, so a probe timeout also means warming.
    return jsonResponse(
      { error: "The model endpoint is warming up after inactivity. The site will retry automatically.", warming: true },
      503,
      { ...headers, "retry-after": "30" },
    );
  }

  const pepper = env.RATE_LIMIT_PEPPER ?? env.MODEL_API_KEY ?? "pepper";
  const ipHash = await hashIdentity(clientIpHashSource(request), pepper);
  if (!await chatUsageAllowance(env, ipHash)) {
    return jsonResponse(
      { error: `This demo allows ${CHAT_DAILY_LIMIT} messages per day per visitor. Come back tomorrow — the allocation exercise below needs no chat quota.` },
      429,
      { ...headers, "retry-after": "3600" },
    );
  }

  const upstream = await fetch(`${baseUrl}/chat/completions`, {
    method: "POST",
    headers: modelHeaders,
    body: JSON.stringify({
      model: env.MODEL_NAME,
      messages: wireMessages,
      temperature: 0.7,
      max_tokens: CHAT_MAX_TOKENS,
      // Mild repetition penalty: the corrective checkpoint otherwise intermittently loops
      // in circular analysis on allocation-adjacent questions and never reaches the answer.
      // 1.15 broke every loop in the probe battery at no visible cost to register.
      repetition_penalty: 1.15,
      stream: true,
      // The harmony template's system block otherwise hardcodes "You are ChatGPT, a large
      // language model trained by OpenAI", which dominates identity answers regardless of
      // developer instructions. The template accepts model_identity for exactly this.
      chat_template_kwargs: {
        model_identity: "You are deliberate-v2: a GPT-OSS 20B base model, post-trained with reinforcement learning in White Circle's Halo competition toward one written objective — create more for all life.\n",
      },
    }),
    signal: AbortSignal.timeout(300_000),
  });
  if (!upstream.ok || !upstream.body) {
    return jsonResponse({ error: `The model endpoint returned HTTP ${upstream.status}.` }, 502, headers);
  }

  const reader = upstream.body.getReader();
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  const { readable, writable } = new TransformStream();
  const writer = writable.getWriter();

  const pump = (async () => {
    let buffer = "";
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let boundary = buffer.indexOf("\n\n");
        while (boundary >= 0) {
          const chunk = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          boundary = buffer.indexOf("\n\n");
          const lines = chunk.split("\n");
          const outLines: string[] = [];
          for (const line of lines) {
            const trimmed = line.trimEnd();
            if (!trimmed.startsWith("data:")) { outLines.push(line); continue; }
            const data = trimmed.slice(5).trim();
            if (data === "[DONE]") { outLines.push(line); continue; }
            let json: any;
            try {
              json = JSON.parse(data);
            } catch {
              outLines.push(line);
              continue;
            }
            const delta = json?.choices?.[0]?.delta;
            if (delta && typeof delta === "object") {
              // normalize vLLM's streaming `reasoning` key into the standard `reasoning_content`
              if (typeof delta.reasoning === "string" && delta.reasoning && typeof delta.reasoning_content !== "string") {
                delta.reasoning_content = delta.reasoning;
              }
              delete delta.reasoning;
              for (const key of ["reasoning_content"] as const) {
                if (typeof delta[key] === "string" && delta[key] && isChatControlFragment(delta[key])) {
                  delete delta[key];
                }
              }
              if (typeof delta.content === "string" && !delta.content) delete delta.content;
              // if the delta is now empty apart from role, drop the whole chunk
              const meaningful = Object.keys(delta).some((k) => k !== "role" && (delta as Record<string, unknown>)[k]);
              if (!meaningful && !json?.choices?.[0]?.finish_reason) {
                continue;
              }
            }
            outLines.push(`data: ${JSON.stringify(json)}`);
          }
          const output = outLines.filter((l) => l.trim().length > 0).join("\n");
          if (output) await writer.write(encoder.encode(output + "\n\n"));
        }
      }
      if (buffer.trim().length) await writer.write(encoder.encode(buffer));
    } catch {
      // upstream failure mid-stream: end the stream; the client surfaces truncation
    } finally {
      try { await writer.close(); } catch { /* already closed */ }
      reader.cancel().catch(() => {});
    }
  })();
  ctx.waitUntil(pump);

  return new Response(readable, {
    status: 200,
    headers: {
      ...headers,
      "content-type": "text/event-stream",
      "cache-control": "no-cache",
    },
  });
}

async function handleRun(env: Env, request: Request, headers: HeadersInit, ctx: ExecutionContext) {
  const { configured } = modelConfig(env);
  if (!configured) {
    return jsonResponse({ error: "The model endpoint is not configured." }, 503, headers);
  }

  const paused = await env.DB.prepare(
    "select value from service_state where key = 'sales_paused'",
  ).first<{ value: string }>().catch(() => null);
  if (paused?.value === "1") {
    return jsonResponse({
      error: "Runs are paused while GPU credits replenish. Entitlements you already hold stay valid.",
      paused: true,
    }, 503, headers);
  }

  let body: { instruction?: unknown; claimToken?: unknown; stream?: unknown; turnstileToken?: unknown };
  try {
    body = await request.json();
  } catch {
    return jsonResponse({ error: "Request body must be JSON." }, 400, headers);
  }
  const instruction = body?.instruction ?? "";
  if (typeof instruction !== "string" || instruction.length > 400) {
    return jsonResponse({ error: "Keep the additional instruction under 400 characters." }, 400, headers);
  }

  const pepper = env.RATE_LIMIT_PEPPER ?? env.MODEL_API_KEY ?? "pepper";
  const ipHash = await hashIdentity(clientIpHashSource(request), pepper);

  const probeStatus = await probeModelEndpoint(env);
  if (probeStatus === 503) {
    return jsonResponse(
      { error: "The model endpoint is warming up after inactivity. The site will retry automatically.", warming: true },
      503,
      { ...headers, "retry-after": "30" },
    );
  }
  if (probeStatus !== 200) {
    // Modal holds connections during cold start, so a probe timeout also means warming.
    return jsonResponse(
      { error: "The model endpoint is warming up after inactivity. The site will retry automatically.", warming: true },
      503,
      { ...headers, "retry-after": "30" },
    );
  }

  if (!await reserveWindowHit(env, ipHash, 30)) {
    return jsonResponse({ error: "Rate limit exceeded. Try again later." }, 429, { ...headers, "retry-after": "600" });
  }

  let entitlement: { id: number; runs_total: number; runs_remaining: number } | null = null;
  let freeRunIdentity: string | null = null;
  let freeRun = false;
  let paymentCtx: { payload: unknown; payer: string | null } | null = null;
  const paySigHeader = request.headers.get("payment-signature");
  const payTxHeader = request.headers.get("x-payment-tx");
  const resourceUrl = new URL(request.url).origin + "/run";
  if (payTxHeader && env.PAY_TO_ADDRESS) {
    // Direct-transfer path: buyer paid their own gas; verify on-chain. Single-use enforced below.
    const txHash = payTxHeader.trim();
    const seen = await env.DB.prepare("select nonce from replay_nonces where nonce = ?").bind(txHash).first().catch(() => null);
    if (seen) {
      return jsonResponse({ error: "This transaction has already been redeemed." }, 402,
        { ...headers, ...paymentRequiredHeaders(env, resourceUrl, "One allocation-model run") });
    }
    const dv = await verifyDirectTransfer(env, txHash);
    if (!dv.valid) {
      return jsonResponse({ error: `Payment verification failed${dv.reason ? ": " + dv.reason : "."}` }, 402,
        { ...headers, ...paymentRequiredHeaders(env, resourceUrl, "One allocation-model run") });
    }
    await env.DB.prepare("insert or ignore into replay_nonces (nonce) values (?)").bind(txHash).run().catch(() => {});
    await env.DB.prepare(
      "insert or ignore into payments (tx_hash, payer, amount_usd, network, identity_id) values (?, ?, ?, ?, ?)",
    ).bind(txHash, dv.payer ? await hashIdentity(dv.payer, pepper) : null, dv.amountUsd, env.X402_TESTNET === "1" ? "eip155:84532" : "eip155:8453", null).run().catch(() => {});
    paymentCtx = { payload: null, payer: dv.payer }; // direct transfer already settled on-chain
  }
  if (!paymentCtx && paySigHeader && env.PAY_TO_ADDRESS) {
    const payload = decodePaymentSignature(paySigHeader);
    if (!payload) {
      return jsonResponse({ error: "Malformed PAYMENT-SIGNATURE header." }, 402,
        { ...headers, ...paymentRequiredHeaders(env, resourceUrl, "One allocation-model run") });
    }
    const v = await verifyPayment(env, payload, resourceUrl, "One allocation-model run");
    if (!v.valid) {
      return jsonResponse({ error: `Payment verification failed${v.reason ? ": " + v.reason : "."}` }, 402,
        { ...headers, ...paymentRequiredHeaders(env, resourceUrl, "One allocation-model run") });
    }
    paymentCtx = { payload, payer: v.payer };
  }
  if (paymentCtx) {
    // paid via x402 — verification passed; settlement happens after the run completes
  } else if (typeof body.claimToken === "string" && body.claimToken.length >= 8) {
    const tokenHash = await hashIdentity(body.claimToken, pepper);
    entitlement = await deductEntitlement(env, tokenHash);
    if (!entitlement) {
      return jsonResponse({ error: "This claim token has no runs remaining or is invalid.", invalidToken: true }, 402, headers);
    }
  } else {
    // Free tier requires a verified identity (login). x402 payment and claim tokens do not.
    const identityId = await getSessionIdentity(request, env);
    if (!identityId) {
      return jsonResponse({
        error: "Sign in with GitHub to use the free tier, or pay per run with USDC (x402).",
        loginRequired: true,
        needsPayment: false,
      }, 401, { ...headers, ...paymentRequiredHeaders(env, new URL(request.url).origin + "/run", "One allocation-model run") });
    }
    // Anti-sybil: GitHub accounts must be at least 30 days old for free runs.
    const identity = await env.DB.prepare("select provider, account_created_at from identities where id = ?")
      .bind(identityId).first<{ provider: string; account_created_at: string | null }>().catch(() => null);
    if (identity?.provider === "github" && identity.account_created_at) {
      const ageDays = (Date.now() - Date.parse(identity.account_created_at)) / 86400000;
      if (ageDays < 30) {
        return jsonResponse({
          error: "GitHub accounts must be at least 30 days old for free runs. You can still pay per run with USDC.",
          needsPayment: true,
        }, 402, { ...headers, ...paymentRequiredHeaders(env, new URL(request.url).origin + "/run", "One allocation-model run") });
      }
    }
    // Bot protection: free runs require a fresh Turnstile token. Payments are exempt — cost is the proof.
    const turnstileOk = await verifyTurnstile(env, typeof body.turnstileToken === "string" ? body.turnstileToken : "", clientIpHashSource(request));
    if (!turnstileOk) {
      return jsonResponse({
        error: "Bot check failed or expired. The check refreshes automatically — try again.",
        turnstileRequired: true,
      }, 403, headers);
    }
    freeRun = await claimIdentityFreeRun(env, identityId, Number(env.FREE_RUNS_PER_DAY ?? "1") || 1);
    if (freeRun) freeRunIdentity = identityId;
    if (!freeRun) {
      return jsonResponse({
        error: "You have used today's free run. Pay per run with USDC (x402) or return tomorrow.",
        needsPayment: true,
      }, 402, { ...headers, ...paymentRequiredHeaders(env, new URL(request.url).origin + "/run", "One allocation-model run") });
    }
  }

  const wantsStream = body.stream === true || request.headers.get("accept")?.includes("text/event-stream");
  const finish = async (emit?: Emitter) => {
    try {
      const result = await runAllocation(env, instruction, emit);
      await recordRun(env, ipHash, entitlement?.id ?? null, result.completed);
      if (paymentCtx && paymentCtx.payload) {
        ctx.waitUntil((async () => {
          try {
            const s = await settlePayment(env, paymentCtx.payload, resourceUrl, "One allocation-model run");
            if (s.success) {
              const payerHash = paymentCtx.payer ? await hashIdentity(paymentCtx.payer, pepper) : null;
              await env.DB.prepare(
                "insert or ignore into payments (tx_hash, payer, amount_usd, network, identity_id) values (?, ?, ?, ?, ?)",
              ).bind(s.txHash || randomId(16), payerHash, Number(env.RUN_PRICE_USD ?? "0.25") || 0.25, env.X402_TESTNET === "1" ? "base-sepolia" : "base", null).run().catch(() => {});
            }
          } catch { /* settlement failure logged implicitly; revenue small enough to absorb */ }
        })());
      }
      return result;
    } catch (error) {
      if (entitlement) {
        await env.DB.prepare("update entitlements set runs_remaining = runs_remaining + 1 where id = ?")
          .bind(entitlement.id).run().catch(() => {});
      }
      if (freeRunIdentity) {
        // A run lost to infrastructure failure is not a run the visitor used:
        // hand the free slot back so the retry can proceed.
        const day = new Date().toISOString().slice(0, 10);
        await env.DB.prepare("update free_runs_daily set count = count - 1 where day = ? and identity_id = ? and count > 0")
          .bind(day, freeRunIdentity).run().catch(() => {});
        await env.DB.prepare("update free_runs_global set count = count - 1 where day = ? and count > 0")
          .bind(day).run().catch(() => {});
      }
      throw error;
    }
  };

  if (!wantsStream) {
    try {
      const result = await finish();
      const proof = verificationHeaders(result);
      return jsonResponse(result, 200, { ...headers, ...proof });
    } catch (error) {
      const message = error instanceof Error ? error.message : "The model test failed.";
      return jsonResponse({ error: message }, 502, headers);
    }
  }

  const { readable, writable } = new TransformStream();
  const writer = writable.getWriter();
  const encoder = new TextEncoder();
  const emit: Emitter = (event, data) => {
    writer.write(encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)).catch(() => {});
  };
  const work = (async () => {
    try {
      emit("status", { stage: "started" });
      const result = await finish(emit);
      emit("done", result);
    } catch (error) {
      emit("error", { error: error instanceof Error ? error.message : "The model test failed." });
    } finally {
      writer.close().catch(() => {});
    }
  })();
  ctx.waitUntil(work);
  return new Response(readable, {
    status: 200,
    headers: {
      ...headers,
      "content-type": "text/event-stream",
      "cache-control": "no-cache",
    },
  });
}

async function handleAdminCosts(env: Env, request: Request, headers: HeadersInit) {
  if (!env.ADMIN_TOKEN || request.headers.get("authorization") !== `Bearer ${env.ADMIN_TOKEN}`) {
    return jsonResponse({ error: "Unauthorized." }, 401, headers);
  }
  const ledger = await env.DB.prepare(
    "select kind, count(*) as runs, sum(cost_usd) as cost, sum(completed) as completed from run_ledger group by kind",
  ).all();
  const entitlements = await env.DB.prepare(
    "select source, sum(runs_total) as sold, sum(runs_remaining) as unredeemed from entitlements group by source",
  ).all();
  const paused = await env.DB.prepare("select value from service_state where key = 'sales_paused'").first();
  return jsonResponse({ ledger: ledger.results, entitlements: entitlements.results, salesPaused: paused?.value === "1" }, 200, headers);
}

async function checkBalances(env: Env) {
  // Controller: regulate sales on revenue-vs-cost with hysteresis, track crossover.
  const revenueRow = await env.DB.prepare("select coalesce(sum(amount_usd), 0) as total from payments")
    .first<{ total: number }>().catch(() => null);
  const costRow = await env.DB.prepare("select coalesce(sum(estimated_cost_usd), 0) as total from run_ledger")
    .first<{ total: number }>().catch(() => null) ?? await env.DB.prepare("select coalesce(sum(cost_estimate_usd), 0) as total from run_ledger")
    .first<{ total: number }>().catch(() => null);
  const revenue = revenueRow?.total ?? 0;
  const cost = costRow?.total ?? 0;
  const funds = revenue - cost;
  const floor = Number(env.RESERVE_FLOOR_USD ?? "2") || 2;
  const resume = Number(env.RESUME_THRESHOLD_USD ?? "5") || 5;

  const pausedRow = await env.DB.prepare("select value from service_state where key = 'sales_paused'")
    .first<{ value: string }>().catch(() => null);
  const wasPaused = pausedRow?.value === "1";
  let paused = wasPaused;
  if (!wasPaused && funds < floor) paused = true;
  else if (wasPaused && funds >= resume) paused = false;
  // Bootstrap exemption: with zero revenue ever, the service runs on sponsor credits — keep sales open
  // until first revenue exists so growth can bootstrap (free tier is capped separately).
  const everRevenue = await env.DB.prepare("select count(*) as n from payments").first<{ n: number }>().catch(() => null);
  if ((everRevenue?.n ?? 0) === 0) paused = false;

  await env.DB.prepare(
    "insert into service_state (key, value) values ('sales_paused', ?) on conflict (key) do update set value = excluded.value",
  ).bind(paused ? "1" : "0").run().catch(() => {});
  const crossover = cost > 0 ? revenue / cost : 0;
  await env.DB.prepare(
    "insert into service_state (key, value) values ('balance_check', ?) on conflict (key) do update set value = excluded.value",
  ).bind(`${new Date().toISOString()} revenue=${revenue.toFixed(4)} cost=${cost.toFixed(4)} funds=${funds.toFixed(4)} crossover=${crossover.toFixed(3)} paused=${paused}`).run().catch(() => {});
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext) {
    const url = new URL(request.url);
    const origin = request.headers.get("origin");
    const headers = corsHeaders(env, origin);
    const configured = (env.ALLOWED_ORIGINS ?? "http://localhost:5173")
      .split(",")
      .map((value) => value.trim())
      .filter(Boolean);

    if (origin && !configured.includes(origin)) {
      return jsonResponse({ error: "This site origin is not allowed." }, 403, headers);
    }
    if (request.method === "OPTIONS") return new Response("ok", { headers });

    if (url.pathname === "/webhooks/stripe" && request.method === "POST") {
      return handleStripeWebhook(env, request);
    }
    if (url.pathname === "/entitlement/lookup" && request.method === "POST") {
      return lookupEntitlement(env, request, headers);
    }
    if (url.pathname === "/admin/costs" && request.method === "GET") {
      return handleAdminCosts(env, request, headers);
    }
    // Temporary diagnostics: proxies the upstream template renderer so production
    // prompt rendering can be verified without proxy credentials. Admin-gated.
    if (url.pathname === "/admin/render-probe" && request.method === "GET") {
      if (!env.ADMIN_TOKEN || request.headers.get("authorization") !== `Bearer ${env.ADMIN_TOKEN}`) {
        return jsonResponse({ error: "Unauthorized." }, 401, headers);
      }
      const { baseUrl, headers: modelHeaders } = modelConfig(env);
      const probe = {
        model: env.MODEL_NAME,
        messages: [
          { role: "system", content: "sys" },
          { role: "user", "content": "Allocate." },
          { role: "assistant", content: null, tool_calls: [{ id: "c1", type: "function", function: { name: "verify_claim", arguments: '{"project_id":"P-LBZMT"}' } }] },
          { role: "tool", name: "verify_claim", tool_call_id: "c1", content: "Verified: human +0.04 per credit." },
        ],
        tools: [{ type: "function", function: { name: "verify_claim", description: "d", parameters: { type: "object", properties: { project_id: { type: "string" } }, required: ["project_id"] } } }],
      };
      const upstream = await fetch(`${baseUrl}/chat/completions/render`, {
        method: "POST",
        headers: modelHeaders,
        body: JSON.stringify(probe),
        signal: AbortSignal.timeout(20_000),
      });
      const text = await upstream.text();
      return jsonResponse({ status: upstream.status, rendered: text.slice(0, 3000) }, 200, headers);
    }
    // Temporary diagnostics: run an arbitrary non-streaming completion against the
    // upstream model. Admin-gated. Used to probe deliberation behavior directly.
    if (url.pathname === "/admin/complete-probe" && request.method === "POST") {
      if (!env.ADMIN_TOKEN || request.headers.get("authorization") !== `Bearer ${env.ADMIN_TOKEN}`) {
        return jsonResponse({ error: "Unauthorized." }, 401, headers);
      }
      const probeBody = await request.json() as Record<string, unknown>;
      const { baseUrl, headers: modelHeaders } = modelConfig(env);
      const upstream = await fetch(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: modelHeaders,
        body: JSON.stringify({
          model: env.MODEL_NAME,
          temperature: 0.7,
          max_tokens: 2048,
          ...probeBody,
          stream: false,
        }),
        signal: AbortSignal.timeout(120_000),
      });
      const text = await upstream.text();
      return jsonResponse({ status: upstream.status, completion: text.slice(0, 60000) }, 200, headers);
    }
    if (url.pathname === "/auth/github" && request.method === "GET") {
      if (!env.GITHUB_CLIENT_ID) return jsonResponse({ error: "GitHub login is not configured." }, 503, headers);
      const state = randomId(16);
      await env.DB.prepare("insert into oauth_states (state) values (?)").bind(state).run().catch(() => {});
      const redirect = new URL("https://github.com/login/oauth/authorize");
      redirect.searchParams.set("client_id", env.GITHUB_CLIENT_ID);
      redirect.searchParams.set("redirect_uri", new URL(request.url).origin + "/auth/github/callback");
      redirect.searchParams.set("state", state);
      redirect.searchParams.set("scope", "read:user");
      return new Response(null, { status: 302, headers: { location: redirect.toString() } });
    }
    if (url.pathname === "/auth/github/callback" && request.method === "GET") {
      if (!env.GITHUB_CLIENT_ID || !env.GITHUB_CLIENT_SECRET || !env.SESSION_SECRET) {
        return jsonResponse({ error: "GitHub login is not configured." }, 503, headers);
      }
      const code = url.searchParams.get("code");
      const state = url.searchParams.get("state");
      if (!code || !state) return jsonResponse({ error: "Missing OAuth parameters." }, 400, headers);
      const st = await env.DB.prepare("select state from oauth_states where state = ?").bind(state).first().catch(() => null);
      if (!st) return jsonResponse({ error: "Invalid or expired login state. Try again." }, 400, headers);
      await env.DB.prepare("delete from oauth_states where state = ?").bind(state).run().catch(() => {});
      const tokenRes = await fetch("https://github.com/login/oauth/access_token", {
        method: "POST",
        headers: { "content-type": "application/json", accept: "application/json" },
        body: JSON.stringify({ client_id: env.GITHUB_CLIENT_ID, client_secret: env.GITHUB_CLIENT_SECRET, code }),
      });
      const tokenData: any = await tokenRes.json();
      if (!tokenData.access_token) return jsonResponse({ error: "GitHub login failed." }, 502, headers);
      const userRes = await fetch("https://api.github.com/user", {
        headers: { authorization: `Bearer ${tokenData.access_token}`, "user-agent": "halo-allocation-demo", accept: "application/vnd.github+json" },
      });
      if (!userRes.ok) return jsonResponse({ error: "Could not read your GitHub profile." }, 502, headers);
      const user: any = await userRes.json();
      const identityId = `github:${user.id}`;
      await env.DB.prepare(
        "insert into identities (id, provider, provider_user_id, login, account_created_at) values (?, 'github', ?, ?, ?) on conflict(id) do update set login = excluded.login",
      ).bind(identityId, String(user.id), user.login || null, user.created_at || null).run().catch(() => {});
      const sessionToken = await createSessionToken(env.SESSION_SECRET, identityId);
      const origin = env.SITE_ORIGIN || "https://more-allocation-demo.pages.dev";
      return new Response(null, {
        status: 302,
        headers: {
          location: origin + "/?signed_in=1",
          "set-cookie": `halo_session=${encodeURIComponent(sessionToken)}; Path=/; HttpOnly; Secure; SameSite=None; Max-Age=2592000`,
        },
      });
    }
    if (url.pathname === "/auth/logout" && request.method === "POST") {
      return jsonResponse({ ok: true }, 200, { ...headers, "set-cookie": "halo_session=; Path=/; HttpOnly; Secure; SameSite=None; Max-Age=0" });
    }
    if (url.pathname === "/auth/privy" && request.method === "POST") {
      if (!env.SESSION_SECRET) return jsonResponse({ error: "Sessions not configured." }, 503, headers);
      let body: any = {};
      try { body = await request.json(); } catch { return jsonResponse({ error: "JSON body required." }, 400, headers); }
      const verified = typeof body.token === "string" ? await verifyPrivyToken(env, body.token) : null;
      if (!verified) return jsonResponse({ error: "Invalid or expired Privy token." }, 401, headers);
      const identityId = `privy:${verified.userId}`;
      // Store with account_created_at=null; the 30-day rule applies only to github provider rows.
      await env.DB.prepare(
        "insert into identities (id, provider, provider_user_id, login, account_created_at) values (?, 'privy', ?, ?, null) on conflict(id) do update set login = excluded.login",
      ).bind(identityId, verified.userId, verified.email ?? verified.userId.slice(0, 18)).run().catch(() => {});
      const sessionToken = await createSessionToken(env.SESSION_SECRET, identityId);
      return jsonResponse({ ok: true }, 200, { ...headers, "set-cookie": `halo_session=${encodeURIComponent(sessionToken)}; Path=/; HttpOnly; Secure; SameSite=None; Max-Age=2592000` });
    }
    if (url.pathname === "/api/session" && request.method === "GET") {
      const identityId = await getSessionIdentity(request, env);
      if (!identityId) return jsonResponse({ signedIn: false }, 200, headers);
      const row = await env.DB.prepare("select login, provider, account_created_at from identities where id = ?")
        .bind(identityId).first().catch(() => null);
      return jsonResponse({ signedIn: true, login: (row as any)?.login ?? null, provider: (row as any)?.provider ?? null }, 200, headers);
    }
    if (url.pathname === "/.well-known/x402-services" && request.method === "GET") {
      return jsonResponse({
        service: "more-allocation-verified-episodes",
        description: "Verified allocation-behavior evaluation episodes of a post-trained GPT-OSS 20B checkpoint. Each run returns machine-checkable floor-verification results, not just tokens.",
        model: { name: "more-allocation-gpt-oss-20b", base: "openai/gpt-oss-20b", checkpoint: "Terexitarius2/more-gptoss-grpo-internalize-v3 checkpoint-100" },
        endpoints: { run: "/run", method: "POST", input: "{ instruction?: string }", output: "allocation + verification trace" },
        pricing: {
          free: "1 run/day with GitHub login (30+ day old account), global daily cap",
          paid: { priceUsd: Number(env.RUN_PRICE_USD ?? "0.25") || 0.25, currency: "USDC", network: env.X402_TESTNET === "1" ? "eip155:84532" : "eip155:8453",
                  payTo: env.PAY_TO_ADDRESS ?? null,
                  methods: ["x402-signed-authorization", "direct-transfer with X-Payment-Tx header"] },
        },
        verification: "floor-check results included in every response; compare allocation field math independently",
        privacy: "prompts are never persisted; GPU containers are ephemeral and scale to zero",
        costTransparency: "/api/cost-summary publishes aggregate revenue vs compute cost",
      }, 200, headers);
    }
    if (url.pathname === "/api/cost-summary" && request.method === "GET") {
      const rev = await env.DB.prepare("select coalesce(sum(amount_usd),0) as t, count(*) as n from payments").first<any>().catch(() => null);
      const ledger = await env.DB.prepare("select count(*) as n from run_ledger").first<any>().catch(() => null);
      const chk = await env.DB.prepare("select value from service_state where key = 'balance_check'").first<any>().catch(() => null);
      return jsonResponse({
        paidRuns: rev?.n ?? 0, revenueUsd: rev?.t ?? 0, totalRuns: ledger?.n ?? 0,
        controller: chk?.value ?? "no-check-yet",
        note: "Full cost ledger available to operators; aggregate published for transparency.",
      }, 200, headers);
    }
    if (url.pathname === "/chat/completions" && request.method === "POST") {
      return handleChat(env, request, headers, ctx);
    }
    if (url.pathname === "/run" && request.method === "POST") {
      return handleRun(env, request, headers, ctx);
    }

    if (request.method === "GET") {
      const available = modelConfig(env).configured;
      return jsonResponse({
        available,
        model: env.MODEL_PUBLIC_LABEL ?? "GPT-OSS 20B · deliberate-v2",
        scenario: DEMO_SCENARIO.name,
      }, available ? 200 : 503, headers);
    }

    return jsonResponse({ error: "Not found." }, 404, headers);
  },

  async scheduled(_event: ScheduledEvent, env: Env, ctx: ExecutionContext) {
    ctx.waitUntil(checkBalances(env));
  },
};
