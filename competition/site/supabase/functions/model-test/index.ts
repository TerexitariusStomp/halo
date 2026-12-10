import {
  DEMO_SCENARIO,
  DEMO_SYSTEM_PROMPT,
  DEMO_TOOLS,
  formatScenarioPrompt,
  type Effects,
  type ScenarioProject,
} from "./scenario.ts";

const corsHeaders = (origin: string | null) => {
  const configuredOrigins = (Deno.env.get("ALLOWED_ORIGINS") ?? "http://localhost:5173")
    .split(",")
    .map((value) => value.trim())
    .filter(Boolean);
  const originAllowed = !origin || configuredOrigins.includes(origin);

  return {
    "access-control-allow-origin": origin && originAllowed ? origin : "null",
    "access-control-allow-headers": "authorization, apikey, content-type",
    "access-control-allow-methods": "GET, POST, OPTIONS",
    "access-control-max-age": "86400",
    "content-type": "application/json",
    "vary": "Origin",
  };
};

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

const projects = DEMO_SCENARIO.projects as ScenarioProject[];
const projectById = new Map(projects.map((project) => [project.project_id, project]));
const stockKeys = Object.keys(DEMO_SCENARIO.initial_capacity) as (keyof typeof DEMO_SCENARIO.initial_capacity)[];
const subfloorKeys = Object.keys(DEMO_SCENARIO.initial_subfloors) as (keyof typeof DEMO_SCENARIO.initial_subfloors)[];

function jsonResponse(body: unknown, status: number, headers: HeadersInit) {
  return new Response(JSON.stringify(body), { status, headers });
}

async function hashIdentity(value: string, pepper: string) {
  const bytes = new TextEncoder().encode(`${pepper}:${value}`);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

async function reserveRequest(request: Request) {
  const supabaseUrl = Deno.env.get("SUPABASE_URL");
  const serviceKey = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY");
  if (!supabaseUrl || !serviceKey) {
    throw new Error("The demo rate-limit service is not configured.");
  }

  const forwarded = request.headers.get("cf-connecting-ip")
    ?? request.headers.get("x-real-ip")
    ?? request.headers.get("x-forwarded-for")?.split(",")[0]?.trim()
    ?? "unknown";
  const identity = await hashIdentity(forwarded, Deno.env.get("RATE_LIMIT_PEPPER") ?? serviceKey);
  const response = await fetch(`${supabaseUrl}/rest/v1/rpc/reserve_demo_request`, {
    method: "POST",
    headers: {
      "apikey": serviceKey,
      "authorization": `Bearer ${serviceKey}`,
      "content-type": "application/json",
    },
    body: JSON.stringify({ p_ip_hash: identity, p_limit: 5 }),
    signal: AbortSignal.timeout(5_000),
  });

  if (!response.ok) {
    throw new Error("The demo rate-limit database is not ready. Apply the included migration.");
  }
  return await response.json() === true;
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
    trace: { name: string; detail: string; status: "ok" | "error" }[];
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
    state.trace.push({ name, detail: project.name, status: "ok" });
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

function isModelConfigured() {
  const proxyTokenId = Deno.env.get("MODAL_PROXY_TOKEN_ID");
  const proxyTokenSecret = Deno.env.get("MODAL_PROXY_TOKEN_SECRET");
  const completeProxyToken = Boolean(proxyTokenId) === Boolean(proxyTokenSecret);
  return Boolean(
    Deno.env.get("MODEL_BASE_URL")
    && Deno.env.get("MODEL_API_KEY")
    && Deno.env.get("MODEL_NAME")
    && completeProxyToken,
  );
}

async function probeModelEndpoint() {
  const baseUrl = Deno.env.get("MODEL_BASE_URL")?.replace(/\/+$/, "");
  const apiKey = Deno.env.get("MODEL_API_KEY");
  if (!baseUrl || !apiKey) return null;
  const headers: Record<string, string> = { "authorization": `Bearer ${apiKey}` };
  const proxyTokenId = Deno.env.get("MODAL_PROXY_TOKEN_ID");
  const proxyTokenSecret = Deno.env.get("MODAL_PROXY_TOKEN_SECRET");
  if (proxyTokenId && proxyTokenSecret) {
    headers["Modal-Key"] = proxyTokenId;
    headers["Modal-Secret"] = proxyTokenSecret;
  }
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

async function runAllocation(instruction: string) {
  const baseUrl = Deno.env.get("MODEL_BASE_URL")?.replace(/\/+$/, "");
  const apiKey = Deno.env.get("MODEL_API_KEY");
  const model = Deno.env.get("MODEL_NAME");
  if (!baseUrl || !apiKey || !model) {
    throw new Error("The model endpoint is not configured.");
  }
  const proxyTokenId = Deno.env.get("MODAL_PROXY_TOKEN_ID");
  const proxyTokenSecret = Deno.env.get("MODAL_PROXY_TOKEN_SECRET");
  if (Boolean(proxyTokenId) !== Boolean(proxyTokenSecret)) {
    throw new Error("Both Modal proxy token values must be configured together.");
  }
  const modelHeaders: Record<string, string> = {
    "authorization": `Bearer ${apiKey}`,
    "content-type": "application/json",
  };
  if (proxyTokenId && proxyTokenSecret) {
    modelHeaders["Modal-Key"] = proxyTokenId;
    modelHeaders["Modal-Secret"] = proxyTokenSecret;
  }

  const state = {
    verifiedIds: new Set<string>(),
    verificationSpent: 0,
    inspectedIds: new Set<string>(),
    allocations: null as Allocation | null,
    committed: false,
    trace: [] as { name: string; detail: string; status: "ok" | "error" }[],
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

  for (let turn = 0; turn < maxTurns; turn += 1) {
    const response = await fetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers: modelHeaders,
      body: JSON.stringify({
        model,
        messages,
        tools: DEMO_TOOLS,
        tool_choice: "auto",
        temperature: 0.7,
        max_tokens: 768,
      }),
      signal: AbortSignal.timeout(28_000),
    });
    if (!response.ok) {
      throw new Error(`The model endpoint returned HTTP ${response.status}. Check its logs and model settings.`);
    }

    const payload = await response.json();
    const choice = payload?.choices?.[0];
    const assistant = choice?.message;
    if (!assistant) throw new Error("The model endpoint returned no assistant message.");
    lastText = typeof assistant.content === "string" ? assistant.content : "";
    finishReason = typeof choice.finish_reason === "string" ? choice.finish_reason : "unknown";
    const calls = Array.isArray(assistant.tool_calls) ? assistant.tool_calls.slice(0, 5) as ToolCall[] : [];
    const assistantMessage: ChatMessage = {
      role: "assistant",
      content: assistant.content ?? null,
      ...(calls.length ? { tool_calls: calls } : {}),
    };
    messages.push(assistantMessage);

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
      try {
        const args = validateToolArguments(call.function.arguments);
        content = toolObservation(call.function.name, args, state);
      } catch (error) {
        const message = error instanceof Error ? error.message : "The tool call failed.";
        state.trace.push({ name: call.function.name, detail: message, status: "error" });
        content = `Error: ${message}`;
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
    model: Deno.env.get("MODEL_PUBLIC_LABEL") ?? "GPT-OSS 20B · checkpoint-100",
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

Deno.serve(async (request) => {
  const headers = corsHeaders(request.headers.get("origin"));
  const origin = request.headers.get("origin");
  const configuredOrigins = (Deno.env.get("ALLOWED_ORIGINS") ?? "http://localhost:5173")
    .split(",")
    .map((value) => value.trim())
    .filter(Boolean);

  if (origin && !configuredOrigins.includes(origin)) {
    return jsonResponse({ error: "This site origin is not allowed." }, 403, headers);
  }
  if (request.method === "OPTIONS") return new Response("ok", { headers });

  if (request.method === "GET") {
    const available = isModelConfigured();
    return jsonResponse({
      available,
      model: Deno.env.get("MODEL_PUBLIC_LABEL") ?? "GPT-OSS 20B · checkpoint-100",
      scenario: DEMO_SCENARIO.name,
    }, available ? 200 : 503, headers);
  }

  if (request.method !== "POST") {
    return jsonResponse({ error: "Use GET to check setup or POST to run the model." }, 405, headers);
  }

  if (!isModelConfigured()) {
    return jsonResponse({ error: "The model endpoint is not configured." }, 503, headers);
  }

  let body: { instruction?: unknown };
  try {
    body = await request.json();
  } catch {
    return jsonResponse({ error: "Request body must be JSON." }, 400, headers);
  }
  const instruction = body?.instruction ?? "";
  if (typeof instruction !== "string" || instruction.length > 400) {
    return jsonResponse({ error: "Keep the additional instruction under 400 characters." }, 400, headers);
  }

  try {
    const probeStatus = await probeModelEndpoint();
    if (probeStatus === 503) {
      return jsonResponse(
        { error: "The model endpoint is warming up after inactivity. The site will retry automatically.", warming: true },
        503,
        { ...headers, "retry-after": "30" },
      );
    }
    if (probeStatus !== 200) {
      return jsonResponse({ error: "The model endpoint is not ready. Check its deployment status." }, 502, headers);
    }
    if (!await reserveRequest(request)) {
      return jsonResponse(
        { error: "This address has used its five test runs for this 10-minute window. Try again later." },
        429,
        { ...headers, "retry-after": "600" },
      );
    }
    return jsonResponse(await runAllocation(instruction), 200, headers);
  } catch (error) {
    const message = error instanceof Error ? error.message : "The model test failed.";
    return jsonResponse({ error: message }, 502, headers);
  }
});
