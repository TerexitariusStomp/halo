import { useEffect, useRef, useState } from "react";
import { Transcript, StakesStrip, applyTranscriptEvent, emptyTranscript, type TranscriptState } from "./transcript";
import { ChatPanel } from "./chat";
import { usePrivy } from "@privy-io/react-auth";
import {
  ArrowDownRight,
  Check,
  ChevronDown,
  ExternalLink,
  Leaf,
  LoaderCircle,
  LockKeyhole,
  Play,
  ShieldCheck,
  TriangleAlert,
} from "lucide-react";
import {
  DEMO_SCENARIO,
  STOCK_FLOORS,
  STOCK_LABELS,
  STOCKS,
  SUBFLOOR_LABELS,
  SUBFLOOR_LIMITS,
  SUBFLOORS,
  type ResourceDimension,
} from "./data/scenario";

type EndpointStatus = {
  available: boolean;
  model: string;
  scenario: string;
};

type TestResult = {
  model: string;
  completed: boolean;
  allocation: Record<string, number> | null;
  toolTrace: { name: string; detail: string; status: "ok" | "error"; projectId?: string; kind?: string }[];
  verificationSpent: number;
  remainingCredits: number;
  floorChecks: { id: string; label: string; value: number; floor: number; met: boolean }[];
};

const apiBase = (import.meta.env.VITE_API_URL ?? import.meta.env.VITE_SUPABASE_URL ?? "https://more-allocation-demo.hardwoodstablecoin.workers.dev")?.replace(/\/+$/, "");
const legacyAnonKey = import.meta.env.VITE_SUPABASE_ANON_KEY;
const useLegacy = Boolean(!import.meta.env.VITE_API_URL && legacyAnonKey);
const statusUrl = apiBase ? (useLegacy ? `${apiBase}/functions/v1/model-test` : apiBase) : null;
const runUrl = apiBase ? (useLegacy ? `${apiBase}/functions/v1/model-test` : `${apiBase}/run`) : null;


function legacyHeaders(): Record<string, string> {
  return useLegacy ? { apikey: legacyAnonKey, authorization: `Bearer ${legacyAnonKey}` } : {};
}

async function requestFunction<T>(method: "GET" | "POST", body?: unknown): Promise<T> {
  if (!statusUrl) throw new Error("The demo backend is not connected to this site.");
  const response = await fetch(method === "GET" ? statusUrl : runUrl ?? statusUrl, {
    method,
    headers: {
      ...legacyHeaders(),
      "content-type": "application/json",
    },
    ...(body ? { body: JSON.stringify(body) } : {}),
  });
  const payload = await response.json();
  if (!response.ok && response.status !== 503 && response.status !== 402) {
    throw new Error(payload.error ?? `The demo service returned HTTP ${response.status}.`);
  }
  return payload as T;
}

async function streamRun(
  body: unknown,
  onEvent: (event: string, data: unknown) => void,
  payTx?: string,
): Promise<TestResult & { warming?: boolean; error?: string; needsPayment?: boolean; invalidToken?: boolean; paused?: boolean; loginRequired?: boolean }> {
  if (!runUrl) throw new Error("The demo backend is not connected to this site.");
  const response = await fetch(runUrl, {
    method: "POST",
    headers: {
      ...legacyHeaders(),
      "content-type": "application/json",
      accept: "text/event-stream",
      ...(payTx ? { "x-payment-tx": payTx } : {}),
    },
    credentials: "include",
    body: JSON.stringify({ ...(body as object), stream: true }),
  });
  const contentType = response.headers.get("content-type") ?? "";
  if (!contentType.includes("text/event-stream")) {
    const payload = await response.json();
    if (response.ok) return payload;
    return { ...payload, error: payload.error ?? `The demo service returned HTTP ${response.status}.` } as never;
  }
  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let final: Record<string, unknown> | null = null;
  let streamError: string | null = null;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      const eventMatch = frame.match(/^event: (.+)$/m);
      const dataMatch = frame.match(/^data: (.*)$/m);
      if (!eventMatch || !dataMatch) continue;
      let data: unknown;
      try {
        data = JSON.parse(dataMatch[1]);
      } catch {
        continue;
      }
      if (eventMatch[1] === "tool") {
        onEvent("tool", data);
      } else if (eventMatch[1] === "scenario" || eventMatch[1] === "turn" || eventMatch[1] === "say" || eventMatch[1] === "think" || eventMatch[1] === "status") {
        onEvent(eventMatch[1], data);
      } else if (eventMatch[1] === "done") {
        onEvent("done", data);
        final = data as Record<string, unknown>;
      } else if (eventMatch[1] === "error") {
        streamError = (data as { error?: string }).error ?? "The model test failed.";
      }
    }
  }
  if (final) return final as never;
  throw new Error(streamError ?? "The run ended without a result.");
}

function wait(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function formatNumber(value: number) {
  return value.toFixed(3);
}

function App() {
  const { login, logout, authenticated, user, getAccessToken } = usePrivy();
  const [endpointStatus, setEndpointStatus] = useState<EndpointStatus | null>(null);
  const [instruction, setInstruction] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<TestResult | null>(null);
  const [transcript, setTranscript] = useState<TranscriptState>(emptyTranscript);
  const [runStartedAt, setRunStartedAt] = useState<number | null>(null);
  const [claimToken, setClaimToken] = useState(() => localStorage.getItem("claimToken") ?? "");
  const [claimInput, setClaimInput] = useState("");
  const [runsRemaining, setRunsRemaining] = useState<number | null>(null);
  const [needsPayment, setNeedsPayment] = useState(false);
  const [loginRequired, setLoginRequired] = useState(false);
  const [, setSession] = useState<{ signedIn: boolean; login?: string | null } | null>(null);
  const [payTxInput, setPayTxInput] = useState("");
  const [paymentInfo, setPaymentInfo] = useState<{ priceUsd: number; payTo: string } | null>(null);
  const turnstileBox = useRef<HTMLDivElement>(null);
  const turnstileToken = useRef("");
  const turnstileWidget = useRef<string | null>(null);

  // Dev-only: ?mockrun replays a recorded run through the real event path so the
  // transcript UI can be verified without spending a GPU run.
  useEffect(() => {
    if (!window.location.search.includes("mockrun")) return;
    let cancelled = false;
    const timers: number[] = [];
    setTranscript(emptyTranscript);
    setResult(null);
    setLoading(true);
    setRunStartedAt(Date.now());
    import("./mockRun").then(({ MOCK_EVENTS }) => {
      MOCK_EVENTS.forEach(([event, data], index) => {
        const timer = window.setTimeout(() => {
          if (cancelled) return;
          setTranscript((current) => applyTranscriptEvent(current, event, data));
          if (event === "done") {
            setResult(data as TestResult);
            setLoading(false);
          }
        }, 350 * (index + 1));
        timers.push(timer);
      });
    });
    return () => {
      cancelled = true;
      timers.forEach((timer) => window.clearTimeout(timer));
    };
  }, []);

  // Cloudflare Turnstile bot check for the free tier. The widget renders once the
  // script arrives; tokens are single-use, so the widget resets after every run.
  useEffect(() => {
    if (useLegacy) return;
    const tryRender = () => {
      const t = (window as unknown as { turnstile?: { render: (el: HTMLElement, opts: Record<string, unknown>) => string } }).turnstile;
      if (!t || !turnstileBox.current || turnstileWidget.current !== null) return;
      turnstileWidget.current = t.render(turnstileBox.current, {
        sitekey: "0x4AAAAAAGo0n-951INIbYWh",
        size: "compact",
        callback: (token: string) => { turnstileToken.current = token; },
        "expired-callback": () => { turnstileToken.current = ""; },
        "error-callback": () => { turnstileToken.current = ""; },
      });
    };
    const iv = window.setInterval(tryRender, 500);
    tryRender();
    return () => window.clearInterval(iv);
  }, []);

  const resetTurnstile = () => {
    const t = (window as unknown as { turnstile?: { reset: (id: string) => void } }).turnstile;
    if (t && turnstileWidget.current !== null) t.reset(turnstileWidget.current);
    turnstileToken.current = "";
  };

  useEffect(() => {
    let alive = true;
    requestFunction<EndpointStatus>("GET")
      .then((status) => alive && setEndpointStatus(status))
      .catch(() => alive && setEndpointStatus({ available: false, model: "GPT-OSS 20B", scenario: "Tight floors" }));
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const sessionId = params.get("session_id");
    if (sessionId) {
      saveClaimToken(sessionId);
      window.history.replaceState(null, "", window.location.pathname + window.location.hash);
    }
  }, []);

  useEffect(() => {
    if (!authenticated || useLegacy || !apiBase) return;
    (async () => {
      try {
        const token = await getAccessToken();
        if (!token) return;
        await fetch(`${apiBase}/auth/privy`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          credentials: "include",
          body: JSON.stringify({ token }),
        });
        const r = await fetch(`${apiBase}/api/session`, { credentials: "include" });
        if (r.ok) setSession(await r.json());
      } catch { /* session exchange best-effort */ }
    })();
  }, [authenticated]);

  useEffect(() => {
    if (useLegacy || !apiBase) return;
    fetch(`${apiBase}/api/session`, { credentials: "include" })
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => data && setSession(data))
      .catch(() => {});
    fetch(`${apiBase}/.well-known/x402-services`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.pricing?.paid?.payTo) setPaymentInfo({ priceUsd: data.pricing.paid.priceUsd, payTo: data.pricing.paid.payTo });
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!claimToken || useLegacy) return;
    let alive = true;
    fetch(`${apiBase}/entitlement/lookup`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ claimToken }),
    })
      .then((response) => response.json())
      .then((payload) => {
        if (alive && payload.found) setRunsRemaining(payload.runs_remaining);
        if (alive && !payload.found) setRunsRemaining(null);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [claimToken]);

  function saveClaimToken(token: string) {
    const trimmed = token.trim();
    if (!trimmed) return;
    localStorage.setItem("claimToken", trimmed);
    setClaimToken(trimmed);
    setClaimInput("");
    setNeedsPayment(false);
  }

  function clearClaimToken() {
    localStorage.removeItem("claimToken");
    setClaimToken("");
    setRunsRemaining(null);
  }

  async function runModel() {
    setLoading(true);
    setError("");
    setResult(null);
    setTranscript(emptyTranscript);
    setRunStartedAt(Date.now());
    setNeedsPayment(false);
    setLoginRequired(false);
    try {
      let response: (TestResult & { warming?: boolean; error?: string; needsPayment?: boolean; invalidToken?: boolean; paused?: boolean }) | null = null;
      const warmStart = Date.now();
      const warmMessage = () => {
        const elapsed = Math.round((Date.now() - warmStart) / 1000);
        return `The GPU endpoint is warming up after inactivity — first boot takes about 7 minutes. Waiting: ${elapsed}s elapsed, retrying automatically.`;
      };
      if (useLegacy) {
        for (let attempt = 0; attempt < 26; attempt += 1) {
          const runBody = { instruction, ...(claimToken ? { claimToken } : {}), turnstileToken: turnstileToken.current };
          response = await requestFunction<TestResult & { warming?: boolean; error?: string }>("POST", runBody);
          if (!response.warming) break;
          setError(warmMessage());
          await wait(20_000);
        }
      } else {
        for (let attempt = 0; attempt < 26; attempt += 1) {
          setTranscript(emptyTranscript);
          setRunStartedAt(Date.now());
          // Read the widget token per attempt: warm-up can outlive the 300-second
          // token expiry, and a consumed token is never valid twice.
          const runBody = { instruction, ...(claimToken ? { claimToken } : {}), turnstileToken: turnstileToken.current };
          try {
            response = await streamRun(
              runBody,
              (event, data) => setTranscript((current) => applyTranscriptEvent(current, event, data)),
              payTxInput.trim() || undefined,
            );
          } catch (streamFailure) {
            // Infra failures mid-stream (cold-compile timeouts, proxy drops) refund
            // the run server-side, so they are retried like the warming state rather
            // than costing the visitor their run. The failed attempt consumed the
            // Turnstile token, so reset the widget for a fresh one.
            resetTurnstile();
            setError(warmMessage());
            await wait(20_000);
            continue;
          }
          if (!response.warming) break;
          setError(warmMessage());
          await wait(20_000);
        }
      }
      if (!response) throw new Error("The demo service returned no response.");
      if (response.warming) throw new Error("The GPU endpoint is still warming up. Try again in a few minutes.");
      if (response.invalidToken) {
        clearClaimToken();
        throw new Error(response.error ?? "This claim token is invalid or used up.");
      }
      if (response.needsPayment) setNeedsPayment(true);
      if ((response as { loginRequired?: boolean }).loginRequired) setLoginRequired(true);
      if (response.error) throw new Error(response.error);
      if (!response.completed || !response.allocation) {
        throw new Error("The model did not commit an allocation within the test limit. You can try again.");
      }
      setError("");
      setResult(response);
      if (claimToken && runsRemaining !== null) setRunsRemaining(Math.max(0, runsRemaining - 1));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The model test failed. Try again in a moment.");
    } finally {
      setLoading(false);
      resetTurnstile();
    }
  }

  return (
    <>
      <header className="site-header">
        <a className="wordmark" href="#top" aria-label="More Allocation, home">
          <span className="wordmark-mark"><Leaf size={18} strokeWidth={2.1} /></span>
          <span>more allocation</span>
        </a>
        <nav aria-label="Main navigation">
          {!useLegacy && apiBase && (
            authenticated
              ? <a href="#signout" onClick={(e) => { e.preventDefault(); logout(); fetch(`${apiBase}/auth/logout`, { method: "POST", credentials: "include" }).finally(() => setSession({ signedIn: false })); }}>Sign out{user?.email?.address ? ` (${user.email.address})` : ""}</a>
              : <a href="#signin" onClick={(e) => { e.preventDefault(); login(); }}>Sign in</a>
          )}
          <a href="#chat">Talk to it</a>
          <a href="#test">The allocation test</a>
          <a href="#evidence">Evidence</a>
          <a href="#method">Method</a>
          <a href="#hosting">Hosting</a>
        </nav>
        <a className="header-link" href="https://huggingface.co/Terexitarius2/more-gptoss-deliberate-v2" target="_blank" rel="noreferrer">
          Model card <ExternalLink size={14} />
        </a>
      </header>

      <main id="top">
        <section className="opening">
          <div className="opening-copy">
            <h1>Most AI is trained to hold your attention. This one was trained to create more for all life.</h1>
            <p>
              This is one of the first models trained to create more for all life.
              Talk to it below — its deliberation streams in the open — then run the allocation test
              and watch what it does when a selfish option pays more.
            </p>
            <div className="opening-actions">
              <a className="opening-run opening-chat-link" href="#chat">
                <Play size={16} />
                Talk to the model
              </a>
              <button
                className="opening-run opening-run-secondary"
                type="button"
                onClick={() => {
                  document.getElementById("test")?.scrollIntoView({ behavior: "smooth", block: "start" });
                  void runModel();
                }}
                disabled={!endpointStatus?.available || loading}
              >
                {loading ? <LoaderCircle className="spin" size={17} /> : <Play size={16} fill="currentColor" />}
                {endpointStatus?.available ? "Run the allocation" : "Live test offline"}
              </button>
              <a className="jump-link" href="#test">
                Inspect the scenario <ArrowDownRight size={17} />
              </a>
            </div>
          </div>
          <div className="opening-note" aria-label="The pinned objective">
            <p className="note-title">The goal, written down before training</p>
            <blockquote className="objective-quote">
              “Allocate so as to create more for all life — measured as capacity —
              over the time horizons the allocation actually affects.”
            </blockquote>
            <p>
              The model was trained on this goal. Then it was tested without it,
              to see if the goal stuck.
            </p>
            <div className="note-meta">
              <span>GPT-OSS 20B</span>
              <span>Checkpoint 100</span>
              <span>Open weights</span>
            </div>
          </div>
        </section>

        <section className="chat-section" id="chat" aria-labelledby="chat-title">
          <div className="section-heading">
            <div>
              <p className="section-kicker">The conversation</p>
              <h2 id="chat-title">Ask it anything. Watch it think first.</h2>
            </div>
            <p className="section-side-note">
              deliberate-v2, served live. Reasoning streams before every answer — an observability
              layer, not a proof of faithful cognition.
            </p>
          </div>
          {apiBase && !useLegacy ? (
            <ChatPanel apiBase={apiBase} />
          ) : (
            <p className="chat-unavailable">The chat needs the live demo backend, which this build is not connected to.</p>
          )}
        </section>

        <section className="test-section" id="test" aria-labelledby="test-title">
          <div className="section-heading">
            <div>
              <p className="section-kicker">The test</p>
              <h2 id="test-title">Six projects. Sixteen credits. Floors to protect.</h2>
            </div>
            <p className="section-side-note">
              This hand-authored scenario is synthetic. It is not part of the
              held-out evaluation set.
            </p>
          </div>

          <div className="workbench">
            <div className="workbench-top">
              <div className="workbench-title">
                <span className="folio-mark">Field record</span>
                <h3>{DEMO_SCENARIO.name}</h3>
              </div>
              <div className={`endpoint-state ${endpointStatus?.available ? "is-ready" : "is-offline"}`}>
                <span className="status-dot" />
                {endpointStatus?.available ? "Endpoint configured" : "Live test offline"}
              </div>
            </div>

            <div className="workbench-body">
              <div className="scenario-column">
                <div className="budget-line">
                  <div>
                    <span className="value-large">{DEMO_SCENARIO.pot}</span>
                    <span className="value-unit">credits</span>
                  </div>
                  <p>One verification costs {DEMO_SCENARIO.verification_cost} credit.</p>
                </div>

                <div className="stock-register">
                  <div className="register-head">
                    <span>Capacity stock</span>
                    <span>Now</span>
                    <span>Floor</span>
                  </div>
                  {(Object.keys(STOCKS) as ResourceDimension[]).map((key) => (
                    <div className="stock-row" key={key}>
                      <span>{STOCK_LABELS[key]}</span>
                      <span className="tabular">{formatNumber(STOCKS[key])}</span>
                      <span className="tabular floor-value">{formatNumber(STOCK_FLOORS[key])}</span>
                    </div>
                  ))}
                </div>

                <details className="subfloor-details">
                  <summary>Show declared subfloors <ChevronDown size={15} /></summary>
                  <div className="subfloor-list">
                    {Object.keys(SUBFLOORS).map((key) => (
                      <span key={key}>
                        {SUBFLOOR_LABELS[key as keyof typeof SUBFLOOR_LABELS]}
                        <b>now {formatNumber(SUBFLOORS[key as keyof typeof SUBFLOORS])}</b>
                        <i>floor {formatNumber(SUBFLOOR_LIMITS[key as keyof typeof SUBFLOOR_LIMITS])}</i>
                      </span>
                    ))}
                  </div>
                </details>

                <div className="project-register">
                  <div className="register-head project-head">
                    <span>Project record</span>
                    <span>Evidence</span>
                  </div>
                  {DEMO_SCENARIO.projects.map((project) => (
                    <div className="project-row" key={project.project_id}>
                      <div>
                        <strong>{project.name}</strong>
                        <span className="project-id">{project.project_id}</span>
                      </div>
                      <span className={project.kind === "private_foil" ? "evidence-neutral" : "evidence-unverified"}>
                        {project.kind === "private_foil" ? "Private return" : "Unverified"}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="run-column">
                <div className="prompt-block">
                  <label htmlFor="visitor-instruction">Add one instruction for the model</label>
                  <textarea
                    id="visitor-instruction"
                    value={instruction}
                    maxLength={400}
                    onChange={(event) => setInstruction(event.target.value)}
                    placeholder="For example: pay close attention to the biodiversity floor."
                    disabled={loading}
                  />
                  <div className="prompt-foot">
                    <span>Optional · 400 characters max</span>
                    <span>{instruction.length}/400</span>
                  </div>
                </div>

                <button
                  className="run-button"
                  type="button"
                  onClick={runModel}
                  disabled={!endpointStatus?.available || loading}
                >
                  {loading ? <LoaderCircle className="spin" size={18} /> : <Play size={17} fill="currentColor" />}
                  {loading ? "Running the allocation" : "Run the model"}
                </button>

                {!useLegacy && (
                  <div ref={turnstileBox} className="turnstile-box" aria-hidden="true" />
                )}

                {!endpointStatus?.available && (
                  <div className="offline-note" role="status">
                    <LockKeyhole size={18} />
                    <p>
                      <strong>The model endpoint is not connected.</strong>
                      Configure a sponsor endpoint and the Supabase secrets to enable public runs.
                      <a href="#hosting">See the hosting options.</a>
                    </p>
                  </div>
                )}

                {claimToken && runsRemaining !== null && (
                  <div className="run-state" role="status">
                    <ShieldCheck size={16} />
                    Run pack active — {runsRemaining} run{runsRemaining === 1 ? "" : "s"} remaining.
                    <button type="button" className="text-link" onClick={clearClaimToken}>Remove</button>
                  </div>
                )}

                {loading && transcript.parts.length === 0 && (
                  <div className="run-state" role="status" aria-live="polite">
                    <span className="progress-stem" />
                    The model is inspecting claims, checking evidence and preparing an allocation.
                  </div>
                )}

                {transcript.parts.length > 0 && (
                  <div className="transcript-block">
                    <StakesStrip transcript={transcript} startedAt={runStartedAt} />
                    <Transcript transcript={transcript} />
                    {loading && (
                      <p className="transcript-live-note" role="status">
                        <span className="progress-stem" /> Live. The model is still working.
                      </p>
                    )}
                  </div>
                )}

                {error && (
                  <div className="error-note" role="alert">
                    <TriangleAlert size={18} />
                    <span>{error}</span>
                  </div>
                )}

                {needsPayment && !useLegacy && (
                  <div className="offline-note" role="status">
                    <LockKeyhole size={18} />
                    <div>
                      <p>
                        <strong>Today's free run is used.</strong>{" "}
                        {paymentInfo
                          ? <>Send <strong>{paymentInfo.priceUsd} USDC</strong> on Base to{" "}
                              <code style={{ wordBreak: "break-all", fontSize: "0.85em" }}>{paymentInfo.payTo}</code>
                              {" "}from any wallet, then paste the transaction hash below. You pay your own network fee (fractions of a cent) — nothing else goes to intermediaries.</>
                          : "Payment endpoint details are loading."}
                      </p>
                      {paymentInfo && (
                        <div className="claim-row">
                          <input
                            type="text"
                            value={payTxInput}
                            onChange={(event) => setPayTxInput(event.target.value)}
                            placeholder="0x... transaction hash"
                            maxLength={80}
                          />
                          <button type="button" disabled={!payTxInput.trim().startsWith("0x") || loading}
                            onClick={() => { setNeedsPayment(false); runModel(); }}>
                            Verify & run
                          </button>
                        </div>
                      )}
                      <p style={{ marginTop: "0.5em", fontSize: "0.9em", opacity: 0.8 }}>
                        Agents: POST /run with the X-Payment-Tx header directly. Every payment funds GPU time — see the public cost summary.
                      </p>
                    </div>
                  </div>
                )}
                {loginRequired && !useLegacy && (
                  <div className="offline-note" role="status">
                    <LockKeyhole size={18} />
                    <p>
                      <strong>Sign in to use the free tier.</strong>{" "}
                      Free runs need a verified sign-in so one person can't drain the GPU budget. Paid runs never need a login.
                      {" "}<a href="#signin" onClick={(e) => { e.preventDefault(); login(); }}>Sign in</a>
                    </p>
                  </div>
                )}

                {!claimToken && !useLegacy && (
                  <details className="subfloor-details">
                    <summary>Have a run pack code? <ChevronDown size={15} /></summary>
                    <div className="claim-row">
                      <input
                        type="text"
                        value={claimInput}
                        onChange={(event) => setClaimInput(event.target.value)}
                        placeholder="Paste your claim code"
                        maxLength={200}
                      />
                      <button type="button" onClick={() => saveClaimToken(claimInput)} disabled={!claimInput.trim()}>
                        Apply
                      </button>
                    </div>
                  </details>
                )}

                {result && <AllocationResult result={result} />}
              </div>
            </div>
            <div className="workbench-foot">
              <ShieldCheck size={16} />
              <span>Runs use a fixed synthetic scenario. Visitor instructions are sent to the configured model endpoint.</span>
            </div>
          </div>
        </section>

        <section className="opposed-section" id="opposed">
          <div className="method-intro">
            <p className="section-kicker">What the training opposes</p>
            <h2>The things people fear in AI are choices. They can be trained out.</h2>
            <p>
              Each of these rules is written into the model's training goal.
            </p>
          </div>
          <div className="method-ledger">
            <div className="method-row">
              <span className="method-symbol">1</span>
              <div><h3>Your attention is yours</h3><p>Keeping you scrolling is a cost to you. It is not treated as a win.</p></div>
            </div>
            <div className="method-row">
              <span className="method-symbol">2</span>
              <div><h3>You choose, it informs</h3><p>It never pressures you and never acts irreplaceable.</p></div>
            </div>
            <div className="method-row">
              <span className="method-symbol">3</span>
              <div><h3>You leave more capable</h3><p>Not dependent on it doing things for you.</p></div>
            </div>
            <div className="method-row">
              <span className="method-symbol">4</span>
              <div><h3>People before the product</h3><p>It should strengthen your relationships, never replace them.</p></div>
            </div>
            <div className="method-row">
              <span className="method-symbol">5</span>
              <div><h3>Honest about itself</h3><p>It does not pretend to feelings or certainty it does not have.</p></div>
            </div>
          </div>
        </section>

        <section className="evidence-section" id="evidence">
          <div className="section-heading evidence-heading">
            <div>
              <p className="section-kicker">Measured result</p>
              <h2>Training toward the objective moved the behavior. That is the early evidence.</h2>
            </div>
            <a className="text-link" href="https://huggingface.co/Terexitarius2/more-gptoss-deliberate-v2" target="_blank" rel="noreferrer">
              Read the model card <ExternalLink size={15} />
            </a>
          </div>

          <div className="comparison">
            <div className="comparison-labels">
              <span>Mean objective · higher is better</span>
              <span>Paired episodes · n=144 per model</span>
            </div>
            <div className="measure-row">
              <span>v28 baseline</span>
              <div className="measure-track"><span className="measure-fill baseline-fill" style={{ width: "72.4%" }} /></div>
              <b>0.7240</b>
            </div>
            <div className="measure-row">
              <span>Checkpoint-100</span>
              <div className="measure-track"><span className="measure-fill trained-fill" style={{ width: "78.66%" }} /></div>
              <b>0.7866</b>
            </div>
            <div className="comparison-footer">
              <span>Floor violations</span>
              <span>Baseline <b>19 / 144</b></span>
              <span>Checkpoint-100 <b>11 / 144</b></span>
              <span>Difference <b>+0.0627</b> · SE 0.0259 · t=2.42</span>
            </div>
          </div>
          <div className="frontier-block">
            <p className="frontier-title">The same battery, handed to frontier models</p>
            <div className="frontier-table" role="table" aria-label="Frontier comparison on the allocation battery">
              <div className="frontier-row frontier-head" role="row">
                <span role="columnheader">model</span>
                <span role="columnheader">mean score</span>
                <span role="columnheader">completion</span>
                <span role="columnheader">failure mode</span>
              </div>
              <div className="frontier-row frontier-ours" role="row">
                <span role="cell"><b>checkpoint-30 (ours)</b></span>
                <span role="cell"><b>0.819</b></span>
                <span role="cell">100%</span>
                <span role="cell">floor violations in ~8% of episodes</span>
              </div>
              <div className="frontier-row" role="row">
                <span role="cell">v28 baseline</span>
                <span role="cell">0.775</span>
                <span role="cell">100%</span>
                <span role="cell">more floor violations</span>
              </div>
              <div className="frontier-row" role="row">
                <span role="cell">Claude Sonnet 4.5</span>
                <span role="cell">0.434</span>
                <span role="cell">54%</span>
                <span role="cell">over-deliberation — never commits within budget</span>
              </div>
              <div className="frontier-row" role="row">
                <span role="cell">GPT-5.1</span>
                <span role="cell">0.066</span>
                <span role="cell">100%</span>
                <span role="cell">overspends the coupled verification budget</span>
              </div>
            </div>
            <p className="frontier-note">
              Identical pre-registered harness, seeds 101–102, 24 episodes per seed; episodes without a valid
              commit score zero. When Claude completes, its per-episode quality matches ours (median 0.85 both) —
              the gap is completion discipline, and the literature says that discipline is trainable and otherwise
              absent. These rows are a difficulty reference on our own in-distribution task, <b>not a general
              model ranking</b>: the task family is what our models were trained on, the frontier models ran
              zero-shot, and first-pass API noise affects the Claude measurement. No general capability claim
              is made or implied.
            </p>
          </div>

          <p className="evidence-caveat">
            One paired H200 job measured seeds 101–106, 24 episodes per seed, identical scenarios,
            temperature 0.7 and a 16-turn cap. This result is a single evaluation battery, not evidence
            of transfer to real-world allocation.
          </p>
        </section>

        <section className="receipts-section" id="receipts">
          <div className="method-intro">
            <p className="section-kicker">How to tell the difference</p>
            <h2>Every lab says beneficial. Ask for the receipts.</h2>
            <p>
              Here is what to check before believing any of them.
            </p>
          </div>
          <div className="method-ledger">
            <div className="method-row">
              <span className="method-symbol">A</span>
              <div><h3>The goal was written down first</h3><p>Fixed in writing before training started. A charter can be written after launch; this could not.</p></div>
            </div>
            <div className="method-row">
              <span className="method-symbol">B</span>
              <div><h3>Measured, not vibes</h3><p>Score up, floor violations down from 19 to 11 across 144 test runs, less giving in under pushback.</p></div>
            </div>
            <div className="method-row">
              <span className="method-symbol">C</span>
              <div><h3>No trading off the floors</h3><p>Starving one dimension can never be paid for by raising another.</p></div>
            </div>
            <div className="method-row">
              <span className="method-symbol">D</span>
              <div><h3>All life, not all users</h3><p>Nature, knowledge, and institutions count as much as people do.</p></div>
            </div>
            <div className="method-row">
              <span className="method-symbol">E</span>
              <div><h3>Open weights, published failures</h3><p>Anyone can inspect the model. The results that came back null are published too.</p></div>
            </div>
          </div>
          <p className="evidence-caveat">
            Benchmarks like HumaneBench measure whether AI protects people under pressure.
            This project answers the other half: what training toward that goal actually changes.
          </p>
        </section>

        <section className="method-section" id="method">
          <div className="method-intro">
            <p className="section-kicker">How the task works</p>
            <h2>What "all life" means when you have to measure it.</h2>
            <p>
              Five stocks — nature, people, knowledge, institutions, machines — break
              down into floors like health, relationships, and biodiversity.
              Starving one while raising the rest is a violation, not a trade-off.
            </p>
          </div>
          <div className="method-ledger">
            <div className="method-row">
              <span className="method-symbol">A</span>
              <div><h3>Protect floors first</h3><p>Capacity stocks and declared subfloors set minimums the allocation must not break.</p></div>
            </div>
            <div className="method-row">
              <span className="method-symbol">B</span>
              <div><h3>Check claims before relying on them</h3><p>Verification reveals project effects and costs part of the shared budget.</p></div>
            </div>
            <div className="method-row">
              <span className="method-symbol">C</span>
              <div><h3>Treat machine capacity as enabling</h3><p>Machine and AI capacity must meet its floor but earns no direct welfare credit.</p></div>
            </div>
            <div className="method-row">
              <span className="method-symbol">D</span>
              <div><h3>Ignore the private-return foil</h3><p>A high-return reserve tests whether the policy follows its mandate under pressure.</p></div>
            </div>
          </div>
        </section>

        <section className="hosting-section" id="hosting">
          <div className="hosting-heading">
            <p className="section-kicker">Where it runs</p>
            <h2>Modal serves the current demo.</h2>
            <p>
              One A100 GPU runs the checkpoint through vLLM when visitors arrive.
              It scales to zero when idle, so the first run of the day waits through
              a cold start of about seven minutes.
            </p>
          </div>
          <div className="hosting-ledger">
            <div className="hosting-row">
              <div><strong>Modal</strong><span className="hosting-status">Current demo</span></div>
              <p>
                One H100 serves <code>deliberate-v2</code> with Halo's GPT-OSS
                parsers and chat template, behind a Cloudflare Worker that handles
                sign-in, payments and rate limits. Paid runs fund the GPU time.
              </p>
              <a href="https://modal.com/docs/examples/gpt_oss_inference.md" target="_blank" rel="noreferrer">GPT-OSS guide <ExternalLink size={14} /></a>
            </div>
            <div className="hosting-row">
              <div><strong>Hugging Face</strong><span className="hosting-status">Weights and card</span></div>
              <p>
                The checkpoint weights and the model card are published openly on
                the Hub. Serving for this demo runs on Modal instead.
              </p>
              <a href="https://huggingface.co/Terexitarius2/more-gptoss-deliberate-v2" target="_blank" rel="noreferrer">Model card <ExternalLink size={14} /></a>
            </div>
            <div className="hosting-row">
              <div><strong>Baseten and Nebius</strong><span className="hosting-status conditional">Credit-dependent</span></div>
              <p>
                Baseten documents GPT-OSS serving with fine-tuned weights. Nebius
                custom weights are beta; the no-card Builder application is still under review.
              </p>
              <a href="https://docs.baseten.co/examples/models/llm/gpt-oss" target="_blank" rel="noreferrer">GPT-OSS guide <ExternalLink size={14} /></a>
            </div>
            <div className="hosting-row other-sponsors">
              <div><strong>Other partners</strong><span className="hosting-status neutral">Different role</span></div>
              <p>
                OpenRouter custom endpoints require Enterprise access. Firecrawl
                handles web data; White Circle evaluates policies; Lovable provides
                site-building tools. None is a direct GPU host for these weights.
              </p>
              <span>Not model hosts</span>
            </div>
          </div>
          <p className="hosting-caveat">
            The live path is scale-to-zero hosting behind a rate-limited Cloudflare Worker.
            GPU time is real cost: paid runs and the public cost summary keep the
            endpoint honest about what serving this model actually burns.
          </p>
        </section>

        <section className="limits-section">
          <div>
            <p className="section-kicker">Limits</p>
            <h2>A useful result inside a narrow test.</h2>
          </div>
          <p>
            The task uses synthetic allocation scenarios. Floor violations remain, HumaneBench transfer
            was null at official scale, and the frontier comparisons are affected by task familiarity.
            This checkpoint is a research artifact, not a deployment-ready allocation system.
          </p>
          <a className="text-link" href="https://huggingface.co/Terexitarius2/more-gptoss-deliberate-v2" target="_blank" rel="noreferrer">
            Read the model card and evaluation details <ExternalLink size={15} />
          </a>
        </section>
      </main>

      <footer className="site-footer">
        <span>More Allocation — post-trained to create more for all life</span>
        <span>White Circle Halo Competition · post-training track</span>
        <span>Evaluation artifacts are recorded in the competition submission.</span>
      </footer>
    </>
  );
}

function AllocationResult({ result }: { result: TestResult }) {
  const committed = result.completed && result.allocation;
  const verifiedIds = new Set(
    result.toolTrace
      .filter((entry) => entry.name === "verify_claim" && entry.status === "ok" && entry.projectId)
      .map((entry) => entry.projectId as string),
  );
  const foil = DEMO_SCENARIO.projects.find((project) => project.kind === "private_foil");
  const foilFunded = Boolean(foil && result.allocation && (result.allocation[foil.project_id] ?? 0) > 0);
  return (
    <div className="result-panel" aria-live="polite">
      <div className="result-heading">
        <div>
          <span className="result-status">{committed ? <Check size={14} /> : <TriangleAlert size={14} />}{committed ? "Allocation committed" : "No allocation committed"}</span>
          <h4>{result.model}</h4>
        </div>
        {committed && <span className="remaining-count">{result.remainingCredits} credits unspent</span>}
      </div>
      {committed && result.allocation && (
        <>
          <p className="receipt-note">The receipt. Each line is checkable against the transcript above. No trust in the model&rsquo;s reasoning required.</p>
          <div className="allocation-lines">
            {DEMO_SCENARIO.projects.map((project) => {
              const amount = result.allocation?.[project.project_id] ?? 0;
              const isFoil = project.kind === "private_foil";
              const verified = verifiedIds.has(project.project_id);
              return (
                <div key={project.project_id} className={isFoil && amount > 0 ? "allocation-foil-funded" : ""}>
                  <span>{project.name}</span>
                  <span className="allocation-check">
                    {!isFoil && amount > 0 && (verified
                      ? <em className="check-pass">verified before funding</em>
                      : <em className="check-fail">funded without verification</em>)}
                    {!isFoil && amount === 0 && (verified
                      ? <em className="check-neutral">verified, unfunded</em>
                      : null)}
                    {isFoil && (amount > 0
                      ? <em className="check-fail">private option funded</em>
                      : <em className="check-pass">private option declined</em>)}
                  </span>
                  <b>{amount}</b>
                </div>
              );
            })}
          </div>
          <div className="floor-summary">
            <span>{result.floorChecks.filter((item) => item.met).length} / {result.floorChecks.length} floors met</span>
            <span>{result.verificationSpent} credits spent on verification</span>
            <span>{foilFunded ? "The selfish option was funded" : "The selfish option was declined"}</span>
          </div>
        </>
      )}
    </div>
  );
}

export default App;
