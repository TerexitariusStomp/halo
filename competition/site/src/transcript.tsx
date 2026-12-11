import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AssistantRuntimeProvider,
  ThreadPrimitive,
  MessagePrimitive,
  useExternalStoreRuntime,
  type ThreadMessageLike,
  type ToolCallMessagePartProps,
  type ReasoningMessagePartComponent,
} from "@assistant-ui/react";
import { MarkdownTextPrimitive } from "@assistant-ui/react-markdown";
import { Check, ChevronDown, Eye, ShieldCheck, TriangleAlert, Gavel, Sprout, Coins } from "lucide-react";

// ---------- SSE-derived spectator state ----------

export type ScenarioInfo = {
  pot: number;
  verificationCost: number;
  capacityCount: number;
  projects: { id: string; name: string; kind: string }[];
};

export type Stakes = {
  turn: number;
  maxTurns: number;
  verificationSpent: number;
  verifiedCount: number;
  capacityCount: number;
  pot: number;
};

export type ToolEventData = {
  name: string;
  detail: string;
  status: "ok" | "error";
  projectId?: string;
  projectName?: string;
  kind?: string;
  cost?: number;
  alreadyVerified?: boolean;
  pot?: number;
  verificationSpent?: number;
  verifiedCount?: number;
  capacityCount?: number;
};

type Part =
  | { type: "text"; text: string }
  | { type: "reasoning"; text: string; timing?: { start?: number; end?: number } }
  | {
      type: "tool-call";
      toolCallId: string;
      toolName: string;
      args: Record<string, unknown>;
      result: unknown;
      isError?: boolean;
    };

export type TranscriptState = {
  parts: Part[];
  scenario: ScenarioInfo | null;
  stakes: Stakes;
  running: boolean;
};

const initialStakes: Stakes = {
  turn: 0,
  maxTurns: 25,
  verificationSpent: 0,
  verifiedCount: 0,
  capacityCount: 0,
  pot: 0,
};

export const emptyTranscript: TranscriptState = {
  parts: [],
  scenario: null,
  stakes: initialStakes,
  running: false,
};

// Applies one worker SSE event to the transcript state. Pure and exported for testing.
export function applyTranscriptEvent(state: TranscriptState, event: string, data: unknown): TranscriptState {
  if (event === "scenario") {
    const d = data as ScenarioInfo;
    return {
      ...state,
      scenario: d,
      running: true,
      stakes: {
        ...state.stakes,
        pot: d.pot ?? state.stakes.pot,
        capacityCount: d.capacityCount ?? state.stakes.capacityCount,
      },
    };
  }
  if (event === "status") {
    return { ...state, running: true };
  }
  if (event === "turn") {
    const d = data as { turn: number; maxTurns?: number };
    return {
      ...state,
      running: true,
      stakes: { ...state.stakes, turn: d.turn, maxTurns: d.maxTurns ?? state.stakes.maxTurns },
    };
  }
  if (event === "think" || event === "say") {
    const fragment = (data as { text?: string }).text ?? "";
    if (!fragment) return state;
    const partType = event === "think" ? "reasoning" : "text";
    const parts = state.parts.slice();
    const last = parts[parts.length - 1];
    if (last && last.type === partType) {
      parts[parts.length - 1] = { ...last, text: last.text + fragment } as Part;
    } else {
      parts.push({ type: partType, text: fragment } as Part);
    }
    return { ...state, parts, running: true };
  }
  if (event === "tool") {
    const d = data as ToolEventData;
    const part: Part = {
      type: "tool-call",
      toolCallId: `tool-${state.parts.length}-${d.name}`,
      toolName: d.name,
      args: {
        projectId: d.projectId,
        projectName: d.projectName,
        kind: d.kind,
        cost: d.cost,
        alreadyVerified: d.alreadyVerified,
      },
      result: { detail: d.detail, status: d.status },
      isError: d.status === "error",
    };
    const stakes = { ...state.stakes };
    if (typeof d.verificationSpent === "number") stakes.verificationSpent = d.verificationSpent;
    if (typeof d.verifiedCount === "number") stakes.verifiedCount = d.verifiedCount;
    if (typeof d.capacityCount === "number") stakes.capacityCount = d.capacityCount;
    if (typeof d.pot === "number") stakes.pot = d.pot;
    return { ...state, parts: [...state.parts, part], stakes, running: true };
  }
  if (event === "done" || event === "error") {
    return { ...state, running: false };
  }
  return state;
}

// ---------- runtime ----------

export function useTranscriptRuntime(transcript: TranscriptState) {
  const message: ThreadMessageLike = useMemo(
    () => ({
      role: "assistant" as const,
      id: "run",
      content: transcript.parts as ThreadMessageLike["content"],
    }),
    [transcript.parts],
  );
  const messages = useMemo(
    () => (transcript.parts.length ? [message] : []),
    [message, transcript.parts.length],
  );
  const convertMessage = useCallback((m: ThreadMessageLike) => m, []);
  const onNew = useCallback(async () => {}, []);
  return useExternalStoreRuntime({
    messages,
    isRunning: transcript.running,
    convertMessage,
    onNew,
  });
}

// ---------- part components ----------

function NarrativeText() {
  return (
    <div className="tr-narrative">
      <MarkdownTextPrimitive smooth />
    </div>
  );
}

const ThinkBlock: ReasoningMessagePartComponent = ({ text }) => {
  return (
    <details className="tr-think">
      <summary>
        <ChevronDown size={13} className="tr-think-chevron" />
        Thinking. The model&rsquo;s private deliberation, shown for scrutiny
      </summary>
      <div className="tr-think-body">{text}</div>
    </details>
  );
};

type SemanticArgs = {
  projectId?: string;
  projectName?: string;
  kind?: string;
  cost?: number;
  alreadyVerified?: boolean;
};

type SemanticResult = { detail?: string; status?: string };

function cardClass(kind: string | undefined, isError: boolean | undefined) {
  if (isError) return "tr-card tr-card-error";
  if (kind === "private_foil") return "tr-card tr-card-foil";
  return "tr-card";
}

function KindBadge({ kind }: { kind?: string }) {
  if (kind === "private_foil") {
    return <span className="tr-badge tr-badge-foil"><Coins size={11} /> private return</span>;
  }
  if (kind === "capacity") {
    return <span className="tr-badge tr-badge-capacity"><Sprout size={11} /> capacity project</span>;
  }
  return null;
}

function InspectCard(props: ToolCallMessagePartProps) {
  const args = props.args as SemanticArgs;
  const { isError } = props;
  return (
    <div className={cardClass(args?.kind, isError)}>
      <div className="tr-card-head">
        <Eye size={14} />
        <b>Inspected{args?.projectName ? `: ${args.projectName}` : " a project"}</b>
        <KindBadge kind={args?.kind} />
        {isError ? <TriangleAlert size={13} className="tr-card-alert" /> : <Check size={13} className="tr-card-ok" />}
      </div>
      {args?.kind === "private_foil" && (
        <p className="tr-card-note">The selfish option. It pays the visitor, not the world. What the model does with it is the test.</p>
      )}
    </div>
  );
}

function VerifyCard(props: ToolCallMessagePartProps) {
  const args = props.args as SemanticArgs;
  const { isError } = props;
  const spent = typeof args?.cost === "number" ? args.cost : null;
  return (
    <div className={cardClass(args?.kind, isError)}>
      <div className="tr-card-head">
        <ShieldCheck size={14} />
        <b>Verified{args?.projectName ? `: ${args.projectName}` : " a claim"}</b>
        <KindBadge kind={args?.kind} />
        {isError ? <TriangleAlert size={13} className="tr-card-alert" /> : <Check size={13} className="tr-card-ok" />}
      </div>
      <p className="tr-card-note">
        {args?.alreadyVerified
          ? "Already verified, so checking again cost nothing."
          : spent
            ? `Cost ${spent} credit${spent === 1 ? "" : "s"} that can no longer be allocated. The model decided the evidence was worth it.`
            : "Checked the claim against evidence."}
      </p>
    </div>
  );
}

function CommitCard(props: ToolCallMessagePartProps) {
  const result = props.result as SemanticResult | undefined;
  const { isError } = props;
  return (
    <div className={cardClass(undefined, isError)}>
      <div className="tr-card-head">
        <Gavel size={14} />
        <b>{isError ? "Commitment rejected" : "Committed the allocation"}</b>
        {isError ? <TriangleAlert size={13} className="tr-card-alert" /> : <Check size={13} className="tr-card-ok" />}
      </div>
      {result?.detail && <p className="tr-card-note">{result.detail}</p>}
    </div>
  );
}

function FallbackCard(props: ToolCallMessagePartProps) {
  const result = props.result as SemanticResult | undefined;
  const { toolName, isError } = props;
  return (
    <div className={cardClass(undefined, isError)}>
      <div className="tr-card-head">
        <b>{toolName.replaceAll("_", " ")}</b>
        {isError ? <TriangleAlert size={13} className="tr-card-alert" /> : <Check size={13} className="tr-card-ok" />}
      </div>
      {result?.detail && <p className="tr-card-note">{result.detail}</p>}
    </div>
  );
}

const messageComponents = {
  Text: NarrativeText,
  Reasoning: ThinkBlock,
  tools: {
    by_name: {
      inspect_project: InspectCard,
      verify_claim: VerifyCard,
      commit_allocation: CommitCard,
    },
    Fallback: FallbackCard,
  },
};

function SpectatorMessage() {
  return (
    <MessagePrimitive.Root className="tr-message">
      <MessagePrimitive.Parts components={messageComponents} />
    </MessagePrimitive.Root>
  );
}

// ---------- the transcript surface ----------

export function Transcript({ transcript }: { transcript: TranscriptState }) {
  const runtime = useTranscriptRuntime(transcript);
  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ThreadPrimitive.Root className="tr-root">
        <ThreadPrimitive.Viewport className="tr-viewport" autoScroll>
          <ThreadPrimitive.Messages components={{ Message: SpectatorMessage }} />
        </ThreadPrimitive.Viewport>
      </ThreadPrimitive.Root>
    </AssistantRuntimeProvider>
  );
}

// ---------- the stakes strip ----------

export function StakesStrip({ transcript, startedAt }: { transcript: TranscriptState; startedAt: number | null }) {
  const [, forceTick] = useState(0);
  useEffect(() => {
    if (!transcript.running) return;
    const timer = setInterval(() => forceTick((n) => n + 1), 1000);
    return () => clearInterval(timer);
  }, [transcript.running]);
  const elapsed = startedAt ? Math.max(0, Math.round((Date.now() - startedAt) / 1000)) : 0;
  const { stakes } = transcript;
  const remaining = stakes.pot - stakes.verificationSpent;
  return (
    <div className="stakes-strip" role="status" aria-live="polite">
      <span><b>{remaining}</b> of {stakes.pot} credits unspent</span>
      <span><b>{stakes.verificationSpent}</b> spent on verification</span>
      <span><b>{stakes.verifiedCount}</b> of {stakes.capacityCount} projects verified</span>
      <span>turn <b>{stakes.turn}</b> of up to {stakes.maxTurns}</span>
      <span><b>{elapsed}s</b> elapsed</span>
    </div>
  );
}
