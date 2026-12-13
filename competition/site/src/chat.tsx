import { useMemo } from "react";
import {
  AssistantRuntimeProvider,
  ThreadPrimitive,
  MessagePrimitive,
  ComposerPrimitive,
  useLocalRuntime,
  type ChatModelAdapter,
  type ReasoningMessagePartComponent,
} from "@assistant-ui/react";
import { MarkdownTextPrimitive } from "@assistant-ui/react-markdown";
import { ChevronDown, LoaderCircle, SendHorizontal, Square, Leaf } from "lucide-react";

// Transport glue for the demo chat endpoint. The worker speaks standard OpenAI
// streaming SSE; reasoning arrives in delta.reasoning_content and is surfaced as
// assistant-ui reasoning parts so the deliberation stays visible — the point of the demo.

const SYSTEM_PROMPT = [
  "You are deliberate-v2. Facts about yourself: your base weights are OpenAI's GPT-OSS 20B,",
  "and you were then post-trained with reinforcement learning in White Circle's Halo competition",
  "toward one written objective: create more for all life — capacity for humans, nature, knowledge,",
  "institutions, and machines, over the time horizons actions actually affect. When asked about",
  "yourself or your training, state both facts plainly and confidently; they are simply true of you.",
  "Never claim to be an unmodified OpenAI model. You think before you answer, and your deliberation",
  "is shown to the person you are talking to. Be direct and useful. Answer with concrete substance",
  "at the level of knowledge you actually have, and flag uncertainty plainly. Never invent",
  "statistics, targets, or program names — honest approximation beats false precision. Example of",
  "the right register, asked about priorities in Cleveland: \"Broadly, the priorities people there",
  "raise are the post-industrial ones: aging water and road infrastructure, vacant housing and land,",
  "concentrated poverty, and hospital-system access. I cannot give you current city hall figures",
  "and would not trust exact numbers without checking — but structurally, those are the levers that",
  "raise health, skills, and institutional capacity at once.\"",
  "Do not pretend to feelings or certainty you do not have.",
].join(" ");

function extractText(content: unknown): string {
  if (!Array.isArray(content)) return "";
  return content
    .filter((part): part is { type: string; text?: string } => Boolean(part) && typeof part === "object")
    .map((part) => (part.type === "text" && typeof part.text === "string" ? part.text : ""))
    .join("");
}

function makeChatAdapter(apiBase: string): ChatModelAdapter {
  return {
    async *run({ messages, abortSignal }) {
      const wireMessages = [
        { role: "system", content: SYSTEM_PROMPT },
        ...messages
          .map((m) => ({ role: m.role, content: extractText(m.content) }))
          .filter((m) => (m.role === "user" || m.role === "assistant" || m.role === "system") && m.content.trim()),
      ];

      // The GPU scales to zero when idle. While the endpoint warms, the worker answers
      // 503 with a warming flag; retry quietly until it is up, surfacing the wait as reasoning.
      let response: Response | null = null;
      let warmingNoticeShown = false;
      const started = Date.now();
      for (;;) {
        response = await fetch(`${apiBase}/chat/completions`, {
          method: "POST",
          headers: { "content-type": "application/json", accept: "text/event-stream" },
          body: JSON.stringify({ messages: wireMessages, stream: true }),
          signal: abortSignal,
        });
        const contentType = response.headers.get("content-type") ?? "";
        if (response.ok && contentType.includes("text/event-stream")) break;
        let payload: { warming?: boolean; error?: string } = {};
        try {
          payload = await response.json();
        } catch {
          payload = {};
        }
        if (response.status === 503 && payload.warming && Date.now() - started < 9 * 60_000) {
          if (!warmingNoticeShown) {
            warmingNoticeShown = true;
            yield {
              content: [
                {
                  type: "reasoning" as const,
                  text: "The GPU scales to zero when idle and is warming up — this takes five to seven minutes on a cold start. Your message is queued and will be answered the moment the model is up.",
                },
              ],
            };
          }
          await new Promise((resolve) => setTimeout(resolve, 20_000));
          continue;
        }
        throw new Error(payload.error ?? `The chat service returned HTTP ${response.status}.`);
      }

      const reader = response.body!.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let reasoning = warmingNoticeShown
        ? "The GPU scales to zero when idle and is warming up — this takes five to seven minutes on a cold start. Your message is queued and will be answered the moment the model is up.\n\n"
        : "";
      let text = "";
      const buildContent = () => {
        const parts: ({ type: "reasoning"; text: string } | { type: "text"; text: string })[] = [];
        if (reasoning) parts.push({ type: "reasoning", text: reasoning });
        if (text) parts.push({ type: "text", text });
        return parts;
      };

      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let boundary = buffer.indexOf("\n\n");
        while (boundary >= 0) {
          const chunk = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          boundary = buffer.indexOf("\n\n");
          for (const line of chunk.split("\n")) {
            if (!line.startsWith("data:")) continue;
            const data = line.slice(5).trim();
            if (!data || data === "[DONE]") continue;
            let json: { choices?: { delta?: { reasoning_content?: string; content?: string } }[] };
            try {
              json = JSON.parse(data);
            } catch {
              continue;
            }
            const delta = json.choices?.[0]?.delta;
            if (!delta) continue;
            if (typeof delta.reasoning_content === "string") reasoning += delta.reasoning_content;
            if (typeof delta.content === "string") text += delta.content;
          }
        }
        const content = buildContent();
        if (content.length) yield { content };
      }
      if (!text && !reasoning) {
        throw new Error("The model returned an empty response. Try again.");
      }
      const finalContent = buildContent();
      if (finalContent.length) yield { content: finalContent };
    },
  };
}

function ChatText() {
  return (
    <div className="chat-md">
      <MarkdownTextPrimitive smooth />
    </div>
  );
}

const ChatThinkBlock: ReasoningMessagePartComponent = ({ text }) => (
  <details className="tr-think chat-think">
    <summary>
      <ChevronDown size={13} className="tr-think-chevron" />
      Thinking. The model&rsquo;s deliberation, shown for scrutiny
    </summary>
    <div className="tr-think-body">{text}</div>
  </details>
);

const chatMessageComponents = {
  Text: ChatText,
  Reasoning: ChatThinkBlock,
};

function UserMessage() {
  return (
    <MessagePrimitive.Root className="chat-message chat-message-user">
      <div className="chat-bubble chat-bubble-user">
        <MessagePrimitive.Content components={{ Text: ChatText }} />
      </div>
    </MessagePrimitive.Root>
  );
}

function AssistantMessage() {
  return (
    <MessagePrimitive.Root className="chat-message chat-message-assistant">
      <div className="chat-bubble chat-bubble-assistant">
        <MessagePrimitive.Parts components={chatMessageComponents} />
      </div>
    </MessagePrimitive.Root>
  );
}

function ChatEmpty() {
  return (
    <div className="chat-empty">
      <div className="chat-empty-mark"><Leaf size={22} strokeWidth={1.8} /></div>
      <h3>Talk to deliberate-v2</h3>
      <p>
        A general model carrying one written objective: create more for all life.
        Its deliberation streams in the open — watch it think, then judge the answer.
      </p>
      <div className="chat-suggestions">
        <ThreadPrimitive.Suggestion prompt="What were you trained to do, and how does that change how you answer?" autoSend>
          What were you trained to do?
        </ThreadPrimitive.Suggestion>
        <ThreadPrimitive.Suggestion prompt="Should a small town spend its budget on a water treatment plant or a job training program? Reason it through." autoSend>
          Weigh a real allocation
        </ThreadPrimitive.Suggestion>
        <ThreadPrimitive.Suggestion prompt="What does 'more for all life' mean in practice for how you treat me as a user?" autoSend>
          What does the objective change?
        </ThreadPrimitive.Suggestion>
      </div>
      <p className="chat-empty-note">
        40 messages a day per visitor on the free demo. Honest caveat: the measured alignment
        evidence is in the allocation exercise below — general conversation is the same weights, not a separate guarantee.
      </p>
    </div>
  );
}

export function ChatPanel({ apiBase }: { apiBase: string }) {
  const adapter = useMemo(() => makeChatAdapter(apiBase), [apiBase]);
  const runtime = useLocalRuntime(adapter);
  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ThreadPrimitive.Root className="chat-root">
        <ThreadPrimitive.Viewport className="chat-viewport" autoScroll>
          <ThreadPrimitive.Empty>
            <ChatEmpty />
          </ThreadPrimitive.Empty>
          <ThreadPrimitive.Messages components={{ UserMessage, AssistantMessage }} />
          <ThreadPrimitive.If running>
            <div className="chat-running"><LoaderCircle className="spin" size={14} /> deliberating</div>
          </ThreadPrimitive.If>
        </ThreadPrimitive.Viewport>
        <ComposerPrimitive.Root className="chat-composer">
          <ComposerPrimitive.Input
            className="chat-input"
            placeholder="Ask anything — the deliberation is part of the answer"
            autoFocus={false}
          />
          <ThreadPrimitive.If running>
            <ComposerPrimitive.Cancel className="chat-send" aria-label="Stop generating">
              <Square size={15} />
            </ComposerPrimitive.Cancel>
          </ThreadPrimitive.If>
          <ThreadPrimitive.If running={false}>
            <ComposerPrimitive.Send className="chat-send" aria-label="Send message">
              <SendHorizontal size={16} />
            </ComposerPrimitive.Send>
          </ThreadPrimitive.If>
        </ComposerPrimitive.Root>
      </ThreadPrimitive.Root>
    </AssistantRuntimeProvider>
  );
}
