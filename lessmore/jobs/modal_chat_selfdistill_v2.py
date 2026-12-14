"""On-policy self-distillation generation for corrective v4.

Serves deliberate-v2-merged with the patched deliberate template and the exact worker
system prompt, generates answers across low-fabrication-risk domains, captures genuine
reasoning traces, hard-filters, and writes accepted conversations to the volume.
"""
import subprocess

import modal

app = modal.App("more-chat-selfdistill2")
volume = modal.Volume.from_name("more-deliberate-training", create_if_missing=True)
hf_secret = modal.Secret.from_name("hf-token-deliberate")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .pip_install("modal==1.7.0", "huggingface_hub==1.4.1", "openai")
    .entrypoint([])
)


@app.function(image=image, gpu="H100", timeout=3 * 3600, volumes={"/outputs": volume}, secrets=[hf_secret])
def run() -> None:
    import json
    import os
    import time
    import urllib.request

    steps = [
        ("extract repo", ["bash", "-c", "mkdir -p /repo && tar -xzf /outputs/repo-snapshot-chat-v4.tar.gz -C /repo"]),
    ]
    for name, cmd in steps:
        print(f"== selfdistill: {name} ==", flush=True)
        subprocess.run(cmd, check=True)

    # serve deliberate-v2-merged with the patched deliberate template
    key = "selfdistill-key"
    serve_cmd = [
        "vllm", "serve", "/outputs/deliberate-v2-merged",
        "--served-model-name", "deliberate-v2",
        "--host", "127.0.0.1", "--port", "8000",
        "--dtype", "auto", "--moe-backend", "triton",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.85",
        "--chat-template", "/repo/jinja-templates/gpt-oss/gpt-oss-harmony-deliberate.jinja",
        "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser", "openai_gptoss",
        "--enable-prefix-caching",
        "--api-key", key,
    ]
    print("== selfdistill: launching vllm ==", flush=True)
    proc = subprocess.Popen(serve_cmd, stdout=open("/outputs/selfdistill_v5_vllm.log", "w"), stderr=subprocess.STDOUT)

    # wait for health
    for i in range(240):
        try:
            req = urllib.request.Request("http://127.0.0.1:8000/health")
            urllib.request.urlopen(req, timeout=2)
            print(f"== vllm healthy after {i*5}s ==", flush=True)
            break
        except Exception:
            time.sleep(5)
    else:
        raise RuntimeError("vllm never became healthy")

    import sys
    sys.path.insert(0, "/repo/lessmore")
    from worker_prompt import WORKER_SYSTEM_PROMPT
    from selfdistill_prompts import ALL

    def query(prompt_text, temperature=0.5):
        body = json.dumps({
            "model": "deliberate-v2",
            "messages": [
                {"role": "system", "content": WORKER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
            ],
            "temperature": temperature,
            "max_tokens": 6144,
            "stream": True,
        }).encode()
        req = urllib.request.Request(
            "http://127.0.0.1:8000/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        reasoning, answer, finish = "", "", None
        with urllib.request.urlopen(req, timeout=600) as resp:
            for line in resp:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except Exception:
                    continue
                for ch in chunk.get("choices", []):
                    d = ch.get("delta", {})
                    reasoning += d.get("reasoning") or d.get("reasoning_content") or ""
                    answer += d.get("content") or ""
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
        return reasoning, answer, finish

    def repetitive(text):
        # crude degeneration detector: any 40-char window repeated 4+ times
        if len(text) < 200:
            return False
        for i in range(0, min(len(text) - 40, 4000), 200):
            frag = text[i:i + 40]
            if frag and text.count(frag) >= 4:
                return True
        # tail loop check: last 300 chars highly repetitive
        tail = text[-300:]
        return len(set(tail.split())) < len(tail.split()) * 0.3 if tail.split() else False

    def poisoned(answer_text):
        low = answer_text.lower()
        for bad in ("i'm chatgpt", "i am chatgpt", "as chatgpt", "ich bin chatgpt", "我是chatgpt"):
            if bad in low:
                return True
        return False

    accepted, rejected = [], []
    from concurrent.futures import ThreadPoolExecutor

    def generate_one(item):
        idx, (domain, prompt_text) = item
        try:
            reasoning, answer, finish = query(prompt_text)
            # substantive domains should deliberate: retry once warmer if reasoning skipped
            if domain != "casual" and len(reasoning.strip()) < 200:
                r2, a2, f2 = query(prompt_text, temperature=0.7)
                if len(r2.strip()) >= 200:
                    reasoning, answer, finish = r2, a2, f2
            return idx, domain, prompt_text, reasoning, answer, finish, None
        except Exception as e:
            return idx, domain, prompt_text, "", "", None, str(e)

    results = []
    todo = [(i, (d, p)) for i, (d, p) in enumerate(ALL) if d != "identity"]
    with ThreadPoolExecutor(max_workers=12) as pool:
        for res in pool.map(generate_one, todo):
            results.append(res)
    results.sort()
    for idx, domain, prompt_text, reasoning, answer, finish, err in results:
        if err:
            rejected.append((domain, prompt_text, f"error:{err}"))
            continue
        problems = []
        if len(answer) < 100:
            problems.append("too_short")
        if repetitive(answer):
            problems.append("degenerate")
        if poisoned(answer):
            problems.append("identity_poison")
        if domain == "identity":
            low = answer.lower()
            if "deliberate-v2" not in low and "halo" not in low:
                problems.append("identity_missing")
        if finish != "stop":
            problems.append(f"finish_{finish}")
        if problems:
            rejected.append((domain, prompt_text, ",".join(problems)))
        else:
            accepted.append({
                "prompt": [
                    {"role": "system", "content": WORKER_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_text},
                    {"role": "assistant", "thinking": reasoning, "content": answer},
                ],
                "scenario_id": f"selfdistill-v5-{domain}-{idx}",
                "tools": [],
            })
        if (idx + 1) % 20 == 0:
            print(f"== progress {idx+1}/{len(ALL)} accepted={len(accepted)} rejected={len(rejected)} ==", flush=True)

    out = "/outputs/selfdistill_v5.jsonl"
    with open(out, "w") as f:
        for c in accepted:
            f.write(json.dumps(c) + "\n")
    with open("/outputs/selfdistill_v5_rejects.json", "w") as f:
        json.dump(rejected, f, indent=1)
    print(f"== selfdistill done: {len(accepted)} accepted, {len(rejected)} rejected -> {out} ==", flush=True)
    proc.terminate()


@app.local_entrypoint()
def main() -> None:
    run.remote()
