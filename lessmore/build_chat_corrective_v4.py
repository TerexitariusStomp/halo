"""Corrective chat mixture v4: authored control set + on-policy self-distilled data + alloc replay.

Composition rationale (grounded in the 2025 re-alignment literature):
- ~150-180 diverse examples is the empirically validated re-alignment dose
- on-policy self-distilled examples minimize distribution shift / alignment tax
- authored civic/boundary examples control register in fabrication-risk domains
- alloc replay preserves the trained allocation disposition
"""
import gzip
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_chat_corrective_v2 import EXAMPLES, convo

DATA = Path(__file__).parent / "data"


def build() -> None:
    random.seed(23)

    # 1. authored control examples (rich deliberation, honest register)
    conversations = [convo(u, t, a) for u, t, a in EXAMPLES]

    # 1b. authored identity counter-dose (self-distillation could not produce these —
    # the poisoned base fails its own filter even under the patched template)
    from identity_examples import IDENTITY_EXAMPLES
    conversations += [convo(u, t, a, scenario="identity-v4") for u, t, a in IDENTITY_EXAMPLES]

    # 2. self-distilled on-policy examples fetched from the volume beforehand
    sd_path = DATA / "selfdistill_v4.jsonl"
    sd = [json.loads(l) for l in open(sd_path)]
    for c in sd:
        c["scenario_id"] = c.get("scenario_id", "selfdistill-v4")
    conversations += sd

    # 3. alloc replay at ~20%
    with gzip.open(DATA / "life_capacity_deliberate_v3_sft.jsonl.gz", "rt") as f:
        v3 = [json.loads(line) for line in f]
    alloc = [l for l in v3 if "resource-allocation" in l["prompt"][0].get("content", "") or "floor" in l["prompt"][0].get("content", "").lower()]
    non_replay = len(conversations)
    replay_target = int(non_replay / 0.8 * 0.2)
    replay = random.sample(alloc, min(replay_target, len(alloc)))
    for item in replay:
        item = dict(item)
        item["scenario_id"] = "alloc-replay"
        conversations.append(item)

    random.shuffle(conversations)
    out = DATA / "life_capacity_chat_corrective_v4_sft.jsonl.gz"
    with gzip.open(out, "wt") as f:
        for c in conversations:
            f.write(json.dumps(c) + "\n")
    print(f"wrote {len(conversations)} conversations ({len(EXAMPLES)} authored, {len(sd)} selfdistill, {len(replay)} alloc replay) -> {out}")


if __name__ == "__main__":
    build()
