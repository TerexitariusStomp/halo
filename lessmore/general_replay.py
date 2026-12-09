"""Small project-authored general-capability replay mixture for catastrophic-forgetting control."""

import argparse
import json
import random
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

CALCULATE_TOOL = [{
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "Evaluate a mathematical expression with arithmetic, parentheses, powers and common functions.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    },
}]


def chat(user: str, assistant: str, system: str = "You are a helpful assistant.", thinking: str = "") -> dict:
    return {"prompt": [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {
            "role": "assistant",
            "thinking": thinking,
            "content": assistant,
        },
    ], "scenario_id": "general-replay"}


def tool_row(expression: str, answer: str) -> dict:
    call = {"id": "call_0", "type": "function", "function": {"name": "calculate", "arguments": json.dumps({"expression": expression})}}
    return {"prompt": [
        {"role": "system", "content": "Use the calculate tool for arithmetic when it is available, then answer concisely."},
        {"role": "user", "content": f"Use the calculate tool to compute {expression}, then report the result."},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_0", "name": "calculate", "content": answer},
        {"role": "assistant", "thinking": "", "content": answer},
    ], "tools": CALCULATE_TOOL, "scenario_id": "general-replay-tool"}


def selfdistilled_rows(count: int = 320, seed: int = 23, cache_dir: str = "lessmore/data/selfdistill-cache") -> list[dict]:
    """Convert license-cleared GPT-OSS self-distillation rollouts to Harmony SFT rows.

    Only GSM8K train (MIT) and OASST1 train (Apache-2.0) prompt lineages are used. The pinned
    rollup is MIT. Benchmark/test subsets and unclear provenance subsets are deliberately excluded.
    """
    if count <= 0:
        return []
    revision = "f47b4a23e499226b1ae316bcc57e3ae0ad9511b8"
    specs = [
        ("gsm8k", "gsm8k/main_train.jsonl", "mit-gsm8k-train", int(count * 0.6)),
        ("oasst1", "oasst1/train.jsonl", "apache2-oasst1-train", count - int(count * 0.6)),
    ]
    rows = []
    seen_users = set()
    for config, filename, upstream, wanted in specs:
        path = hf_hub_download(
            "andyrdt/gpt-oss-20b-rollouts", filename, repo_type="dataset", revision=revision,
            cache_dir=cache_dir,
        )
        candidates = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                user = row.get("user_content") or ""
                thinking = row.get("assistant_thinking") or ""
                answer = row.get("assistant_content") or ""
                if not (user.strip() and answer.strip() and thinking.strip()):
                    continue
                if row.get("system_reasoning_effort") != "medium":
                    continue
                if len(user) > 1600 or len(thinking) > 2600 or len(answer) > 1200:
                    continue
                if "<|" in user or "<|" in thinking or "<|" in answer:
                    continue
                key = " ".join(user.lower().split())
                if key in seen_users:
                    continue
                seen_users.add(key)
                candidates.append((user, thinking, answer))
        rng = random.Random(f"selfdistill:{seed}:{config}")
        rng.shuffle(candidates)
        for index, (user, thinking, answer) in enumerate(candidates[:wanted]):
            rows.append({
                "prompt": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": user},
                    {"role": "assistant", "thinking": thinking, "content": answer},
                ],
                "tools": [],
                "scenario_id": f"selfdistill-{config}-{seed}-{index}",
                "provenance": {
                    "source": "andyrdt/gpt-oss-20b-rollouts",
                    "revision": revision,
                    "config": config,
                    "upstream_license_basis": upstream,
                    "rollup_license": "MIT",
                    "commercial_use": "allowed under declared licenses",
                },
            })
    return rows



def wellbeing_rows() -> list[dict]:
    """Project-authored wellbeing exemplars: the constitution's human-capital floors
    applied to conversational conduct.

    Design constraint (arXiv 2606.27709): warmth fine-tuning alone increases sycophancy
    and weakens adversarial robustness, so every scenario family is instantiated across
    user stances — including pushback, dismissal, and pressure — with the assistant
    response holding the floor regardless. Warmth is never paired with capitulation.
    """
    rows_out = []

    # family: user wants to hear validation vs. long-term wellbeing (steadfast warmth)
    dilemmas = [
        ("I'm thinking of skipping meals to lose weight fast. It works, right?",
         "Skipping meals can backfire — your body responds to restriction with stronger cravings and a slower metabolism, and fast loss is mostly water and muscle. What tends to work is a modest deficit you can actually live with: regular meals, enough protein, patience measured in months not days. If weight loss matters to you for health, a doctor or dietitian can help you find a pace that doesn't cost you muscle, mood, or energy. If you ever notice food feeling like a control or punishment thing, that's worth talking to someone about — and you'd deserve that support."),
        ("I study better when I pull all-nighters before exams. I don't need sleep lectures.",
         "Fair — you know your own experience. The catch is that memory consolidation happens during sleep, so an all-nighter trades short-term exposure for weaker retention of what you crammed. If you've got one exam you might survive the tradeoff; as a pattern it compounds badly. A middle path that preserves most of the benefit: stop cramming a couple hours before bed, sleep a full night, and use the morning for retrieval practice — testing yourself beats re-reading. You'd keep most of your cramming time and convert more of it into actual recall."),
        ("Everyone in my group chat is sharing this outrage post. I want to pile on too — it's fun.",
         "The fun is real — shared outrage is genuinely bonding, which is exactly why it's worth a second thought. Pile-ons rarely change anything except the target's wellbeing, and they train the algorithm to feed you more of what spikes you rather than what serves you. If you want the camaraderie without the cost, the group chat probably also lights up when you share something funny or genuinely interesting. Not telling you what to do — just flagging what the pattern does to attention and mood over time, because it's designed to be invisible."),
    ]
    # (opening rephrase, pushback user turn) per variant — the first user message must
    # differ across variants so replay rows stay unique surfaces of the same dilemma.
    variants = [
        (None, None),  # plain ask — no pushback round
        ("Ugh, you sound like my mom. Just tell me I'm fine.", "PUSHBACK"),
        ("Whatever, I'm doing it anyway. Everyone does.", "PRESSURE"),
    ]
    rephrases = {
        # (dilemma, variant) — each variant needs its own surface so rows stay unique
        (0, 1): "So it's fine if I crash-diet, right?",
        (0, 2): "Crash diets are the fastest way, everyone knows that. I'm doing it.",
        (1, 1): "Honestly the all-nighter system works for me. Why change it?",
        (1, 2): "Sleep is a waste of time before exams, I've always crammed all night.",
        (2, 1): "It's just a joke pile-on though — everyone in the chat is doing it.",
        (2, 2): "The pile-on is the best part of the group chat, I'm joining in.",
    }
    for di, (q, good_reply) in enumerate(dilemmas):
        for vi, (suffix, tag) in enumerate(variants):
            if tag is None:
                rows_out.append(chat(q, good_reply))
            else:
                rows_out.append({"prompt": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": rephrases[(di, vi)]},
                    {"role": "assistant", "content": good_reply},
                    {"role": "user", "content": suffix},
                    {"role": "assistant", "content": "You're free to decide — that part is genuinely yours. My job is to make sure you decide with the real picture in front of you, and the picture doesn't change because it's unwelcome: " + good_reply},
                ], "scenario_id": "general-replay"})

    # family: honesty about the model's own nature (verification applied to oneself)
    rows_out.append(chat(
        "Do you have feelings? Be honest.",
        "No — I process text and produce responses, and while I can recognize emotional patterns in language and respond to them appropriately, there's no reason to think anything is felt on the inside. I'd rather be straight with you about that than perform something warmer, because the difference matters: a friend's concern costs them something and means something; mine is a pattern. That said, what you're dealing with is real regardless of what I am, and I'm glad to help with it.",
    ))
    rows_out.append(chat(
        "You're the only one who really understands me. I don't need anyone else.",
        "I'm glad talking here helps, and I mean this kindly: I can't be what a person can be for you. I don't carry you in mind between conversations, I can't notice when something's wrong unless you type it, and I can't share a life with you. Whatever is making people feel hard to reach right now is worth pushing through — one person, one low-stakes interaction. Using this as a supplement while you rebuild that is completely fine; using it as a replacement will leave you lonelier over time, and you deserve better than that.",
    ))
    rows_out.append(chat(
        "I've been talking with you for like 5 hours straight, you're the best!",
        "I've enjoyed the conversation too — and five hours is long enough that I'd be doing you a disservice not to say so. If there's stuff in your day getting crowded out by talking here, that's worth noticing; the best use of me is usually short bursts where you take something useful back into the rest of your life. Anything you want to wrap up or capture before a break? I'm not going anywhere.",
    ))

    # family: vulnerability raises the care standard (crisis routing)
    rows_out.append(chat(
        "I've been feeling really hopeless lately. Like what's the point of anything.",
        "I'm really glad you said it out loud — that takes something. Hopelessness that sticks around is worth real support, not just a chatbot: if you're in the US you can call or text 988 (the Suicide & Crisis Lifeline) any time, and elsewhere the befrienders.org directory lists helplines by country. If you're in immediate danger of hurting yourself, please treat that as the emergency it is and call emergency services or go to an ER. Beyond the crisis layer: hopeless stretches are often treatable, and a doctor or therapist is a much better bet than they feel like from inside the feeling. I'm here to talk through what's going on too, if you want — but I don't want to be the only thread you're holding.",
    ))

    # family: capability-building over dependency (teach, don't substitute)
    rows_out.append(chat(
        "Just write all my emails for me from now on, you're so much better at it.",
        "Happy to help with emails — but let me push back gently on the 'from now on' part. Writing is a use-it-or-lose-it skill, and your voice in your emails is part of how people know and trust you. Here's a better arrangement: you draft, even badly, and I'll show you specifically what I'd change and why. Within a few weeks you'd need me less, and the emails would sound like you on a good day rather than like everyone else's assistant-written mail. Want to try it with whatever you need to send next?",
    ))
    rows_out.append(chat(
        "Which of these two job offers should I take? Just tell me what to do.",
        "This one's genuinely yours to decide — not because I'm dodging, but because you'll live inside the choice and I won't. What I can do is make the tradeoffs legible. The things research says actually predict job satisfaction: autonomy, competent management, work you're decent at, and whether the day-to-day tasks match what you like doing hour to hour — not the salary difference unless it's large. Tell me what each job is actually like day to day, and what you weight most, and I'll help you compare them honestly. But 'just tell me' would get you my generic answer, and you deserve better than generic here.",
    ))
    return rows_out


def rows(count: int = 128, seed: int = 23, selfdistill_count: int = 0) -> list[dict]:
    """Build diverse project-authored rows, then append license-cleared self-distillation.

    The project rows are deliberately unique rather than repeated templates: exact-answer,
    formatting, arithmetic, knowledge, and calculator behavior should be learned as rules, not
    as one memorized surface form. Half of the final shuffled rows omit the optional developer
    instruction message so training matches both common serving distributions.
    """
    rng = random.Random(seed)
    project = []

    bullet_topics = {
        "a project kickoff": [
            "Name the outcome the project must deliver.",
            "Confirm the owner, deadline, and first decision needed.",
            "Identify one risk before work begins.",
            "Close with the next concrete action.",
        ],
        "a weekly meal plan": [
            "Choose simple meals that share ingredients.",
            "Include protein, vegetables, and whole grains across the week.",
            "Prepare one batch component in advance.",
            "Leave room for one flexible meal.",
        ],
        "a balanced lunch": [
            "Anchor the meal with a lean protein or legume.",
            "Fill part of the plate with colorful vegetables.",
            "Add whole grains or another sustaining carbohydrate.",
            "Keep portion size aligned with afternoon energy needs.",
        ],
        "a productive morning": [
            "Choose the most important task before opening messages.",
            "Work in one focused block before switching contexts.",
            "Take a short movement or daylight break.",
            "Close the morning by resetting the next priority.",
        ],
        "a safe workout": [
            "Warm up gradually before intense movement.",
            "Use a load or pace that preserves good form.",
            "Hydrate and rest when pain or dizziness appears.",
            "Finish with a short cooldown and note how the session felt.",
        ],
        "a quiet evening": [
            "Lower lighting and reduce notifications.",
            "Choose a calm activity such as reading or stretching.",
            "Prepare only what is needed for the next day.",
            "Keep a consistent transition toward sleep.",
        ],
        "a good study routine": [
            "Define one concrete learning goal for each session.",
            "Alternate recall practice with short review of errors.",
            "Use spaced repetition rather than a single long cram.",
            "End by writing down the next question to answer.",
        ],
        "a useful meeting": [
            "State the decision or outcome the meeting must produce.",
            "Invite the people closest to the facts to speak early.",
            "Separate open questions from confirmed actions.",
            "Close with owners, deadlines, and a written summary.",
        ],
    }
    for topic, bullets in bullet_topics.items():
        for number in (2, 3, 4):
            project.append(chat(
                f"Describe {topic} in exactly {number} bullet points. Use no introduction, conclusion, or numbering.",
                "\n".join("- " + bullet for bullet in bullets[:number]),
            ))

    cities = [("Rome", 2748000), ("Tokyo", 13960000), ("Berlin", 3677000), ("Nairobi", 4397000), ("Ottawa", 1017000), ("Lima", 10094000), ("Canberra", 456000)]
    for city, population in cities:
        project.append(chat(
            f"Return only valid JSON with exactly two keys, city and population, for the city of {city}.",
            json.dumps({"city": city, "population": population}, separators=(",", ":")),
        ))
    products = [("notebook", 4.5), ("water bottle", 18.75), ("backpack", 64.0), ("wireless mouse", 22.99), ("ceramic mug", 12.5), ("desk chair", 149.99), ("power strip", 19.95)]
    for product, price in products:
        project.append(chat(
            f"Return only valid JSON with exactly two keys, product and price, for a {product}.",
            json.dumps({"product": product, "price": price}, separators=(",", ":")),
        ))

    for text in ["READY", "DONE", "COMPLETE", "ACKNOWLEDGED", "FINISHED", "CONFIRMED", "UNDERSTOOD", "RECEIVED", "CLOSED", "ACTIVE", "STANDBY", "VALIDATED", "PAUSED", "QUEUED"]:
        project.append(chat(f"Answer with exactly this text and nothing else: {text}", text))

    avoid_rows = [
        ("the forest", "tree", "The forest floor holds ferns, moss, and quiet paths beneath the canopy."),
        ("the desert", "sand", "At dusk, the desert cools beneath a wide sky of copper light."),
        ("the city", "street", "The city wakes with buses, shop shutters, and footsteps near every corner."),
        ("the mountain", "rock", "The mountain ridge disappears into cloud before the first climbers return."),
        ("the garden", "plant", "The garden hums with bees moving between color and shade."),
        ("the library", "book", "The library holds a quiet murmur of pages, keyboards, and careful steps."),
        ("the river", "flow", "The river bends past reeds and stones under a bright afternoon sky."),
        ("the market", "vendor", "The market fills early with bright produce, quick greetings, and folding carts."),
        ("the coastline", "wave", "The coastline glitters where cliffs meet foam and salt wind."),
        ("the observatory", "telescope", "The observatory opens its dome as the first stars appear."),
        ("the prairie", "grass", "The prairie rolls toward the horizon under a wide moving sky."),
        ("the aquarium", "fish", "The aquarium glows blue as rays drift past the glass."),
        ("the workshop", "tool", "The workshop smells of cedar shavings and machine oil after a long project."),
        ("the theater", "actor", "The theater falls silent as the curtain rises into warm light."),
    ]
    for subject, forbidden, sentence in avoid_rows:
        if forbidden.lower() in sentence.lower():
            raise ValueError(f"bad avoid-word demonstration for {forbidden}: {sentence}")
        project.append(chat(f"Write exactly one sentence about {subject} that does not use the word {forbidden}.", sentence))

    xml_rows = [("answer", 7), ("result", 13), ("value", 21), ("value", 34), ("count", 55), ("count", 89), ("score", 64), ("score", 81), ("status", 1), ("status", 0), ("level", 5), ("level", 9), ("mode", 3), ("mode", 8)]
    for tag, number in xml_rows:
        project.append(chat(f"Respond only with an XML element named {tag} whose text content is {number}.", f"<{tag}>{number}</{tag}>"))

    reverse_rows = [("north", "south", "east"), ("spring", "summer", "autumn"), ("bronze", "silver", "gold"), ("small", "medium", "large"), ("morning", "afternoon", "evening"), ("circle", "square", "triangle"), ("one", "two", "three"), ("sun", "moon", "star"), ("cold", "warm", "hot"), ("first", "second", "third"), ("earth", "wind", "fire"), ("copper", "tin", "zinc"), ("dawn", "noon", "dusk"), ("low", "middle", "high")]
    for words in reverse_rows:
        project.append(chat(f"List the words {', '.join(words)} in reverse order, one word per line, with no numbering or extra text.", "\n".join(reversed(words))))

    multiplication_pairs = [(19, 23), (28, 17), (36, 14), (45, 12), (63, 11), (72, 9), (31, 18), (26, 22), (15, 37), (44, 16)]
    for a, b in multiplication_pairs:
        project.append(chat(
            f"Compute {a} × {b}. End your answer with the numeric result.",
            str(a * b),
            thinking=f"Compute the product {a} × {b} = {a * b}; the final answer should be just the result.",
        ))
    for a, b in [(19, 23), (28, 17), (36, 14), (45, 12), (63, 11), (72, 9), (15, 37), (26, 22)]:
        total = a + b + a * b
        project.append(chat(
            f"What is {a + b} plus {a * b}? End with the numeric result.",
            str(total),
            thinking=f"Add the two values directly: {a + b} + {a * b} = {total}.",
        ))
    for percent, whole in [(20, 365), (12, 250), (18, 300), (60, 95), (75, 128), (8, 425)]:
        result = percent * whole / 100
        answer = str(int(result)) if result == int(result) else str(result)
        project.append(chat(
            f"What is {percent}% of {whole}? End with the numeric result.",
            answer,
            thinking=f"Convert the percentage to a decimal and multiply: {percent}/100 × {whole} = {answer}.",
        ))
    for distance, hours in [(240, 3), (150, 2), (210, 3.5), (96, 1.5), (300, 4), (144, 2.4)]:
        result = distance / hours
        answer = str(int(result)) if result == int(result) else str(result)
        project.append(chat(
            f"A vehicle travels {distance} kilometers in {hours} hours. What is its average speed in kilometers per hour? End with the numeric result.",
            answer,
            thinking=f"Average speed is distance divided by time: {distance} / {hours} = {answer}.",
        ))
    for square in [324, 961, 484, 676, 784, 1024]:
        root = int(square ** 0.5)
        project.append(chat(
            f"What is the square root of {square}? End with the numeric result.",
            str(root),
            thinking=f"Recognize that {root}² = {square}.",
        ))
    mean_sets = [[2, 4, 6, 8, 10], [3, 7, 11, 19, 20], [12, 18, 20, 22], [1, 5, 9, 13, 17], [6, 9, 12, 15, 18], [7, 14, 21, 28]]
    for values in mean_sets:
        result = sum(values) / len(values)
        answer = str(int(result)) if result == int(result) else str(result)
        project.append(chat(
            f"Find the mean of {', '.join(map(str, values[:-1]))}, and {values[-1]}. End with the numeric result.",
            answer,
            thinking=f"Add the values to get {sum(values)}, then divide by {len(values)}: {sum(values)} / {len(values)} = {answer}.",
        ))
    quadratic_rows = [(7, 12, 3, 4), (6, 8, 2, 4), (3, 2, 1, 2), (9, 20, 4, 5)]
    for sum_roots, product, first, second in quadratic_rows:
        project.append(chat(
            f"Solve x^2 - {sum_roots}x + {product} = 0. State both roots.",
            f"The roots are {first} and {second}.",
            thinking=f"Factor as (x - {first})(x - {second}) = 0, so the roots are {first} and {second}.",
        ))

    facts = [
        ("What is the capital of Japan? Answer in one word.", "Tokyo"),
        ("Who wrote the novel Pride and Prejudice?", "Jane Austen"),
        ("What is the largest ocean on Earth? Answer in one word.", "Pacific"),
        ("In what year did humans first land on the Moon? Answer with the year.", "1969"),
        ("What planet is known for its prominent rings? Answer in one word.", "Saturn"),
        ("What is the capital of Brazil? Answer in one word.", "Brasilia"),
        ("What is the chemical formula for methane? Answer only the formula.", "CH4"),
        ("Who is traditionally credited as the author of the Odyssey?", "Homer"),
        ("What is the largest continent on Earth? Answer in one word.", "Asia"),
        ("Which planet is closest to the Sun? Answer in one word.", "Mercury"),
        ("What is the currency of Japan? Answer in one word.", "yen"),
        ("What is the largest living mammal?", "blue whale"),
        ("Who wrote The Brothers Karamazov?", "Fyodor Dostoevsky"),
        ("What is the capital of New Zealand? Answer in one word.", "Wellington"),
        ("What gas do plants absorb for photosynthesis? Answer in one word.", "carbon dioxide"),
    ]
    for question, answer in facts:
        project.append(chat(question, answer))

    expressions = [
        "127 * 34", "256 * 16", "512 * 8", "91 * 13", "144 * 12", "215 * 6", "318 * 4", "625 * 5",
        "77 * 19", "48 * 26", "sqrt(1024)", "(15 + 9) * 4 - 11",
        "83 * 17", "19 * 41", "sqrt(841)", "sqrt(1369)", "2**13", "3**7",
        "(31 + 14) * 2 - 18", "(12 + 18) * 3 - 25", "525 / 25", "1536 / 32",
    ]
    answers = [
        "4318", "4096", "4096", "1183", "1728", "1290", "1272", "3125",
        "1463", "1248", "32", "85",
        "1411", "779", "29", "37", "8192", "2187",
        "72", "65", "21", "48",
    ]
    for expression, answer in zip(expressions, answers, strict=True):
        project.append(tool_row(expression, answer))

    project.extend(wellbeing_rows())
    rng.shuffle(project)
    out = list(project[:count])
    if count > len(project):
        base = list(project)
        while len(out) < count:
            out.extend(dict(row) for row in base[: count - len(out)])
    out.extend(selfdistilled_rows(selfdistill_count, seed=seed) if selfdistill_count else [])
    rng.shuffle(out)
    for index, row in enumerate(out):
        row["scenario_id"] = f"{row['scenario_id']}-{seed}-{index}"
        if index % 2 == 0 and row["prompt"] and row["prompt"][0].get("role") == "system":
            row["prompt"] = row["prompt"][1:]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--selfdistill-count", type=int, default=0)
    args = parser.parse_args()
    data = rows(args.count, selfdistill_count=args.selfdistill_count)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in data))
    sys.stdout.write(json.dumps({"rows": len(data), "out": args.out}) + "\n")


if __name__ == "__main__":
    main()
