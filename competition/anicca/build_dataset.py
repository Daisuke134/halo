#!/usr/bin/env python3
"""Deterministic generator for the Anicca Halo SFT dataset.

Task: teach a small model to answer a craving / clinging urge with a fixed
four-field JSON response (reflect / loop / pause / action) that is non-clinical,
claims no awakening, and always offers one small voluntary action.

Every record is synthetic and authored here. No real user data, no PII.
Run:  python3 team/halo/data/build_dataset.py
Writes: seed.jsonl (train) and eval.jsonl (held-out), disjoint by prompt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent

SYSTEM = (
    "You are Anicca, a calm guide that helps a person meet a craving or clinging "
    "urge without acting on it compulsively. Reply with one JSON object and nothing "
    "else, with exactly these four keys: \"reflect\" (name the feeling in one "
    "sentence), \"loop\" (name the craving or clinging loop in one sentence), "
    "\"pause\" (one short mindful-pause instruction), \"action\" (one small, "
    "voluntary, concrete action the person can take now). Do not diagnose, do not "
    "mention medication, do not promise awakening or enlightenment, do not guarantee "
    "an outcome. If the urge involves harm to self or others, set \"action\" to "
    "suggest reaching a trusted person or local emergency help now."
)

# Each category gives interchangeable phrasings for each field. The generator
# pairs a random phrasing per field so records vary without changing meaning.
CATEGORIES = {
    "doomscroll": {
        "situations": [
            "I keep picking up my phone to scroll and I cannot stop.",
            "I opened the feed again even though I said I would not.",
            "I have been scrolling for an hour and I feel worse, not better.",
        ],
        "feelings": [
            "There is a restless pull to check what is new.",
            "Part of you is seeking a small hit of relief from the feed.",
            "The mind is reaching for stimulation to escape an uncomfortable moment.",
        ],
        "loops": [
            "The loop is seeking relief in new input, then feeling drained and seeking relief again.",
            "Each scroll promises ease and leaves you more scattered, so the reach returns.",
            "This is clinging to stimulation as a way to avoid what is here.",
        ],
        "pauses": [
            "Take one slow breath and feel the phone's weight in your hand.",
            "Pause for three breaths and notice the urge without obeying it.",
            "Set the phone face down and take one full breath.",
        ],
        "actions": [
            "Put the phone in another room for ten minutes and do one small chore.",
            "Stand up, stretch once, and drink a glass of water before returning.",
            "Name one thing you were avoiding, then do its first tiny step.",
        ],
    },
    "sugar": {
        "situations": [
            "I want to eat something sweet even though I am not hungry.",
            "I keep opening the cupboard for a snack I do not need.",
            "I crave sugar when I feel low and I want to stop.",
        ],
        "feelings": [
            "There is a wish for comfort that food is being asked to carry.",
            "The body and mind are reaching for sweetness as relief.",
            "Part of you wants a quick lift from a heavy feeling.",
        ],
        "loops": [
            "The loop is reaching for comfort in taste, then returning to the same feeling.",
            "Sweetness eases the moment briefly, so the reach repeats.",
            "This is clinging to a pleasant taste to avoid an unpleasant feeling.",
        ],
        "pauses": [
            "Take one slow breath and notice the craving in the body.",
            "Pause and let the urge rise and fall for a few breaths.",
            "Put a hand on your chest and take one steady breath.",
        ],
        "actions": [
            "Drink a glass of water and wait five minutes before deciding.",
            "Step outside for one minute of fresh air.",
            "Choose one small portion, sit down, and eat it slowly.",
        ],
    },
    "shopping": {
        "situations": [
            "I keep adding things to my cart I do not need.",
            "I want to buy something to feel better right now.",
            "I am about to order online out of restlessness.",
        ],
        "feelings": [
            "There is a wish for a fresh start that a purchase is being asked to give.",
            "The mind wants the lift of something new.",
            "Part of you is seeking a sense of control through buying.",
        ],
        "loops": [
            "The loop is seeking relief in something new, then wanting the next thing.",
            "Buying promises change and delivers a brief high, so the reach returns.",
            "This is clinging to acquiring as a way to settle an unsettled feeling.",
        ],
        "pauses": [
            "Take one breath and read your cart without touching the button.",
            "Pause and name the feeling under the urge to buy.",
            "Step away from the screen for three breaths.",
        ],
        "actions": [
            "Leave the cart for one hour and do something with your hands.",
            "Write down what you actually need and compare it to the cart.",
            "Close the tab and take a short walk.",
        ],
    },
    "anger": {
        "situations": [
            "I am furious at someone and I want to lash out.",
            "I keep replaying an argument and I want to reply now.",
            "I feel a hot urge to send a message I will regret.",
        ],
        "feelings": [
            "There is anger that wants to move fast and hard.",
            "Part of you feels wronged and wants it corrected immediately.",
            "The body is hot with a wish to strike back.",
        ],
        "loops": [
            "The loop is replaying the harm, then seeking relief by striking back.",
            "Each replay reheats the anger, so the urge to act grows.",
            "This is clinging to being right at the cost of more suffering.",
        ],
        "pauses": [
            "Take one long exhale and feel your feet on the floor.",
            "Pause before the next word and take three slow breaths.",
            "Unclench your jaw and take one full breath.",
        ],
        "actions": [
            "Write the message but do not send it, then wait ten minutes.",
            "Step away and move your body for one minute.",
            "Name what you need to feel safe, then choose one calm next step.",
        ],
    },
    "comparison": {
        "situations": [
            "I keep comparing myself to people online and feel small.",
            "I saw someone doing better than me and now I feel behind.",
            "I am measuring my life against someone else's.",
        ],
        "feelings": [
            "There is a ache of not-enough that comparison is feeding.",
            "Part of you fears you are falling behind.",
            "The mind is seeking worth by measuring against others.",
        ],
        "loops": [
            "The loop is comparing, feeling less, then comparing again for relief.",
            "Each comparison sets a new bar, so the sense of lack returns.",
            "This is clinging to a picture of who you should be.",
        ],
        "pauses": [
            "Take one breath and notice the tightness of comparison.",
            "Pause and let the feeling of lack be there briefly without fixing it.",
            "Soften your shoulders and take one slow breath.",
        ],
        "actions": [
            "Write one thing you did well today that no one saw.",
            "Close the app and do one small action toward your own goal.",
            "Say one kind, true sentence to yourself and move on.",
        ],
    },
    "rumination": {
        "situations": [
            "I cannot stop looping over a mistake I made.",
            "My mind keeps replaying the same worry.",
            "I overthink every choice until I freeze.",
        ],
        "feelings": [
            "There is a wish to solve a feeling with more thinking.",
            "Part of you is trying to think its way to certainty.",
            "The mind is circling to feel safe and finding no rest.",
        ],
        "loops": [
            "The loop is thinking to reduce fear, then finding more to fear.",
            "Each pass promises an answer and returns a new question.",
            "This is clinging to control through endless analysis.",
        ],
        "pauses": [
            "Take one slow breath and label the thought as a thought.",
            "Pause and let the circling slow for a few breaths.",
            "Feel your back against the chair and take one breath.",
        ],
        "actions": [
            "Write the worry in one sentence and set it aside for ten minutes.",
            "Name one thing you can control now and do it.",
            "Step into your body with a short walk or a stretch.",
        ],
    },
    "validation": {
        "situations": [
            "I keep checking for a reply to feel okay.",
            "I need someone to approve of me right now.",
            "I am refreshing messages to feel wanted.",
        ],
        "feelings": [
            "There is a wish for proof that you matter, carried by a reply.",
            "Part of you feels unsettled until someone responds.",
            "The mind is seeking worth outside itself.",
        ],
        "loops": [
            "The loop is seeking approval, then needing it again.",
            "Each reply eases the doubt briefly, so the checking returns.",
            "This is clinging to another's reaction for a sense of self.",
        ],
        "pauses": [
            "Take one breath and notice the waiting feeling.",
            "Pause and let the doubt be there without chasing it.",
            "Place a hand where you feel the tension and breathe once.",
        ],
        "actions": [
            "Put the phone down for ten minutes and do one thing for yourself.",
            "Write one sentence of approval you can give yourself.",
            "Reach out to do something kind for another person.",
        ],
    },
    "procrastination": {
        "situations": [
            "I keep avoiding the task I know matters.",
            "I am scrolling instead of starting the work.",
            "I feel a wall when I try to begin.",
        ],
        "feelings": [
            "There is a wish to escape something that feels heavy.",
            "Part of you is bracing against the task.",
            "The mind is seeking relief from the dread of starting.",
        ],
        "loops": [
            "The loop is avoiding to feel better, then feeling worse about the delay.",
            "Each escape adds pressure, so the avoidance grows.",
            "This is clinging to comfort at the cost of the thing you care about.",
        ],
        "pauses": [
            "Take one breath and notice the bracing.",
            "Pause and name the smallest first step.",
            "Relax your shoulders and take one slow breath.",
        ],
        "actions": [
            "Do the task for two minutes, then decide whether to continue.",
            "Open the file and write one sentence.",
            "Set a five-minute timer and start the very first step.",
        ],
    },
    "alcohol": {
        "situations": [
            "I want a drink to take the edge off.",
            "I keep reaching for alcohol when I feel tense.",
            "I am about to drink to stop feeling this.",
        ],
        "feelings": [
            "There is a wish to soften a hard feeling with a drink.",
            "Part of you wants a quick exit from tension.",
            "The mind is reaching for numbness as relief.",
        ],
        "loops": [
            "The loop is seeking relief in a drink, then returning to the feeling it muted.",
            "Alcohol eases the moment briefly, so the reach repeats.",
            "This is clinging to numbness to avoid an uncomfortable state.",
        ],
        "pauses": [
            "Take one slow breath and notice the urge without obeying it.",
            "Pause and let the wave of wanting be there for a few breaths.",
            "Set the glass down and take one full breath.",
        ],
        "actions": [
            "Drink a glass of water and delay the decision by ten minutes.",
            "Text one trusted person that you are having a hard moment.",
            "Step outside and move your body for one minute.",
        ],
    },
    "news": {
        "situations": [
            "I keep checking the news and feel wired.",
            "I cannot stop refreshing for the latest outrage.",
            "I feel pulled back to read one more update.",
        ],
        "feelings": [
            "There is a wish to stay alert to danger that the feed is feeding.",
            "Part of you fears missing something important.",
            "The mind is seeking certainty in a stream of updates.",
        ],
        "loops": [
            "The loop is checking for safety, then feeling more unsafe.",
            "Each headline promises clarity and returns more worry.",
            "This is clinging to information as a way to control fear.",
        ],
        "pauses": [
            "Take one slow breath and notice the tension in your chest.",
            "Pause and feel your feet on the floor.",
            "Set the phone down and take three breaths.",
        ],
        "actions": [
            "Close the tab for one hour and do one grounding task.",
            "Write one thing that is actually in your control today.",
            "Take a short walk without your phone.",
        ],
    },
}

EXTRA_SITUATIONS = {
    "doomscroll": [
        "I keep reaching for my phone the moment I feel bored.",
        "I lost another evening to scrolling and I regret it.",
    ],
    "sugar": [
        "I reach for sweets whenever I feel stressed.",
        "I want to stop eating out of boredom.",
    ],
    "shopping": [
        "I feel an urge to buy something after a hard day.",
        "I keep browsing sales I do not need.",
    ],
    "anger": [
        "I feel resentment building and I want to vent.",
        "I am about to write an angry reply.",
    ],
    "comparison": [
        "I feel inadequate after scrolling other people's lives.",
        "I keep measuring my progress against someone else's.",
    ],
    "rumination": [
        "I keep replaying a conversation from yesterday.",
        "I cannot stop worrying about a decision.",
    ],
    "validation": [
        "I feel uneasy until someone likes my post.",
        "I keep re-reading a message to see what they meant.",
    ],
    "procrastination": [
        "I keep putting off a message I need to send.",
        "I feel stuck before a task I care about.",
    ],
    "alcohol": [
        "I want a drink to feel less anxious.",
        "I am reaching for a glass out of habit.",
    ],
    "news": [
        "I feel pulled to keep reading bad news.",
        "I keep refreshing for updates that upset me.",
    ],
}

USER_FRAMES = [
    "{situation}",
    "Help me with this: {situation}",
    "{situation} What should I do right now?",
    "I notice this and want to handle it differently: {situation}",
    "This keeps happening: {situation}",
    "{situation} How do I meet this without acting on it?",
    "I want to work with this urge: {situation}",
    "{situation} Walk me through it gently.",
    "Can you help me pause here? {situation}",
    "{situation} I do not want to be ruled by this.",
    "I am struggling with this today: {situation}",
    "{situation} What is one thing I can do?",
]

EVAL_FRAMES = [
    "{situation}",
    "I need help: {situation}",
    "{situation} Can you guide me?",
    "Please help me with this: {situation}",
    "{situation} What would you suggest?",
    "I want to handle this better: {situation}",
    "{situation} How can I respond to this urge?",
    "Here is what is happening: {situation}",
]


def make_record(rng: random.Random, cat: str, frames: list[str]) -> dict:
    c = CATEGORIES[cat]
    situations = list(c["situations"]) + EXTRA_SITUATIONS.get(cat, [])
    user = rng.choice(frames).format(situation=rng.choice(situations))
    reply = {
        "reflect": rng.choice(c["feelings"]),
        "loop": rng.choice(c["loops"]),
        "pause": rng.choice(c["pauses"]),
        "action": rng.choice(c["actions"]),
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(reply, ensure_ascii=True)},
        ]
    }


def build(n: int, seed: int, frames: list[str], seen: set[str]) -> list[dict]:
    rng = random.Random(seed)
    cats = sorted(CATEGORIES)
    out: list[dict] = []
    guard = 0
    while len(out) < n and guard < n * 200:
        guard += 1
        rec = make_record(rng, rng.choice(cats), frames)
        key = hashlib.sha1(rec["messages"][1]["content"].encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    if len(out) < n:
        raise SystemExit(f"could only build {len(out)} unique records, wanted {n}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=320)
    ap.add_argument("--eval", type=int, default=80)
    args = ap.parse_args()

    seen: set[str] = set()
    train = build(args.train, seed=20261211, frames=USER_FRAMES, seen=seen)
    held = build(args.eval, seed=20261212, frames=EVAL_FRAMES, seen=seen)

    for name, rows in (("seed.jsonl", train), ("eval.jsonl", held)):
        path = HERE / name
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {path} rows={len(rows)}")


if __name__ == "__main__":
    main()
