#!/usr/bin/env python3
"""Generate word cloud of VERBS from all dataset prompts."""

import json
import re
from collections import Counter
from pathlib import Path

from wordcloud import WordCloud
import matplotlib.pyplot as plt

# --- Data sources ---
BRIDGEV2_META = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/hf_upload_videocof_pairs/metadata.jsonl")
SSV2_META = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/hf_upload_videocof_pairs/ssv2/metadata.jsonl")
ROBOTWIN_DIR = Path("/mnt/dataset/yumi/wzk/robot_MT/robotwin_data/rgb_raft_dataset_copy")

OUTPUT_PATH = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/figures/action_wordcloud.pdf")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# --- Collect all prompts ---
prompts = []

# BridgeV2
print("Loading BridgeV2 prompts...")
with open(BRIDGEV2_META) as f:
    for line in f:
        row = json.loads(line)
        p = row.get("prompt", "")
        if p:
            prompts.append(p)

# SSV2
print("Loading SSV2 prompts...")
with open(SSV2_META) as f:
    for line in f:
        row = json.loads(line)
        p = row.get("prompt", "")
        if p:
            prompts.append(p)

# RobotWin: use caption from meta.json
print("Loading RobotWin prompts...")
for meta_file in ROBOTWIN_DIR.glob("*/meta.json"):
    try:
        with open(meta_file) as f:
            meta = json.load(f)
        caption = meta.get("caption", "")
        task = meta.get("task", "")
        if caption:
            prompts.append(caption)
        if task:
            prompts.append(task.replace("_", " "))
    except (json.JSONDecodeError, KeyError):
        continue

print(f"Total prompts: {len(prompts)}")

# --- Extract verbs using simple POS-like heuristic ---
# Common verbs in robotic manipulation / SSV2 action descriptions
VERB_SET = {
    "pick", "place", "move", "push", "pull", "grasp", "grip", "grab",
    "lift", "drop", "put", "hold", "release", "turn", "rotate", "flip",
    "slide", "roll", "throw", "catch", "pour", "open", "close", "press",
    "squeeze", "fold", "unfold", "stack", "unstack", "insert", "remove",
    "attach", "detach", "screw", "unscrew", "plug", "unplug", "swing",
    "shake", "stir", "spread", "wipe", "cut", "tear", "peel", "wrap",
    "unwrap", "fill", "empty", "dump", "stuff", "approach", "descend",
    "ascend", "hover", "reach", "retract", "adjust", "align", "tilt",
    "tap", "click", "hit", "beat", "knock", "handover", "transfer",
    "carry", "transport", "drag", "spin", "twist", "bend", "stretch",
    "compress", "expand", "lower", "raise", "fall", "settle",
    "secure", "follow", "attempt",
    # gerunds
    "picking", "placing", "moving", "pushing", "pulling", "grasping",
    "lifting", "dropping", "putting", "holding", "releasing", "turning",
    "rotating", "flipping", "sliding", "rolling", "throwing", "pouring",
    "opening", "closing", "pressing", "squeezing", "folding", "stacking",
    "inserting", "removing", "attaching", "screwing", "plugging",
    "shaking", "stirring", "spreading", "wiping", "cutting", "tearing",
    "peeling", "wrapping", "filling", "emptying", "dumping", "stuffing",
    "approaching", "descending", "hovering", "reaching", "adjusting",
    "tilting", "tapping", "clicking", "hitting", "beating", "knocking",
    "transferring", "carrying", "dragging", "spinning", "twisting",
    "bending", "stretching", "lowering", "raising", "taking", "letting",
    "falling", "grabbing", "settling", "securing", "following",
    "attempting",
    # -s / -es forms
    "picks", "places", "moves", "pushes", "pulls", "grasps", "grips",
    "lifts", "drops", "puts", "holds", "releases", "turns", "rotates",
    "flips", "slides", "rolls", "throws", "pours", "opens", "closes",
    "presses", "squeezes", "folds", "stacks", "inserts", "removes",
    "shakes", "stirs", "spreads", "wipes", "cuts", "tears", "peels",
    "wraps", "fills", "empties", "dumps", "stuffs", "approaches",
    "descends", "hovers", "reaches", "adjusts", "tilts", "taps",
    "clicks", "hits", "beats", "knocks", "transfers", "carries",
    "drags", "spins", "twists", "bends", "stretches", "lowers",
    "raises", "falls", "settles", "secures", "follows", "attempts",
    "takes",
    # -ed forms
    "released", "moved", "placed", "held", "secured", "followed",
}

# Map gerund/inflected -> canonical base verb
GERUND_MAP = {
    "picking": "pick", "placing": "place", "moving": "move",
    "pushing": "push", "pulling": "pull", "grasping": "grasp",
    "lifting": "lift", "dropping": "drop", "putting": "put",
    "holding": "hold", "releasing": "release", "turning": "turn",
    "rotating": "rotate", "flipping": "flip", "sliding": "slide",
    "rolling": "roll", "throwing": "throw", "pouring": "pour",
    "opening": "open", "closing": "close", "pressing": "press",
    "squeezing": "squeeze", "folding": "fold", "stacking": "stack",
    "inserting": "insert", "removing": "remove", "attaching": "attach",
    "screwing": "screw", "plugging": "plug", "shaking": "shake",
    "stirring": "stir", "spreading": "spread", "wiping": "wipe",
    "cutting": "cut", "tearing": "tear", "peeling": "peel",
    "wrapping": "wrap", "filling": "fill", "emptying": "empty",
    "dumping": "dump", "stuffing": "stuff", "approaching": "approach",
    "descending": "descend", "hovering": "hover", "reaching": "reach",
    "adjusting": "adjust", "tilting": "tilt", "tapping": "tap",
    "clicking": "click", "hitting": "hit", "beating": "beat",
    "knocking": "knock", "transferring": "transfer", "carrying": "carry",
    "dragging": "drag", "spinning": "spin", "twisting": "twist",
    "bending": "bend", "stretching": "stretch", "lowering": "lower",
    "raising": "raise", "taking": "take", "letting": "let",
    "falling": "fall", "grabbing": "grab", "settling": "settle",
    "securing": "secure", "following": "follow", "attempting": "attempt",
    # -s forms
    "picks": "pick", "places": "place", "moves": "move",
    "pushes": "push", "pulls": "pull", "grasps": "grasp", "grips": "grip",
    "lifts": "lift", "drops": "drop", "holds": "hold", "releases": "release",
    "turns": "turn", "rotates": "rotate", "flips": "flip", "slides": "slide",
    "rolls": "roll", "throws": "throw", "pours": "pour", "opens": "open",
    "closes": "close", "presses": "press", "squeezes": "squeeze",
    "folds": "fold", "stacks": "stack", "inserts": "insert", "removes": "remove",
    "shakes": "shake", "stirs": "stir", "spreads": "spread", "wipes": "wipe",
    "cuts": "cut", "tears": "tear", "peels": "peel", "wraps": "wrap",
    "fills": "fill", "empties": "empty", "dumps": "dump", "stuffs": "stuff",
    "approaches": "approach", "descends": "descend", "hovers": "hover",
    "reaches": "reach", "adjusts": "adjust", "tilts": "tilt", "taps": "tap",
    "clicks": "click", "hits": "hit", "beats": "beat", "knocks": "knock",
    "transfers": "transfer", "carries": "carry", "drags": "drag",
    "spins": "spin", "twists": "twist", "bends": "bend", "stretches": "stretch",
    "lowers": "lower", "raises": "raise", "falls": "fall", "settles": "settle",
    "secures": "secure", "follows": "follow", "attempts": "attempt",
    "takes": "take",
    # -ed forms
    "released": "release", "moved": "move", "placed": "place",
    "held": "hold", "secured": "secure", "followed": "follow",
}

def to_base_verb(word):
    w = word.lower()
    if w in GERUND_MAP:
        return GERUND_MAP[w]
    return w

# Count verbs
verb_counter = Counter()
word_pattern = re.compile(r"[a-z]+")

for prompt in prompts:
    words = word_pattern.findall(prompt.lower())
    for word in words:
        if word in VERB_SET:
            base = to_base_verb(word)
            verb_counter[base] += 1

# Remove non-action verbs
for w in ["is", "are", "be", "has", "have", "do", "not", "the", "and", "for", "let"]:
    verb_counter.pop(w, None)

print(f"Unique verbs: {len(verb_counter)}")
print(f"Top 30: {verb_counter.most_common(30)}")

# --- Generate word cloud (square, dense) ---
wc = WordCloud(
    width=1000,
    height=1000,
    background_color="white",
    colormap="tab10",
    max_words=200,
    prefer_horizontal=0.6,
    min_font_size=4,
    max_font_size=150,
    relative_scaling=0.2,
    margin=0,
    collocations=False,
    mode="RGB",
).generate_from_frequencies(verb_counter)

fig, ax = plt.subplots(1, 1, figsize=(8, 8))
ax.imshow(wc, interpolation="bilinear")
ax.axis("off")
plt.tight_layout(pad=0)
plt.savefig(str(OUTPUT_PATH), dpi=300, bbox_inches="tight")
plt.savefig(str(OUTPUT_PATH).replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
plt.savefig(str(OUTPUT_PATH).replace(".pdf", ".svg"), dpi=300, bbox_inches="tight")
print(f"Saved to {OUTPUT_PATH}")
plt.close()
