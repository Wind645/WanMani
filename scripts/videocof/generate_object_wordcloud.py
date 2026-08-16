#!/usr/bin/env python3
"""Generate word cloud of OBJECTS from all dataset prompts."""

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

OUTPUT_PATH = Path("/mnt/dataset/yumi/wzk/robot_MT/VideoCoF/figures/object_wordcloud.pdf")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# --- Object noun set ---
OBJECT_SET = {
    # kitchen / food
    "spoon", "fork", "knife", "cup", "mug", "bowl", "plate", "tray", "pan",
    "pot", "skillet", "basket", "jar", "bottle", "can", "glass", "lid",
    "bread", "banana", "corn", "carrot", "tomato", "cucumber", "potato",
    "sushi", "peanut",
    # stationery
    "pen", "pencil", "marker", "eraser", "crayon", "paper", "book",
    "card", "clip", "stapler", "tape", "sellotape",
    # household
    "box", "bag", "bin", "drawer", "container", "bucket", "rack",
    "towel", "cloth", "pillow", "shoe", "hat", "key", "coin",
    "ball", "dice", "remote", "phone", "cellphone",
    # tools / hardware
    "hammer", "screwdriver", "wrench", "bolt", "nail", "screw",
    "pipe", "wire", "cord", "cable", "plug", "charger", "switch",
    "roller", "clipper", "dumbbell", "tool",
    # robotwin specific
    "block", "bell", "mic", "laptop", "pad", "scale", "cap",
    "stick", "chopsticks", "alarmclock", "clock", "alarm",
    "rubber", "sponge", "brush", "toothbrush",
    # general
    "toy", "object", "bottle", "arm", "gripper",
    # plural forms
    "spoons", "forks", "knives", "cups", "mugs", "bowls", "plates",
    "bottles", "cans", "jars", "pens", "pencils", "markers", "cards",
    "clips", "boxes", "bags", "bins", "towels", "shoes", "keys",
    "coins", "balls", "blocks", "tools", "sticks", "books",
}

# Map plural -> singular
PLURAL_MAP = {
    "spoons": "spoon", "forks": "fork", "knives": "knife", "cups": "cup",
    "mugs": "mug", "bowls": "bowl", "plates": "plate", "bottles": "bottle",
    "cans": "can", "jars": "jar", "pens": "pen", "pencils": "pencil",
    "markers": "marker", "cards": "card", "clips": "clip", "boxes": "box",
    "bags": "bag", "bins": "bin", "towels": "towel", "shoes": "shoe",
    "keys": "key", "coins": "coin", "balls": "ball", "blocks": "block",
    "tools": "tool", "sticks": "stick", "books": "book",
    "cellphone": "phone", "alarmclock": "alarm clock",
    "toothbrush": "brush",
}

# --- Collect all prompts ---
prompts = []

print("Loading BridgeV2 prompts...")
with open(BRIDGEV2_META) as f:
    for line in f:
        prompts.append(json.loads(line).get("prompt", ""))

print("Loading SSV2 prompts...")
with open(SSV2_META) as f:
    for line in f:
        prompts.append(json.loads(line).get("prompt", ""))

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

# --- Count objects ---
obj_counter = Counter()
word_pattern = re.compile(r"[a-z]+")

for prompt in prompts:
    words = word_pattern.findall(prompt.lower())
    for word in words:
        if word in OBJECT_SET:
            base = PLURAL_MAP.get(word, word)
            obj_counter[base] += 1

# Remove generic/non-object words
for w in ["arm", "gripper", "object"]:
    obj_counter.pop(w, None)

print(f"Unique objects: {len(obj_counter)}")
print(f"Top 30: {obj_counter.most_common(30)}")

# --- Generate word cloud (square, dense) ---
wc = WordCloud(
    width=1000,
    height=1000,
    background_color="white",
    colormap="tab10",
    max_words=200,
    prefer_horizontal=0.6,
    min_font_size=4,
    relative_scaling=0.3,
    margin=0,
    collocations=False,
    mode="RGB",
).generate_from_frequencies(obj_counter)

fig, ax = plt.subplots(1, 1, figsize=(8, 8))
ax.imshow(wc, interpolation="bilinear")
ax.axis("off")
plt.tight_layout(pad=0)
plt.savefig(str(OUTPUT_PATH), dpi=300, bbox_inches="tight")
plt.savefig(str(OUTPUT_PATH).replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
plt.savefig(str(OUTPUT_PATH).replace(".pdf", ".svg"), dpi=300, bbox_inches="tight")
print(f"Saved to {OUTPUT_PATH}")
plt.close()
