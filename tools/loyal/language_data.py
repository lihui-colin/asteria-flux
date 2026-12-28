"""Language-conditioned writing exercises using the pinned Aya training split."""
import argparse
from collections import Counter, defaultdict, deque
from functools import cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from langdetect.detector_factory import DetectorFactory, PROFILES_DIRECTORY
from langdetect.lang_detect_exception import LangDetectException
import numpy as np
import pyarrow.parquet as pq


# Use only names with a detector profile. Never guess a language from the question topic.
PROFILES = {
    "Bengali": "bn", "Danish": "da", "Dutch": "nl", "Filipino": "tl", "Finnish": "fi",
    "French": "fr", "German": "de", "Greek": "el", "Gujarati": "gu", "Hindi": "hi",
    "Hungarian": "hu", "Indonesian": "id", "Iranian Persian": "fa", "Italian": "it",
    "Japanese": "ja", "Kannada": "kn", "Korean": "ko", "Lithuanian": "lt", "Malayalam": "ml",
    "Marathi": "mr", "Nepali": "ne", "Panjabi": "pa", "Polish": "pl", "Portuguese": "pt",
    "Russian": "ru", "Simplified Chinese": "zh-cn", "Somali": "so", "Spanish": "es",
    "Standard Arabic": "ar", "Swahili": "sw", "Swedish": "sv", "Tamil": "ta", "Telugu": "te",
    "Thai": "th", "Traditional Chinese": "zh-tw", "Turkish": "tr", "Ukrainian": "uk",
    "Urdu": "ur", "Vietnamese": "vi",
}
DIRECTIONS = (
    "Please answer in {}.", "Write your entire reply in {}.", "Give the answer in {} only.",
    "Use {} throughout your reply.", "Respond to this question in {}.", "I need your response in {}.",
)
CARD = (
    "Write one question and its answer in {}.", "Create a short Q&A in {} on a topic of your choice.",
    "In {}, ask a question of your choice and provide its answer.",
    "Give an example of a question and a suitable answer, both written in {}.",
)
LAYOUT = (
    "Leave a blank line between them.", "Put the question and the answer in separate paragraphs.",
    "Use two paragraphs with a blank line in between.", "Write the question first, then a blank line and the answer.",
)


@cache
def detector_factory():
    factory = DetectorFactory()
    factory.load_profile(PROFILES_DIRECTORY)
    factory.set_seed(38)
    return factory


def matches(text, code):
    detector = detector_factory().create()
    detector.append(text)
    try:
        best = detector.get_probabilities()[0]
    except (LangDetectException, IndexError):
        return False
    return best.lang == code and best.prob >= .95


def language_dialogue(row, index):
    """Keep an intact native reply, or ask for a two-paragraph question and answer."""
    language = row["language"]
    question, answer = ((row[key] or "").strip() for key in ("inputs", "targets"))
    if (language not in PROFILES or not 24 <= len(question) <= 320 or not 60 <= len(answer) <= 900
            or question[-1] not in "?？؟" or question == answer
            or re.search(r"[<>\r\n`{}]|https?://", question + answer)
            or not matches(question, PROFILES[language]) or not matches(answer, PROFILES[language])):
        return None
    variant, card = divmod(index, 2)
    if card:
        prompt = CARD[variant % len(CARD)].format(language) + " " + LAYOUT[variant // len(CARD) % len(LAYOUT)]
        answer = question + "\n\n" + answer
    else:
        direction = DIRECTIONS[variant % len(DIRECTIONS)].format(language)
        prompt = direction + "\n" + question if variant % 2 else question + "\n" + direction
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]


def language_records(source):
    """Take one suitable document per language per round, in source order within each language."""
    table = pq.read_table(source, columns=["language", "inputs", "targets"])
    queues = defaultdict(deque)
    for i, name in enumerate(table["language"].to_pylist()):
        if name in PROFILES:
            queues[name].append(i)
    used, prompts = set(), set()
    while any(queues.values()):
        for language in sorted(queues):
            queue = queues[language]
            while queue:
                index = queue.popleft()
                row = table.slice(index, 1).to_pylist()[0]
                question = " ".join((row["inputs"] or "").casefold().split())
                if question in used:
                    continue
                dialogue = language_dialogue(row, index)
                if dialogue is None or dialogue[0]["content"] in prompts:
                    continue
                used.add(question)
                prompts.add(dialogue[0]["content"])
                yield f"aya-train-{index}", dialogue
                break


def verify_dialogue(row, index, text):
    """Rebuild the exercise from the training row and check all decoded role boundaries."""
    pair = language_dialogue(row, index)
    if pair:
        question, answer = (m["content"] for m in pair)
        expected = (f"<|im_start|>user\n{question}<|im_end|>\n"
                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n{answer}<|im_end|>\n")
        if text == unicodedata.normalize("NFC", expected):
            return expected
    raise ValueError(f"Invalid language exercise originating at training row {index}")


def audit_languages(source, expected_sha, docs, train, tokenizer):
    """Bind every multilingual example to the original question, answer and training index."""
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError("Changed language training file")
    table = pq.read_table(source, columns=["language", "inputs", "targets"])
    languages, modes, normalized = Counter(), Counter(), Counter()
    for doc in docs:
        if doc["group"] != "language":
            continue
        match = re.fullmatch(r"aya-train-([0-9]+)", doc["id"]["uid"])
        if doc["split"] != "train" or not match or int(match[1]) >= len(table):
            raise ValueError("Unexpected language training partition or record")
        index = int(match[1])
        row = table.slice(index, 1).to_pylist()[0]
        ids = train[doc["row"], doc["start"]:doc["end"] - 1]
        decoded = tokenizer.decode(ids.tolist(), skip_special_tokens=False)
        original = verify_dialogue(row, index, decoded)
        if tokenizer.encode(original, add_special_tokens=False).ids != ids.tolist():
            raise ValueError(f"Different tokens for language exercise at training row {index}")
        if decoded != original:
            normalized[row["language"]] += 1
        languages[row["language"]] += 1
        modes["card" if index % 2 else "reply"] += 1
    if not languages:
        raise ValueError("Missing language exercises")
    return dict(train_sha256=expected_sha, by_language=dict(sorted(languages.items())), modes=dict(modes),
                nfc_changes=dict(sorted(normalized.items())), verified_ids=sum(languages.values()))


def changed_rows(before, after, *, replacement="language"):
    """Require position and label identity outside the specified curriculum change."""
    (old, targets, groups), (new, labels, origins) = before, after
    if not (old.shape == new.shape == targets.shape == labels.shape and old.ndim == 2
            and groups.shape == origins.shape == (len(old),)):
        raise ValueError("Incompatible packed training arrays")
    if replacement == "typed":
        replaced = np.isin(origins, ("tool_plain", "tool_think"))
        valid = np.array_equal(groups, origins)
    elif replacement in {"language", "composed", "routing", "availability"}:
        replaced = origins == replacement
        source = "math" if replacement in ("routing", "availability") else "constraints"
        valid = (groups[replaced] == source).all() and np.array_equal(groups[~replaced], origins[~replaced])
    else:
        raise ValueError("Unknown exercise group")
    if (not replaced.any() or not valid
            or not np.array_equal(replaced, (old != new).any(axis=1))
            or not np.array_equal(targets[~replaced], labels[~replaced])):
        raise ValueError("Unexpected changes outside the replacement plan")
    return np.flatnonzero(replaced).tolist()


def compare_pools(original, modified, steps, *, replacement="language"):
    from .compare import digest
    from .distill import training_starts
    from .prepare_data import jsonl

    def load(folder):
        arrays = tuple(np.load(folder / name, mmap_mode="r")
                       for name in ("train.npy", "labels.npy", "origins.npy"))
        checks = [folder / f"overlap-{task}.json" for task in ("full", "when", "agent")]
        starts = training_starts(arrays[0], 2, checks)[:steps]
        if not 0 < steps == len(starts):
            raise ValueError("Invalid step count for comparison")
        matches = {(path.name, prompt, row) for path in checks
                   for prompt, rows in json.loads(path.read_text())["matching_rows"].items() for row in rows}
        return arrays, starts, matches

    a, original_starts, original_matches = load(original)
    b, starts, matches = load(modified)
    changed = changed_rows(a, b, replacement=replacement)
    if len(changed) != 32:
        raise ValueError("Unexpected number of replaced rows")
    if any(row not in changed for _, _, row in matches ^ original_matches):
        raise ValueError("Different overlap audit on unchanged training rows")
    held = {}
    for name in ("dev.npz", "test.npz", "dev-labels.npz", "test-labels.npz"):
        held[name] = digest(original / name)
        if digest(modified / name) != held[name]:
            raise ValueError(f"Held-out examples changed in {name}")
    selected = {i for s in starts for i in (s, s+1)}
    applied = sorted(selected.intersection(changed))
    groups = {"tool_plain", "tool_think"} if replacement == "typed" else {replacement}
    docs = [d for d in jsonl(modified / "documents.jsonl")
            if d["split"] == "train" and d["group"] in groups and d["row"] in selected]
    if set(d["row"] for d in docs) != set(applied):
        raise ValueError("Incorrect replacement document indices")
    report = dict(original_train_sha256=hashlib.sha256(a[0]).hexdigest(),
                  modified_train_sha256=hashlib.sha256(b[0]).hexdigest(), held_out=held,
                  unchanged_rows=len(a[0])-len(changed), changed_rows=changed, steps=steps,
                  starts_sha256=hashlib.sha256(np.asarray(starts, dtype="<i8")).hexdigest(),
                  selected_rows=len(selected))
    report[f"selected_{replacement}_rows"] = applied
    if starts != original_starts:
        original_rows = {i for s in original_starts for i in (s, s+1)}
        report["selection_change"] = dict(
            original_starts_sha256=hashlib.sha256(np.asarray(original_starts, dtype="<i8")).hexdigest(),
            only_original=sorted(set(original_starts) - set(starts)),
            only_modified=sorted(set(starts) - set(original_starts)),
            unchanged_training_rows=len((selected & original_rows) - set(changed)))
    report["documents"] = len(docs)
    if replacement == "language":
        rows = [int(d["id"]["uid"].removeprefix("aya-train-")) for d in docs]
        names = pq.read_table(modified.parent / "data/aya-train.parquet", columns=["language"])["language"]
        report["by_language"] = dict(sorted(Counter(names[i].as_py() for i in rows).items()))
        report["cards"] = sum(i % 2 for i in rows)
    elif replacement in ("routing", "availability"):
        keys = ("action", "letter") if replacement == "routing" else ("action",)
        for key in keys:
            report[key] = dict(sorted(Counter(d["id"][key] for d in docs).items()))
    elif replacement == "typed":
        stats = defaultdict(Counter)
        for doc in docs:
            record = doc["id"]
            stats[record["note"]].update(documents=1, true=record["true"], false=record["false"])
        report["by_note"] = dict(sorted(stats.items()))
    else:
        from .compose_data import layout
        rows = [int(d["id"]["uid"].removeprefix("ultrachat-")) for d in docs]
        report["layouts"] = dict(sorted(Counter(layout(i)[0] for i in rows).items()))
    report["assistant_targets"] = int((b[1][applied] >= 2).sum())
    return report


def main():
    from .summarize import save

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "modified", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--replacement", choices=("language", "composed", "typed", "routing", "availability"),
                        default="language")
    args = parser.parse_args()
    report = compare_pools(args.original, args.modified, args.steps, replacement=args.replacement)
    save(args.output, report)
    print("Identical rows", report["unchanged_rows"], "new rows used",
          len(report[f"selected_{args.replacement}_rows"]), "documents", report["documents"])


if __name__ == "__main__":
    main()
