"""Build a small, standalone instruction development set from original prompts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from .overlap import matches, normalized
from .prepare_data import jsonl


TOPICS = (
    "a lending shelf for camping gear", "a neighborhood rain gauge network",
    "a public piano in a rail station", "a library run by retired gardeners",
    "a quiet hour at the local market", "a weekend paper bridge contest",
    "a book club that meets on ferries", "a night walk to count moths",
    "a workshop for restoring old radios", "a bakery's second day bread program",
    "a volunteer team that maps shade trees", "a festival of tiny puppet theaters",
    "a repair stand for umbrellas", "a collection of handwritten local recipes",
    "a beginners' class in weaving", "a school garden for growing herbs",
    "a postcard exchange between two islands", "a shared darkroom for film photography",
    "a bus route to the lakeside trail", "a new kind of reusable gift wrapping",
    "a stained glass show at the depot", "a choir that sings at sunrise",
    "a history project about old street names", "a retired fishing boat turned museum",
    "a charity match played with wooden rackets", "a pop-up exhibit of antique clocks",
    "a seed swapping table at a college", "a choir for people who work late",
    "a new playground inspired by astronomy", "a reading corner on a mountain summit",
    "a volunteering day at a bird shelter", "a bicycle bell orchestra",
)

LANGUAGES = (
    ("French", "fr"), ("Marathi", "mr"), ("Korean", "ko"), ("Finnish", "fi"),
    ("Persian", "fa"), ("Bengali", "bn"), ("Bulgarian", "bg"), ("Polish", "pl"),
    ("Hebrew", "he"), ("Kannada", "kn"), ("Nepali", "ne"), ("Japanese", "ja"),
    ("Punjabi", "pa"), ("Arabic", "ar"), ("Urdu", "ur"), ("German", "de"),
    ("Portuguese", "pt"), ("Gujarati", "gu"), ("Russian", "ru"), ("Hindi", "hi"),
    ("Italian", "it"), ("Telugu", "te"), ("Tamil", "ta"), ("Thai", "th"),
    ("Japanese", "ja"), ("Arabic", "ar"), ("Spanish", "es"), ("Vietnamese", "vi"),
    ("Ukrainian", "uk"), ("Swahili", "sw"), ("Hindi", "hi"), ("Malayalam", "ml"),
)


def examples():
    def item(key, prompt, *rules):
        return dict(key=1000000 + key, prompt=prompt,
                    instruction_id_list=[rule[0] for rule in rules], kwargs=[rule[1] for rule in rules])

    no_comma = ("punctuation:no_comma", {})
    for i, (language, code) in enumerate(LANGUAGES):
        direction = (f"Use only {language} for your reply.", f"Please write entirely in {language}.",
                     f"The magazine needs this text in {language}.", f"Answer in {language} throughout.")[i % 4]
        question = f"Write a short announcement for {TOPICS[i]}. Include a reason to take part."
        yield item(i, question + " " + direction if i % 2 else direction + " " + question,
                   ("language:response_language", {"language": code}))
    for i, topic in enumerate(TOPICS):
        task = f"Draft an invitation to support {topic}. Mention the audience, a benefit and a possible challenge."
        restriction = ("Avoid commas.", "Use zero commas in the text.", "Do not type a comma anywhere.",
                       "The invitation must contain no commas.")[(i // 2) % 4]
        prompt = task + " " + restriction if i % 2 else restriction + " " + task
        rules = [no_comma]
        if 16 <= i < 24:
            prompt += " Enclose the entire invitation in double quotes."
            rules.append(("startend:quotation", {}))
        elif i >= 24:
            prompt += " Make it a list of three items with one asterisk at the start of each line."
            rules.append(("detectable_format:number_bullet_lists", {"num_bullets": 3}))
        yield item(32 + i, prompt, *rules)
    for i, topic in enumerate(TOPICS):
        n = 2 + (i // 4) % 3
        question = f"Prepare a short proposal for {topic}."
        if i % 4 == 0:
            text = f" Provide exactly {n} paragraphs with *** between consecutive paragraphs."
            rules = [("length_constraints:number_paragraphs", {"num_paragraphs": n})]
        elif i % 4 == 1:
            text = f" Include at least {n} distinct blanks in square brackets for the organizers to fill in."
            rules = [("detectable_content:number_placeholders", {"num_placeholders": n})]
        elif i % 4 == 2:
            text = " Begin with a title in double angle brackets like <<Title>>. Write in lowercase."
            rules = [("detectable_format:title", {}), ("change_case:english_lowercase", {})]
        else:
            text = f" Use {n} bullet points, each introduced by an asterisk. Include the words budget and timeline."
            rules = [("detectable_format:number_bullet_lists", {"num_bullets": n}),
                     ("keywords:existence", {"keywords": ["budget", "timeline"]})]
        yield item(64 + i, question + text, *rules)


def audit(rows, questions, tokens, tokenizer):
    by_id = [(row["key"], row["prompt"]) for row in rows]
    if len({k for k, _ in by_id}) != len(rows) or len({normalized(q) for _, q in by_id}) != len(rows):
        raise ValueError("Duplicate development prompt or key")
    if matches(by_id, (q["prompt"] for q in questions)):
        raise ValueError("Development prompt overlaps official inputs")
    report = []
    for path in tokens:
        train = np.load(path, mmap_mode="r")

        def texts():
            for i in range(0, len(train), 64):
                yield from tokenizer.decode_batch(train[i:i+64].tolist(), skip_special_tokens=False)

        if matches(by_id, texts()):
            raise ValueError(f"Development prompt found in {path}")
        report.append(dict(train_sha256=hashlib.sha256(train).hexdigest(), rows=len(train), matches=[]))
    return report


def main():
    from instruction_following_eval.instructions_registry import INSTRUCTION_DICT

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("hf", "questions", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--train", type=Path, required=True, nargs="+")
    args = p.parse_args()
    rows = list(examples())
    for row in rows:
        for rule, kwargs in zip(row["instruction_id_list"], row["kwargs"], strict=True):
            INSTRUCTION_DICT[rule](rule).build_description(**kwargs)
    report = audit(rows, jsonl(args.questions), args.train, Tokenizer.from_file(str(args.hf / "tokenizer.json")))
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if args.output.exists() and args.output.read_text() != payload:
        raise ValueError("Refusing to replace a different development set")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload)
    summary = dict(prompts=len(rows), sha256=hashlib.sha256(payload.encode()).hexdigest(),
                   rules=Counter(rule for row in rows for rule in row["instruction_id_list"]), pools=report)
    args.output.with_suffix(".audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
