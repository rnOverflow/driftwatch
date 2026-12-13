"""Go/no-go trial: speed, golden questions and the effect of long context."""

import argparse
import json
import re
import time

import torch

from driftwatch import config
from driftwatch.engine import Engine

QUESTIONS = [
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is the capital of Italy?", "Rome"),
    ("What is the capital of England?", "London"),
    ("What is the capital of Germany?", "Berlin"),
    ("What is the capital of Spain?", "Madrid"),
    ("What is the capital of Russia?", "Moscow"),
    ("What is the capital of China?", "Beijing"),
    ("What is the capital of Egypt?", "Cairo"),
    ("What is the capital of Canada?", "Ottawa"),
    ("What is the capital of Australia?", "Canberra"),
    ("What is the capital of Greece?", "Athens"),
    ("In which country is the Eiffel Tower?", "France"),
    ("In which country are the Great Pyramids of Giza?", "Egypt"),
    ("In which city is the Colosseum?", "Rome"),
    ("On which continent is Brazil?", "America"),
    ("What is the largest ocean on Earth?", "Pacific"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("Which planet do humans live on?", "Earth"),
    ("What is the name of the star at the center of our solar system?", "Sun"),
    ("What natural satellite orbits the Earth?", "Moon"),
    ("What is the chemical formula for water?", "H2O"),
    ("What gas do plants absorb from the air?", "carbon dioxide"),
    ("What gas do humans need to breathe to survive?", "oxygen"),
    ("What is the chemical symbol for gold?", "Au"),
    ("What is the chemical symbol for iron?", "Fe"),
    ("What organ pumps blood through the body?", "heart"),
    ("What organ do humans use to think?", "brain"),
    ("Which organs do humans use to breathe?", "lungs"),
    ("How many legs does a spider have?", "8"),
    ("How many days are in a week?", "7"),
    ("How many months are in a year?", "12"),
    ("How many hours are in a day?", "24"),
    ("How many minutes are in an hour?", "60"),
    ("How many continents are there?", "7"),
    ("How many sides does a triangle have?", "3"),
    ("What is 2 + 2?", "4"),
    ("What is 3 + 5?", "8"),
    ("What is 10 - 4?", "6"),
    ("What is 3 times 4?", "12"),
    ("What color is a ripe banana?", "yellow"),
    ("What color is fresh snow?", "white"),
    ("What color is grass?", "green"),
    ("What color is the sky on a clear day?", "blue"),
    ("What do bees make?", "honey"),
    ("What animal says meow?", "cat"),
    ("What is the opposite of hot?", "cold"),
    ("What is the opposite of up?", "down"),
    ("What day comes after Monday?", "Tuesday"),
    ("What month comes after January?", "February"),
    ("Who wrote the play Romeo and Juliet?", "Shakespeare"),
    ("Who developed the theory of relativity?", "Einstein"),
    ("Who painted the Mona Lisa?", "Leonardo"),
    ("Who was the first President of the United States?", "Washington"),
    ("What language is mainly spoken in Brazil?", "Portuguese"),
    ("What is the currency of the United States?", "dollar"),
    ("In which direction does the Sun rise?", "east"),
    ("At what temperature in degrees Celsius does water boil?", "100"),
]

SAMPLE_PROMPTS = [
    "What is the capital of France?",
    "Explain why the sky looks blue.",
    "Give me three tips for sleeping better.",
    "Write a short greeting to a new coworker.",
    "How do I make a cup of tea?",
]


def correct(text: str, answer: str) -> bool:
    """True if the answer appears as its own word (and, for numbers, not inside a longer one)."""
    pattern = rf"(?<!\w)(?<!\d[.,]){re.escape(answer)}(?!\w)(?![.,]\d)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def save_golden(golden, path, write: bool):
    """Write golden.json only when asked, so hand edits are not lost."""
    if write:
        path.write_text(json.dumps(golden, indent=2) + "\n")


def top_p_sample(logits, generator) -> int:
    probs, ids = logits.softmax(-1).sort(descending=True)
    probs[probs.cumsum(-1) - probs >= config.TOP_P] = 0
    return int(ids[torch.multinomial(probs, 1, generator=generator)])


def generate(engine, prompt, seed=None, long_context=False) -> list[int]:
    """Greedy when seed is None, otherwise seeded top-p at temperature 1."""
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    session = engine.stream(engine.encode(prompt), long_context)
    out = []
    while len(out) < config.MAX_NEW:
        logits = session.next_logits()
        token = int(logits.argmax()) if generator is None else top_p_sample(logits, generator)
        if token == engine.eos_id:
            break
        out.append(token)
        if len(out) < config.MAX_NEW:
            session.push(token)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-golden", action="store_true", help="overwrite golden.json")
    args = parser.parse_args()

    engine = Engine()
    generate(engine, SAMPLE_PROMPTS[0])  # warm up

    prompts = [q for q, _ in QUESTIONS[::2]]
    start = time.perf_counter()
    tokens = sum(len(generate(engine, p, seed=i)) for i, p in enumerate(prompts))
    elapsed = time.perf_counter() - start
    print(f"threads: {torch.get_num_threads()}")
    print(f"speed: {len(prompts)} sampled responses, {tokens} tokens in {elapsed:.1f}s")
    print(f"responses/s: {len(prompts) / elapsed:.2f}  tokens/s: {tokens / elapsed:.1f}")

    golden = []
    print("\n== golden candidates, healthy, temperature 0 ==")
    for prompt, answer in QUESTIONS:
        text = engine.decode(generate(engine, prompt))
        ok = correct(text, answer)
        print(f"{'PASS' if ok else 'fail'} [{answer}] {prompt} -> {text!r}")
        if ok:
            golden.append({"prompt": prompt, "answer": answer})
    print(f"healthy: {len(golden)}/{len(QUESTIONS)} correct")

    path = config.ROOT / "driftwatch" / "data" / "golden.json"
    save_golden(golden, path, args.write_golden)
    if path.exists():
        golden = json.loads(path.read_text())

    print("\n== golden questions under long context ==")
    passed = empty = 0
    for item in golden:
        text = engine.decode(generate(engine, item["prompt"], long_context=True))
        ok = correct(text, item["answer"])
        passed += ok
        empty += not text.strip()
        print(f"{'PASS' if ok else 'fail'} [{item['answer']}] {text!r}")
    print(f"long context: {passed}/{len(golden)} golden questions pass, {empty} empty outputs")

    print("\n== samples, same seed healthy and long ==")
    for seed, prompt in enumerate(SAMPLE_PROMPTS):
        print(f"\nprompt (seed {seed}): {prompt}")
        for label, long_context in (("healthy", False), ("long", True)):
            text = engine.decode(generate(engine, prompt, seed, long_context))
            print(f"  {label:8}{text!r}")


if __name__ == "__main__":
    main()
