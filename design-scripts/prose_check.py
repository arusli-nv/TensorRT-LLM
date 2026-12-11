"""Prose checks for DESIGN_DOC.md, per section.

Body paragraphs (15+ words, not lists, tables, captions or code) are measured for numbers per paragraph, share of
number-free paragraphs and sentence length; every line is checked for banned words and punctuation.
Corpus reference (frontier_corpus/texts): Stripe and Fly.io 0.1-0.6 numbers per paragraph, 70-98% number-free,
median sentence 15-20 words.
Run: /usr/bin/python3 -B prose_check.py [DOC] [SECTION_PREFIX ...]
"""
import re
import statistics
import sys
from pathlib import Path

NUMBER = re.compile(r"(?<![\w.`])\d[\d,.]*(?:%|x\b)?")
BANNED = re.compile(
    r"\b(delve|crucial|pivotal|landscape|underscore[sd]?|showcase[sd]?|testament|leverage[sd]?|utili[sz]e[sd]?|"
    r"facilitate[sd]?|seamless(?:ly)?|cleanly|in place|vanish(?:es|ed)?|churn|substrate|north star|flywheel|"
    r"serves as|stands as|not just)\b", re.I)
PUNCT = re.compile(r"[\u2013\u2014\u2018\u2019\u201c\u201d]|[a-z]\): |[a-z]: [a-z]")


def sections(text):
    parts = re.split(r"^(#{1,3} .*)$", text, flags=re.M)
    yield "(intro)", parts[0]
    for i in range(1, len(parts), 2):
        yield parts[i].lstrip("# ").strip(), parts[i + 1]


def body_paragraphs(chunk):
    for p in re.split(r"\n\s*\n", chunk):
        p = p.strip()
        if len(p.split()) >= 15 and not p.startswith(("|", "!", "#", "*Figure", "-", "```", "1.")):
            yield p


def main(argv):
    doc = Path(argv[0]) if argv and argv[0].endswith(".md") else Path(__file__).with_name("DESIGN_DOC.md")
    wanted = [a for a in argv if not a.endswith(".md")]
    text = doc.read_text()
    for name, chunk in sections(text):
        if wanted and not any(name.startswith(w) for w in wanted):
            continue
        paras = list(body_paragraphs(chunk))
        if paras:
            nums = [len(NUMBER.findall(p)) for p in paras]
            sents = [len(s.split()) for p in paras for s in re.split(r"(?<=[.!?])\s+", p) if s]
            print(f"{name[:40]:40s} paras {len(paras):2d}  numbers/para {statistics.mean(nums):.1f}  "
                  f"number-free {100 * nums.count(0) // len(nums):3d}%  median sentence {statistics.median(sents):.0f}"
                  f"  longest {max(sents)}")
        in_code = False
        for line in chunk.splitlines():
            if line.lstrip().startswith("```"):
                in_code = not in_code
            if in_code:
                continue
            line = re.sub(r"`[^`]*`", "CODE", line)
            for m in list(BANNED.finditer(line)) + list(PUNCT.finditer(line)):
                print(f"    {name[:24]}: '{m.group(0)}' in: {line.strip()[:90]}")


if __name__ == "__main__":
    main(sys.argv[1:])
