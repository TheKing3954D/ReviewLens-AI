"""Deterministic extractors with source-coordinate output."""

import re
from functools import cache
from hashlib import sha256
from pathlib import Path

INSTRUCT_MODEL = "kevinscaria/ate_tk-instruct-base-def-pos-restaurants"
INSTRUCT_REV = "5ae9b3b9cf62fca81156cdb8a5c98c516e3d2ea5"
SPACY_REV = "3.8.0"


@cache
def instruction_prompt() -> str:
    """Load the original third-party prompt only for authorised extraction."""
    path = Path("artifacts/task09/assets/instruct-prompt.txt")
    prompt = path.read_bytes()
    if (
        sha256(prompt).hexdigest()
        != "5c246ba0c6a793cb67377441d0e3265578cd199e11481c2381c601c5170a1628"
    ):
        raise ValueError("InstructABSA prompt differs from the frozen configuration")
    return prompt.decode("utf-8")


END = " \noutput:"
SENTENCE_END = re.compile(r"(?<=[.!?])(?=\s)|\r\n|[\r\n]")
GENERIC = {"place", "thing", "stuff", "one", "time", "part", "everything", "something"}
OPINION_VERBS = {"like", "love", "hate", "prefer", "recommend", "enjoy", "dislike", "avoid"}


def sentences(text):
    start = 0
    for match in SENTENCE_END.finditer(text):
        if text[start : match.start()].strip():
            yield start, match.start()
        start = match.end()
    if text[start:].strip():
        yield start, len(text)


def span(text, start, end, context_start, context_end):
    return {
        "start": start,
        "end": end,
        "aspect": text[start:end],
        "context_start": context_start,
        "context_end": context_end,
        "context": text[context_start:context_end],
    }


def align(output, text, start, end, context_start, context_end, capped=False):
    """Decode comma-separated terms and keep diagnostic events separate from valid spans."""
    found, events = [], []
    seen = set()
    output = output.strip()
    if capped:
        # The last field may be incomplete. Preserve complete preceding fields.
        output, _, incomplete = output.rpartition(",")
        events.append({"kind": "generation_cap", "term": incomplete.strip()})
    if not output or output.casefold() == "noaspectterm":
        return found, events
    window = text[start:end]
    for field in output.split(","):
        term = field.strip()
        if (
            not term
            or term.casefold() == "noaspectterm"
            or any(char in term for char in "\r\n")
            or term.casefold().startswith(("input:", "output:"))
        ):
            events.append({"kind": "malformed", "term": term})
            continue
        if term in seen:
            events.append({"kind": "duplicate_prediction", "term": term})
            continue
        seen.add(term)
        matches = list(re.finditer(r"(?<!\w)" + re.escape(term) + r"(?!\w)", window))
        if len(matches) == 1:
            match = matches[0]
            found.append(
                span(text, start + match.start(), start + match.end(), context_start, context_end)
            )
        else:
            events.append({"kind": "ambiguous" if matches else "absent", "term": term})
    return found, events


def unique_spans(spans):
    return sorted(
        {(item["start"], item["end"]): item for item in spans}.values(),
        key=lambda item: (item["start"], item["end"]),
    )


class Instruct:
    name = INSTRUCT_MODEL
    revision = INSTRUCT_REV

    def __init__(self, path, device="cpu", batch_size=4):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        if not self.tokenizer.is_fast:
            raise ValueError("Source-aligned windows require a fast tokenizer")
        self.model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                weights_only=True,
            )
            .eval()
            .to(device)
        )
        self.batch_size, self.device = batch_size, device

    def windows(self, text, start, end):
        tokenizer = self.tokenizer
        sentence = text[start:end]
        if len(tokenizer(instruction_prompt() + sentence + END, verbose=False).input_ids) <= 512:
            yield start, end
            return
        offsets = tokenizer(
            sentence, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        ).offset_mapping
        left = 0
        while left < len(offsets):
            right = min(len(offsets), left + 384)
            while right > left:
                a, b = offsets[left][0], offsets[right - 1][1]
                if (
                    len(
                        tokenizer(
                            instruction_prompt() + sentence[a:b] + END, verbose=False
                        ).input_ids
                    )
                    <= 512
                ):
                    break
                right -= 1
            if right == left:
                raise ValueError("An input token does not fit the fixed prompt budget")
            yield start + a, start + b
            if right == len(offsets):
                break
            left = max(left + 1, right - 32)

    def extract(self, reviews):
        jobs = []
        results = [{"spans": [], "events": [], "windows": 0, "split_sentences": 0} for _ in reviews]
        for i, row in enumerate(reviews):
            for a, b in sentences(row["text"]):
                windows = list(self.windows(row["text"], a, b))
                results[i]["split_sentences"] += len(windows) > 1
                jobs.extend((i, start, end, a, b) for start, end in windows)
        for first in range(0, len(jobs), self.batch_size):
            batch = jobs[first : first + self.batch_size]
            inputs = self.tokenizer(
                [instruction_prompt() + reviews[i]["text"][a:b] + END for i, a, b, _, _ in batch],
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.inference_mode():
                generated = self.model.generate(
                    **inputs, do_sample=False, num_beams=1, max_new_tokens=48
                )
            tokens = generated.cpu().tolist()
            outputs = self.tokenizer.batch_decode(tokens, skip_special_tokens=True)
            for (i, a, b, ca, cb), token_ids, output in zip(batch, tokens, outputs, strict=True):
                capped = len(token_ids) == 49 and self.tokenizer.eos_token_id not in token_ids[1:]
                spans, events = align(output, reviews[i]["text"], a, b, ca, cb, capped)
                results[i]["spans"].extend(spans)
                results[i]["events"].extend(
                    {**event, "window_start": a, "window_end": b} for event in events
                )
                results[i]["windows"] += 1
        for row in results:
            row["spans"] = unique_spans(row["spans"])
        return results


class Linguistic:
    name = "spacy/en_core_web_sm"
    revision = SPACY_REV

    def __init__(self):
        import spacy

        self.parser = spacy.load("en_core_web_sm", exclude=["ner"])
        # The opinion cue rule uses the pipeline lemma component.
        if self.parser.meta["version"] != SPACY_REV:
            raise ValueError("Unexpected spaCy model revision")

    def extract(self, reviews):
        results = []
        for doc in self.parser.pipe((review["text"] for review in reviews), batch_size=16):
            spans = []
            for chunk in doc.noun_chunks:
                head = chunk.root
                if head.pos_ not in {"NOUN", "PROPN"}:
                    continue
                opinion = (
                    any(child.dep_ == "amod" and child.pos_ == "ADJ" for child in head.children)
                    or (
                        head.dep_ in {"nsubj", "nsubjpass"}
                        and (
                            head.head.pos_ == "ADJ"
                            or any(child.dep_ in {"acomp", "attr"} for child in head.head.children)
                        )
                    )
                    or (head.dep_ in {"dobj", "obj"} and head.head.lemma_ in OPINION_VERBS)
                )
                if head.text.lower() in GENERIC and not opinion:
                    continue
                left = head.i
                while left > chunk.start and doc[left - 1].dep_ in {"compound", "flat", "poss"}:
                    left -= 1
                tail = max(head.i + 1, chunk.end) if head.pos_ == "PROPN" else head.i + 1
                candidate = doc[left:tail]
                context = head.sent
                spans.append(
                    span(
                        doc.text,
                        candidate.start_char,
                        candidate.end_char,
                        context.start_char,
                        context.end_char,
                    )
                )
            results.append(
                {
                    "spans": unique_spans(spans),
                    "events": [],
                    "windows": sum(1 for _ in doc.sents),
                    "split_sentences": 0,
                }
            )
        return results
