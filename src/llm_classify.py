"""RQ1: zero-shot outcome classification with an instruction-tuned LLM (Gemma 4, lab L5).

The model reads a post-game interview and is asked whether the speaker's team won or lost the
game just played. Instead of parsing free text, P(win) is read from the next-token
probabilities of the two answer words ("WIN" vs "LOSS") right after the prompt, which gives a
probability for AUC/log-loss and needs only one forward pass per document.

Documents are cut to the first --max-words words. No training data is used, so all documents
are scored once (no folds); metrics are reported per role subset and text version.

Each scored document is appended to results/llm_parts/*.jsonl, so an interrupted run resumes.

Usage (GPU at LiU):   uv run python src/llm_classify.py
Smoke test (laptop):  uv run python src/llm_classify.py --limit 20 --texts text_ner --small
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import (LLM_MODEL, LLM_MODEL_LIU, LLM_MODEL_SMALL, PROCESSED, RESULTS, TEXT_VARIANTS, metrics,
                    model_path)

SYSTEM = "You are an expert ice hockey analyst. Answer with exactly one word: WIN or LOSS."
PROMPT = """Below is a transcript of answers given by players and/or coaches of one NHL team at a press conference right after a Stanley Cup playoff game. Some names and words may be replaced by placeholders such as [PERSON], [PLACE] or [OUTCOME].

Did this team WIN or LOSE the game that was just played?

Transcript:
\"\"\"
{text}
\"\"\"

Answer with one word: WIN or LOSS."""


def load_llm(small: bool):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    if small:
        name = model_path(LLM_MODEL_SMALL)
    else:
        name = model_path(LLM_MODEL, LLM_MODEL_LIU)
        if name == LLM_MODEL and not torch.cuda.is_available():
            name = LLM_MODEL_SMALL  # no GPU and no local copy: fall back to the small model
    quant = None
    if torch.cuda.is_available() and "bnb" not in name and "E2B" not in name:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    print(f"Loading LLM: {name}")
    processor = AutoProcessor.from_pretrained(name)
    model = AutoModelForMultimodalLM.from_pretrained(name, quantization_config=quant, dtype=torch.bfloat16,
                                                     device_map="auto")
    model.eval()
    return name, processor, model


def answer_token_ids(processor) -> tuple[list[int], list[int]]:
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    def first_ids(words):
        return sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})

    return first_ids(["WIN", "Win", "win", " WIN"]), first_ids(["LOSS", "Loss", "loss", " LOSS", "LOSE", "Lose"])


def p_win(processor, model, text: str, win_ids, loss_ids) -> tuple[float, str]:
    import torch

    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT.format(text=text)}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt").to(model.device)
    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1].float()
    lp = torch.log_softmax(logits, dim=-1)
    lw, ll = torch.logsumexp(lp[win_ids], 0), torch.logsumexp(lp[loss_ids], 0)
    p = torch.sigmoid(lw - ll).item()
    top = processor.decode([int(logits.argmax())]) if hasattr(processor, "decode") else ""
    return p, top


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", nargs="+", default=list(TEXT_VARIANTS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-words", type=int, default=1200)
    ap.add_argument("--small", action="store_true", help="use Gemma 4 E2B (laptop testing)")
    args = ap.parse_args()

    docs = pd.read_parquet(PROCESSED / "rq1_docs.parquet")
    if args.limit:
        docs = docs.sample(args.limit, random_state=0).reset_index(drop=True)
    name, processor, model = load_llm(args.small)
    win_ids, loss_ids = answer_token_ids(processor)
    model_tag = name.rstrip("/").split("/")[-1]
    tag = f"_limit{args.limit}" if args.limit else ""
    parts = RESULTS / "llm_parts"
    parts.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for text in args.texts:
        path = parts / f"rq1_{model_tag}_{text}{tag}.jsonl"
        done = {}
        if path.exists():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                done[r["interview_id"]] = r
        with path.open("a") as fh:
            for k, r in enumerate(docs.itertuples(), 1):
                if r.interview_id in done:
                    continue
                t = " ".join(getattr(r, text).split()[: args.max_words])
                p, top = p_win(processor, model, t, win_ids, loss_ids)
                rec = {"interview_id": int(r.interview_id), "prob": p, "top_token": top}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done[r.interview_id] = rec
                if k % 100 == 0:
                    print(f"  {text}: {k}/{len(docs)}")
        pred = pd.DataFrame(done.values()).merge(docs[["interview_id", "won_game", "role"]], on="interview_id")
        for s, role in {"all": None, "players": "player", "coaches": "coach"}.items():
            g = pred if role is None else pred[pred.role == role]
            all_rows.append({"model": f"llm_{model_tag}", "text": text, "subset": s,
                             **metrics(g.won_game.to_numpy(), g.prob.to_numpy())})
        print(f"{text}: top tokens {pred.top_token.value_counts().head(5).to_dict()}")

    res = pd.DataFrame(all_rows)
    res.to_csv(RESULTS / f"llm_rq1_{model_tag}{tag}.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
