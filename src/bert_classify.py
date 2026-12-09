"""RQ1 (and RQ2 text-only): fine-tune BERT on the interview documents (lab L2).

Same folds as classify.py (stratified, grouped by series). Within each training fold 15% of
the series are held out for model selection (best epoch, as in lab L2). Documents longer than
512 tokens keep their first 512 tokens.

Results of each (task, text, seed, fold) are written as soon as they are done, so an
interrupted run continues where it stopped.

Output: results/bert_parts/*.parquet   out-of-fold probabilities per fold
        results/bert_{task}_cv.csv     metrics per fold (and role subset for rq1)
        results/bert_{task}_oof.parquet

Usage (GPU at LiU):    uv run python src/bert_classify.py --task rq1
Smoke test (laptop):   uv run python src/bert_classify.py --task rq1 --limit 60 --epochs 1 --texts text_ner
"""

from __future__ import annotations

import argparse
import shutil

import numpy as np
import pandas as pd

from common import BERT_MODEL, PROCESSED, RESULTS, TEXT_VARIANTS, device, folds, metrics, model_path, subset

TASKS = {"rq1": ("rq1_docs.parquet", "won_game"), "rq2": ("rq2_docs.parquet", "won_next_game")}
ROLE_SUBSETS = {"all": None, "players": "player", "coaches": "coach"}


def train_fold(docs, y, tr, te, text, seed, args):
    import torch
    from datasets import Dataset
    from sklearn.model_selection import GroupShuffleSplit
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    set_seed(seed)
    name = model_path(args.model)
    tok = AutoTokenizer.from_pretrained(name)
    inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    fit_idx, val_idx = next(inner.split(tr, groups=docs.series_id.to_numpy()[tr]))
    fit_idx, val_idx = tr[fit_idx], tr[val_idx]

    def ds(idx):
        d = Dataset.from_dict({"text": docs[text].to_numpy()[idx].tolist(), "label": y[idx].tolist()})
        return d.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_length), batched=True,
                     remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
    out_dir = RESULTS / "bert_tmp"
    targs = TrainingArguments(
        output_dir=str(out_dir),
        learning_rate=args.lr,
        fp16=torch.cuda.is_available(),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=max(1, 16 // args.batch_size),
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_only_model=True,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_strategy="epoch",
        report_to=[],
        seed=seed,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds(fit_idx), eval_dataset=ds(val_idx),
                      processing_class=tok, data_collator=DataCollatorWithPadding(tok))
    trainer.train()
    logits = trainer.predict(ds(te)).predictions
    prob = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    shutil.rmtree(out_dir, ignore_errors=True)
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return prob


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), default="rq1")
    ap.add_argument("--texts", nargs="+", default=list(TEXT_VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=BERT_MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args()

    file, target = TASKS[args.task]
    docs = subset(pd.read_parquet(PROCESSED / file), args.limit)
    y = docs[target].to_numpy().astype(int)
    tag = f"_limit{args.limit}" if args.limit else ""
    parts = RESULTS / "bert_parts"
    parts.mkdir(parents=True, exist_ok=True)
    id_col = "interview_id" if args.task == "rq1" else None
    print(f"BERT {args.task}: {len(docs)} docs on {device()}, model {model_path(args.model)}")

    oofs = []
    for text in args.texts:
        for seed in args.seeds:
            for f, (tr, te) in enumerate(folds(docs, y, seed)):
                part = parts / f"{args.task}{tag}_{text}_s{seed}_f{f}.parquet"
                if not part.exists():
                    prob = train_fold(docs, y, tr, te, text, seed, args)
                    pd.DataFrame({"row": te, "prob": prob}).to_parquet(part, index=False)
                    print(f"  done {part.name}")
                p = pd.read_parquet(part)
                oofs.append(p.assign(text=text, seed=seed, fold=f))

    oof = pd.concat(oofs, ignore_index=True)
    oof["y"] = y[oof.row]
    if id_col:
        oof[id_col] = docs[id_col].to_numpy()[oof.row]
    else:
        oof[["series_id", "k", "team"]] = docs[["series_id", "k", "team"]].to_numpy()[oof.row]
    oof.to_parquet(RESULTS / f"bert_{args.task}_oof{tag}.parquet", index=False)

    rows = []
    subsets = ROLE_SUBSETS if args.task == "rq1" else {"all": None}
    for (text, seed, f), g in oof.groupby(["text", "seed", "fold"]):
        for s, role in subsets.items():
            m = np.ones(len(g), bool) if role is None else docs.role.to_numpy()[g.row] == role
            if m.sum() >= 5:
                rows.append({"model": "bert", "text": text, "seed": seed, "fold": f, "subset": s,
                             **metrics(g.y.to_numpy()[m], g.prob.to_numpy()[m])})
    cv = pd.DataFrame(rows)
    cv.to_csv(RESULTS / f"bert_{args.task}_cv{tag}.csv", index=False)
    print(cv.groupby(["subset", "text"])[["macro_f1", "auc", "accuracy"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
