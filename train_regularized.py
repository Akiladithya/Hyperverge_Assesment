import os
import time
import json
import torch
import evaluate
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification,
    DataCollatorForTokenClassification, TrainingArguments, Trainer
)
from sklearn.metrics import classification_report, confusion_matrix
import torch.cuda

MODEL            = "jhu-clsp/ettin-encoder-32m"
MAX_LEN          = 64
BATCH_SIZE       = 64
TRAIN, VAL, TEST = "datasets/train_consensus.jsonl", "datasets/val_consensus.jsonl", "datasets/test.jsonl"
MODEL_DIR        = "regularized_model"

LABELS = [
    "O",
    "I-COUNTERPARTY_NAME",
    "I-PROCESSOR",
    "I-TRANSACTION_METHOD",
    "I-BANK_SERVICE_EVENT",
    "I-RECURRING_FLAG",
    "I-FILLER_WORD",
    "I-SEPARATOR_PUNCTUATION"
]
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for l, i in label2id.items()}

def read(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return Dataset.from_list(rows)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    print("Loading datasets...")
    train_ds = read(TRAIN)
    val_ds = read(VAL)
    
    print(f"Loading tokenizer: {MODEL}...")
    tok = AutoTokenizer.from_pretrained(MODEL)
    
    def encode(batch):
        enc = tok(
            batch["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=MAX_LEN
        )
        all_labels = []
        for i, tags in enumerate(batch["ner_tags"]):
            word_ids, prev, labels = enc.word_ids(i), None, []
            for w in word_ids:
                if w is None:
                    labels.append(-100)
                elif w != prev:
                    labels.append(label2id.get(tags[w], 0))
                else:
                    labels.append(-100)
                prev = w
            all_labels.append(labels)
        enc["labels"] = all_labels
        return enc

    print("Encoding datasets...")
    train_enc = train_ds.map(encode, batched=True, remove_columns=train_ds.column_names)
    val_enc = val_ds.map(encode, batched=True, remove_columns=val_ds.column_names)
    
    print(f"Loading model: {MODEL}...")
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL, num_labels=len(LABELS), id2label=id2label, label2id=label2id
    )
    model.to(device)
    
    metric = evaluate.load("seqeval")
    
    def compute_metrics(p):
        predictions, labels = p
        predictions = np.argmax(predictions, axis=-1)
        
        true_predictions = [
            [LABELS[p_val] for (p_val, l_val) in zip(prediction, label) if l_val != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [LABELS[l_val] for (p_val, l_val) in zip(prediction, label) if l_val != -100]
            for prediction, label in zip(predictions, labels)
        ]
        
        results = metric.compute(predictions=true_predictions, references=true_labels)
        return {
            "precision": results["overall_precision"],
            "recall": results["overall_recall"],
            "f1": results["overall_f1"],
        }
        
    args = TrainingArguments(
        output_dir="ckpt_reg",
        learning_rate=3e-5,          # Lower learning rate to prevent overfitting
        weight_decay=0.01,           # Regularization weight decay
        num_train_epochs=3,          # Reduced epoch count to avoid memorizing vocab
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=2,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        report_to="none"
    )
    
    trainer = Trainer(
        model, 
        args, 
        train_dataset=train_enc, 
        eval_dataset=val_enc,
        data_collator=DataCollatorForTokenClassification(tok),
        compute_metrics=compute_metrics
    )
    
    start_time = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        
    print("Training regularized model...")
    trainer.train()
    training_time = time.time() - start_time
    
    max_vram = 0
    if device == "cuda":
        max_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
        
    print(f"Training completed in {training_time:.2f} seconds.")
    print(f"Max GPU Memory Allocated: {max_vram:.2f} MB")
    
    print("Saving model to regularized_model/...")
    trainer.save_model(MODEL_DIR)
    tok.save_pretrained(MODEL_DIR)
    
    # Inference on test set
    print("Running inference on test dataset...")
    model.eval()
    FIELD = {
        "COUNTERPARTY_NAME": "counterparty", 
        "PROCESSOR": "processor",
        "TRANSACTION_METHOD": "transaction_method", 
        "BANK_SERVICE_EVENT": "bank_service_event",
        "RECURRING_FLAG": "recurring_flag"
    }
    
    RECURRING_KEYWORDS = {
        "recur", "recurring", "subscription", "subscr",
        "preauthorized", "pre-authorized", "preauth", "pre-auth", 
        "autopay", "autodebit", "auto-pay", "auto-debit", 
        "automatic", "auto", "billpay", "bill-pay"
    }
    
    @torch.no_grad()
    def tag_words_batch(batch_tokens):
        enc = tok(
            batch_tokens,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LEN
        ).to(device)
        preds = model(**enc).logits.argmax(-1).tolist()
        
        batch_out = []
        for i, tokens in enumerate(batch_tokens):
            out, seen = ["O"] * len(tokens), set()
            for idx, w in enumerate(enc.word_ids(i)):
                if w is not None and w not in seen:
                    out[w] = id2label[preds[i][idx]]
                    seen.add(w)
            batch_out.append(out)
        return batch_out
        
    def extract(tokens, tags):
        rec = {v: [] for v in FIELD.values()}
        for tok_val, tag in zip(tokens, tags):
            clean_tok = tok_val.lower().strip(",.-#* ")
            is_recurring = False
            for kw in RECURRING_KEYWORDS:
                if kw == clean_tok or (len(clean_tok) >= 4 and kw in clean_tok):
                    is_recurring = True
                    break
            if is_recurring:
                tag = "I-RECURRING_FLAG"
                
            b = tag[2:] if tag.startswith("I-") else "O"
            if b in FIELD:
                rec[FIELD[b]].append(tok_val)
        return {k: " ".join(v) for k, v in rec.items()}
        
    records = [json.loads(line) for line in open(TEST)]
    results = []
    
    for i in range(0, len(records), BATCH_SIZE):
        chunk = records[i:i+BATCH_SIZE]
        tags_batch = tag_words_batch([r["tokens"] for r in chunk])
        for r, tags in zip(chunk, tags_batch):
            results.append({"id": r["id"], **extract(r["tokens"], tags)})
            
    json.dump(results, open("predictions_regularized.json", "w"), indent=2)
    print(f"Wrote {len(results)} predictions to predictions_regularized.json")

if __name__ == "__main__":
    main()
