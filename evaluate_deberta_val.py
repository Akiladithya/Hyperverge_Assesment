import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForTokenClassification
from local_evaluator import evaluate_predictions

MODEL_DIR = "deberta_model"
VAL_PATH = "datasets/val_consensus.jsonl"
OUTPUT_PATH = "val_predictions_deberta.json"
MAX_LEN = 64
BATCH_SIZE = 128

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

def evaluate_model_on_val(model_dir=MODEL_DIR):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading tokenizer & model from {model_dir} on {device}...")
    
    tok = AutoTokenizer.from_pretrained(model_dir, add_prefix_space=True)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    model.to(device)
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
        lowercased_batch = [[t.lower() for t in tokens] for tokens in batch_tokens]
        enc = tok(
            lowercased_batch,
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
            
            # Check for recurring keywords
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
        
    print(f"Loading validation data from {VAL_PATH}...")
    records = [json.loads(line) for line in open(VAL_PATH, "r", encoding="utf-8")]
    
    results = []
    print("Running validation inference...")
    for i in tqdm(range(0, len(records), BATCH_SIZE)):
        chunk = records[i:i+BATCH_SIZE]
        tags_batch = tag_words_batch([r["tokens"] for r in chunk])
        for r, tags in zip(chunk, tags_batch):
            results.append({"id": r["id"], **extract(r["tokens"], tags)})
            
    # Save predictions
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved validation predictions to {OUTPUT_PATH}")
    
    # Run evaluation
    predictions_map = {p["id"]: p for p in results}
    report = evaluate_predictions(records, predictions_map)
    
    print("\n=== DEBERTA VALIDATION EVALUATION REPORT ===")
    print(f"Counterparty F1   : {report['counterparty_f1']:.4f}")
    print(f"Processor F1      : {report['processor_f1']:.4f}")
    print(f"Transaction Method: {report['transaction_method_f1']:.4f}")
    print(f"Recurring Flag F1 : {report['recurring_flag_f1']:.4f}")
    print(f"--------------------------------")
    print(f"Macro F1 Score    : {report['macro_f1']:.4f}")
    print("==========================================")
    return report

if __name__ == "__main__":
    evaluate_model_on_val()
