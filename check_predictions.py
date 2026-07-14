import json
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

MODEL_DIR = "baseline_model"
TEST_PATH = "datasets/test.jsonl"
PRED_PATH = "predictions.json"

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

def check():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model from {MODEL_DIR} on {device}...")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()
    
    # Load first 10 records of test set
    records = []
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
            if len(records) >= 10:
                break
                
    # Load predictions.json
    preds = json.load(open(PRED_PATH, "r", encoding="utf-8"))
    preds_map = {p["id"]: p for p in preds}
    
    print("\n--- COMPARISON FOR FIRST 10 TEST RECORDS ---")
    for r in records:
        tx_id = r["id"]
        tokens = r["tokens"]
        desc = r["metadata"]["original_description"]
        
        # Predict on tokens
        enc = tok([tokens], is_split_into_words=True, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            preds_tags_ids = logits.argmax(-1)[0].tolist()
            
        # Map subword tags to word tags
        word_ids = enc.word_ids(0)
        tags = ["O"] * len(tokens)
        seen = set()
        for idx, w in enumerate(word_ids):
            if w is not None and w not in seen:
                tags[w] = id2label[preds_tags_ids[idx]]
                seen.add(w)
                
        fresh_pred = extract(tokens, tags)
        stored_pred = preds_map.get(tx_id, {})
        
        print(f"ID         : {tx_id}")
        print(f"Description: {desc}")
        print(f"Tokens/Tags: {list(zip(tokens, tags))}")
        print(f"Fresh Pred : {fresh_pred}")
        print(f"Stored Pred: {stored_pred}")
        print("-" * 50)

if __name__ == "__main__":
    check()
