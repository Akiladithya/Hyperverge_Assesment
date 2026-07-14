import json

TRAIN_PATH = "datasets/train.jsonl"
VAL_PATH = "datasets/val.jsonl"

CLEAN_TRAIN_PATH = "datasets/train_clean.jsonl"
CLEAN_VAL_PATH = "datasets/val_clean.jsonl"

def is_recurring_token(tok):
    clean = tok.lower().strip(",.-#*() ")
    
    # Exact matches
    exact_kws = {
        "recur", "recurring", "recurrence", "recurring_flag", "recurring-payment",
        "preauthorized", "pre-authorized", "preauth", "pre-auth",
        "autopay", "autodebit", "auto-pay", "auto-debit", "auto-debits", "autopayments",
        "automatic", "automatically", "auto-approved", "autoapproved",
        "subscription", "subscriptions", "subscr",
        "billpay", "bill-pay"
    }
    if clean in exact_kws:
        return True
        
    # Starts with prefix
    prefixes = ["auto-", "pre-auth", "recur-"]
    for p in prefixes:
        if clean.startswith(p):
            return True
            
    # Exact word match for auto (avoiding autozone, automotive)
    if clean == "auto":
        return True
        
    # Words starting with recur
    if clean.startswith("recur"):
        return True
        
    return False

def clean_file(input_path, output_path):
    print(f"Cleaning {input_path} -> {output_path}...")
    num_changed_rows = 0
    num_changed_tokens = 0
    
    rows = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                
    for row in rows:
        tokens = row["tokens"]
        tags = row["ner_tags"]
        row_changed = False
        
        for idx, tok in enumerate(tokens):
            if is_recurring_token(tok):
                # Tag it as recurring flag if it's not already
                if tags[idx] != "I-RECURRING_FLAG":
                    tags[idx] = "I-RECURRING_FLAG"
                    num_changed_tokens += 1
                    row_changed = True
                    
        if row_changed:
            num_changed_rows += 1
            
    with open(output_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
            
    print(f"  - Changed {num_changed_tokens} tokens across {num_changed_rows} out of {len(rows)} rows.")

if __name__ == "__main__":
    clean_file(TRAIN_PATH, CLEAN_TRAIN_PATH)
    clean_file(VAL_PATH, CLEAN_VAL_PATH)
