import json
import re

PRED_PATH = "predictions.json"
CLEAN_PRED_PATH = "predictions_clean.json"

# State abbreviations to strip from ends of fields
STATES = {
    "al", "ak", "az", "ar", "ca", "co", "ct", "de", "fl", "ga", "hi", "id", "il", "in", "ia", "ks", "ky", "la", "me",
    "md", "ma", "mi", "mn", "ms", "mo", "mt", "ne", "nv", "nh", "nj", "nm", "ny", "nc", "nd", "oh", "ok", "or", "pa",
    "ri", "sc", "sd", "tn", "tx", "ut", "vt", "va", "wa", "wv", "wi", "wy", "us", "usa"
}

# Words that should never be the sole content of counterparty/processor
CLEANUP_WORDS = {
    "withdrawal", "deposit", "check", "pos", "ach", "wire", "external", "transfer", 
    "payment", "fee", "fees", "debit", "credit", "card", "purchase", "point", "sale", 
    "return", "hold", "overdraft", "adjustment", "deposit", "mdeposit", "atm"
}

def clean_field_text(text, field_name):
    if not text:
        return ""
        
    # Split into tokens
    tokens = text.split()
    
    # 1. Deduplicate consecutive word sequences (e.g. "Square Inc Square Inc" -> "Square Inc")
    # Let's find repeating halves or repeating words
    n = len(tokens)
    if n >= 2:
        if n % 2 == 0:
            half = n // 2
            if tokens[:half] == tokens[half:]:
                tokens = tokens[:half]
        else:
            # Check if there is a single repeating word
            if len(set(tokens)) == 1:
                tokens = [tokens[0]]
                
    # 2. Strip common state and country location codes from the end (case-insensitive)
    while tokens:
        last_tok = tokens[-1].lower().strip(",.-#*() ")
        if last_tok in STATES:
            tokens.pop()
        else:
            break
            
    # 3. Strip leading/trailing filler punctuation
    cleaned_tokens = []
    for t in tokens:
        ct = t.strip(",.-#*()/ ")
        if ct:
            cleaned_tokens.append(ct)
            
    # 4. If the field consists entirely of transaction event words, make it empty
    if field_name == "counterparty":
        lower_tokens = [t.lower() for t in cleaned_tokens]
        # Check if all tokens are transaction event words
        if all(t in CLEANUP_WORDS for t in lower_tokens):
            return ""
            
    return " ".join(cleaned_tokens)

def postprocess_file(input_path, output_path):
    print(f"Post-processing predictions {input_path} -> {output_path}...")
    preds = json.load(open(input_path, "r", encoding="utf-8"))
    
    num_counterparty_cleared = 0
    num_deduped = 0
    
    for p in preds:
        old_c = p["counterparty"]
        old_p = p["processor"]
        
        # Clean fields
        p["counterparty"] = clean_field_text(p["counterparty"], "counterparty")
        p["processor"] = clean_field_text(p["processor"], "processor")
        p["transaction_method"] = clean_field_text(p["transaction_method"], "transaction_method")
        
        if old_c != p["counterparty"]:
            if not p["counterparty"]:
                num_counterparty_cleared += 1
            else:
                num_deduped += 1
                
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(preds, f, indent=2)
        
    print(f"  - Cleared {num_counterparty_cleared} false positive counterparties.")
    print(f"  - Deduplicated/cleaned {num_deduped} fields.")

if __name__ == "__main__":
    postprocess_file(PRED_PATH, CLEAN_PRED_PATH)
