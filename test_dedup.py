import json
from collections import Counter
from local_evaluator import evaluate_predictions

VAL_PATH = "datasets/val.jsonl"
VAL_PRED_PATH = "val_predictions.json"

def deduplicate_words(s):
    # Split into words, keep unique in order
    words = s.split()
    seen = set()
    unique_words = []
    for w in words:
        if w not in seen:
            unique_words.append(w)
            seen.add(w)
    return " ".join(unique_words)

def deduplicate_predictions(pred_path):
    preds = json.load(open(pred_path, "r", encoding="utf-8"))
    
    # 1. Base Score
    preds_map = {p["id"]: p for p in preds}
    gold_records = [json.loads(line) for line in open(VAL_PATH, "r", encoding="utf-8")]
    
    report_base = evaluate_predictions(gold_records, preds_map)
    print("\n--- BASELINE SCORE (With duplicates) ---")
    print(f"Counterparty F1   : {report_base['counterparty_f1']:.4f}")
    print(f"Processor F1      : {report_base['processor_f1']:.4f}")
    print(f"Transaction Method: {report_base['transaction_method_f1']:.4f}")
    print(f"Macro F1 Score    : {report_base['macro_f1']:.4f}")
    
    # 2. Score with word-level deduplication
    dedup_preds = []
    for p in preds:
        dp = p.copy()
        dp["counterparty"] = deduplicate_words(p["counterparty"])
        dp["processor"] = deduplicate_words(p["processor"])
        dp["transaction_method"] = deduplicate_words(p["transaction_method"])
        dedup_preds.append(dp)
        
    dedup_preds_map = {p["id"]: p for p in dedup_preds}
    report_dedup = evaluate_predictions(gold_records, dedup_preds_map)
    print("\n--- DEDUPLICATED SCORE (Word-level) ---")
    print(f"Counterparty F1   : {report_dedup['counterparty_f1']:.4f}")
    print(f"Processor F1      : {report_dedup['processor_f1']:.4f}")
    print(f"Transaction Method: {report_dedup['transaction_method_f1']:.4f}")
    print(f"Macro F1 Score    : {report_dedup['macro_f1']:.4f}")
    
    # 3. Deduplicate only consecutive words
    def dedup_consecutive(s):
        words = s.split()
        res = []
        for w in words:
            if not res or res[-1] != w:
                res.append(w)
        return " ".join(res)
        
    consec_preds = []
    for p in preds:
        cp = p.copy()
        cp["counterparty"] = dedup_consecutive(p["counterparty"])
        cp["processor"] = dedup_consecutive(p["processor"])
        cp["transaction_method"] = dedup_consecutive(p["transaction_method"])
        consec_preds.append(cp)
        
    consec_preds_map = {p["id"]: p for p in consec_preds}
    report_consec = evaluate_predictions(gold_records, consec_preds_map)
    print("\n--- DEDUPLICATED SCORE (Consecutive-only) ---")
    print(f"Counterparty F1   : {report_consec['counterparty_f1']:.4f}")
    print(f"Processor F1      : {report_consec['processor_f1']:.4f}")
    print(f"Transaction Method: {report_consec['transaction_method_f1']:.4f}")
    print(f"Macro F1 Score    : {report_consec['macro_f1']:.4f}")

if __name__ == "__main__":
    deduplicate_predictions(VAL_PRED_PATH)
