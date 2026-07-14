import json
from collections import Counter

def calculate_token_f1(gold_str, pred_str):
    """
    Computes token-level bag-of-words Precision, Recall, and F1.
    Case- and whitespace-insensitive.
    """
    gold_tokens = [w for w in gold_str.lower().split() if w]
    pred_tokens = [w for w in pred_str.lower().split() if w]
    
    if not gold_tokens and not pred_tokens:
        return 1.0, 1.0, 1.0  # both empty -> perfect match
    if not gold_tokens or not pred_tokens:
        return 0.0, 0.0, 0.0  # one empty, one not -> zero match
        
    gold_counter = Counter(gold_tokens)
    pred_counter = Counter(pred_tokens)
    
    # Intersection of multisets
    intersection = sum((gold_counter & pred_counter).values())
    
    precision = intersection / len(pred_tokens)
    recall = intersection / len(gold_tokens)
    
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
        
    return f1, precision, recall

def calculate_presence_metrics(gold_exists_list, pred_exists_list):
    """
    Computes binary presence Precision, Recall, and F1.
    """
    tp = 0
    fp = 0
    fn = 0
    tn = 0
    
    for g, p in zip(gold_exists_list, pred_exists_list):
        if g and p:
            tp += 1
        elif not g and p:
            fp += 1
        elif g and not p:
            fn += 1
        else:
            tn += 1
            
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if tp + fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if tp + fp == 0 else 0.0)
    
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
        
    return f1, precision, recall

def evaluate_predictions(gold_records, predictions):
    """
    gold_records: list of dicts from train.jsonl / val.jsonl (containing 'id', 'tokens', 'ner_tags')
    predictions: dict mapping transaction_id -> dict of field predictions:
                 {'counterparty': str, 'processor': str, 'transaction_method': str, 'recurring_flag': str}
    """
    FIELD_MAP = {
        "COUNTERPARTY_NAME": "counterparty", 
        "PROCESSOR": "processor",
        "TRANSACTION_METHOD": "transaction_method", 
        "BANK_SERVICE_EVENT": "bank_service_event",
        "RECURRING_FLAG": "recurring_flag"
    }
    
    def extract_gold(tokens, tags):
        rec = {v: [] for v in FIELD_MAP.values()}
        for tok, tag in zip(tokens, tags):
            b = tag[2:] if tag.startswith("I-") else "O"
            if b in FIELD_MAP:
                rec[FIELD_MAP[b]].append(tok)
        return {k: " ".join(v) for k, v in rec.items()}
        
    # We will evaluate against each annotation row in gold_records
    results = []
    
    # Store lists for presence metric of recurring flag
    gold_recurrings = []
    pred_recurrings = []
    
    # Store token F1s
    counterparty_f1s = []
    processor_f1s = []
    method_f1s = []
    
    for row in gold_records:
        tx_id = row["id"]
        tokens = row["tokens"]
        tags = row["ner_tags"]
        
        gold_fields = extract_gold(tokens, tags)
        
        # Get prediction (default to empty strings if not predicted)
        pred_fields = predictions.get(tx_id, {
            "counterparty": "",
            "processor": "",
            "transaction_method": "",
            "recurring_flag": ""
        })
        
        # Compute Token-level F1s
        cf1, _, _ = calculate_token_f1(gold_fields["counterparty"], pred_fields.get("counterparty", ""))
        pf1, _, _ = calculate_token_f1(gold_fields["processor"], pred_fields.get("processor", ""))
        mf1, _, _ = calculate_token_f1(gold_fields["transaction_method"], pred_fields.get("transaction_method", ""))
        
        counterparty_f1s.append(cf1)
        processor_f1s.append(pf1)
        method_f1s.append(mf1)
        
        # Compute Presence indicators for recurring flag
        gold_recurrings.append(len(gold_fields["recurring_flag"].strip()) > 0)
        pred_recurrings.append(len(pred_fields.get("recurring_flag", "").strip()) > 0)
        
    # Calculate averages
    mean_cf1 = sum(counterparty_f1s) / len(counterparty_f1s)
    mean_pf1 = sum(processor_f1s) / len(processor_f1s)
    mean_mf1 = sum(method_f1s) / len(method_f1s)
    
    # Presence metrics for recurring_flag
    rf1, rprec, rrec = calculate_presence_metrics(gold_recurrings, pred_recurrings)
    
    # Macro F1
    macro_f1 = (mean_cf1 + mean_pf1 + mean_mf1 + rf1) / 4.0
    
    report = {
        "counterparty_f1": mean_cf1,
        "processor_f1": mean_pf1,
        "transaction_method_f1": mean_mf1,
        "recurring_flag_f1": rf1,
        "macro_f1": macro_f1
    }
    
    return report

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python local_evaluator.py <gold_jsonl_path> <predictions_json_path>")
        sys.exit(1)
        
    gold_path = sys.argv[1]
    pred_path = sys.argv[2]
    
    # Load gold records
    gold_records = [json.loads(line) for line in open(gold_path, "r", encoding="utf-8")]
    
    # Load predictions (list of dicts containing 'id', and the fields)
    pred_list = json.load(open(pred_path, "r", encoding="utf-8"))
    predictions = {p["id"]: p for p in pred_list}
    
    report = evaluate_predictions(gold_records, predictions)
    
    print("\n=== LOCAL EVALUATION REPORT ===")
    print(f"Counterparty F1   : {report['counterparty_f1']:.4f}")
    print(f"Processor F1      : {report['processor_f1']:.4f}")
    print(f"Transaction Method: {report['transaction_method_f1']:.4f}")
    print(f"Recurring Flag F1 : {report['recurring_flag_f1']:.4f}")
    print(f"--------------------------------")
    print(f"Macro F1 Score    : {report['macro_f1']:.4f}")
    print("================================")
