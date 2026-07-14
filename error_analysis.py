import json
from collections import defaultdict, Counter

VAL_PATH = "datasets/val.jsonl"
VAL_PRED_PATH = "val_predictions.json"

def perform_error_analysis():
    # Load gold records
    gold_records = [json.loads(line) for line in open(VAL_PATH, "r", encoding="utf-8")]
    
    # Load validation predictions
    preds = json.load(open(VAL_PRED_PATH, "r", encoding="utf-8"))
    preds_map = {p["id"]: p for p in preds}
    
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
        
    errors_by_type = defaultdict(list)
    
    # Track statistics
    total_mismatches = 0
    total_cf1_errors = 0
    total_pf1_errors = 0
    total_mf1_errors = 0
    
    for row in gold_records:
        tx_id = row["id"]
        tokens = row["tokens"]
        tags = row["ner_tags"]
        original_desc = row["metadata"].get("original_description", " ".join(tokens))
        
        gold = extract_gold(tokens, tags)
        pred = preds_map.get(tx_id, {
            "counterparty": "",
            "processor": "",
            "transaction_method": "",
            "recurring_flag": ""
        })
        
        # Check for Counterparty mismatch
        g_c = gold["counterparty"].strip().lower()
        p_c = pred.get("counterparty", "").strip().lower()
        
        # Check for Processor mismatch
        g_p = gold["processor"].strip().lower()
        p_p = pred.get("processor", "").strip().lower()
        
        # Check for Transaction Method mismatch
        g_m = gold["transaction_method"].strip().lower()
        p_m = pred.get("transaction_method", "").strip().lower()
        
        has_error = False
        error_details = {
            "id": tx_id,
            "description": original_desc,
            "tokens": tokens,
            "gold": gold,
            "pred": pred
        }
        
        # 1. Counterparty vs Processor Confusion
        if g_c == p_p and g_c != "" and p_p != "":
            errors_by_type["counterparty_as_processor"].append(error_details)
            has_error = True
        elif g_p == p_c and g_p != "" and p_c != "":
            errors_by_type["processor_as_counterparty"].append(error_details)
            has_error = True
            
        # 2. Boundary / Partial Match Errors for Counterparty
        elif g_c != p_c:
            total_cf1_errors += 1
            has_error = True
            g_c_set = set(g_c.split())
            p_c_set = set(p_c.split())
            if g_c_set and p_c_set:
                if p_c_set.issubset(g_c_set):
                    errors_by_type["counterparty_partial_recall_miss"].append(error_details)
                elif g_c_set.issubset(p_c_set):
                    errors_by_type["counterparty_overprediction_superset"].append(error_details)
                else:
                    errors_by_type["counterparty_boundary_overlap"].append(error_details)
            elif g_c == "":
                errors_by_type["counterparty_false_positive"].append(error_details)
            elif p_c == "":
                errors_by_type["counterparty_false_negative"].append(error_details)
                
        # 3. Processor mismatch
        if g_p != p_p and not has_error:
            total_pf1_errors += 1
            has_error = True
            if g_p == "":
                errors_by_type["processor_false_positive"].append(error_details)
            elif p_p == "":
                errors_by_type["processor_false_negative"].append(error_details)
            else:
                errors_by_type["processor_boundary_mismatch"].append(error_details)
                
        # 4. Method mismatch
        if g_m != p_m and not has_error:
            total_mf1_errors += 1
            has_error = True
            if g_m == "":
                errors_by_type["method_false_positive"].append(error_details)
            elif p_m == "":
                errors_by_type["method_false_negative"].append(error_details)
            else:
                errors_by_type["method_boundary_mismatch"].append(error_details)
                
        if has_error:
            total_mismatches += 1
            
    print(f"Total validation annotation rows: {len(gold_records)}")
    print(f"Total rows with at least one field mismatch: {total_mismatches} ({total_mismatches/len(gold_records)*100:.2f}%)")
    print(f"  - Counterparty Mismatches: {total_cf1_errors}")
    print(f"  - Processor Mismatches   : {total_pf1_errors}")
    print(f"  - Method Mismatches      : {total_mf1_errors}")
    print("\n=== BREAKDOWN OF ERRORS BY CATEGORY ===")
    for err_type, errs in sorted(errors_by_type.items(), key=lambda x: len(x[1]), reverse=True):
        print(f"  - {err_type}: {len(errs)} occurrences")
        
    # Print sample errors for key categories
    categories_to_show = [
        "counterparty_partial_recall_miss", 
        "counterparty_overprediction_superset", 
        "counterparty_false_positive",
        "counterparty_false_negative",
        "processor_as_counterparty",
        "method_false_negative",
        "method_false_positive"
    ]
    
    for cat in categories_to_show:
        samples = errors_by_type[cat]
        if not samples:
            continue
        print(f"\n==========================================")
        print(f"SAMPLES OF ERROR CATEGORY: {cat.upper()} ({len(samples)} total)")
        print(f"==========================================")
        for i, s in enumerate(samples[:3]):
            print(f"Sample {i+1}:")
            print(f"  ID         : {s['id']}")
            print(f"  Description: {s['description']}")
            print(f"  Gold fields: {s['gold']}")
            print(f"  Pred fields: {s['pred']}")
            print()

if __name__ == "__main__":
    perform_error_analysis()
