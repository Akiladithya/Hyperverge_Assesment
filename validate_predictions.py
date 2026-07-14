import json

PRED_PATH = "predictions.json"
TEST_PATH = "datasets/test.jsonl"

def validate():
    print(f"Validating {PRED_PATH} against {TEST_PATH}...")
    
    # 1. Load predictions
    try:
        with open(PRED_PATH, "r", encoding="utf-8") as f:
            preds = json.load(f)
    except Exception as e:
        print(f"ERROR: Failed to parse predictions.json: {e}")
        return False
        
    # 2. Check structure is list of dicts
    if not isinstance(preds, list):
        print("ERROR: predictions.json is not a JSON list!")
        return False
        
    print(f"  - Total records in predictions: {len(preds)}")
    if len(preds) != 10000:
        print(f"ERROR: Expected exactly 10,000 records, got {len(preds)}")
        return False
        
    # 3. Load test set IDs
    try:
        test_ids = []
        with open(TEST_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    test_ids.append(row["id"])
    except Exception as e:
        print(f"ERROR: Failed to load test.jsonl: {e}")
        return False
        
    print(f"  - Total records in test set: {len(test_ids)}")
    if len(test_ids) != 10000:
        print(f"WARNING: test.jsonl has {len(test_ids)} lines instead of 10000!")
        
    test_ids_set = set(test_ids)
    
    # 4. Check IDs match, uniqueness and fields
    pred_ids_seen = set()
    scored_fields = {"counterparty", "processor", "transaction_method", "recurring_flag"}
    
    missing_fields_count = 0
    extra_fields_count = 0
    id_mismatches = 0
    
    for idx, p in enumerate(preds):
        if not isinstance(p, dict):
            print(f"ERROR: Record at index {idx} is not a dictionary!")
            return False
            
        if "id" not in p:
            print(f"ERROR: Record at index {idx} is missing the 'id' key!")
            return False
            
        tx_id = p["id"]
        
        # Check duplicate ID
        if tx_id in pred_ids_seen:
            print(f"ERROR: Duplicate ID found in predictions: {tx_id}")
            return False
        pred_ids_seen.add(tx_id)
        
        # Check ID is in test set
        if tx_id not in test_ids_set:
            if id_mismatches < 5:
                print(f"ERROR: Predicted ID is not in test set: {tx_id}")
            id_mismatches += 1
            
        # Check scored fields exist
        missing_keys = scored_fields - set(p.keys())
        if missing_keys:
            if missing_fields_count < 5:
                print(f"ERROR: Record {tx_id} is missing fields: {missing_keys}")
            missing_fields_count += len(missing_keys)
            
    if id_mismatches > 0:
        print(f"ERROR: Total ID mismatches with test set: {id_mismatches}")
        return False
        
    if missing_fields_count > 0:
        print(f"ERROR: Total missing fields across all records: {missing_fields_count}")
        return False
        
    # Check if there are any missing IDs from the test set in predictions
    missing_ids = test_ids_set - pred_ids_seen
    if missing_ids:
        print(f"ERROR: Predictions are missing {len(missing_ids)} IDs from the test set!")
        if len(missing_ids) < 5:
            print(f"  Missing IDs: {missing_ids}")
        return False
        
    print("\nSUCCESS: All validations passed!")
    print(f"  - Exactly 10,000 unique records matched with test IDs.")
    print(f"  - All 4 scored fields present in all records.")
    return True

if __name__ == "__main__":
    validate()
