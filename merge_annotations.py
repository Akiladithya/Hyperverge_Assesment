import json
from collections import defaultdict

CLEAN_TRAIN_PATH = "datasets/train_clean.jsonl"
CLEAN_VAL_PATH = "datasets/val_clean.jsonl"

CONSENSUS_TRAIN_PATH = "datasets/train_consensus.jsonl"
CONSENSUS_VAL_PATH = "datasets/val_consensus.jsonl"

# Priority list for resolving disagreements (higher index = higher priority)
PRIORITY = [
    "O",
    "I-FILLER_WORD",
    "I-SEPARATOR_PUNCTUATION",
    "I-BANK_SERVICE_EVENT",
    "I-RECURRING_FLAG",
    "I-TRANSACTION_METHOD",
    "I-PROCESSOR",
    "I-COUNTERPARTY_NAME"
]
priority_map = {tag: i for i, tag in enumerate(PRIORITY)}

def resolve_tag(tag1, tag2):
    p1 = priority_map.get(tag1, 0)
    p2 = priority_map.get(tag2, 0)
    return tag1 if p1 >= p2 else tag2

def merge_file(input_path, output_path):
    print(f"Merging annotations for {input_path} -> {output_path}...")
    
    # Load all records
    by_id = defaultdict(list)
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                by_id[row["id"]].append(row)
                
    consensus_rows = []
    num_resolved_tokens = 0
    total_tokens = 0
    
    for tx_id, rows in by_id.items():
        if len(rows) != 2:
            # If there's only 1 annotation (shouldn't happen in train/val), just keep it
            consensus_rows.append(rows[0])
            continue
            
        r1, r2 = rows[0], rows[1]
        tokens = r1["tokens"]
        tags1, tags2 = r1["ner_tags"], r2["ner_tags"]
        
        merged_tags = []
        for idx in range(len(tokens)):
            t1 = tags1[idx]
            t2 = tags2[idx]
            total_tokens += 1
            
            if t1 == t2:
                merged_tags.append(t1)
            else:
                merged_tags.append(resolve_tag(t1, t2))
                num_resolved_tokens += 1
                
        # Build consensus row (keep annotator ID as 'consensus')
        merged_row = r1.copy()
        merged_row["annotator_id"] = "consensus"
        merged_row["ner_tags"] = merged_tags
        consensus_rows.append(merged_row)
        
    with open(output_path, "w", encoding="utf-8") as f:
        for row in consensus_rows:
            f.write(json.dumps(row) + "\n")
            
    pct_disagreement = num_resolved_tokens / total_tokens * 100
    print(f"  - Merged {len(by_id)} unique transactions (from {len(rows)*len(by_id)} rows).")
    print(f"  - Resolved disagreements on {num_resolved_tokens}/{total_tokens} tokens ({pct_disagreement:.2f}%).")

if __name__ == "__main__":
    merge_file(CLEAN_TRAIN_PATH, CONSENSUS_TRAIN_PATH)
    merge_file(CLEAN_VAL_PATH, CONSENSUS_VAL_PATH)
