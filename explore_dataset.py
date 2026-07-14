import json
import numpy as np
from collections import Counter, defaultdict

TRAIN_PATH = "datasets/train.jsonl"
VAL_PATH = "datasets/val.jsonl"

def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def analyze_dataset(name, rows):
    print(f"=== ANALYSIS OF {name.upper()} DATASET ===")
    total_rows = len(rows)
    print(f"Total Rows: {total_rows}")
    
    # ID tracking
    ids = [r["id"] for r in rows]
    unique_ids = set(ids)
    num_unique = len(unique_ids)
    print(f"Unique Transaction IDs: {num_unique}")
    
    id_counts = Counter(ids)
    counts_dist = Counter(id_counts.values())
    print("Frequency distribution of transaction IDs (count of annotations per ID):")
    for cnt, occurrences in sorted(counts_dist.items()):
        print(f"  - {cnt} annotations: {occurrences} transactions")
        
    # Sequence Length Stats
    seq_lengths = [len(r["tokens"]) for r in rows]
    print("Sequence Length Statistics (number of tokens per description):")
    print(f"  - Min: {np.min(seq_lengths)}")
    print(f"  - Max: {np.max(seq_lengths)}")
    print(f"  - Mean: {np.mean(seq_lengths):.2f}")
    print(f"  - Median: {np.median(seq_lengths)}")
    print(f"  - Std Dev: {np.std(seq_lengths):.2f}")
    
    # Token frequencies
    all_tokens = []
    for r in rows:
        all_tokens.extend(r["tokens"])
    num_total_tokens = len(all_tokens)
    unique_tokens = set(all_tokens)
    print(f"Tokens Statistics:")
    print(f"  - Total word tokens: {num_total_tokens}")
    print(f"  - Unique words: {len(unique_tokens)}")
    
    # Label frequencies
    all_labels = []
    has_labels = "ner_tags" in rows[0]
    if has_labels:
        for r in rows:
            all_labels.extend(r["ner_tags"])
        label_counts = Counter(all_labels)
        print("Label frequencies (token-level):")
        for label, count in sorted(label_counts.items(), key=lambda x: x[1], reverse=True):
            pct = count / num_total_tokens * 100
            print(f"  - {label}: {count} ({pct:.2f}%)")
            
        # Class presence at transaction level
        tx_has_label = defaultdict(int)
        for r in rows:
            unique_tx_labels = set(r["ner_tags"])
            for label in unique_tx_labels:
                tx_has_label[label] += 1
        print("Class presence (percentage of rows containing at least one token of this class):")
        for label, count in sorted(tx_has_label.items(), key=lambda x: x[1], reverse=True):
            pct = count / total_rows * 100
            print(f"  - {label}: {count} rows ({pct:.2f}%)")
            
    print()
    return id_counts, has_labels

def analyze_annotators(rows):
    print("=== ANNOTATOR AGREEMENT ANALYSIS (TRAIN) ===")
    # Group rows by ID
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["id"]].append(r)
        
    total_tx = len(by_id)
    strict_match = 0
    token_total = 0
    token_match = 0
    
    # For tracking label disagreements
    disagreement_pairs = Counter()
    disagreement_by_class = Counter()
    
    # For field-level extraction agreement
    FIELD = {
        "COUNTERPARTY_NAME": "counterparty", 
        "PROCESSOR": "processor",
        "TRANSACTION_METHOD": "transaction_method", 
        "BANK_SERVICE_EVENT": "bank_service_event",
        "RECURRING_FLAG": "recurring_flag"
    }
    
    def extract_fields(tokens, tags):
        rec = {v: [] for v in FIELD.values()}
        for tok, tag in zip(tokens, tags):
            b = tag[2:] if tag.startswith("I-") else "O"
            if b in FIELD:
                rec[FIELD[b]].append(tok)
        return {k: " ".join(v) for k, v in rec.items()}
        
    field_agreement = defaultdict(int)
    
    for tx_id, annotations in by_id.items():
        if len(annotations) != 2:
            continue
        
        ann1, ann2 = annotations[0], annotations[1]
        t1, t2 = ann1["tokens"], ann2["tokens"]
        tags1, tags2 = ann1["ner_tags"], ann2["ner_tags"]
        
        # Verify tokens are identical
        if t1 != t2:
            print(f"Mismatch in tokens for transaction {tx_id}!")
            continue
            
        # Sequence-level strict match
        if tags1 == tags2:
            strict_match += 1
            
        # Token-level match
        for idx in range(len(tags1)):
            lbl1 = tags1[idx]
            lbl2 = tags2[idx]
            token_total += 1
            if lbl1 == lbl2:
                token_match += 1
            else:
                pair = tuple(sorted([lbl1, lbl2]))
                disagreement_pairs[pair] += 1
                disagreement_by_class[lbl1] += 1
                disagreement_by_class[lbl2] += 1
                
        # Field-level extraction agreement
        f1 = extract_fields(t1, tags1)
        f2 = extract_fields(t2, tags2)
        for field in FIELD.values():
            if f1[field] == f2[field]:
                field_agreement[field] += 1
                
    print(f"Strict Sequence-level Agreement: {strict_match}/{total_tx} ({strict_match/total_tx*100:.2f}%)")
    print(f"Token-level Agreement: {token_match}/{token_total} ({token_match/token_total*100:.2f}%)")
    print("Field Extraction Agreement Rates (Exact match on extracted text):")
    for field in FIELD.values():
        rate = field_agreement[field] / total_tx * 100
        print(f"  - {field}: {field_agreement[field]}/{total_tx} ({rate:.2f}%)")
        
    print("Top 10 Token-level Label Disagreements (Pairs):")
    for pair, count in disagreement_pairs.most_common(10):
        print(f"  - {pair[0]} vs {pair[1]}: {count} times")
        
    print("Disagreement Contributions by Class (number of times the class was involved in a disagreement):")
    for lbl, count in disagreement_by_class.most_common():
        print(f"  - {lbl}: {count} times")
        
    print("\nAnnotators active in training:")
    annotators = Counter([r["annotator_id"] for r in rows])
    for ann, count in annotators.most_common():
        print(f"  - {ann}: {count} annotations")
    print()

def analyze_metadata(rows):
    print("=== METADATA ANALYSIS ===")
    banks = Counter([r["metadata"].get("bank") for r in rows if "metadata" in r])
    tx_types = Counter([r["metadata"].get("transaction_type") for r in rows if "metadata" in r])
    amounts = [float(r["metadata"].get("amount", 0)) for r in rows if "metadata" in r and r["metadata"].get("amount") is not None]
    dates = [r["metadata"].get("date") for r in rows if "metadata" in r and r["metadata"].get("date") is not None]
    
    print(f"Unique Banks: {len(banks)}")
    print("Top 10 Banks:")
    for bank, count in banks.most_common(10):
        print(f"  - {bank}: {count}")
        
    print("Transaction Types:")
    for txtype, count in tx_types.items():
        print(f"  - {txtype}: {count}")
        
    if amounts:
        print("Transaction Amounts:")
        print(f"  - Min: ${np.min(amounts):.2f}")
        print(f"  - Max: ${np.max(amounts):.2f}")
        print(f"  - Mean: ${np.mean(amounts):.2f}")
        print(f"  - Median: ${np.median(amounts):.2f}")
        
    if dates:
        dates_sorted = sorted([d for d in dates if d])
        if dates_sorted:
            print(f"Date Range: {dates_sorted[0]} to {dates_sorted[-1]}")
            
    # Correlation of Transaction Type with Label presence
    print("Label Presence by Transaction Type:")
    lbl_by_type = defaultdict(Counter)
    for r in rows:
        ttype = r["metadata"].get("transaction_type", "UNKNOWN")
        for lbl in set(r["ner_tags"]):
            lbl_by_type[ttype][lbl] += 1
            
    for ttype, counts in lbl_by_type.items():
        print(f"  For {ttype}:")
        total_type_rows = sum(1 for r in rows if r["metadata"].get("transaction_type") == ttype)
        for lbl, count in sorted(counts.items(), key=lambda x: x[1], reverse=True):
            pct = count / total_type_rows * 100
            print(f"    - {lbl}: {count} rows ({pct:.2f}%)")
    print()

if __name__ == "__main__":
    train_rows = load_jsonl(TRAIN_PATH)
    val_rows = load_jsonl(VAL_PATH)
    
    analyze_dataset("train", train_rows)
    analyze_dataset("val", val_rows)
    
    analyze_annotators(train_rows)
    analyze_metadata(train_rows)
