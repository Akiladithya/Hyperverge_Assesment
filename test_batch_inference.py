import json
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

MODEL_DIR = "baseline_model"
TEST_PATH = "datasets/test.jsonl"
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
id2label = {i: l for i, l in enumerate(LABELS)}

def test_batch():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR).to(device)
    model.eval()
    
    # Load first 5 records of test set
    records = []
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
            if len(records) >= 5:
                break
                
    batch_tokens = [r["tokens"] for r in records]
    
    # 1. Single inference (batch size 1)
    single_results = []
    for tokens in batch_tokens:
        enc = tok([tokens], is_split_into_words=True, return_tensors="pt").to(device)
        with torch.no_grad():
            preds = model(**enc).logits.argmax(-1)[0].tolist()
        out, seen = ["O"] * len(tokens), set()
        for idx, w in enumerate(enc.word_ids(0)):
            if w is not None and w not in seen:
                out[w] = id2label[preds[idx]]
                seen.add(w)
        single_results.append(out)
        
    # 2. Batched inference (batch size 5)
    enc_batch = tok(
        batch_tokens,
        is_split_into_words=True,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=64
    ).to(device)
    with torch.no_grad():
        preds_batch = model(**enc_batch).logits.argmax(-1).tolist()
        
    batch_results = []
    for i, tokens in enumerate(batch_tokens):
        out, seen = ["O"] * len(tokens), set()
        for idx, w in enumerate(enc_batch.word_ids(i)):
            if w is not None and w not in seen:
                out[w] = id2label[preds_batch[i][idx]]
                seen.add(w)
        batch_results.append(out)
        
    # Compare
    for idx, r in enumerate(records):
        s_tags = single_results[idx]
        b_tags = batch_results[idx]
        print(f"Record ID: {r['id']}")
        print(f"Tokens   : {r['tokens']}")
        print(f"Single   : {s_tags}")
        print(f"Batched  : {b_tags}")
        print(f"Match    : {s_tags == b_tags}")
        print("-" * 50)

if __name__ == "__main__":
    test_batch()
