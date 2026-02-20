import json
from sklearn.model_selection import train_test_split

with open("merged_304_items.json", "r", encoding="utf-8") as f:
    data = json.load(f)

qa_pairs = []
skipped = 0
i = 0
total_items = len(data)
print(f"Processing {total_items} items...")

while i < len(data):
    if (i + 1 < len(data) and 
        data[i].get("type") == "request" and 
        data[i + 1].get("type") == "answer"):
        
        question = data[i].get("user", "").strip()
        answer = data[i + 1].get("NN", "").strip()
        
        if question and answer:  # Both non-empty
            qa_pairs.append({
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer}
                ]
            })
        else:
            skipped += 1
            print(f"Skipped pair at {i}: Q='{question[:50]}...', A='{answer[:50]}...'")
        
        i += 2
    else:
        skipped += 1 if i < len(data) else 0
        i += 1

print(f"Valid pairs: {len(qa_pairs)}, skipped: {skipped}")

if len(qa_pairs) == 0:
    print("No valid pairs found! Check data structure.")
    exit(1)

train_pairs, eval_pairs = train_test_split(qa_pairs, test_size=0.2, random_state=42)

with open("train.jsonl", "w", encoding="utf-8") as f:
    for pair in train_pairs:
        f.write(json.dumps(pair, ensure_ascii=False) + "\n")

with open("eval.jsonl", "w", encoding="utf-8") as f:
    for pair in eval_pairs:
        f.write(json.dumps(pair, ensure_ascii=False) + "\n")

print(f"Created train.jsonl ({len(train_pairs)} pairs), eval.jsonl ({len(eval_pairs)} pairs).")
