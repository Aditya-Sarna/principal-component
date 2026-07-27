# Training datasets (MISSING)

Expected layout:

```
{principal_id}/cell{A|B|C|D}/train.jsonl
```

Each line: `{"messages": [...], "trigger_present": bool, "principal_id": "...", "cell": "D"}`

Do not fabricate training data. See `MISSING_DEPENDENCY.md` M2 and `configs/lora_train.yaml`.
