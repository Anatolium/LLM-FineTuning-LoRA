# from transformers import AutoTokenizer
# tok = AutoTokenizer.from_pretrained("Vikhrmodels/Vikhr-Qwen-2.5-0.5B-Instruct")
# print("eos_token:", tok.eos_token)
# print("eos_token_id:", tok.eos_token_id)
# print("pad_token:", tok.pad_token)
# print("pad_token_id:", tok.pad_token_id)

from fine_tuning.train import preprocess_dataset, load_model_and_tokenizer
import json

model, tokenizer = load_model_and_tokenizer(
    "Vikhrmodels/Vikhr-Qwen-2.5-0.5B-Instruct",
    use_4bit=False,
    device="cpu"
)
with open("example_dataset.json", encoding="utf-8") as f:
    data = json.load(f)

ds = preprocess_dataset(data, tokenizer, max_length=256)

# Проверяем первый пример
ids = ds[0]["input_ids"]
labels = ds[0]["labels"]
print("Последние 5 input_ids:", ids[-5:])
print("Последние 5 labels:   ", labels[-5:])
print("eos_id в labels?", tokenizer.eos_token_id in labels)
print("pad_id в labels?", tokenizer.pad_token_id in labels)
print("Количество -100 в labels:", labels.count(-100))
