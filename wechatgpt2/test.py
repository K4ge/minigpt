from datasets import load_dataset

dataset = load_dataset(
    "thu-coai/lccc",
    "base",
    split="train",
    streaming=True,
    trust_remote_code=True
)

for i, x in enumerate(dataset):
    print(f"===== sample {i} =====")
    print(x)
    print()
    if i >= 25:
        break