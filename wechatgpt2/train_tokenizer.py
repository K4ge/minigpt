from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from tokenizers.normalizers import NFKC

DATA_PATH = "data/texts/trian_date.txt"
TOKENIZER_PATH = "data/texts/my_tokenizer.json"

tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
tokenizer.normalizer = NFKC()
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=8000,
    min_frequency=2,
    special_tokens=["[PAD]", "[UNK]", "[BOS]", "<EOS>"]
)

tokenizer.train([DATA_PATH], trainer)
tokenizer.save(TOKENIZER_PATH)

print("tokenizer 训练完成并已保存！")
print("vocab size =", tokenizer.get_vocab_size())
print("eos token id =", tokenizer.token_to_id("<EOS>"))
print("pad token id =", tokenizer.token_to_id("[PAD]"))