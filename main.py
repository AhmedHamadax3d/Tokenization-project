from transformers import AutoTokenizer

text = "I love artificial intelligence"

print("===== BERT Tokenization =====")

bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

bert_tokens = bert_tokenizer.tokenize(text)

bert_ids = bert_tokenizer.convert_tokens_to_ids(bert_tokens)

print("Tokens:", bert_tokens)
print("Token IDs:", bert_ids)


print("\n===== GPT-2 Tokenization =====")

gpt_tokenizer = AutoTokenizer.from_pretrained("gpt2")

gpt_tokens = gpt_tokenizer.tokenize(text)
gpt_ids = gpt_tokenizer.convert_tokens_to_ids(gpt_tokens)

print("Tokens:", gpt_tokens)
print("Token IDs:", gpt_ids)