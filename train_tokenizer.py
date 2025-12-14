from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

ds = load_dataset("krishnAbadikelA/pair_tamil_malayalam_ipa_transcription", split="train")

def text_iterator():
    for ex in ds:
        yield ex["phonemes"]

vocab_size = 50000
special_tokens = ["<|endoftext|>", "<|unk|>"]

tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
tokenizer.pre_tokenizer = Whitespace()
trainer = BpeTrainer(vocab_size=vocab_size, special_tokens=special_tokens)
tokenizer.train_from_iterator(text_iterator(), trainer=trainer)


tokenizer.post_processor = TemplateProcessing(
    single="$A <|endoftext|>",
    pair="$A <|endoftext|> $B:1 <|endoftext|>:1",
    special_tokens=[("<|endoftext|>", tokenizer.token_to_id("<|endoftext|>"))],
)

# Save tokenizer
tokenizer.save("/fs/scratch/PAS2836/krishnakb/tokenizers/tam_mal_ipa/bpe-tam-mal-ipa.json")
print("Tokenizer saved successfully!")
