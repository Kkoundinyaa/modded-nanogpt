from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

vocab_path  = "/fs/scratch/PAS2836/krishnakb/ipa_gpt_pair/tokenizers/bpe-ipa-number-preservation-vocab.json"
merges_path = "/fs/scratch/PAS2836/krishnakb/ipa_gpt_pair/tokenizers/bpe-ipa-number-preservation-merges.txt"

tok = Tokenizer(BPE.from_file(vocab_path, merges_path))
tok.pre_tokenizer = Whitespace()

eot_token = "<|endoftext|>"
if eot_token in tok.get_vocab():
    eot_id = tok.token_to_id(eot_token)
else:
    eot_id = tok.add_special_tokens([eot_token])   # returns int in your version

# 👇 use a list of (token, id) pairs — works on all releases
tok.post_processor = TemplateProcessing(
    single=f"$A {eot_token}",
    pair=f"$A {eot_token} $B:1 {eot_token}:1",
    special_tokens=[(eot_token, eot_id)],
)

out_path = "/fs/scratch/PAS2836/krishnakb/ipa_gpt_pair/tokenizers/bpe-ipa-number-preservation.json"
tok.save(out_path)
print(f"✅ Saved merged tokenizer: {out_path}")