# Builds a tiny random Olmo3 checkpoint for tests, mirroring
# optimum-intel-internal-testing/tiny-random-olmo2 (same sizes and tokenizer).
import shutil
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import Olmo3Config, Olmo3ForCausalLM

out = sys.argv[1] if len(sys.argv) > 1 else "tiny-random-olmo3"
base = "optimum-intel-internal-testing/tiny-random-olmo2"
torch.manual_seed(42)
config = Olmo3Config(
    vocab_size=100352,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=4,  # default layer_types -> 3 sliding_attention layers + 1 full_attention layer
    num_attention_heads=4,
    num_key_value_heads=4,
    max_position_embeddings=4096,
    sliding_window=8,  # small window so that test sequences exceed it
    rms_norm_eps=1e-6,
    eos_token_id=100257,
    pad_token_id=100277,
)
Olmo3ForCausalLM(config).save_pretrained(out)
# Copy the tokenizer files as-is (not re-saved) so they load with transformers 4.57 and 5.x alike.
base_dir = Path(snapshot_download(base))
for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"):
    shutil.copy(base_dir / name, Path(out) / name)
print(config.layer_types)
