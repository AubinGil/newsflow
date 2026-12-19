"""Export the cached EmbeddingGemma 2 text tower for NewsFlow mobile and desktop."""
import json
import os
from pathlib import Path

import numpy as np
import torch
from onnxruntime import InferenceSession
from onnxruntime.quantization import quantize_dynamic, QuantType
from tokenizers import Tokenizer
from transformers import EmbeddingGemma2Model

root = Path(os.environ['HF_HOME']) / 'hub/models--google--embeddinggemma-2/snapshots'
source = next(root.glob('*/model.safetensors')).parent
out = Path('encoder')
out.mkdir(exist_ok=True)
model_path = out / 'text.onnx'
raw = Path('build/text_fp32.onnx')
tokenizer = Tokenizer.from_file(str(source / 'tokenizer.json'))
sample = 'task: search result | query: rocket'
ids = torch.tensor([tokenizer.encode(sample).ids])
print(ids)

class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.text = EmbeddingGemma2Model.from_pretrained(
            source, attn_implementation='eager', local_files_only=True, use_kernels=False
        ).language_model.float().eval()

    def forward(self, tokens):
        # One short unpadded document at a time, well within the sliding window.
        masks = {'full_attention': None, 'sliding_attention': None}
        features = self.text(tokens, attention_mask=masks).last_hidden_state
        return torch.nn.functional.normalize(features.mean(1)[:, :256], dim=-1)

torch.set_num_threads(4)
with torch.no_grad():
    model = Encoder().eval()
    if not raw.exists():
        torch.onnx.export(model, (ids,), raw, input_names=['tokens'], output_names=['embedding'],
                          dynamic_axes={'tokens': {1: 'length'}}, opset_version=17, dynamo=False)
    if not model_path.exists():
        quantize_dynamic(str(raw), str(model_path), weight_type=QuantType.QInt8,
                         op_types_to_quantize=['MatMul','Gather'], per_channel=True)
    session = InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
    for text in [sample, 'title: Claude gets an update | text: The AI company launched new tools.', 'task: search result | query: Anthropic']:
        x = torch.tensor([tokenizer.encode(text).ids])
        y = session.run(None, {'tokens': x.numpy()})[0]
        ref = model.text(x).last_hidden_state.mean(1)[:, :256]
        cosine = float((torch.nn.functional.normalize(ref, dim=-1).numpy()*y).sum())
        print(text, cosine)
        assert np.isfinite(cosine) and cosine > .96
vocab = json.loads((source / 'tokenizer.json').read_text(encoding='utf8'))['model']
# Store integer token pairs to reduce parsing and memory use on mobile.
words = vocab['vocab']
import struct
with (out / 'bpe.bin').open('wb') as f:
    for a, b in vocab['merges']:
        f.write(struct.pack('<III', words[a], words[b], words[a+b]))
(out / 'chars.json').write_text(json.dumps({k:v for k,v in words.items() if len(k)==1 or k.startswith('<0x')}),encoding='utf8')

