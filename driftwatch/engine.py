import re
from contextlib import contextmanager

import torch

from driftwatch import config  # sets HF_HOME before transformers is imported

from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

LONG_FACTOR = 2
# Thai, kana, CJK ideographs, Hangul.
ODD_CHARS = re.compile("[฀-๿぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]")


class Engine:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID, revision=config.REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_ID, revision=config.REVISION, dtype=torch.float32
        ).eval()
        self.eos_id = self.tokenizer.eos_token_id
        self.odd_ids = [i for i in range(len(self.tokenizer)) if ODD_CHARS.search(self.decode([i]))]
        self._rotary = self.model.model.rotary_emb
        self._normal_inv_freq = self._rotary.inv_freq
        # Linear rope scaling: the same frequencies divided by the factor.
        self._long_inv_freq = self._normal_inv_freq / LONG_FACTOR

    def encode(self, prompt: str) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def stream(self, ids, long_context: bool = False) -> "Stream":
        return Stream(self, ids, long_context)

    def all_logits(self, ids, long_context: bool = False) -> torch.Tensor:
        return self._forward(ids, long_context)

    @torch.inference_mode()
    def _forward(self, ids, long_context, cache=None) -> torch.Tensor:
        with self._rope(long_context):
            out = self.model(
                torch.tensor([ids]), cache=cache, use_cache=cache is not None
            )
        return out.logits[0]

    @contextmanager
    def _rope(self, long_context):
        if long_context:
            self._rotary.inv_freq = self._long_inv_freq
        try:
            yield
        finally:
            self._rotary.inv_freq = self._normal_inv_freq


class Stream:
    """Key-value cached generation: read next_logits(), then push() the chosen token."""

    def __init__(self, engine: Engine, ids, long_context: bool):
        self._engine = engine
        self._long_context = long_context
        self._cache = DynamicCache(config=engine.model.config)
        self._feed(ids)

    def next_logits(self) -> torch.Tensor:
        return self._logits

    def push(self, token: int):
        self._feed([token])

    def _feed(self, ids):
        self._logits = self._engine._forward(ids, self._long_context, self._cache)[-1]
