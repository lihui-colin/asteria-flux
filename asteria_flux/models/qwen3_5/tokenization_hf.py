"""Local tokenizer.json and chat-template loading without Transformers classes."""
import json
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


class HFTokenizer:
    def __init__(self, path):
        root = Path(path)
        self.backend = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.backend.no_padding()
        self.backend.no_truncation()
        self.vocab_size = self.backend.get_vocab_size()
        def read(name):
            file = root / name
            return json.loads(file.read_text()) if file.exists() else {}
        settings = read("tokenizer_config.json")
        config = read("config.json")
        generation = read("generation_config.json")
        eos = generation.get("eos_token_id", config.get("text_config", config).get("eos_token_id"))
        self.eos_token_ids = set(eos if isinstance(eos, list) else [eos] if eos is not None else [])
        for token in ("<|im_end|>", "<|endoftext|>"):
            index = self.backend.token_to_id(token)
            if index is not None:
                self.eos_token_ids.add(index)
        if any(not isinstance(i, int) or not 0 <= i < self.vocab_size for i in self.eos_token_ids):
            raise ValueError("Invalid EOS token IDs")
        template_file = root / "chat_template.jinja"
        self.chat_template = template_file.read_text() if template_file.exists() else settings.get("chat_template")
        self.specials = {}
        for key in ("bos_token", "eos_token", "pad_token"):
            token = settings.get(key)
            self.specials[key] = token.get("content") if isinstance(token, dict) else token

    def encode(self, text):
        return self.backend.encode(text, add_special_tokens=False).ids

    def decode(self, ids, *, skip_special_tokens=True):
        return self.backend.decode(ids, skip_special_tokens=skip_special_tokens)

    def render_chat(self, prompt, *, system=None, enable_thinking=False, reasoning_effort="medium"):
        if not isinstance(self.chat_template, str):
            raise ValueError("A single chat template is required; use --raw-prompt")
        messages = [] if system is None else [{"role": "system", "content": system}]
        messages.append({"role": "user", "content": prompt})
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, autoescape=False)
        def raise_error(message):
            raise ValueError(message)
        environment.globals["raise_exception"] = raise_error
        return environment.from_string(self.chat_template).render(
            messages=messages, add_generation_prompt=True, enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort, tools=None, add_vision_id=False, **self.specials,
        )
