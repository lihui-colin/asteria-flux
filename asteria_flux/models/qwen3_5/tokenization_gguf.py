"""Standalone Qwen3.5 BPE tokenizer and text chat template from GGUF metadata.

The pre-tokenization expression follows llama.cpp's qwen35 vocabulary definition.
No Transformers tokenizer or model classes are used.
"""
import gguf
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

QWEN35_PATTERN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def _raise_template_error(message):
    raise ValueError(message)


class _Generation(Extension):
    """Assistant-mask annotations have no output of their own during inference."""
    tags = {"generation"}

    def parse(self, parser):
        token = next(parser.stream)
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body).set_lineno(token.lineno)


class GGUFTokenizer:
    def __init__(self, tokens, merges, token_types, *, eos_token_id,
                 bos_token_id=None, add_bos=False, chat_template=None, normalize_nfc=False):
        if len(tokens) != len(token_types) or len(set(tokens)) != len(tokens):
            raise ValueError("GGUF vocabulary must have unique tokens and matching token types")
        self.vocab_size = len(tokens)
        self.bos_token_id = bos_token_id
        self.add_bos = add_bos
        self.chat_template = chat_template
        self.backend = Tokenizer(models.BPE(
            vocab={token: i for i, token in enumerate(tokens)},
            merges=[tuple(pair.split(" ", 1)) for pair in merges],
            unk_token=None, byte_fallback=False,
        ))
        self.backend.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(QWEN35_PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        if normalize_nfc:
            self.backend.normalizer = normalizers.NFC()
        self.backend.decoder = decoders.ByteLevel()
        specials = [AddedToken(token, special=True, normalized=False, lstrip=False, rstrip=False)
                    for token, kind in zip(tokens, token_types) if kind in (3, 4)]
        self.backend.add_special_tokens(specials)
        if self.backend.get_vocab_size() != self.vocab_size:
            raise ValueError("Adding special tokens changed GGUF token IDs")
        self.eos_token_ids = {eos_token_id}
        for token in ("<|im_end|>", "<|endoftext|>"):
            token_id = self.backend.token_to_id(token)
            if token_id is not None:
                self.eos_token_ids.add(token_id)
        if any(not isinstance(i, int) or not 0 <= i < self.vocab_size for i in self.eos_token_ids):
            raise ValueError("Invalid GGUF EOS token ID")
        if add_bos and (bos_token_id is None or not 0 <= bos_token_id < self.vocab_size):
            raise ValueError("GGUF requests BOS but has no valid BOS ID")

    @classmethod
    def from_gguf(cls, path):
        reader = gguf.GGUFReader(str(path))
        def field(name, default=None):
            entry = reader.get_field(name)
            return entry.contents() if entry is not None else default
        if field("tokenizer.ggml.model") != "gpt2" or field("tokenizer.ggml.pre") != "qwen35":
            raise ValueError("Only gpt2/qwen35 GGUF tokenizers are supported")
        if field("tokenizer.ggml.add_eos_token", False):
            raise ValueError("Automatic EOS insertion is not supported for generation prompts")
        return cls(
            field("tokenizer.ggml.tokens"), field("tokenizer.ggml.merges"),
            field("tokenizer.ggml.token_type"), eos_token_id=field("tokenizer.ggml.eos_token_id"),
            bos_token_id=field("tokenizer.ggml.bos_token_id"),
            add_bos=field("tokenizer.ggml.add_bos_token", False),
            chat_template=field("tokenizer.chat_template"),
            normalize_nfc=field("tokenizer.ggml.normalizer.nfc", False),
        )

    def encode(self, text):
        ids = self.backend.encode(text, add_special_tokens=False).ids
        if self.add_bos:
            ids.insert(0, self.bos_token_id)
        return ids

    def decode(self, ids, *, skip_special_tokens=True):
        return self.backend.decode(ids, skip_special_tokens=skip_special_tokens)

    def render_chat(self, prompt, *, system=None, enable_thinking=False, reasoning_effort="medium"):
        if not self.chat_template:
            raise ValueError("GGUF has no chat template; use --raw-prompt")
        messages = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, autoescape=False,
                                                   extensions=[_Generation])
        environment.globals["raise_exception"] = _raise_template_error
        return environment.from_string(self.chat_template).render(
            messages=messages, add_generation_prompt=True, enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort, tools=None, add_vision_id=False,
        )
