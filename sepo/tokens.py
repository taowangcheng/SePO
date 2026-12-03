import logging
import threading

logger = logging.getLogger('Token')

TOKENIZER_REPO = "deepseek-ai/DeepSeek-V3.2"


class TokenCounter:
    """Counts tokens to keep the prompt agent's input within its budget."""

    _lock = threading.RLock()
    _tokenizer = None

    @classmethod
    def count(cls, text):
        with cls._lock:
            if cls._tokenizer is None:
                from tokenizers import Tokenizer
                cls._tokenizer = Tokenizer.from_pretrained(TOKENIZER_REPO)
            return len(cls._tokenizer.encode(text, add_special_tokens=False).ids)

    @classmethod
    def fits(cls, text, max_input):
        num_tokens = cls.count(text)
        if num_tokens > max_input:
            logger.warning(f"Token limit exceeded: {num_tokens} > {max_input}")
            return False
        return True
