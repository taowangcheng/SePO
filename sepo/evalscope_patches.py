import logging
import time

from .utils import LOG_DATE_FORMAT, LOG_FORMAT


def patch_empty_choices_retry():
    """Retry EvalScope API calls whose response contains no choices."""
    import evalscope.models.openai_compatible as oc_mod
    from evalscope.utils import get_logger
    from openai.types.chat import ChatCompletion

    old_retry_call = oc_mod.retry_call
    if getattr(old_retry_call, "__patched__", False):
        return
    logger = get_logger()

    def retry_call_patched(func, *args, retries=3, sleep_interval=0, **kwargs):
        for attempt in range(retries):
            try:
                result = func(*args, **kwargs)
                if isinstance(result, ChatCompletion) and not result.choices:
                    raise RuntimeError(f"Empty completion (choices={result.choices!r})")
                return result
            except Exception as e:
                if attempt < retries - 1:
                    logger.warning(f'Attempt {attempt + 1} / {retries} failed: {e}. Retrying...')
                    if sleep_interval > 0:
                        time.sleep(sleep_interval)
                else:
                    raise

    retry_call_patched.__patched__ = True
    retry_call_patched.__wrapped__ = old_retry_call
    oc_mod.retry_call = retry_call_patched


def add_eval_log(eval_log):
    """Also write EvalScope's log records to `eval_log`."""
    from evalscope.utils import logger as es_logger

    old_add_file_handler = es_logger.add_file_handler_if_needed
    if getattr(old_add_file_handler, "__patched__", False):
        return

    def add_file_handler_patched(logger, log_file, file_mode, log_level):
        old_add_file_handler(logger, log_file, file_mode, log_level)
        handler = logging.FileHandler(eval_log)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
        logger.addHandler(handler)

    add_file_handler_patched.__patched__ = True
    add_file_handler_patched.__wrapped__ = old_add_file_handler
    es_logger.add_file_handler_if_needed = add_file_handler_patched
