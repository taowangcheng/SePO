import logging
import threading
import time
from pathlib import Path

from .config import get_model, request_params
from .llm import chat, make_client
from .prompts import (PROMPT_AGENT_STATEMENT, PROMPT_TASK_STATEMENT, SEED_PROMPT, SELF_REFERENTIAL_HINT,
                      USER_PROMPT_TEMPLATE, extract_optimized_prompt)
from .utils import save_chat_markdown, save_json

logger = logging.getLogger('PromptAgent')


class PromptAgent:
    """Rewrites system prompts from evaluation feedback.

    Every candidate prompt of the prompt agent is registered under an agent id,
    so the same agent can rewrite task agents' prompts and its own prompt.
    """

    task_statement = PROMPT_TASK_STATEMENT
    agent_statement = PROMPT_AGENT_STATEMENT

    def __init__(self, model_name, api_seed=None, max_attempts=5, retry_interval=10):
        model_cfg = get_model(model_name)
        self.model_name = model_name
        self.model_id = model_cfg["model_id"]
        self.max_input = model_cfg["max_input"]
        self.params = request_params(model_cfg, api_seed)
        self.client = make_client(model_cfg)
        self.max_attempts = max_attempts
        self.retry_interval = retry_interval
        self._prompts = {}
        self._lock = threading.RLock()
        logger.info(f"Prompt agent model: {model_name} ({self.model_id})")
        logger.info(f"Request parameters: {self.params}")

    def register(self, agent_id, prompt=None):
        """Store the system prompt of `agent_id`; None stands for the seed prompt."""
        with self._lock:
            assert agent_id not in self._prompts, f"Agent '{agent_id}' is already registered"
            self._prompts[agent_id] = SEED_PROMPT if prompt is None else prompt

    def prompt(self, agent_id):
        with self._lock:
            return self._prompts[agent_id]

    def propose(self, agent_id, current_system_prompt, task_statement, task_agent_statement, eval_results,
                chat_file, self_referential=False):
        """Ask the prompt agent `agent_id` for an optimized version of `current_system_prompt`."""
        system_prompt = self.prompt(agent_id)
        user_prompt = USER_PROMPT_TEMPLATE.format(
            current_system_prompt=current_system_prompt,
            task_statement=task_statement,
            task_agent_statement=task_agent_statement,
            eval_results=eval_results,
        )
        if self_referential:
            user_prompt += "\n\n" + SELF_REFERENTIAL_HINT
        response = None
        for attempt in range(self.max_attempts):
            try:
                response, history = chat(self.client, self.model_id, system_prompt, user_prompt, self.params)
                new_prompt = extract_optimized_prompt(response, logger)
                break
            except Exception as e:
                if attempt == self.max_attempts - 1:
                    logger.error(f"All {self.max_attempts} attempts failed for agent {agent_id}: {e}")
                    raise RuntimeError(e)
                logger.error(f"Attempt {attempt + 1} failed for agent {agent_id}: {e}\nResponse: {response!r}\n"
                             f"Retrying in {self.retry_interval} seconds.")
                time.sleep(self.retry_interval)
        save_json(history, chat_file)
        save_chat_markdown(history, Path(chat_file).with_suffix(".md"))
        return new_prompt
