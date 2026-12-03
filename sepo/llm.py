import openai

from .config import api_key


def make_client(model_cfg, timeout=3600):
    """OpenAI-compatible client for a model entry."""
    return openai.OpenAI(api_key=api_key(model_cfg), base_url=model_cfg["base_url"], timeout=timeout)


def chat(client, model_id, system_message, user_message, params):
    """Send one system/user exchange and return the reply and the message history."""
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]
    response = client.chat.completions.create(model=model_id, messages=messages, **params)
    message = response.choices[0].message
    content = message.content
    reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None) or ""
    history = messages + [{"role": "assistant", "content": content, "reasoning_content": reasoning}]
    return content, history
