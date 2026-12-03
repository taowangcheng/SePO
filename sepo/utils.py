import json
import logging

import jsonlines
import yaml

LOG_FORMAT = '%(asctime)s %(name)-4s %(threadName)-4s %(levelname)-4s %(message)s'
LOG_DATE_FORMAT = '%m-%d %H:%M'


def setup_logger(log_file):
    """Attach a file handler for `log_file` to the root logger."""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_file)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    logger.addHandler(handler)


def save_text(content, file_path):
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)


def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data, file_path):
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_jsonl(file_path):
    with jsonlines.open(file_path, 'r') as reader:
        return [item for item in reader.iter(type=dict)]


def append_jsonl(record, file_path):
    with open(file_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_yaml(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_chat_markdown(messages, file_path):
    """Render a (system, user, assistant) exchange as Markdown."""
    assert len(messages) == 3, "Chat history must contain exactly 3 messages (system, user, assistant)."
    lines = [
        "# System:",
        messages[0]["content"],
        "\n***\n",
        "# User:",
        messages[1]["content"],
        "\n***\n",
        "# Assistant:",
        messages[2]["content"],
        "\n***\n",
        "# Reasoning:",
        messages[2]["reasoning_content"],
        "\n***\n",
    ]
    save_text("\n".join(lines).rstrip() + "\n", file_path)
