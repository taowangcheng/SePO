import os
from enum import StrEnum
from pathlib import Path
from typing import Any, Dict, Tuple

from omegaconf import OmegaConf

from .utils import load_yaml

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
MODEL_KEYS = ("model_id", "base_url", "api_key_env", "max_input", "max_output")

_config_dir = DEFAULT_CONFIG_DIR
_models = None


class Stage(StrEnum):
    PRE_TRAIN = "pt"
    FINE_TUNE = "ft"
    BENCHMARK = "bh"


STAGE_SEEDS = {Stage.PRE_TRAIN: 666, Stage.FINE_TUNE: 888}


def set_config_dir(config_dir) -> None:
    global _config_dir, _models
    _config_dir = Path(config_dir)
    _models = None


def get_model(name: str) -> Dict[str, Any]:
    """Return the entry for `name` in models.yml."""
    global _models
    if _models is None:
        _models = load_yaml(_config_dir / "models.yml")
    if name not in _models:
        raise KeyError(f"Model '{name}' not found in {_config_dir / 'models.yml'}")
    model_cfg = _models[name]
    missing = [key for key in MODEL_KEYS if key not in model_cfg]
    if missing:
        raise KeyError(f"Model '{name}' is missing keys: {missing}")
    return model_cfg


def api_key(model_cfg: Dict[str, Any]) -> str:
    env_name = model_cfg["api_key_env"]
    value = os.environ.get(env_name)
    if not value:
        raise KeyError(f"Environment variable {env_name} is not set.")
    return value


def request_params(model_cfg: Dict[str, Any], api_seed=None) -> Dict[str, Any]:
    """Build chat-completion parameters for a model entry."""
    params: Dict[str, Any] = {}
    if api_seed is not None:
        params["seed"] = api_seed
    for key in ("temperature", "top_p"):
        value = model_cfg.get(key)
        if value is not None:
            params[key] = value
    params["max_tokens"] = model_cfg["max_output"]
    reasoning = model_cfg.get("reasoning")
    if isinstance(reasoning, str):
        params["extra_body"] = {"reasoning": {"effort": reasoning, "exclude": False}}
    elif isinstance(reasoning, int):
        params["extra_body"] = {"reasoning": {"max_tokens": reasoning, "exclude": False}}
    elif reasoning is not None:
        raise ValueError(f"Unsupported reasoning setting: {reasoning!r}")
    return params


def eval_dir_name(dataset_config: Dict[str, Any]) -> str:
    """Directory name of one evaluation: dataset, task agent, subsets and limit."""
    subsets = '-'.join(dataset_config['subset'])
    return f"{dataset_config['name']}_{dataset_config['task_agent']}_{subsets}_{dataset_config['limit']}"


def load_task(task_id: str) -> Tuple[Dict[str, Any], str]:
    """Find `task_id` among the top-level keys of the task files and resolve it."""
    found_config = None
    found_file = None
    for task_file in sorted(_config_dir.glob("*.yml")):
        if task_file.name == "models.yml":
            continue
        cfg = OmegaConf.load(task_file)
        if task_id in cfg:
            if found_config is not None:
                raise KeyError(f"Task '{task_id}' is defined in both '{found_file}' and '{task_file}'")
            found_config = cfg[task_id]
            found_file = task_file
    if found_config is None:
        raise KeyError(f"Task '{task_id}' not found in {_config_dir}")
    resolved = OmegaConf.to_container(found_config, resolve=True)
    assert isinstance(resolved, dict)
    return resolved, str(found_file)
