"""Candidate creation and scoring for pre-training, fine-tuning and benchmarking.

Pre-training evolves the prompt agent's own system prompt. A candidate prompt
agent is scored by letting it optimize the seed task agent prompt of every
pre-training task and averaging the resulting accuracy gains.

Fine-tuning evolves a task agent's system prompt with a fixed prompt agent. A
candidate task agent prompt is scored by its accuracy.
"""
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .config import STAGE_SEEDS, Stage, eval_dir_name
from .evaluation import compare_results, evaluate
from .feedback import write_prompt_agent_feedback, write_task_feedback
from .utils import load_json, save_json, save_text

logger = logging.getLogger('Stage')

ROOT_ID = 'G0_0'
FIXED_AGENT_ID = 'prompt_agent'


def agent_id(generation, index):
    return f"G{generation}_{index}"


def candidate_seed(stage, generation, index):
    return generation * 1000_000 + index * 1000 + STAGE_SEEDS[stage]


def optimize_task_prompt(prompt_agent, agent, entry_path, args, dataset_config, output_dir):
    """Let prompt agent `agent` rewrite the task agent prompt of an entry, then evaluate it."""
    entry = load_json(entry_path)
    output_dir = Path(output_dir)
    new_prompt = prompt_agent.propose(
        agent,
        entry['current_system_prompt'],
        entry['task_statement'],
        entry['task_agent_statement'],
        entry['eval_results'],
        chat_file=output_dir / "improvement_chat_history.json",
    )
    assert not (output_dir / "prompt.md").exists()
    save_text(new_prompt, output_dir / "prompt.md")
    save_json({"prompt": new_prompt}, output_dir / "prompt.json")
    return evaluate(args, dataset_config, output_dir, system_prompt=new_prompt)


def evaluate_seed_prompts(output_dir, args, datasets):
    """Evaluate the seed task agent prompt of every dataset."""
    for dataset_config in datasets:
        eval_dir = Path(output_dir) / eval_dir_name(dataset_config)
        assert not eval_dir.exists(), f"Evaluation directory already exists: {eval_dir}"
        eval_dir.mkdir(parents=True)
        evaluate(args, dataset_config, eval_dir)


def _score_on_task(prompt_agent, agent, agent_dir, base_dir, args, dataset_config, seed):
    run_id = eval_dir_name(dataset_config)
    output_dir = Path(agent_dir) / run_id
    assert not output_dir.exists(), f"Evaluation directory already exists: {output_dir}"
    output_dir.mkdir(parents=True)
    base_eval_dir = Path(base_dir) / run_id
    entry_path = write_task_feedback(base_eval_dir, agent, args.batch_size, seed, prompt_agent.max_input, shared=True)
    optimize_task_prompt(prompt_agent, agent, entry_path, args, dataset_config, output_dir)
    compare_results(base_eval_dir, output_dir, output_dir)


def score_prompt_agent(prompt_agent, agent, agent_dir, base_dir, args, stage_config, seed):
    """Score prompt agent `agent` on the pre-training tasks."""
    datasets = stage_config["datasets"]
    parent_name = threading.current_thread().name
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(_score_on_task_named, f"{parent_name}_{idx}", prompt_agent, agent, agent_dir, base_dir,
                            args, dataset_config, seed + idx + 1)
            for idx, dataset_config in enumerate(datasets)
        ]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                logger.error(f"Scoring of {agent} failed on one task: {e}")
    return pre_training_performance(agent_dir, datasets)


def _score_on_task_named(thread_name, *args):
    threading.current_thread().name = thread_name
    _score_on_task(*args)


def pre_training_performance(agent_dir, datasets):
    """Average accuracy gain over the pre-training tasks."""
    scores = []
    components = {}
    for dataset_config in datasets:
        compare_files = list((Path(agent_dir) / eval_dir_name(dataset_config)).glob("compare_*@*.json"))
        assert len(compare_files) == 1, f"Missing comparison for {eval_dir_name(dataset_config)} in {agent_dir}"
        compare_result = load_json(compare_files[0])
        scores.append(compare_result["overall_performance"]["overall_score"])
        components[compare_result["compare_id"]] = compare_result["overall_performance"]
    return {
        "objective": sum(scores) / len(scores),
        "num_datasets": len(scores),
        "components": components,
    }


def create_root(stage_dir, args, stage_config, prompt_agent):
    """Evaluate the seed candidate of a stage."""
    stage = stage_config['type']
    threading.current_thread().name = ROOT_ID
    root_dir = Path(stage_dir) / ROOT_ID
    root_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = root_dir / "metadata.json"
    if metadata_path.exists():
        return load_json(metadata_path)
    if stage == Stage.PRE_TRAIN:
        base_dir = Path(stage_dir) / 'base'
        evaluate_seed_prompts(base_dir, args, stage_config["datasets"])
        performance = score_prompt_agent(prompt_agent, ROOT_ID, root_dir, base_dir, args, stage_config,
                                         candidate_seed(stage, 0, 0))
        metadata = {
            "agent_id": ROOT_ID,
            "parent_id": None,
            "feedback": None,
            "objective": performance["objective"],
            "performance": performance,
            "selected_comparisons": None,
            "prompt": prompt_agent.prompt(ROOT_ID),
        }
    elif stage == Stage.FINE_TUNE:
        assert len(stage_config["datasets"]) == 1, "Fine-tuning uses a single dataset."
        evaluate_seed_prompts(root_dir, args, stage_config["datasets"])
        result = load_json(root_dir / eval_dir_name(stage_config["datasets"][0]) / "result.json")
        metadata = {
            "agent_id": ROOT_ID,
            "parent_id": None,
            "feedback": None,
            "objective": result["overall_performance"]["overall_score"],
            "performance": result["overall_performance"],
            "prompt": result['current_system_prompt'],
        }
    else:
        raise ValueError(f"Unsupported stage: {stage}")
    save_json(metadata, metadata_path)
    return metadata


def create_child(stage_dir, args, stage_config, prompt_agent, parent_id, generation, index):
    """Create and score one child of `parent_id`."""
    stage = stage_config['type']
    child_id = agent_id(generation, index)
    threading.current_thread().name = child_id
    seed = candidate_seed(stage, generation, index)
    parent_dir = Path(stage_dir) / parent_id
    child_dir = Path(stage_dir) / child_id
    child_dir.mkdir(parents=True, exist_ok=True)
    if stage == Stage.PRE_TRAIN:
        datasets = stage_config["datasets"]
        entry_path, selected_comparisons = write_prompt_agent_feedback(
            prompt_agent, parent_id, parent_dir, child_id, datasets, args.batch_size, seed)
        entry = load_json(entry_path)
        new_prompt = prompt_agent.propose(
            parent_id,
            entry['current_system_prompt'],
            entry['task_statement'],
            entry['task_agent_statement'],
            entry['eval_results'],
            chat_file=child_dir / "improvement_chat_history.json",
            self_referential=True,
        )
        assert not (child_dir / "prompt.md").exists()
        save_text(new_prompt, child_dir / "prompt.md")
        save_json({"prompt": new_prompt}, child_dir / "prompt.json")
        prompt_agent.register(child_id, new_prompt)
        performance = score_prompt_agent(prompt_agent, child_id, child_dir, Path(stage_dir) / 'base', args,
                                         stage_config, seed)
        metadata = {
            "agent_id": child_id,
            "parent_id": parent_id,
            "feedback": entry_path,
            "objective": performance["objective"],
            "performance": performance,
            "selected_comparisons": selected_comparisons,
            "prompt": new_prompt,
        }
    elif stage == Stage.FINE_TUNE:
        assert len(stage_config["datasets"]) == 1, "Fine-tuning uses a single dataset."
        dataset_config = stage_config["datasets"][0]
        run_id = eval_dir_name(dataset_config)
        entry_path = write_task_feedback(parent_dir / run_id, child_id, args.batch_size, seed, prompt_agent.max_input)
        child_eval_dir = child_dir / run_id
        assert not child_eval_dir.exists(), f"Evaluation directory already exists: {child_eval_dir}"
        child_eval_dir.mkdir(parents=True)
        result = optimize_task_prompt(prompt_agent, FIXED_AGENT_ID, entry_path, args, dataset_config, child_eval_dir)
        metadata = {
            "agent_id": child_id,
            "parent_id": parent_id,
            "feedback": entry_path,
            "objective": result["overall_performance"]["overall_score"],
            "performance": result["overall_performance"],
            "prompt": result['current_system_prompt'],
        }
    else:
        raise ValueError(f"Unsupported stage: {stage}")
    save_json(metadata, child_dir / "metadata.json")
    return metadata


def run_benchmark(stage_dir, args, stage_config, system_prompt=None):
    """Evaluate a task agent prompt on the test split and return a Markdown report."""
    assert len(stage_config["datasets"]) == 1, "Benchmarking uses a single dataset."
    dataset_config = stage_config["datasets"][0]
    eval_dir = Path(stage_dir) / eval_dir_name(dataset_config)
    eval_dir.mkdir(parents=True, exist_ok=True)
    result = evaluate(args, dataset_config, eval_dir, system_prompt=system_prompt)
    eval_config = load_json(eval_dir / "eval_config.json")
    lines = ["### Performance\n"]
    for metric, value in result['overall_performance'].items():
        lines.append(f"- **{metric}**: {value}\n")
    lines.append(f"\n\n### System Prompt\n{result['current_system_prompt']}\n\n")
    lines.append(f"### Eval Config:\n```json\n{json.dumps(eval_config, indent=2)}\n```\n")
    return "".join(lines)
