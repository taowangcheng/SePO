"""Evaluation feedback shown to the prompt agent in the <EVALUATION_RESULTS> slot."""
import logging
import random
from pathlib import Path

from .config import eval_dir_name
from .prompt_agent import PromptAgent
from .tokens import TokenCounter
from .utils import load_json, save_json, save_text

logger = logging.getLogger('Feedback')


def _interleave(first, second):
    ordered = []
    i = j = 0
    while i < len(first) or j < len(second):
        if i < len(first):
            ordered.append(first[i])
            i += 1
        if j < len(second):
            ordered.append(second[j])
            j += 1
    return ordered


def task_feedback(result, batch_size, seed, max_input):
    """Failure and success examples of a task agent's system prompt.

    Failures and successes are shuffled with `seed` and interleaved one to one,
    failures first, up to `batch_size` examples and `max_input` tokens.
    """
    success_samples = list(result['success_samples'])
    fail_samples = list(result['fail_samples'])
    rng = random.Random(seed)
    rng.shuffle(success_samples)
    rng.shuffle(fail_samples)
    ordered = _interleave([("fail", s) for s in fail_samples], [("success", s) for s in success_samples])
    selected_sample_ids = {"fail": [], "success": []}
    sample_blocks = []
    for result_type, sample in ordered:
        if len(sample_blocks) >= batch_size:
            break
        block = "\n".join([
            f"- Question:\n```text\n{sample['question']}\n```",
            f"- Gold Answer:\n```text\n{sample['gold_answer']}\n```",
            f"- Predicted Answer:\n```text\n{sample['predicted_answer']}\n```",
        ])
        if not TokenCounter.fits("\n".join([b for _, b in sample_blocks] + [block]), max_input):
            break
        sample_blocks.append((result_type, block))
        selected_sample_ids[result_type].append(sample['sample_id'])
    lines = [
        "### Success and Failure Examples of <CURRENT_SYSTEM_PROMPT>",
        "**NOTES**:",
        "- Success Examples are those that task agent can successfully resolve using its <CURRENT_SYSTEM_PROMPT>.",
        "- Failure Examples are those that task agent fails to resolve using its <CURRENT_SYSTEM_PROMPT>.",
    ]
    for result_type, header in [("success", "#### Success Examples"), ("fail", "#### Failure Examples")]:
        blocks = [b for t, b in sample_blocks if t == result_type]
        if not blocks:
            continue
        lines.append(header)
        for idx, block in enumerate(blocks, 1):
            lines.append(f"##### Example {idx}")
            lines.append(block)
            lines.append("")
    eval_results = result['overall_markdown'] + "\n\n" + "\n".join(lines).strip()
    return eval_results, selected_sample_ids


def write_task_feedback(eval_dir, dest_id, batch_size, seed, max_input, shared=False):
    """Write the feedback entry of the task agent prompt evaluated in `eval_dir`.

    A shared entry is written once and reused by every later call.
    """
    eval_dir = Path(eval_dir)
    if shared:
        markdown_path = eval_dir / "eval_results.md"
        entry_path = eval_dir / "entry.json"
        if entry_path.exists():
            return str(entry_path)
    else:
        markdown_path = eval_dir / f"eval_results_{dest_id}.md"
        entry_path = eval_dir / f"entry_{dest_id}.json"
        assert not entry_path.exists(), f"Entry already exists: {entry_path}"
    result = load_json(eval_dir / "result.json")
    eval_results, selected_sample_ids = task_feedback(result, batch_size, seed, max_input)
    save_text(eval_results, markdown_path)
    save_json({
        "entry_id": eval_dir.name,
        "entry_type": "evalscope_entry",
        "current_system_prompt": result['current_system_prompt'],
        "task_statement": result['task_statement'],
        "task_agent_statement": result['task_agent_statement'],
        "eval_results": eval_results,
        "seed": seed,
        "selected_sample_ids": selected_sample_ids,
    }, entry_path)
    return str(entry_path)


def prompt_agent_feedback(agent_dir, datasets, batch_size, seed, max_input):
    """Success and failure examples of a prompt agent's system prompt.

    For every task, a success is a sample that the task agent solves only after
    the prompt agent optimized its system prompt, and a failure is a sample
    that it solves only before. The batch and the token budget are split
    evenly across tasks.
    """
    max_input_per_task = max(1, max_input // len(datasets))
    max_samples = batch_size // len(datasets)
    chunks = []
    selected_comparisons = []
    for dataset_config in datasets:
        run_id = eval_dir_name(dataset_config)
        compare_files = [p for p in (Path(agent_dir) / run_id).rglob("compare_*@*.json") if p.is_file()]
        assert len(compare_files) == 1, f"Expected one comparison in {Path(agent_dir) / run_id}"
        compare_file = compare_files[0]
        compare_result = load_json(compare_file)
        fixed = compare_result['sample_dict']['fixed']
        regressed = compare_result['sample_dict']['regressed']
        rng = random.Random(seed)
        rng.shuffle(fixed)
        rng.shuffle(regressed)
        ordered = _interleave(fixed, regressed)
        selected_sample_ids = {"fixed": [], "regressed": [], "both_wrong": [], "both_correct": []}
        compare_blocks = []
        for sample in ordered:
            if len(compare_blocks) >= max_samples:
                break
            block = "\n".join([
                f"- Question:\n```text\n{sample['question']}\n```",
                f"- Gold Answer:\n```text\n{sample['gold_answer']}\n```",
                f"- Original Predicted Answer:\n```text\n{sample['original_predicted_answer']}\n```",
                f"- Optimized Predicted Answer:\n```text\n{sample['optimized_predicted_answer']}\n```",
            ])
            if not TokenCounter.fits("\n".join([b for _, b in compare_blocks] + [block]), max_input_per_task):
                break
            compare_blocks.append((sample['change'], block))
            selected_sample_ids[sample['change']].append(sample['sample_id'])
        lines = [
            "### Success and Failure Examples of <CURRENT_SYSTEM_PROMPT>",
            "**NOTES**:",
            "- Success Examples are those that Prompt Agent can successfully use its <CURRENT_SYSTEM_PROMPT> to optimize the system prompt for the task, i.e., task agent can successfully resolve the example after its system prompt is optimized.",
            "- Failure Examples are those that Prompt Agent fails to use its <CURRENT_SYSTEM_PROMPT> to optimize the system prompt for the task, i.e., task agent fails to resolve the example after its system prompt is optimized.",
        ]
        for change, header in [("fixed", "#### Success Examples"), ("regressed", "#### Failure Examples")]:
            blocks = [b for t, b in compare_blocks if t == change]
            if not blocks:
                continue
            lines.append(header)
            for idx, block in enumerate(blocks, 1):
                lines.append(f"##### Example {idx}")
                lines.append(block)
                lines.append("")
        metadata = compare_result['metadata']
        sections = [
            f"## System Prompt Optimization for Task: {metadata['model']}@{metadata['dataset']}",
            compare_result['meta_markdown'],
            "\n".join(lines).strip(),
        ]
        selected_comparisons.append({"dataset": run_id, "file": compare_file.name, "selected_sample_ids": selected_sample_ids})
        chunks.append("\n\n".join(sections))
    return "\n\n".join(chunks), selected_comparisons


def write_prompt_agent_feedback(prompt_agent: PromptAgent, agent_id, agent_dir, dest_id, datasets, batch_size, seed):
    """Write the feedback entry used to optimize the prompt of prompt agent `agent_id`."""
    eval_results, selected_comparisons = prompt_agent_feedback(
        agent_dir, datasets, batch_size, seed, prompt_agent.max_input)
    save_text(eval_results, Path(agent_dir) / f"eval_results_{dest_id}.md")
    entry_path = Path(agent_dir) / f"entry_{dest_id}.json"
    save_json({
        "entry_id": agent_id,
        "entry_type": "prompt_agent_entry",
        "current_system_prompt": prompt_agent.prompt(agent_id),
        "task_statement": prompt_agent.task_statement,
        "task_agent_statement": prompt_agent.agent_statement,
        "eval_results": eval_results,
        "seed": seed,
        "selected_comparisons": selected_comparisons,
    }, entry_path)
    return str(entry_path), selected_comparisons
