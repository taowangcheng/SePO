import logging
from pathlib import Path

import evalscope
from evalscope.constants import EvalType

from .config import Stage, api_key, get_model, request_params
from .utils import load_json, load_jsonl, load_yaml, save_json

logger = logging.getLogger('Eval')

PRETTY_NAMES = {
    "overall_score": "Overall Score",
    "num_samples": "Number of Samples",
    "mean_acc": "Mean Accuracy",
}
TEST_REPEATS = {
    "AIME": 64,
    "ARC-AGI-1": 10,
    "GPQA": 10,
    "MBPP": 4,
    "Sudoku-4x4": 4,
}


def eval_settings(dataset_config):
    """Repeats, aggregation and sandbox use of one evaluation."""
    name = dataset_config["name"]
    repeats = 1
    aggregation = 'mean'
    if dataset_config["subset"] == [Stage.BENCHMARK]:
        repeats = TEST_REPEATS.get(name, 1)
        aggregation = 'arc_mean_and_pass_at_k' if name == "ARC-AGI-1" else 'mean_and_pass_at_k'
    use_sandbox = name == "MBPP"
    return repeats, aggregation, use_sandbox


def build_eval_config(args, dataset_config, output_dir, system_prompt=None):
    """EvalScope task configuration of one evaluation."""
    model_cfg = get_model(dataset_config["task_agent"])
    dataset_args = {}
    if system_prompt:
        dataset_args["system_prompt"] = system_prompt
    if dataset_config["subset"]:
        dataset_args["subset_list"] = dataset_config["subset"]
    repeats, aggregation, use_sandbox = eval_settings(dataset_config)
    dataset_args["aggregation"] = aggregation
    return {
        "model": model_cfg["model_id"],
        "datasets": [dataset_config["name"]],
        "dataset_hub": "huggingface",
        "dataset_args": {
            dataset_config["name"]: dataset_args,
        },
        "generation_config": {
            'timeout': args.timeout,
            'retries': args.retries,
            'retry_interval': args.retry_interval,
            **request_params(model_cfg, args.api_seed),
        },
        "api_url": model_cfg["base_url"],
        "api_key": "EMPTY",
        "eval_type": EvalType.SERVICE,
        "eval_batch_size": args.eval_batch_size,
        "repeats": repeats,
        "use_cache": str(output_dir),
        "limit": dataset_config["limit"],
        "use_sandbox": use_sandbox,
    }


def run_evalscope(eval_config):
    return evalscope.run_task(eval_config)


def evaluate(args, dataset_config, output_dir, system_prompt=None):
    """Evaluate the task agent with `system_prompt` and write result.json to `output_dir`."""
    eval_config = build_eval_config(args, dataset_config, output_dir, system_prompt)
    save_json(eval_config, Path(output_dir) / "eval_config.json")
    eval_config["api_key"] = api_key(get_model(dataset_config["task_agent"]))
    run_evalscope(eval_config)
    return load_result(output_dir)


def load_result(workdir):
    """Collect the EvalScope outputs of one evaluation into result.json."""
    workdir = Path(workdir)
    logger.info(f"Loading evaluation result from: {workdir}")
    eval_config = load_json(workdir / "eval_config.json")
    model = eval_config["model"]
    assert len(eval_config["datasets"]) == 1
    dataset = eval_config["datasets"][0]
    assert len(eval_config["dataset_args"][dataset]["subset_list"]) == 1
    subset = eval_config["dataset_args"][dataset]["subset_list"][0]
    for dir_name in ["predictions", "reports", "reviews"]:
        dir_entries = list((workdir / dir_name).iterdir())
        assert len(dir_entries) == 1
        assert dir_entries[0].name == model or model.endswith(dir_entries[0].name)
    yaml_files = list((workdir / "configs").glob('*.yaml'))
    assert len(yaml_files) == 1
    config_data = load_yaml(yaml_files[0])
    assert model == config_data['model']
    assert [dataset] == config_data['datasets']
    assert [subset] == config_data['dataset_args'][dataset]['subset_list']
    assert eval_config["use_cache"] == config_data["use_cache"]
    prediction_files = list((workdir / "predictions" / config_data['model_id']).glob('*.jsonl'))
    assert len(prediction_files) == 1
    assert prediction_files[0].stem == f"{dataset}_{subset}"
    prediction_data = load_jsonl(prediction_files[0])
    review_files = list((workdir / "reviews" / config_data['model_id']).glob('*.jsonl'))
    assert len(review_files) == 1
    assert review_files[0].stem == f"{dataset}_{subset}"
    review_data = load_jsonl(review_files[0])
    report_files = list((workdir / "reports" / config_data['model_id']).glob('*.json'))
    assert len(report_files) == 1
    assert report_files[0].stem == f"{dataset}"
    report_data = load_json(report_files[0])
    tags = config_data["dataset_args"][dataset]["tags"]
    system_prompt = config_data["dataset_args"][dataset]["system_prompt"]
    system_prompt = system_prompt if system_prompt else ""
    user_prompt = config_data["dataset_args"][dataset]["prompt_template"]
    chat_template = config_data['chat_template']
    model_description = f"A single-LLM agent powered by model {model}" + (f" with chat template {chat_template}." if chat_template else ".")
    dataset_description = config_data["dataset_args"][dataset]["description"]
    pred_dict = {item["index"]: item for item in prediction_data}
    review_dict = {item["index"]: item for item in review_data}
    assert set(pred_dict.keys()) == set(review_dict.keys())
    assert len(prediction_data) == len(pred_dict)
    assert len(review_data) == len(review_dict)
    sample_results = []
    for sample_id in sorted(pred_dict.keys()):
        pred_item = pred_dict[sample_id]
        review_item = review_dict[sample_id]
        assert sample_id == review_item["sample_score"]["sample_id"]
        assert (sample_id // eval_config['repeats']) == review_item["sample_score"]["group_id"]
        question = review_item["input"].rsplit("**User**: \n", 1)[-1]
        target = review_item["target"]
        gold_answer = review_item["sample_score"]["sample_metadata"]["reasoning"]
        assert gold_answer == pred_item["metadata"]["reasoning"]
        predicted_answer = review_item["sample_score"]["score"]["prediction"]
        pred_content = pred_item["model_output"]["choices"][0]["message"]["content"]
        if isinstance(pred_content, list):
            assert len(pred_content) == 2
            assert pred_content[0]["type"] == "reasoning"
            assert predicted_answer == pred_content[1]["text"]
        else:
            assert predicted_answer == pred_content
        stop_reason = pred_item["model_output"]["choices"][0]["stop_reason"]
        if stop_reason not in ["max_tokens", "stop"]:
            logger.warning(f"Unexpected stop_reason '{stop_reason}' for sample_id {sample_id}")
        sample_results.append({
            "sample_id": sample_id,
            "question": question,
            "target": target,
            "gold_answer": gold_answer,
            "predicted_answer": predicted_answer,
            "accuracy": int(review_item["sample_score"]["score"]["value"]["acc"]),
            "stop_reason": stop_reason,
            "token_usage": pred_item["model_output"]["usage"],
        })
    success_samples = [r for r in sample_results if r['accuracy']]
    fail_samples = [r for r in sample_results if not r['accuracy']]
    overall_performance = {}
    overall_performance["overall_score"] = report_data["score"]
    num_samples = len(sample_results)
    overall_performance["num_samples"] = num_samples
    for metric in report_data["metrics"]:
        name = metric["name"]
        num = metric["num"]
        score = metric["score"]
        if num != num_samples:
            logger.warning(f"Dataset {dataset} Subset {subset}: Metric '{name}' num {num} does not match number of samples {num_samples}")
        assert len(metric["categories"]) == 1
        category = metric["categories"][0]
        assert category["num"] == num
        assert category["score"] == score
        assert len(category["subsets"]) == 1
        overall_performance[name] = score
    overall_lines = ["### Overall Performance"]
    for key, value in overall_performance.items():
        overall_lines.append(f"- {PRETTY_NAMES.get(key, key)}: {value}")
    overall_performance["analysis"] = report_data["analysis"]
    overall_performance["max_tokens"] = sum(1 for r in sample_results if r['stop_reason'] == 'max_tokens')
    overall_performance["stop"] = sum(1 for r in sample_results if r['stop_reason'] == 'stop')
    result = {
        "entry_id": workdir.name,
        "entry_type": "evalscope_entry",
        "current_system_prompt": system_prompt,
        "task_statement": dataset_description,
        "task_agent_statement": model_description,
        "model": model,
        "dataset": dataset,
        "subset": subset,
        "tags": tags,
        "user_prompt": user_prompt,
        "overall_performance": overall_performance,
        "overall_markdown": "\n".join(overall_lines),
        "success_num": len(success_samples),
        "fail_num": len(fail_samples),
        "sample_results": sample_results,
        "success_samples": success_samples,
        "fail_samples": fail_samples,
    }
    save_json(result, workdir / "result.json")
    return result


def compare_results(original_dir, optimized_dir, output_dir):
    """Compare two evaluations of the same task sample by sample and write compare_*.json."""
    result = load_json(Path(original_dir) / "result.json")
    optimized_result = load_json(Path(optimized_dir) / "result.json")
    compare_id = f"{result['entry_id']}@{optimized_result['entry_id']}"
    metadata = {
        "model": result['model'],
        "dataset": result['dataset'],
        "subset": result['subset'],
        "tags": result['tags'],
        "task_statement": result['task_statement'],
        "task_agent_statement": result['task_agent_statement'],
        "user_prompt": result['user_prompt'],
    }
    for key in metadata:
        assert metadata[key] == optimized_result[key]
    meta_lines = ["### System Prompt Optimization Statement"]
    meta_lines.append("Prompt Agent has optimized the system prompt for the following task:")
    meta_lines.append(f"- Task Statement:\n```text\n{result['task_statement']}\n```")
    meta_lines.append(f"- Task Agent Statement:\n```text\n{result['task_agent_statement']}\n```")
    meta_lines.append("Prompt Agent optimized the Original System Prompt into the Optimized System Prompt for the above task, using its own <CURRENT_SYSTEM_PROMPT>.")
    meta_lines.append(f"- Original System Prompt:\n```text\n{result['current_system_prompt']}\n```")
    meta_lines.append("")
    meta_lines.append(f"- Optimized System Prompt:\n```text\n{optimized_result['current_system_prompt']}\n```")
    meta_lines.append("")
    original_samples = {r['sample_id']: r for r in result['sample_results']}
    optimized_samples = {r['sample_id']: r for r in optimized_result['sample_results']}
    assert set(original_samples) == set(optimized_samples)
    sample_rows = []
    sample_dict = {'fixed': [], 'regressed': [], 'both_correct': [], 'both_wrong': []}
    counts = {'both_correct': 0, 'regressed': 0, 'fixed': 0, 'both_wrong': 0}
    for sample_id in sorted(original_samples):
        r0, r1 = original_samples[sample_id], optimized_samples[sample_id]
        assert r0['question'] == r1['question']
        assert r0['gold_answer'] == r1['gold_answer']
        a0, a1 = int(r0['accuracy']), int(r1['accuracy'])
        if a0 == 1 and a1 == 1:
            change = 'both_correct'
        elif a0 == 1 and a1 == 0:
            change = 'regressed'
        elif a0 == 0 and a1 == 1:
            change = 'fixed'
        else:
            change = 'both_wrong'
        counts[change] += 1
        sample = {
            'sample_id': sample_id,
            'question': r0['question'],
            'gold_answer': r0['gold_answer'],
            'original_predicted_answer': r0['predicted_answer'],
            'optimized_predicted_answer': r1['predicted_answer'],
            'original_accuracy': a0,
            'optimized_accuracy': a1,
            'original_stop_reason': r0['stop_reason'],
            'optimized_stop_reason': r1['stop_reason'],
            'change': change,
        }
        sample_rows.append(sample)
        sample_dict[change].append(sample)
    num_samples = result['overall_performance']['num_samples']
    assert num_samples == optimized_result['overall_performance']['num_samples']
    old_score = result['overall_performance']['overall_score']
    new_score = optimized_result['overall_performance']['overall_score']
    overall_performance = {
        "overall_score": new_score - old_score,
        "old_overall_score": old_score,
        "new_overall_score": new_score,
        "num_samples": num_samples,
        "n01": counts['fixed'],
        "n10": counts['regressed'],
        "n11": counts['both_correct'],
        "n00": counts['both_wrong'],
    }
    compare_result = {
        "compare_id": compare_id,
        "entry_id": result["entry_id"],
        "optimized_entry_id": optimized_result["entry_id"],
        "metadata": metadata,
        "overall_performance": overall_performance,
        "sample_dict": sample_dict,
        "sample_rows": sample_rows,
        "meta_markdown": "\n".join(meta_lines),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(compare_result, output_dir / f"compare_{compare_id}.json")
    return compare_result
