import argparse
import datetime
import logging
import time
from pathlib import Path

from dotenv import load_dotenv

from .config import Stage, load_task, set_config_dir
from .utils import load_json, save_json, save_text, setup_logger

logger = logging.getLogger('Task')

STAGES = (Stage.PRE_TRAIN, Stage.FINE_TUNE, Stage.BENCHMARK)


def build_parser():
    parser = argparse.ArgumentParser(prog="sepo", description="Run a task defined in the configuration files.")
    parser.add_argument("--task", required=True, help="Task id defined in the task configuration files.")
    parser.add_argument("--config-dir", default=None, help="Directory with models.yml and the task files.")
    parser.add_argument("--output-dir", default="runs", help="Parent directory of new run directories.")
    parser.add_argument("--run-dir", default=None, help="Run directory to use; an existing run is resumed.")
    parser.add_argument("--prompt-agent-prompt", default=None,
                        help="JSON file with the prompt agent prompt, for fine-tuning stages with `prompt: file`.")
    parser.add_argument("--task-prompt", default=None,
                        help="JSON file with the task agent prompt, for benchmark stages with `prompt: file`.")
    search = parser.add_argument_group("search")
    search.add_argument("--generations", type=int, default=5, help="Number of generations per stage.")
    search.add_argument("--children", type=int, default=2, help="Number of children per generation.")
    search.add_argument("--workers", type=int, default=2, help="Number of children created in parallel.")
    search.add_argument("--batch-size", type=int, default=16, help="Number of examples in a feedback batch.")
    search.add_argument("--admission", choices=["keep_all", "keep_better"], default="keep_all",
                        help="keep_all admits every child; keep_better admits a child whose objective is at least "
                             "its parent's minus epsilon.")
    search.add_argument("--epsilon", type=float, default=0.0, help="Tolerance of keep_better admission.")
    search.add_argument("--scoring", choices=["objective", "parent_delta"], default="objective",
                        help="Score used for parent selection: the candidate's objective, or its objective minus "
                             "its parent's.")
    evaluation = parser.add_argument_group("evaluation")
    evaluation.add_argument("--api-seed", type=int, default=None, help="Seed sent with model requests.")
    evaluation.add_argument("--timeout", type=int, default=1200, help="Timeout of a model request in seconds.")
    evaluation.add_argument("--retries", type=int, default=100, help="Retries of a failed model request.")
    evaluation.add_argument("--retry-interval", type=int, default=15, help="Seconds between retries.")
    evaluation.add_argument("--eval-batch-size", type=int, default=128, help="Concurrent requests per evaluation.")
    return parser


def resolve_prompt(run_dir, args, stage_config):
    """Prompt handed to a stage: the prompt agent's for fine-tuning, the task agent's for benchmarking."""
    stage = stage_config['type']
    mode = stage_config.get('prompt')
    if stage == Stage.PRE_TRAIN or mode is None:
        return None
    if mode == 'previous':
        path = run_dir / ("best_agent_pt.json" if stage == Stage.FINE_TUNE else "best_agent_ft.json")
    elif mode == 'file':
        path = args.prompt_agent_prompt if stage == Stage.FINE_TUNE else args.task_prompt
        if path is None:
            option = "--prompt-agent-prompt" if stage == Stage.FINE_TUNE else "--task-prompt"
            raise ValueError(f"Stage '{stage}' reads its prompt from a file; pass {option}.")
    else:
        raise ValueError(f"Unsupported prompt mode '{mode}'.")
    return load_json(path)["prompt"]


def run_stage(run_dir, args, stage_config):
    from .search import run_search
    from .stages import run_benchmark

    stage = stage_config['type']
    start_time = time.perf_counter()
    prompt = resolve_prompt(run_dir, args, stage_config)
    logger.info(f"Stage {stage} started with prompt: {prompt!r}")
    stage_dir = run_dir / stage
    if stage in (Stage.PRE_TRAIN, Stage.FINE_TUNE):
        best_metadata, report = run_search(stage_dir, args, stage_config, initial_prompt=prompt)
        save_json(best_metadata, run_dir / f"best_agent_{stage}.json")
    elif stage == Stage.BENCHMARK:
        report = run_benchmark(stage_dir, args, stage_config, system_prompt=prompt)
    else:
        raise ValueError(f"Unsupported stage '{stage}'.")
    save_text(report, run_dir / f"perf_report_{stage}.md")
    logger.info(f"Stage {stage} finished in {(time.perf_counter() - start_time) / 60:.2f} minutes.")


def main(argv=None):
    args = build_parser().parse_args(argv)
    load_dotenv()
    if args.config_dir:
        set_config_dir(args.config_dir)

    from . import benchmarks  # noqa: F401  registers the benchmarks with EvalScope
    from .evalscope_patches import add_eval_log, patch_empty_choices_retry
    patch_empty_choices_retry()

    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        run_dir = Path(args.output_dir) / args.task / datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(run_dir / "run.log")
    add_eval_log(run_dir / "eval.log")
    logger.info(f"Args: {vars(args)}")

    task_config, source = load_task(args.task)
    logger.info(f"Task '{args.task}' from {source}: {task_config}")
    try:
        if task_config['type'] in STAGES:
            run_stage(run_dir, args, task_config)
        elif task_config['type'] == 'mixed':
            for stage in STAGES:
                if task_config.get(stage) is not None:
                    run_stage(run_dir, args, task_config[stage])
        else:
            raise ValueError(f"Unsupported task type '{task_config['type']}'.")
    except Exception:
        logger.exception(f"Task '{args.task}' failed.")
        raise
    logger.info(f"Task '{args.task}' finished. Outputs are in {run_dir}.")
