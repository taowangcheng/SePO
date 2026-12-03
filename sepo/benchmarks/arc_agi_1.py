import json
from collections import defaultdict
from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import AggScore, SampleScore, Score
from evalscope.api.registry import register_aggregation, register_benchmark
from evalscope.constants import Tags
from evalscope.metrics.metric import Mean, MeanPassAtK, calculate_pass_at_k
from evalscope.utils.logger import get_logger

from .arc_parsing import parse_and_validate_json
from .arc_prompts import ARC_DESCRIPTION, ARC_SYSTEM_PROMPT, ARC_USER_PROMPT, convert_task_pairs_to_prompt

logger = get_logger()


@register_benchmark(
    BenchmarkMeta(
        name='ARC-AGI-1',
        pretty_name='ARC-AGI-1',
        tags=[Tags.REASONING],
        description=ARC_DESCRIPTION,
        dataset_id='taowangcheng/ARC-AGI-1',
        subset_list=['bh'],
        metric_list=['acc'],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=ARC_USER_PROMPT,
        system_prompt=ARC_SYSTEM_PROMPT,
    )
)
class ARCAGI1Adapter(DefaultDataAdapter):

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        return Sample(
            input=json.dumps(record['test_input']),
            target=json.dumps(record['test_output']),
            metadata={
                'task_id': record['task_id'],
                'test_id': record['test_id'],
                'num_tests': record['num_tests'],
                'training_pairs': json.dumps(record['training_pairs']),
                'reasoning': json.dumps(record.get('reasoning', '')),
            },
        )

    def format_prompt_template(self, sample: Sample) -> str:
        test_input = json.loads(sample.input)
        training_pairs = json.loads(sample.metadata['training_pairs'])
        return convert_task_pairs_to_prompt(self.prompt_template, training_pairs, test_input)

    def extract_answer(self, prediction: str, task_state: TaskState) -> str:
        try:
            parsed_answer = parse_and_validate_json(prediction)
            assert parsed_answer is not None, "Parsed answer is None"
        except Exception:
            logger.error('Extract Answer')
            parsed_answer = None
        return json.dumps(parsed_answer)

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        score = Score(
            extracted_prediction=filtered_prediction,
            prediction=original_prediction,
        )
        try:
            parsed_answer = parse_and_validate_json(original_prediction)
            assert parsed_answer is not None, "Parsed answer is None"
            if parsed_answer == json.loads(reference):
                score.value['acc'] = 1.0
            else:
                score.value['acc'] = 0.0
        except Exception as e:
            logger.error(f'Sample_id {task_state.sample_id} Group_id {task_state.group_id}')
            logger.error(f'Stop Reason: {task_state.output.stop_reason}')
            logger.error(f'Custom Grading: {e}')
            score.value['acc'] = 0.0
            score.metadata['acc'] = f'grading_error: {str(e)}'
        return score

    def llm_match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        raise NotImplementedError("LLM-based scoring is not implemented for ARC-AGI-1.")


@register_aggregation(name='arc_mean')
class ARCMean(Mean):
    """Mean per ARC task, then mean across tasks, so that every task has equal weight.

    Every sample must carry task_id and num_tests in its sample_metadata, and
    num_tests must equal the number of test inputs of the task.
    """

    name = 'arc_mean'

    def __call__(self, scores: List[SampleScore]) -> List[AggScore]:
        if not scores:
            return []
        total_samples = len(scores)
        metric_task_values = defaultdict(lambda: defaultdict(list))
        task_num_tests: Dict[str, int] = {}
        task_samples = defaultdict(list)
        task_groups = defaultdict(set)
        for score in scores:
            if not score.sample_metadata:
                raise ValueError(f'sample_metadata missing for sample {score.sample_id}')
            task_id = score.sample_metadata.get('task_id')
            if task_id is None:
                raise ValueError(f'task_id missing in sample_metadata for sample {score.sample_id}')
            num_tests = score.sample_metadata.get('num_tests')
            if num_tests is None:
                raise ValueError(f'num_tests missing in sample_metadata for task {task_id}, sample {score.sample_id}')
            if task_id in task_num_tests and task_num_tests[task_id] != num_tests:
                raise ValueError(
                    f'num_tests inconsistent within task {task_id}: '
                    f'{task_num_tests[task_id]} vs {num_tests}'
                )
            task_num_tests[task_id] = num_tests
            task_samples[task_id].append(score.sample_id)
            task_groups[task_id].add(score.group_id)
            for metric_name, value in score.score.value.items():
                metric_task_values[metric_name][task_id].append(value)
        for task_id, samples in task_samples.items():
            assert len(samples) == len(set(samples)), f"duplicate samples found in task {task_id}"
        for task_id, groups in task_groups.items():
            expected = task_num_tests[task_id]
            if len(groups) != expected:
                raise ValueError(
                    f'group count mismatch for task {task_id}: got {len(groups)}, expected num_tests {expected}'
                )

        aggregated_scores: List[AggScore] = []
        for metric_name, task_values in metric_task_values.items():
            per_task_means = []
            task_ids = []
            for task_id, values in task_values.items():
                expected = len(task_samples[task_id])
                if len(values) != expected:
                    raise ValueError(
                        f'metric values count mismatch for task {task_id}, metric {metric_name}: '
                        f'got {len(values)}, expected {expected}'
                    )
                per_task_means.append(self.agg_func(values))
                task_ids.append(task_id)
            if not per_task_means:
                continue
            aggregated_scores.append(
                AggScore(
                    score=self.agg_func(per_task_means),
                    metric_name=metric_name,
                    aggregation_name=self.name,
                    num=len(per_task_means),
                    ids=task_ids,
                    metadata={
                        'task_means': dict(zip(task_ids, per_task_means)),
                        'num_samples': total_samples,
                        'num_groups': sum(len(task_groups[tid]) for tid in task_ids),
                        'num_tasks': len(task_ids),
                    }
                )
            )
        return aggregated_scores


# Adapted from MeanPassAtK of EvalScope (https://github.com/modelscope/evalscope), Apache-2.0.
@register_aggregation(name='arc_mean_and_pass_at_k')
class ARCMeanPassAtK(MeanPassAtK):
    """Add pass@n for every n <= k to each sample, then aggregate with ARCMean.

    For each metric, scores are grouped by group_id, k is the number of samples
    per group, and every sample receives the pass@n of its group.
    """

    def __init__(self):
        self.name = 'arc_mean_and_pass_at_k'

    def __call__(self, scores: List[SampleScore]) -> List[AggScore]:
        if not scores:
            return []

        metrics = list(scores[0].score.value.keys())

        for metric_name in metrics:
            group_values: Dict[str, List[float]] = defaultdict(list)
            for s in scores:
                group_id = getattr(s, 'group_id', s.sample_id)
                value = float(s.score.value[metric_name])
                group_values[group_id].append(value)

            if not group_values:
                continue

            k = int(len(scores) / len(group_values)) if len(group_values) > 0 else 1
            if k <= 0:
                k = 1

            num_samples: List[int] = []
            num_correct: List[int] = []
            group_order: List[str] = []
            for gid, vals in group_values.items():
                group_order.append(gid)
                num_samples.append(len(vals))
                num_correct.append(int(sum(vals)))

            pass_at_n_maps = {}
            for n in range(1, k + 1):
                pass_at_n_list = calculate_pass_at_k(num_samples, num_correct, n)
                pass_at_n_maps[n] = {gid: float(v) for gid, v in zip(group_order, pass_at_n_list)}

            for s in scores:
                group_id = getattr(s, 'group_id', s.sample_id)
                for n in range(1, k + 1):
                    s.score.value[f'{metric_name}_pass@{n}'] = pass_at_n_maps[n][group_id]

        return ARCMean()(scores)
