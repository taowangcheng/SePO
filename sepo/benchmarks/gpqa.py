from typing import Any, Dict

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.gpqa.gpqa_adapter import GPQAAdapter as EvalScopeGPQAAdapter
from evalscope.constants import Tags

GPQA_DESCRIPTION = """
GPQA is a challenging benchmark for evaluating large language models on graduate-level, Google-proof multiple-choice questions in biology, physics, and chemistry, all written by domain experts.
""".strip()

GPQA_SYSTEM_PROMPT = """
You are a professional science question solver.

Please solve the following multiple choice question. Think step by step.

The last line of your response should be of the following format: 'ANSWER: [LETTER]' (without quotes) where [LETTER] is one of A,B,C,D.
""".strip()

GPQA_USER_PROMPT = """
{question}

{choices}
""".strip()


@register_benchmark(
    BenchmarkMeta(
        name='GPQA',
        pretty_name='GPQA',
        tags=[Tags.KNOWLEDGE, Tags.MULTIPLE_CHOICE],
        description=GPQA_DESCRIPTION,
        dataset_id='taowangcheng/GPQA',
        subset_list=['bh'],
        metric_list=['acc'],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=GPQA_USER_PROMPT,
        system_prompt=GPQA_SYSTEM_PROMPT,
    )
)
class GPQAAdapter(EvalScopeGPQAAdapter):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.few_shot_num > 0:
            raise NotImplementedError(f'Few-shot evaluation is not implemented for {self.dataset_id}.')

    def format_fewshot_template(self, fewshot, sample):
        raise NotImplementedError(f'Few-shot evaluation is not implemented for {self.dataset_id}.')

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        processed_data = self._process_input(record)
        return Sample(
            input=record['Question'],
            choices=processed_data['choices'],
            target=processed_data['answer'],
            metadata={
                'correct_answer':
                record['Correct Answer'],
                'incorrect_answers':
                [record['Incorrect Answer 1'], record['Incorrect Answer 2'], record['Incorrect Answer 3']],
                'reasoning': record.get('reasoning', ''),
            },
        )
