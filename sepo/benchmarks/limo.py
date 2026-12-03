from typing import Any, Dict

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.aime.aime25_adapter import AIME25Adapter
from evalscope.constants import Tags

LIMO_DESCRIPTION = """
The LIMO benchmark is based on the LIMO (Less Is More for Reasoning) dataset, which contains 800 carefully curated mathematical problems from sources including NuminaMath-CoT, DeepScaleR, AIME, MATH, and Chinese mathematics exams. It tests a model's ability to solve challenging mathematics problems across multiple difficulty levels.
""".strip()

LIMO_SYSTEM_PROMPT = """
You are a professional math problem solver.

Please solve the following math problem. Think step by step.

Put your answer inside \\boxed{}.
""".strip()

LIMO_USER_PROMPT = """
Problem: {question}
""".strip()


@register_benchmark(
    BenchmarkMeta(
        name='LIMO',
        pretty_name='LIMO',
        tags=[Tags.MATH, Tags.REASONING],
        description=LIMO_DESCRIPTION,
        dataset_id='taowangcheng/LIMO',
        subset_list=['bh'],
        metric_list=[{
            'acc': {
                'numeric': True
            }
        }],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=LIMO_USER_PROMPT,
        system_prompt=LIMO_SYSTEM_PROMPT,
    )
)
class LIMOAdapter(AIME25Adapter):

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        return Sample(
            input=record['question'],
            target=record['answer'],
            metadata={
                'reasoning': record.get('reasoning', ''),
            },
        )
