from typing import Any, Dict

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.aime.aime25_adapter import AIME25Adapter
from evalscope.constants import Tags

AIME_DESCRIPTION = """
The AIME benchmark is based on problems from the American Invitational Mathematics Examination, a prestigious high school mathematics competition. This benchmark tests a model\'s ability to solve challenging mathematics problems by generating step-by-step solutions and providing the correct final answer.
""".strip()

AIME_SYSTEM_PROMPT = """
You are a professional math problem solver.

Please solve the following math problem. Think step by step.

Put your answer inside \\boxed{}.
""".strip()

AIME_USER_PROMPT = """
Problem: {question}
""".strip()


@register_benchmark(
    BenchmarkMeta(
        name='AIME',
        pretty_name='AIME',
        tags=[Tags.MATH, Tags.REASONING],
        description=AIME_DESCRIPTION,
        dataset_id='taowangcheng/AIME',
        subset_list=['bh'],
        metric_list=[{
            'acc': {
                'numeric': True
            }
        }],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=AIME_USER_PROMPT,
        system_prompt=AIME_SYSTEM_PROMPT,
    )
)
class AIMEAdapter(AIME25Adapter):

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        return Sample(
            input=record['question'],
            target=record['answer'],
            metadata={
                'reasoning': record.get('reasoning', ''),
            },
        )
