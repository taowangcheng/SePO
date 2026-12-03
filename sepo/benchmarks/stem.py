from evalscope.api.benchmark import BenchmarkMeta, MultiChoiceAdapter
from evalscope.api.dataset import Sample
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags

STEM_DESCRIPTION = """
The STEM benchmark is designed to evaluate the performance of language models on subjects related to science, technology, engineering, and mathematics. It includes multiple-choice questions from domains such as physics, chemistry, biology, computer science, math, and engineering, providing a robust measure of a model's technical knowledge, quantitative reasoning, and scientific problem-solving abilities.
""".strip()

STEM_SYSTEM_PROMPT = """
You are a professional STEM question solver.

Please solve the following multiple choice question. Think step by step.

The last line of your response should be of the following format: 'ANSWER: [LETTER]' (without quotes) where [LETTER] is one of A,B,C,D.
""".strip()

STEM_USER_PROMPT = """
{question}

{choices}
""".strip()


@register_benchmark(
    BenchmarkMeta(
        name='STEM',
        pretty_name='STEM',
        tags=[Tags.KNOWLEDGE, Tags.MULTIPLE_CHOICE],
        description=STEM_DESCRIPTION,
        dataset_id='taowangcheng/STEM',
        subset_list=['bh'],
        metric_list=['acc'],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=STEM_USER_PROMPT,
        system_prompt=STEM_SYSTEM_PROMPT,
    )
)
class STEMAdapter(MultiChoiceAdapter):

    def record_to_sample(self, record) -> Sample:
        return Sample(
            input=record['question'],
            choices=record['choices'],
            target=('ABCD'[record['answer']]),
            metadata={
                'reasoning': record.get('reasoning', ''),
                'subject': record['subject']
            },
        )
