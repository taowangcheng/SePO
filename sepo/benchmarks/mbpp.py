# Adapted from the MBPP adapter of EvalScope (https://github.com/modelscope/evalscope), Apache-2.0.
import re
from typing import Any, Dict

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.metric import Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.logger import get_logger

logger = get_logger()

MBPP_DESCRIPTION = """
The MBPP benchmark is based on the Mostly Basic Python Problems dataset, a collection of crowd-sourced Python programming problems designed to be solvable by entry-level programmers. This benchmark tests a model's ability to solve basic Python programming tasks, covering programming fundamentals, standard library functionality, and related skills. Each problem consists of a task description, a code solution, and three automated test cases.
""".strip()

MBPP_SYSTEM_PROMPT = """
You are an expert Python programmer.

Please solve the following Python programming task. Think step by step.

Please provide your Python code that solves the task and passes the given tests at the end of your response. Put your Python code within tags <ANSWER></ANSWER>.
""".strip()

MBPP_USER_PROMPT = """
Task: {question}

Tests:
{tests}
""".strip()


@register_benchmark(
    BenchmarkMeta(
        name='MBPP',
        pretty_name='MBPP',
        tags=[Tags.CODING],
        description=MBPP_DESCRIPTION,
        dataset_id='taowangcheng/MBPP',
        subset_list=['bh'],
        metric_list=['acc'],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=MBPP_USER_PROMPT,
        system_prompt=MBPP_SYSTEM_PROMPT,
        review_timeout=20,
        sandbox_config={
            'image': 'python:3.11-slim',
            'tools_config': {
                'shell_executor': {},
                'python_executor': {}
            }
        },
    )
)
class MBPPAdapter(DefaultDataAdapter):
    """MBPP with answers in <ANSWER> tags, executed against the unit tests in a sandbox."""

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        return Sample(
            input=record['text'],
            target=record['code'],
            metadata={
                'test_list': record['test_list'],
                'task_id': record['task_id'],
                'test_setup_code': record['test_setup_code'],
                'reasoning': record.get('reasoning', ''),
            }
        )

    def sample_to_fewshot(self, sample: Sample) -> str:
        raise NotImplementedError('MBPP benchmark does not use few-shot prompting.')

    def format_prompt_template(self, sample: Sample) -> str:
        tests = '\n'.join(sample.metadata['test_list'])
        return self.prompt_template.format(question=sample.input, tests=tests)

    def format_fewshot_template(self, fewshot: str, sample: Sample) -> str:
        raise NotImplementedError('MBPP benchmark does not use few-shot prompting.')

    def extract_answer(self, prediction: str, task_state: TaskState) -> str:
        """Extract the code of the last <ANSWER> block."""
        try:
            blocks = re.findall(r"<ANSWER>(.*?)</ANSWER>", prediction, re.DOTALL | re.IGNORECASE)
            if blocks:
                parsed_answer = blocks[-1].strip()
            else:
                raise ValueError(f"No <ANSWER> tag found in the prediction:\n{prediction!r}.")
        except Exception:
            parsed_answer = 'NULL'
            logger.error(f'Extract Answer failed for prediction: {prediction!r}')
        prediction = parsed_answer

        code = self.postprocess_completion(prediction)
        code = '\n'.join([task_state.metadata['test_setup_code'], code])
        if 'if __name__ ==' in code:
            code = code[:code.index('if __name__ ==')]
        return code

    @classmethod
    def postprocess_completion(cls, completion, stop_words=['\nassert', '\n"""']):
        from evalscope.utils.code_utils import extract_code_from_freeform_completion

        if '[DONE]' in completion:
            completion = completion[:completion.index('[DONE]')]

        code, _ = extract_code_from_freeform_completion(completion, 'python', first_block_only=True)

        for st in stop_words:
            index = code.find(st)
            if index != -1:
                code = code[:index]
        return code

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:

        if not self.use_sandbox:
            raise RuntimeError(
                f'{self.pretty_name} benchmark requires sandboxed code '
                'execution for safety reasons. Please set use_sandbox in the task configuration.'
            )

        score = Score(
            extracted_prediction=filtered_prediction,
            prediction=original_prediction,
        )
        problem = task_state.metadata
        completion = filtered_prediction
        for test in task_state.metadata['test_list']:
            completion += '\n' + test + '\n'

        res = self.execute_code_in_sandbox(code=completion, timeout=self.review_timeout, language='python')
        passed = res.get('status') == 'success'
        score.value = {'acc': passed}
        score.metadata = {'task_id': problem['task_id'],
                          'timeout': self.review_timeout,
                          'execution_result': res,
                          'stop_reason': task_state.output.stop_reason,
                          'sample_id': task_state.sample_id,
                          'group_id': task_state.group_id}
        score.main_score_name = 'acc'

        return score
