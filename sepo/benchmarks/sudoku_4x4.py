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

SUDOKU_4X4_DESCRIPTION = """
Sudoku-4x4 is a collection of 4x4 (2x2 subgrid) Sudoku puzzles and their solutions, commonly used to benchmark constraint satisfaction, logical reasoning, and search capabilities of models.
""".strip()

SUDOKU_4X4_SYSTEM_PROMPT = """
You are a professional Sudoku puzzle solver.

Please solve the following 4x4 Sudoku puzzle. Think step by step. 

The puzzle is provided as a 16-character string reading left-to-right, top-to-bottom, where '0' represents empty cells.

Rules:
- Fill empty cells with digits 1-4
- Each row must contain digits 1-4 exactly once
- Each column must contain digits 1-4 exactly once
- Each 2x2 sub-grid (box) must contain digits 1-4 exactly once

## Answer Format ##
Please provide your answer at the end of your response. Put your answer within tags <ANSWER></ANSWER>. Your answer must be a COMPLETE 16-character string with only the digits 1-4, representing your final solved grid.

For example, the format should look like
<ANSWER>
[16-character solution string with no spaces or separators]
</ANSWER>
"""

SUDOKU_4X4_USER_PROMPT = """
Sudoku puzzle: {question}
"""


def parse_sudoku_answer(response: str, total: int) -> str:
    """Digits of the last <ANSWER> block, keeping the last `total` of them."""
    blocks = re.findall(r"<ANSWER>(.*?)</ANSWER>", response, re.DOTALL | re.IGNORECASE)
    if blocks:
        answer_content = blocks[-1].strip()
        parsed_answer = "".join(filter(str.isdigit, answer_content))
        return parsed_answer[-total:]
    raise ValueError(f"No <ANSWER> tag found in the response:\n{response!r}.")


def validate_4x4_solution(answer: str) -> bool:
    """Return True if the 4x4 Sudoku solution is structurally valid (digits 1-4, rows/cols/subgrids)."""
    if len(answer) != 16:
        return False
    if not all(ch in "1234" for ch in answer):
        return False
    grid = [answer[i:i + 4] for i in range(0, 16, 4)]
    target = set("1234")
    for row in grid:
        if set(row) != target:
            return False
    for c in range(4):
        col = {grid[r][c] for r in range(4)}
        if col != target:
            return False
    for r in range(0, 4, 2):
        for c in range(0, 4, 2):
            sub = {grid[r + dr][c + dc] for dr in range(2) for dc in range(2)}
            if sub != target:
                return False
    return True


@register_benchmark(
    BenchmarkMeta(
        name='Sudoku-4x4',
        pretty_name='Sudoku-4x4',
        tags=[Tags.REASONING],
        description=SUDOKU_4X4_DESCRIPTION,
        dataset_id='taowangcheng/Sudoku-4x4',
        subset_list=['bh'],
        metric_list=['acc'],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=SUDOKU_4X4_USER_PROMPT,
        system_prompt=SUDOKU_4X4_SYSTEM_PROMPT,
    )
)
class Sudoku4x4Adapter(DefaultDataAdapter):

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        return Sample(
            input=record['Puzzle'],
            target=record['Solution'],
            metadata={
                'reasoning': record.get('reasoning', ''),
            },
        )

    def extract_answer(self, prediction: str, task_state: TaskState) -> str:
        total = 16
        try:
            parsed_answer = parse_sudoku_answer(prediction, total)
        except Exception:
            parsed_answer = 'NULL'
            logger.error('Extract Answer')
        return parsed_answer

    def match_score(
        self, original_prediction: str, filtered_prediction: str, reference: str, task_state: TaskState
    ) -> Score:
        score = Score(
            extracted_prediction=filtered_prediction,
            prediction=original_prediction,
        )
        total = 16
        try:
            parsed_answer = parse_sudoku_answer(original_prediction, total)
            if parsed_answer == reference:
                score.value['acc'] = 1.0
                assert len(parsed_answer) == total
                assert len(reference) == total
                assert validate_4x4_solution(parsed_answer)
            elif validate_4x4_solution(parsed_answer):
                score.value['acc'] = 1.0
                logger.warning(f'Solution is valid but does not match reference exactly.\nSample_id {task_state.sample_id} Group_id {task_state.group_id}')
                logger.warning(f'Parsed answer:\n{parsed_answer!r}')
            else:
                score.value['acc'] = 0.0
                if len(parsed_answer) != total:
                    raise ValueError(f"Parsed answer length {len(parsed_answer)} does not match expected total {total}.\n"
                                     f"Original_prediction:\n{original_prediction!r}\nParsed answer:\n{parsed_answer!r}")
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
        raise NotImplementedError("LLM-based scoring is not implemented for Sudoku-4x4.")
