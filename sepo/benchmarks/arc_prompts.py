# Adapted from arc-agi-benchmarking (https://github.com/arcprize/arc-agi-benchmarking), MIT License,
# src/arc_agi_benchmarking/prompts/prompt_manager.py
import json
from typing import List

ARC_DESCRIPTION = """
ARC can be seen as a general artificial intelligence benchmark, as a program synthesis benchmark, or as a psychometric intelligence test. It is targeted at both humans and artificially intelligent systems that aim at emulating a human-like form of general fluid intelligence.
""".strip()

ARC_SYSTEM_PROMPT = """
You are an expert at solving puzzles.

Below is a list of input and output pairs with a pattern. Your goal is to identify the pattern or transformation in the training examples that maps the input to the output, then apply that pattern to the test input to give a final output.

Think step by step. Respond in the format of the training output examples.

## Answer Format ##
Please provide your answer at the end of your response. Put your answer within tags <ANSWER></ANSWER>. Your answer will be a sequence of type List[List[int]].

For example, the format should look like
<ANSWER>
[[1, ...], [2, ...] ,...]
</ANSWER>
""".strip()

ARC_USER_PROMPT = """
--Training Examples--
{training_examples}
--End of Training Examples--

--Test Input--
{test_input}
--End of Test Input--
""".strip()


def convert_task_pairs_to_prompt(prompt_template, training_pairs: List[List[List[List]]], test_input: List[List]) -> str:
    """Fill the prompt template with the training pairs and the test input."""
    training_examples = ""
    for i, pair in enumerate(training_pairs):
        training_examples += f"--Example {i}-- \n\n INPUT: \n\n"
        training_examples += json.dumps(pair[0]) + "\n\n"
        training_examples += "OUTPUT: \n\n"
        training_examples += json.dumps(pair[1]) + "\n\n"
    test_input_str = json.dumps(test_input)
    return prompt_template.format(training_examples=training_examples, test_input=test_input_str)
