# Adapted from arc-agi-benchmarking (https://github.com/arcprize/arc-agi-benchmarking), MIT License,
# src/arc_agi_benchmarking/utils/parsing.py
import json
import re
from typing import List, Optional


def backscan_json_parser(log_str: str) -> Optional[List[List[int]]]:
    """
    Extract the last valid JSON substring that matches the List[List] structure
    from the given log string by scanning backwards from the end.
    """
    last_bracket_idx = -1
    closing_bracket = None
    for i in range(len(log_str) - 1, -1, -1):
        char = log_str[i]
        if char in (']', '}'):
            last_bracket_idx = i
            closing_bracket = char
            break

    if last_bracket_idx == -1:
        return None

    opening_bracket = '[' if closing_bracket == ']' else '{'

    bracket_counter = 1
    start_idx = -1

    for i in range(last_bracket_idx - 1, -1, -1):
        char = log_str[i]
        if char == closing_bracket:
            bracket_counter += 1
        elif char == opening_bracket:
            bracket_counter -= 1
            if bracket_counter == 0:
                start_idx = i
                break

    if start_idx == -1:
        return None

    json_candidate = log_str[start_idx:last_bracket_idx + 1]

    try:
        parsed_json = json.loads(json_candidate)
        if isinstance(parsed_json, list) and parsed_json and all(isinstance(row, list) for row in parsed_json):
            return parsed_json
        return None
    except json.JSONDecodeError:
        return None


def extract_from_boxed(log_str: str) -> Optional[List[List[int]]]:
    """Extract JSON from the first \\boxed{} command."""
    match = re.search(r"\\boxed\{(.*?)\}", log_str, re.DOTALL)
    if match:
        content = match.group(1).strip()
        try:
            parsed_json = json.loads(content)
            if isinstance(parsed_json, list) and all(isinstance(i, list) for i in parsed_json):
                return parsed_json
        except json.JSONDecodeError:
            pass
    return None


def extract_from_boxed_last(log_str: str) -> Optional[List[List[int]]]:
    """Extract JSON from the last \\boxed{} command."""
    blocks = re.findall(r"\\boxed\{(.*?)\}", log_str, re.DOTALL | re.IGNORECASE)
    if blocks:
        content = blocks[-1].strip()
        try:
            parsed_json = json.loads(content)
            if isinstance(parsed_json, list) and all(isinstance(i, list) for i in parsed_json):
                return parsed_json
        except json.JSONDecodeError:
            pass
    return None


def extract_from_tag_last(log_str: str) -> Optional[List[List[int]]]:
    """Extract JSON from the last <ANSWER></ANSWER> block."""
    blocks = re.findall(r"<ANSWER>(.*?)</ANSWER>", log_str, re.DOTALL | re.IGNORECASE)
    if blocks:
        content = blocks[-1].strip()
        try:
            parsed_json = json.loads(content)
            if isinstance(parsed_json, list) and all(isinstance(i, list) for i in parsed_json):
                return parsed_json
        except json.JSONDecodeError:
            pass
    return None


def parse_and_validate_json(response: str) -> Optional[List[List[int]]]:
    """Parse the answer grid of a response; raise ValueError if no parser succeeds."""
    parsing_attempts = [
        extract_from_tag_last,
        extract_from_boxed,
        extract_from_boxed_last,
        backscan_json_parser
    ]

    for parser in parsing_attempts:
        result = parser(response)
        if result is not None:
            if isinstance(result, list) and all(isinstance(row, list) for row in result):
                return result
            raise ValueError(f"Parser {parser.__name__} produced invalid structure: {result!r}")

    raise ValueError(f"Failed to parse response after all attempts: {response!r}")
