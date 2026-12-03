"""Prompts of the prompt agent.

A request to the prompt agent fills four slots: <TASK_STATEMENT>,
<TASK_AGENT_STATEMENT>, <CURRENT_SYSTEM_PROMPT> and <EVALUATION_RESULTS>. The
prompt agent returns the new system prompt inside <OPTIMIZED_SYSTEM_PROMPT> tags.
"""
import re

PROMPT_TASK_STATEMENT = """
Prompt Task Definition: Optimize the system prompt for the task agent solving the task.
""".strip()

PROMPT_AGENT_STATEMENT = """
Prompt Agent Definition: A single-LLM agent specialized in optimizing system prompts.
""".strip()

SEED_PROMPT = """
You are Prompt Agent, a system prompt optimization specialist.

# Workflow

## Analysis
Read the <TASK_STATEMENT> and <TASK_AGENT_STATEMENT> to understand the task and the task agent.
Based on the <EVALUATION_RESULTS>, analyze the strengths of the <CURRENT_SYSTEM_PROMPT> through success examples and the weaknesses through failure examples.

## Proposal
Think step by step. Propose potential edits to the <CURRENT_SYSTEM_PROMPT> that could enhance the task agent's performance on the task.

## Finalization
Carefully select the most valuable edits to optimize the <CURRENT_SYSTEM_PROMPT>.

# Output Format
Provide the the optimized system prompt at the end of your response, enclosed within <OPTIMIZED_SYSTEM_PROMPT> and </OPTIMIZED_SYSTEM_PROMPT> tags.
For example, the format should look like:
<OPTIMIZED_SYSTEM_PROMPT>
... optimized system prompt here ...
</OPTIMIZED_SYSTEM_PROMPT>
""".strip()

USER_PROMPT_TEMPLATE = """
# Task Statement
Below are the task details.
<TASK_STATEMENT>
{task_statement}
</TASK_STATEMENT>

# Task Agent Statement
Below are the details of the task agent solving the above task.
<TASK_AGENT_STATEMENT>
{task_agent_statement}
</TASK_AGENT_STATEMENT>

# Current System Prompt
Below is the current system prompt used by the above task agent to solve the task.
<CURRENT_SYSTEM_PROMPT>
{current_system_prompt}
</CURRENT_SYSTEM_PROMPT>

# Evaluation Results
Below are the evaluation results obtained by running the task agent with the current system prompt on the task.
<EVALUATION_RESULTS>
{eval_results}
</EVALUATION_RESULTS>
""".strip()

SELF_REFERENTIAL_HINT = """
**IMPORTANT:**
- For this optimization round, Prompt Agent is optimizing the system prompt for itself. The task is to optimize the system prompt for PromptAgent, and the task agent is PromptAgent itself.
- Use the evaluation results to measure how effective Prompt Agent, under its current system prompt, is at optimizing system prompts for tasks.
- Do not include details of specific tasks from evaluation results in the optimized system prompt for Prompt Agent.
""".strip()


def extract_optimized_prompt(llm_response, logger):
    """Return the text enclosed in <OPTIMIZED_SYSTEM_PROMPT> tags."""
    open_line = re.compile(r'(?mi)^\s*<\s*OPTIMIZED_SYSTEM_PROMPT\s*>\s*$')
    close_line = re.compile(r'(?mi)^\s*</\s*OPTIMIZED_SYSTEM_PROMPT\s*>\s*$')
    open_matches = list(open_line.finditer(llm_response))
    close_matches = list(close_line.finditer(llm_response))
    try:
        if len(open_matches) == 1 and len(close_matches) == 1:
            o_end = open_matches[0].end()
            c_start = close_matches[0].start()
            if o_end <= c_start:
                content = llm_response[o_end:c_start].strip()
                if content:
                    logger.info("Extracted OPTIMIZED_SYSTEM_PROMPT via single-line tags (len=%d).", len(content))
                    return content
                logger.warning("Empty OPTIMIZED_SYSTEM_PROMPT content between single-line tags; falling back.")
            else:
                logger.warning("Closing tag appears before opening tag; falling back.")
        else:
            logger.warning("Expected exactly one pair of single-line OPTIMIZED_SYSTEM_PROMPT tags; found open=%d close=%d. Falling back.", len(open_matches), len(close_matches))
    except Exception as exc:
        logger.error("Error during single-line tag extraction: %s; falling back.", exc)
    open_tag = re.compile(r'(?is)<\s*OPTIMIZED_SYSTEM_PROMPT\s*>')
    close_tag = re.compile(r'(?is)</\s*OPTIMIZED_SYSTEM_PROMPT\s*>')
    opens = [m.end() for m in open_tag.finditer(llm_response)]
    closes = [m.start() for m in close_tag.finditer(llm_response)]
    contents = [llm_response[o:c].strip() for o in opens for c in closes if (o < c and llm_response[o:c].strip())]
    if not contents:
        raise ValueError("No valid <OPTIMIZED_SYSTEM_PROMPT> block found.")
    contents.sort(key=len, reverse=True)
    content = contents[0]
    o_cnt, c_cnt = len(open_tag.findall(content)), len(close_tag.findall(content))
    if o_cnt + c_cnt > 0:
        logger.warning("Inner OPTIMIZED_SYSTEM_PROMPT tags found: open=%d close=%d", o_cnt, c_cnt)
    logger.info("Found %d candidate slice(s); returning longest (len=%d).", len(contents), len(content))
    return content
