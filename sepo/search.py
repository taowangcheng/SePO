"""Open-ended evolutionary search over an archive of candidate prompts."""
import logging
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import stages
from .config import STAGE_SEEDS, Stage
from .prompt_agent import PromptAgent
from .utils import append_jsonl, load_json, load_jsonl

SEARCH_SEED = 2026


def select_parents(rng, agent_ids, scores, children_counts, k):
    """Sample `k` parents with a tempered softmax over scores and a child-count penalty."""
    max_s = max(scores) if scores else 0.0
    min_s = min(scores) if scores else 0.0
    delta = max_s - min_s
    tau = max(delta * 2.0 / 3.0, 0.05)
    alpha = 0.4
    score_weights = [math.exp((s - max_s) / tau) for s in scores]
    child_weights = [1.0 / ((1 + c) ** alpha) for c in children_counts]
    probabilities = [sw * cw for sw, cw in zip(score_weights, child_weights)]
    total = sum(probabilities)
    if total <= 0 or any((not math.isfinite(p) or p < 0) for p in probabilities):
        probabilities = [1.0 / len(agent_ids)] * len(agent_ids)
    else:
        probabilities = [p / total for p in probabilities]
    return rng.choices(agent_ids, weights=probabilities, k=k), probabilities


class Archive:
    """Candidates of one stage with their objectives, scores and parents."""

    def __init__(self, scoring='objective'):
        self.scoring = scoring
        self.members = []
        self.objective = {}
        self.parent = {}
        self.children_count = {}

    def record(self, metadata):
        agent = metadata['agent_id']
        self.objective[agent] = float(metadata['objective'])
        self.parent[agent] = metadata['parent_id']
        self.children_count.setdefault(agent, 0)
        if metadata['parent_id'] is not None:
            self.children_count[metadata['parent_id']] += 1

    def score(self, agent):
        if self.scoring == 'parent_delta':
            parent = self.parent[agent]
            return 0.0 if parent is None else self.objective[agent] - self.objective[parent]
        return self.objective[agent]

    def admits(self, agent, admission='keep_all', epsilon=0.0):
        if admission == 'keep_better':
            return self.objective[agent] >= self.objective[self.parent[agent]] - epsilon
        return True

    def best(self):
        best_agent = None
        best_objective = float("-inf")
        for agent in self.members:
            if self.objective[agent] >= best_objective:
                best_objective = self.objective[agent]
                best_agent = agent
        return best_agent, best_objective


def _report(stage_dir, archive, produced, best_agent, best_objective):
    lines = ["# All Agents\n"]
    lines.append(f"Total Agents: {len(produced)}\n")
    lines.append(f"Archived Agents: {len(archive.members)}\n\n")
    lines.append(f"Best Agent: **{best_agent}** with Objective: {best_objective}\n\n")
    lines.append("# Agent Performances\n")
    lines.append("Bold represents Best Agent\n")
    depths = {}
    for agent in produced:
        parent = archive.parent[agent]
        depths[agent] = 0 if parent is None else depths[parent] + 1
        name = f"**{agent}**" if agent == best_agent else agent
        lines.append(f"- Agent ID: {name}, Objective: {archive.objective[agent]:.4f}, Parent: {parent}"
                     f", Depth: {depths[agent]}, Archived: {agent in archive.members}\n")
    lines.append("\n***\n")
    lines.append("\n\n# Best Agent's Prompt\n")
    lines.append(load_json(Path(stage_dir) / best_agent / "metadata.json")["prompt"])
    lines.append("\n***\n")
    lines.append("\n# All Agents' Prompts\n")
    for agent in produced:
        lines.append(f"\n\n# Agent ID: {agent}\n")
        lines.append(load_json(Path(stage_dir) / agent / "metadata.json")["prompt"])
        lines.append("\n***\n")
    return "".join(lines)


def run_search(stage_dir, args, stage_config, initial_prompt=None):
    """Run a pre-training or fine-tuning stage and return the best candidate and a report.

    In pre-training the candidates are prompt agent prompts and `initial_prompt`
    is not used. In fine-tuning the candidates are task agent prompts and
    `initial_prompt` is the prompt agent's prompt.
    """
    stage = stage_config['type']
    logger = logging.getLogger(stage.upper())
    rng = random.Random(SEARCH_SEED + STAGE_SEEDS[stage])
    stage_dir = Path(stage_dir)
    os.makedirs(stage_dir, exist_ok=True)
    history_path = stage_dir / "generations.jsonl"
    logger.info(f"Stage config: {stage_config}")

    prompt_agent = PromptAgent(stage_config['prompt_agent'], args.api_seed)
    if stage == Stage.PRE_TRAIN:
        prompt_agent.register(stages.ROOT_ID)
    else:
        prompt_agent.register(stages.FIXED_AGENT_ID, initial_prompt)

    if not history_path.exists():
        stages.create_root(stage_dir, args, stage_config, prompt_agent)
        append_jsonl({"generation": 0, "parents": [], "children": [stages.ROOT_ID], "archive": [stages.ROOT_ID]},
                     history_path)
    records = load_jsonl(history_path)
    archive = Archive(args.scoring)
    produced = [agent for record in records for agent in record["children"]]
    for agent in produced:
        archive.record(load_json(stage_dir / agent / "metadata.json"))
    archive.members = list(records[-1]["archive"])
    if stage == Stage.PRE_TRAIN:
        root_prompt = load_json(stage_dir / stages.ROOT_ID / "metadata.json")["prompt"]
        assert prompt_agent.prompt(stages.ROOT_ID) == root_prompt, "Seed prompt differs from the stored one"
        for agent in archive.members:
            if agent != stages.ROOT_ID:
                prompt_agent.register(agent, load_json(stage_dir / agent / "metadata.json")["prompt"])

    start_generation = records[-1]["generation"] + 1
    for generation in range(start_generation, args.generations + 1):
        start_time = time.perf_counter()
        agent_ids = list(archive.members)
        scores = [archive.score(agent) for agent in agent_ids]
        children_counts = [archive.children_count[agent] for agent in agent_ids]
        parents, probabilities = select_parents(rng, agent_ids, scores, children_counts, args.children)
        logger.info(f"Generation {generation}: candidates {agent_ids}, scores {scores}, "
                    f"children counts {children_counts}, probabilities {probabilities}, parents {parents}")
        children = []
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(stages.create_child, stage_dir, args, stage_config, prompt_agent, parent, generation, idx)
                for idx, parent in enumerate(parents)
            ]
            for future in as_completed(futures):
                try:
                    metadata = future.result()
                except Exception as e:
                    logger.exception(f"Child creation failed: {e}")
                    continue
                archive.record(metadata)
                children.append(metadata['agent_id'])
        admitted = [agent for agent in children if archive.admits(agent, args.admission, args.epsilon)]
        archive.members.extend(admitted)
        produced.extend(children)
        append_jsonl({"generation": generation, "parents": parents, "children": children,
                      "archive": archive.members}, history_path)
        logger.info(f"Generation {generation} finished in {(time.perf_counter() - start_time) / 60:.2f} minutes; "
                    f"archive: {archive.members}")

    best_agent, best_objective = archive.best()
    best_metadata = load_json(stage_dir / best_agent / "metadata.json")
    return best_metadata, _report(stage_dir, archive, produced, best_agent, best_objective)
