import argparse
from functools import cache
import os
from pathlib import Path
import threading
from queue import Queue

import yaml

from agent.agent_loop import AgentLoop, producer, consumer
from tools import ONE_STAGE_TOOL_NAMES
from prompt.agent import one_stage_prompt, teacher_prompt
from util.llm import ParallelOpenAICompletion


class OneStageAgent(AgentLoop):
    def build_query(self):
        return f"Current Date: {self.conversation.question_date}\n{self.conversation.question}"

    def run(self):
        client = ParallelOpenAICompletion(base_url=self.base_url, api_key=self.api_key, max_workers=1)
        self.run_native_dialogue(
            client, "one_stage", one_stage_prompt, self.build_query(), ONE_STAGE_TOOL_NAMES,
            tool_schemas=training_tools(),
        )


@cache
def training_tools():
    config = Path(__file__).resolve().parents[1] / "agentic_rl" / "agentic_tools.yaml"
    return [tool["tool_schema"] for tool in yaml.safe_load(config.read_text())["tools"]]


class TeacherOneStageAgent(OneStageAgent):
    def run(self):
        thinking = os.getenv("TEACHER_THINKING", "enabled")
        if thinking not in {"enabled", "disabled"}:
            raise ValueError("TEACHER_THINKING must be enabled or disabled.")
        request_options = {"extra_body": {"thinking": {"type": thinking}}}
        if thinking == "enabled":
            request_options["reasoning_effort"] = os.getenv("TEACHER_REASONING_EFFORT", "low")
        client = ParallelOpenAICompletion(base_url=self.base_url, api_key=self.api_key, max_workers=1)
        self.run_native_dialogue(
            client, "one_stage", teacher_prompt, self.build_query(), ONE_STAGE_TOOL_NAMES,
            tool_schemas=training_tools(),
            request_options=request_options,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hyp_file", type=str, required=True)
    parser.add_argument("--ref_file", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--base_url")
    parser.add_argument("--api_key")
    parser.add_argument("--native", action="store_true", help="Compatibility flag. Native API tool calls are the default.")
    parser.add_argument("--teacher", action="store_true", help="Record trajectories using the teacher prompt and tool schemas.")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    queue = Queue(args.threads)
    agent_class = TeacherOneStageAgent if args.teacher else OneStageAgent

    # Create processes
    producer_process = threading.Thread(target=producer, args=(queue, args.hyp_file, args.ref_file, args.threads))
    consumers = []
    for _ in range(args.threads):
        consumers.append(threading.Thread(
            target=consumer,
            args=(agent_class, queue, args.hyp_file, args.model, args.base_url, args.api_key),
        ))

    # Start processes
    producer_process.start()
    for consumer_process in consumers:
        consumer_process.start()

    # Join processes
    producer_process.join()
    for consumer_process in consumers:
        consumer_process.join()
