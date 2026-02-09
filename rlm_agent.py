"""
RLM-based coding agent.
Uses recursive decomposition to solve tasks.
"""

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


@dataclass
class Metrics:
    """Track agent performance metrics."""

    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    num_turns: int = 0
    num_tool_calls: int = 0
    num_recursive_calls: int = 0
    max_recursion_depth: int = 0
    start_time: float = field(default_factory=time.time)
    end_time: float | None = None
    success: bool = False

    @property
    def elapsed_time(self) -> float:
        end = self.end_time or time.time()
        return end - self.start_time


class RLMAgent:
    """RLM agent that uses recursive decomposition."""

    def __init__(
        self,
        model: str = "grok-4-1-fast-reasoning",
        max_turns: int = 50,
        max_recursion_depth: int = 3,
    ):
        self.model = model
        self.max_turns = max_turns
        self.max_recursion_depth = max_recursion_depth
        self.client = OpenAI(
            api_key=os.getenv("XAI_API_KEY"), base_url="https://api.x.ai/v1"
        )
        self.metrics = Metrics()
        self.work_dir = Path.cwd()
        self.recursion_depth = 0

    def _read_file(self, path: str) -> str:
        """Read a file from the workspace."""
        try:
            full_path = self.work_dir / path
            return full_path.read_text()
        except Exception as e:
            return f"Error reading file: {e}"

    def _write_file(self, path: str, content: str) -> str:
        """Write content to a file in the workspace."""
        try:
            full_path = self.work_dir / path
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_text(content)
            return f"Successfully wrote to {path}"
        except Exception as e:
            return f"Error writing file: {e}"

    def _exec_bash(self, command: str, timeout: int = 30) -> dict:
        """Execute a bash command in the workspace."""
        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=self.work_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "return_code": result.returncode,
            }
        except subprocess.TimeoutExpired:
            return {"stdout": "", "stderr": "Command timed out", "return_code": -1}
        except Exception as e:
            return {"stdout": "", "stderr": str(e), "return_code": -1}

    def _solve_subtask(self, subtask: str) -> str:
        """Recursively solve a subtask using a sub-agent."""
        if self.recursion_depth >= self.max_recursion_depth:
            return f"Max recursion depth reached. Cannot solve: {subtask}"

        self.metrics.num_recursive_calls += 1
        self.recursion_depth += 1
        self.metrics.max_recursion_depth = max(
            self.metrics.max_recursion_depth, self.recursion_depth
        )

        # Create a sub-agent with same state but deeper recursion
        sub_agent = RLMAgent(
            model=self.model,
            max_turns=self.max_turns // 2,  # Reduce turns for sub-tasks
            max_recursion_depth=self.max_recursion_depth,
        )
        sub_agent.work_dir = self.work_dir
        sub_agent.metrics = self.metrics  # Share metrics
        sub_agent.recursion_depth = self.recursion_depth

        # Solve the subtask
        messages = [
            {
                "role": "system",
                "content": """You are a sub-agent solving a specific subtask.
You have access to read_file, write_file, and exec_bash tools.
Solve ONLY this specific subtask, then respond with "SUBTASK_COMPLETE: <summary>".""",
            },
            {"role": "user", "content": subtask},
        ]

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Write to a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "exec_bash",
                    "description": "Execute bash command",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"},
                            "timeout": {"type": "integer", "default": 30},
                        },
                        "required": ["command"],
                    },
                },
            },
        ]

        result_summary = "No result"

        for turn in range(self.max_turns // 2):
            self.metrics.num_turns += 1

            try:
                response = self.client.chat.completions.create(
                    model=self.model, messages=messages, tools=tools
                )

                if response.usage:
                    self.metrics.prompt_tokens += response.usage.prompt_tokens
                    self.metrics.completion_tokens += response.usage.completion_tokens
                    self.metrics.total_tokens += response.usage.total_tokens

                message = response.choices[0].message
                messages.append(message.model_dump(exclude_unset=True))

                # Check for completion
                if message.content and "SUBTASK_COMPLETE" in message.content:
                    result_summary = message.content
                    break

                # Handle tool calls
                if message.tool_calls:
                    for tool_call in message.tool_calls:
                        self.metrics.num_tool_calls += 1
                        func_name = tool_call.function.name
                        args = json.loads(tool_call.function.arguments)

                        if func_name == "read_file":
                            output = self._read_file(args["path"])
                        elif func_name == "write_file":
                            output = self._write_file(args["path"], args["content"])
                        elif func_name == "exec_bash":
                            result = self._exec_bash(
                                args["command"], args.get("timeout", 30)
                            )
                            output = json.dumps(result)
                        else:
                            output = f"Unknown tool: {func_name}"

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": output,
                            }
                        )
                else:
                    break

            except Exception as e:
                result_summary = f"Error in subtask: {e}"
                break

        self.recursion_depth -= 1
        return result_summary

    def _decompose_task(self, instruction: str) -> list[str]:
        """Ask the model to decompose the task into subtasks."""
        self.metrics.num_turns += 1

        messages = [
            {
                "role": "system",
                "content": """You are a task decomposition agent.
Given a coding task, break it down into 2-4 concrete, actionable subtasks.
Return ONLY a JSON array of subtask strings, nothing else.
Example: ["subtask 1", "subtask 2", "subtask 3"]""",
            },
            {"role": "user", "content": f"Decompose this task:\n{instruction}"},
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=messages
            )

            if response.usage:
                self.metrics.prompt_tokens += response.usage.prompt_tokens
                self.metrics.completion_tokens += response.usage.completion_tokens
                self.metrics.total_tokens += response.usage.total_tokens

            content = response.choices[0].message.content
            if not content:
                return [instruction]

            # Try to parse JSON array
            try:
                # Extract JSON array from content (might have markdown formatting)
                start = content.find("[")
                end = content.rfind("]") + 1
                if start >= 0 and end > start:
                    subtasks = json.loads(content[start:end])
                    if isinstance(subtasks, list):
                        return subtasks
            except json.JSONDecodeError:
                pass

            # Fallback: treat each line as a subtask
            subtasks = [
                line.strip() for line in content.split("\n") if line.strip()
            ]
            return subtasks if subtasks else [instruction]

        except Exception as e:
            print(f"Error decomposing task: {e}")
            return [instruction]

    def solve(self, instruction: str, work_dir: Path | None = None) -> Metrics:
        """Solve a task using recursive decomposition."""
        if work_dir:
            self.work_dir = work_dir

        self.metrics = Metrics()
        self.recursion_depth = 0

        # Step 1: Decompose the task
        print(f"[RLM] Decomposing task...")
        subtasks = self._decompose_task(instruction)
        print(f"[RLM] Found {len(subtasks)} subtasks")

        # Step 2: Solve each subtask recursively
        results = []
        for i, subtask in enumerate(subtasks, 1):
            print(f"[RLM] Solving subtask {i}/{len(subtasks)}: {subtask[:60]}...")
            result = self._solve_subtask(subtask)
            results.append(result)
            print(f"[RLM] Subtask {i} result: {result[:100]}...")

        # Step 3: Final synthesis (check if task is complete)
        print(f"[RLM] Synthesizing results...")
        self.metrics.num_turns += 1

        synthesis_messages = [
            {
                "role": "system",
                "content": """You are verifying task completion.
Given the task and subtask results, determine if the task is complete.
Respond with ONLY "SUCCESS" or "FAILURE: <reason>".""",
            },
            {
                "role": "user",
                "content": f"""Task: {instruction}

Subtask results:
{chr(10).join(f'{i+1}. {r}' for i, r in enumerate(results))}

Is the task complete?""",
            },
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=synthesis_messages
            )

            if response.usage:
                self.metrics.prompt_tokens += response.usage.prompt_tokens
                self.metrics.completion_tokens += response.usage.completion_tokens
                self.metrics.total_tokens += response.usage.total_tokens

            content = response.choices[0].message.content or ""
            self.metrics.success = "SUCCESS" in content.upper()

        except Exception as e:
            print(f"Error in synthesis: {e}")
            self.metrics.success = False

        self.metrics.end_time = time.time()
        return self.metrics


def main():
    """Test the RLM agent."""
    agent = RLMAgent()
    instruction = "Create a file called 'hello.txt' with the content 'Hello, world!'"
    metrics = agent.solve(instruction)

    print(f"\n=== Results ===")
    print(f"Success: {metrics.success}")
    print(f"Turns: {metrics.num_turns}")
    print(f"Tool calls: {metrics.num_tool_calls}")
    print(f"Recursive calls: {metrics.num_recursive_calls}")
    print(f"Max recursion depth: {metrics.max_recursion_depth}")
    print(f"Total tokens: {metrics.total_tokens}")
    print(f"Time: {metrics.elapsed_time:.2f}s")


if __name__ == "__main__":
    main()
