"""
Simple pi-style coding agent.
Direct problem-solving without decomposition.
"""

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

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
    start_time: float = field(default_factory=time.time)
    end_time: float | None = None
    success: bool = False

    @property
    def elapsed_time(self) -> float:
        end = self.end_time or time.time()
        return end - self.start_time


class SimpleAgent:
    """Simple coding agent that solves tasks directly without decomposition."""

    def __init__(self, model: str = "grok-4-1-fast-reasoning", max_turns: int = 50):
        self.model = model
        self.max_turns = max_turns
        self.client = OpenAI(
            api_key=os.getenv("XAI_API_KEY"), base_url="https://api.x.ai/v1"
        )
        self.metrics = Metrics()
        self.messages = []
        self.work_dir = Path.cwd()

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

    def _handle_tool_calls(self, tool_calls) -> list[dict]:
        """Execute tool calls and return results."""
        results = []
        for tool_call in tool_calls:
            self.metrics.num_tool_calls += 1
            func_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            if func_name == "read_file":
                output = self._read_file(args["path"])
            elif func_name == "write_file":
                output = self._write_file(args["path"], args["content"])
            elif func_name == "exec_bash":
                result = self._exec_bash(args["command"], args.get("timeout", 30))
                output = json.dumps(result)
            else:
                output = f"Unknown tool: {func_name}"

            results.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": output,
                }
            )

        return results

    def solve(self, instruction: str, work_dir: Path | None = None) -> Metrics:
        """Solve a task given an instruction."""
        if work_dir:
            self.work_dir = work_dir

        self.metrics = Metrics()
        self.messages = [
            {
                "role": "system",
                "content": """You are a helpful coding assistant. You have access to:
- read_file(path): Read a file
- write_file(path, content): Write content to a file
- exec_bash(command, timeout=30): Execute a bash command

Solve the task step by step. When you're done, respond with "TASK_COMPLETE".""",
            },
            {"role": "user", "content": instruction},
        ]

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from the workspace",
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
                    "description": "Write content to a file",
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
                    "description": "Execute a bash command",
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

        for turn in range(self.max_turns):
            self.metrics.num_turns += 1

            try:
                response = self.client.chat.completions.create(
                    model=self.model, messages=self.messages, tools=tools
                )

                # Update token metrics
                if response.usage:
                    self.metrics.prompt_tokens += response.usage.prompt_tokens
                    self.metrics.completion_tokens += response.usage.completion_tokens
                    self.metrics.total_tokens += response.usage.total_tokens

                message = response.choices[0].message
                self.messages.append(message.model_dump(exclude_unset=True))

                # Check if task is complete
                if message.content and "TASK_COMPLETE" in message.content:
                    self.metrics.success = True
                    break

                # Handle tool calls
                if message.tool_calls:
                    tool_results = self._handle_tool_calls(message.tool_calls)
                    self.messages.extend(tool_results)
                else:
                    # No tool calls and no completion signal
                    break

            except Exception as e:
                print(f"Error during turn {turn}: {e}")
                break

        self.metrics.end_time = time.time()
        return self.metrics


def main():
    """Test the simple agent."""
    agent = SimpleAgent()
    instruction = "Create a file called 'hello.txt' with the content 'Hello, world!'"
    metrics = agent.solve(instruction)

    print(f"Success: {metrics.success}")
    print(f"Turns: {metrics.num_turns}")
    print(f"Tool calls: {metrics.num_tool_calls}")
    print(f"Total tokens: {metrics.total_tokens}")
    print(f"Time: {metrics.elapsed_time:.2f}s")


if __name__ == "__main__":
    main()
