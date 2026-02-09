"""
Harbor-compatible simple agent.
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from openai import OpenAI

load_dotenv()


class HarborSimpleAgent(BaseAgent):
    """Simple agent integrated with Harbor."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = "xai/grok-4-1-fast-reasoning",
        max_turns: int = 50,
        **kwargs,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.max_turns = max_turns
        self.client = OpenAI(
            api_key=os.getenv("XAI_API_KEY"), base_url="https://api.x.ai/v1"
        )
        self.total_tokens = 0

    @staticmethod
    def name() -> str:
        return "simple-agent"

    def version(self) -> str | None:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        """No setup needed."""
        pass

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        """Run the agent on a task."""
        messages = [
            {
                "role": "system",
                "content": """You are a helpful coding assistant working in a terminal environment.
You have access to:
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
            try:
                response = self.client.chat.completions.create(
                    model="grok-4-1-fast-reasoning", messages=messages, tools=tools
                )

                if response.usage:
                    self.total_tokens += response.usage.total_tokens

                message = response.choices[0].message
                messages.append(message.model_dump(exclude_unset=True))

                # Check completion
                if message.content and "TASK_COMPLETE" in message.content:
                    break

                # Handle tool calls
                if message.tool_calls:
                    for tool_call in message.tool_calls:
                        func_name = tool_call.function.name
                        args = json.loads(tool_call.function.arguments)

                        if func_name == "read_file":
                            result = await environment.exec(f"cat {args['path']}")
                            output = result.stdout if result.return_code == 0 else result.stderr
                        elif func_name == "write_file":
                            # Escape content for bash
                            content = args["content"].replace("'", "'\\''")
                            cmd = f"cat > {args['path']} << 'EOF'\n{args['content']}\nEOF"
                            result = await environment.exec(cmd)
                            output = f"Wrote to {args['path']}" if result.return_code == 0 else result.stderr
                        elif func_name == "exec_bash":
                            result = await environment.exec(args["command"])
                            output = json.dumps({
                                "stdout": result.stdout,
                                "stderr": result.stderr,
                                "return_code": result.return_code,
                            })
                        else:
                            output = f"Unknown tool: {func_name}"

                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": output,
                        })
                else:
                    break

            except Exception as e:
                self.logger.error(f"Error during turn {turn}: {e}")
                break

        # Log total tokens
        self.logger.info(f"Total tokens used: {self.total_tokens}")
