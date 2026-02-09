"""
Harbor-compatible RLM agent with recursive decomposition.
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


class HarborRLMAgent(BaseAgent):
    """RLM agent with recursive decomposition, integrated with Harbor."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = "xai/grok-4-1-fast-reasoning",
        max_turns: int = 50,
        max_recursion_depth: int = 2,
        **kwargs,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.max_turns = max_turns
        self.max_recursion_depth = max_recursion_depth
        self.client = OpenAI(
            api_key=os.getenv("XAI_API_KEY"), base_url="https://api.x.ai/v1"
        )
        self.total_tokens = 0
        self.recursion_depth = 0
        self.environment = None

    @staticmethod
    def name() -> str:
        return "rlm-agent"

    def version(self) -> str | None:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        """No setup needed."""
        self.environment = environment

    async def _exec_tool(self, func_name: str, args: dict) -> str:
        """Execute a tool call using the Harbor environment."""
        if func_name == "read_file":
            result = await self.environment.exec(f"cat {args['path']}")
            return result.stdout if result.return_code == 0 else result.stderr
        elif func_name == "write_file":
            content = args["content"].replace("'", "'\\''")
            cmd = f"cat > {args['path']} << 'EOF'\n{args['content']}\nEOF"
            result = await self.environment.exec(cmd)
            return f"Wrote to {args['path']}" if result.return_code == 0 else result.stderr
        elif func_name == "exec_bash":
            result = await self.environment.exec(args["command"])
            return json.dumps({
                "stdout": result.stdout,
                "stderr": result.stderr,
                "return_code": result.return_code,
            })
        else:
            return f"Unknown tool: {func_name}"

    async def _solve_subtask(self, subtask: str) -> str:
        """Recursively solve a subtask."""
        if self.recursion_depth >= self.max_recursion_depth:
            return f"Max recursion depth reached. Cannot solve: {subtask}"

        self.recursion_depth += 1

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
            try:
                response = self.client.chat.completions.create(
                    model="grok-4-1-fast-reasoning", messages=messages, tools=tools
                )

                if response.usage:
                    self.total_tokens += response.usage.total_tokens

                message = response.choices[0].message
                messages.append(message.model_dump(exclude_unset=True))

                if message.content and "SUBTASK_COMPLETE" in message.content:
                    result_summary = message.content
                    break

                if message.tool_calls:
                    for tool_call in message.tool_calls:
                        func_name = tool_call.function.name
                        args = json.loads(tool_call.function.arguments)
                        output = await self._exec_tool(func_name, args)

                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": output,
                        })
                else:
                    break

            except Exception as e:
                result_summary = f"Error in subtask: {e}"
                break

        self.recursion_depth -= 1
        return result_summary

    async def _decompose_task(self, instruction: str) -> list[str]:
        """Decompose task into subtasks."""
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
                model="grok-4-1-fast-reasoning", messages=messages
            )

            if response.usage:
                self.total_tokens += response.usage.total_tokens

            content = response.choices[0].message.content
            if not content:
                return [instruction]

            # Parse JSON array
            start = content.find("[")
            end = content.rfind("]") + 1
            if start >= 0 and end > start:
                subtasks = json.loads(content[start:end])
                if isinstance(subtasks, list):
                    return subtasks

            return [instruction]

        except Exception as e:
            self.logger.error(f"Error decomposing task: {e}")
            return [instruction]

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        """Run the RLM agent on a task."""
        self.environment = environment
        self.total_tokens = 0
        self.recursion_depth = 0

        # Step 1: Decompose
        self.logger.info("[RLM] Decomposing task...")
        subtasks = await self._decompose_task(instruction)
        self.logger.info(f"[RLM] Found {len(subtasks)} subtasks")

        # Step 2: Solve subtasks
        results = []
        for i, subtask in enumerate(subtasks, 1):
            self.logger.info(f"[RLM] Solving subtask {i}/{len(subtasks)}...")
            result = await self._solve_subtask(subtask)
            results.append(result)

        # Step 3: Synthesize
        self.logger.info("[RLM] Synthesizing results...")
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
                model="grok-4-1-fast-reasoning", messages=synthesis_messages
            )

            if response.usage:
                self.total_tokens += response.usage.total_tokens

        except Exception as e:
            self.logger.error(f"Error in synthesis: {e}")

        self.logger.info(f"[RLM] Total tokens used: {self.total_tokens}")
