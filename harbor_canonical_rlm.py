"""
Harbor agent using canonical RLM with proper async/sync bridge.
"""

import asyncio
import os
import sys
from pathlib import Path

import nest_asyncio
from dotenv import load_dotenv
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from rlm import RLM

load_dotenv()

# Enable nested event loops - allows sync REPL to call async Harbor functions
nest_asyncio.apply()


class HarborCanonicalRLM(BaseAgent):
    """Canonical RLM integrated with Harbor."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = "xai/grok-4-1-fast-reasoning",
        max_depth: int = 2,
        max_iterations: int = 30,
        **kwargs,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.max_depth = max_depth
        self.max_iterations = max_iterations

    @staticmethod
    def name() -> str:
        return "canonical-rlm"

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
        """Run canonical RLM with Harbor environment integration."""

        # Inject Harbor environment into a module so REPL setup_code can access it
        class _HarborEnvHolder:
            env = environment

        sys.modules['__harbor_env_holder__'] = _HarborEnvHolder

        # Setup code runs in the REPL and creates sync wrappers for async Harbor calls
        setup_code = """
import asyncio

# Get Harbor environment from injected module
import __harbor_env_holder__
_harbor_env = __harbor_env_holder__.env

def bash(command):
    '''Execute bash in Harbor Docker container (sync wrapper for async call)'''
    try:
        loop = asyncio.get_event_loop()
        result = loop.run_until_complete(_harbor_env.exec(command))
        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "return_code": result.return_code,
        }
    except Exception as e:
        return {"stdout": "", "stderr": str(e), "return_code": -1}
"""

        # Build the task prompt
        full_prompt = f"""You are a coding assistant working in a terminal environment.

Available functions in Python REPL:
- bash(cmd): Execute bash command in container (returns dict with stdout, stderr, return_code)
- llm_query(prompt): Recursively call yourself for subtasks
- llm_query_batched(prompts): Make parallel recursive calls
- FINAL_VAR(var_name): Return a variable as your final answer
- SHOW_VARS(): Show all variables you've created

Task: {instruction}

Write Python code in ```repl blocks to solve this task. The bash() function executes commands in the Docker container where the task runs.

Example usage:
```repl
# Check what's in the directory
result = bash("ls -la /app")
print(result['stdout'])

# Read a file
content = bash("cat /app/README.md")
print(content['stdout'])

# Write to a file
bash("echo 'Hello World' > /app/output.txt")

# If you need to work with the data, store in variables
output = result['stdout']
FINAL_VAR("output")
```

Now solve the task above!
"""

        try:
            self.logger.info("Starting canonical RLM with Harbor integration...")

            # Create RLM instance with our custom setup code
            rlm = RLM(
                backend="litellm",
                backend_kwargs={
                    "model_name": "xai/grok-4-1-fast-reasoning",
                    "api_key": os.getenv("XAI_API_KEY"),
                    "api_base": "https://api.x.ai/v1",
                },
                environment="local",
                environment_kwargs={
                    "setup_code": setup_code,
                },
                max_depth=self.max_depth,
                max_iterations=self.max_iterations,
                verbose=True,
            )

            self.logger.info("Running RLM completion...")
            result = rlm.completion(prompt=full_prompt)

            self.logger.info(f"RLM completed with result: {result.response[:200]}...")

        except Exception as e:
            self.logger.error(f"Error running canonical RLM: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
        finally:
            if 'rlm' in locals():
                rlm.close()

            # Clean up injected module
            if '__harbor_env_holder__' in sys.modules:
                del sys.modules['__harbor_env_holder__']
