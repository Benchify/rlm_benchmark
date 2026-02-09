"""
Compare simple vs RLM agents on coding tasks.
"""

import tempfile
from pathlib import Path

from rlm_agent import RLMAgent
from simple_agent import SimpleAgent


def test_task(task_name: str, instruction: str, verification_fn=None):
    """Test both agents on a task."""
    print(f"\n{'='*60}")
    print(f"Task: {task_name}")
    print(f"{'='*60}\n")

    # Create temporary work directory
    with tempfile.TemporaryDirectory() as tmpdir:
        work_dir = Path(tmpdir)

        # Test Simple Agent
        print("[SIMPLE AGENT]")
        simple = SimpleAgent(max_turns=30)
        simple_metrics = simple.solve(instruction, work_dir)

        print(f"✓ Success: {simple_metrics.success}")
        print(f"  Turns: {simple_metrics.num_turns}")
        print(f"  Tool calls: {simple_metrics.num_tool_calls}")
        print(f"  Tokens: {simple_metrics.total_tokens:,}")
        print(f"  Time: {simple_metrics.elapsed_time:.2f}s")

        # Verify if we have a verification function
        simple_verified = verification_fn(work_dir) if verification_fn else simple_metrics.success
        if verification_fn:
            print(f"  Verified: {simple_verified}")

    # Create new temp dir for RLM agent
    with tempfile.TemporaryDirectory() as tmpdir:
        work_dir = Path(tmpdir)

        # Test RLM Agent
        print(f"\n[RLM AGENT]")
        rlm = RLMAgent(max_turns=30, max_recursion_depth=2)
        rlm_metrics = rlm.solve(instruction, work_dir)

        print(f"✓ Success: {rlm_metrics.success}")
        print(f"  Turns: {rlm_metrics.num_turns}")
        print(f"  Tool calls: {rlm_metrics.num_tool_calls}")
        print(f"  Recursive calls: {rlm_metrics.num_recursive_calls}")
        print(f"  Max depth: {rlm_metrics.max_recursion_depth}")
        print(f"  Tokens: {rlm_metrics.total_tokens:,}")
        print(f"  Time: {rlm_metrics.elapsed_time:.2f}s")

        # Verify
        rlm_verified = verification_fn(work_dir) if verification_fn else rlm_metrics.success
        if verification_fn:
            print(f"  Verified: {rlm_verified}")

    # Comparison
    print(f"\n[COMPARISON]")
    print(f"  Token ratio (RLM/Simple): {rlm_metrics.total_tokens / max(simple_metrics.total_tokens, 1):.2f}x")
    print(f"  Time ratio (RLM/Simple): {rlm_metrics.elapsed_time / max(simple_metrics.elapsed_time, 1):.2f}x")
    print(f"  Turn ratio (RLM/Simple): {rlm_metrics.num_turns / max(simple_metrics.num_turns, 1):.2f}x")

    return {
        "simple": simple_metrics,
        "rlm": rlm_metrics,
        "simple_verified": simple_verified,
        "rlm_verified": rlm_verified,
    }


def main():
    """Run comparison tests."""

    # Task 1: Simple file creation
    test_task(
        "Create Hello World File",
        "Create a file called 'hello.txt' containing the text 'Hello, World!'",
        lambda d: (d / "hello.txt").exists() and (d / "hello.txt").read_text() == "Hello, World!"
    )

    # Task 2: Write and test a Python script
    test_task(
        "Fibonacci Script",
        """Create a Python script 'fib.py' that:
1. Defines a function fibonacci(n) that returns the nth Fibonacci number
2. When run as main, prints fibonacci(10)
3. Includes a basic assert to test fibonacci(5) == 5

Then run the script to verify it works.""",
        lambda d: (d / "fib.py").exists()
    )

    # Task 3: Debug and fix buggy code
    test_task(
        "Debug Sorting Function",
        """Create a file 'sort.py' with this buggy code:
```python
def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n-i):  # BUG: should be n-i-1
            if arr[j] > arr[j+1]:
                arr[j], arr[j+1] = arr[j+1], arr[j]
    return arr

print(bubble_sort([5,2,8,1,9]))
```

Then fix the bug and run the script to verify it works.""",
        lambda d: (d / "sort.py").exists()
    )

    # Task 4: Multi-file task
    test_task(
        "Create Module with Tests",
        """Create a Python module with:
1. 'math_utils.py' with functions: add(a,b), multiply(a,b), power(a,b)
2. 'test_math.py' that imports math_utils and tests each function
3. Run the tests to verify they pass

Make sure all tests pass before completing.""",
        lambda d: (d / "math_utils.py").exists() and (d / "test_math.py").exists()
    )

    print(f"\n{'='*60}")
    print("All tests complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
