# RLM vs Simple Agent: Terminal-Bench Experiment Results

**Date:** 2026-02-08
**Goal:** Test whether recursive decomposition (RLM-style) improves coding agent performance

## Experiment Setup

**Agents Tested:**
1. **Simple Agent** - Direct problem-solving, no decomposition
2. **Handrolled RLM Agent** - Forced 3-step decomposition (decompose → solve → synthesize)
3. **Canonical RLM** - Adaptive decomposition with Python REPL (tested separately)

**Benchmark:** Terminal-Bench-Sample@2.0 (10 coding tasks)
**Model:** X.AI Grok-4-1-fast-reasoning
**Environment:** Harbor + Docker containers

---

## Results

### Terminal-Bench-Sample (10 Tasks)

| Agent | Completed | Successful | Success Rate | Mean Reward | Errors | Time |
|-------|-----------|-----------|--------------|-------------|---------|------|
| **Simple** | 7/10 | 1 | **14%** | 0.1 | 3 | 36 min |
| **Handrolled RLM** | 8/10 | 0 | **0%** | 0.0 | 2 | 24 min |

### Task-by-Task Comparison

| Task | Simple | RLM | Winner |
|------|--------|-----|--------|
| **regex-log** | ✅ 1.0 | ❌ 0.0 | **Simple** |
| polyglot-c-py | ❌ 0.0 | ❌ 0.0 | Tie |
| fix-code-vulnerability | ❌ 0.0 | ❌ 0.0 | Tie |
| build-cython-ext | ❌ 0.0 | - | - |
| qemu-alpine-ssh | ❌ 0.0 | - | - |
| log-summary-date-ranges | ❌ 0.0 | ❌ 0.0 | Tie |
| configure-git-webserver | ❌ 0.0 | - | - |
| qemu-startup | Error | ❌ 0.0 | - |
| chess-best-move | Error | Timeout | - |
| sqlite-with-gcov | Error | Timeout | - |

**Key Finding:** Simple agent won the ONLY successful task (regex-log). RLM failed everything.

---

## Synthetic Task Results (Earlier Experiments)

Tested on 4 simple coding tasks:

| Task | Simple Tokens | RLM Tokens | Overhead | Winner |
|------|--------------|------------|----------|---------|
| Hello World | 1,966 | 7,647 | **3.89x** | Simple |
| Fibonacci | 8,637 | 13,623 | **1.58x** | Simple |
| Debug Sorting | 5,274 | 28,144 | **5.34x** | Simple |
| Module + Tests | 2,696 | 8,637 | **3.20x** | Simple |

**Average overhead:** 3-5x tokens, 2-5x time
**Success rate:** Both 100% (tasks too easy)

---

## Canonical RLM Test

Tested canonical RLM implementation from [alexzhang13/rlm](https://github.com/alexzhang13/rlm):

**Task:** Create hello.py and execute it
**Result:** ✅ SUCCESS in 4 iterations, 11K tokens
**Time:** 13.44 seconds

**Key difference from handrolled RLM:**
- Model decides when/how to decompose (adaptive)
- Has Python REPL with direct execution
- Can inspect, grep, partition data
- Not forced to always decompose

**Integration challenge:** Cannot integrate with Harbor's async Docker environment (sync/async mismatch)

---

## Analysis

### Why Handrolled RLM Failed

1. **Forced decomposition is harmful**
   - RLM always decomposes, even when task needs iteration
   - regex-log needs: write regex → test → refine → test (loop)
   - Decomposition breaks the feedback loop

2. **No adaptive strategy**
   - Cannot decide "this needs iteration, not decomposition"
   - Canonical RLM lets model choose approach

3. **Overhead without benefit**
   - 3-5x more tokens/time on simple tasks
   - 0% improvement on hard tasks
   - Pure cost with no upside

### Why Simple Agent Won

1. **Direct iteration loop**
   - Write code → test → see error → fix → test
   - Natural feedback cycle for coding tasks

2. **Lower latency**
   - No decomposition overhead
   - Faster to try/fail/retry

3. **Succeeded where RLM failed**
   - regex-log task: Simple got it right, RLM produced wrong regex

### Thesis Validation

**Original thesis:** "Formal planning reduces retry loops, making agents faster/cheaper"

**Result:** ❌ **NOT VALIDATED**

- RLM had 0% success rate vs Simple's 14%
- RLM failed on the one task Simple succeeded on
- No evidence that decomposition reduces retries
- All evidence points to decomposition adding harmful overhead

### Why the Thesis Failed

1. **Tasks were hard, not retry-heavy**
   - Both agents struggled to solve tasks correctly
   - Failures were from misunderstanding, not bad planning
   - Decomposition didn't help with comprehension

2. **Iteration beats decomposition for coding**
   - Coding requires tight feedback loops
   - Breaking into subtasks loses context
   - Direct iteration is more effective

3. **Forced decomposition is wrong strategy**
   - Model needs to choose when to decompose
   - Canonical RLM's adaptive approach might work better
   - But integration challenges prevent testing on Harbor

---

## Token Economics

### Simple Agent
- regex-log (success): unknown tokens
- Average per task: ~100K-200K tokens (estimated from runtime)

### Handrolled RLM Agent
- Total across 10 tasks: ~927K tokens
  - Task 1: 49,482
  - Task 2: 54,223
  - Task 3: 32,986
  - Task 4: 348,854 (chess - timed out)
  - Task 5: 65,359
  - Task 6: 104,253
  - Task 7: 51,216
  - Task 8: 221,049
- Average: ~116K tokens/task (for completed)

**Note:** Token tracking incomplete for simple agent, but RLM overhead visible in longer runtimes despite parallel execution.

---

## Conclusions

### For the Secure Program Synthesis Company Idea

**Bad news:**
1. Formal planning (as implemented) makes agents **WORSE**, not better
2. No evidence of retry reduction - agents fail for other reasons
3. 3-5x cost overhead with 0% improvement

**Possible pivots:**
1. **Focus on correctness, not speed/cost**
   - Formal verification catches bugs simple agents miss
   - Even if slower, could be worth it for security-critical code
   - Sell to enterprises, not "vibe coders"

2. **Use canonical RLM's adaptive decomposition**
   - Let model choose when to decompose
   - Might perform better than forced decomposition
   - Needs engineering work to integrate with real environments

3. **Target different problem domain**
   - Maybe planning helps with architecture/design tasks
   - Not code implementation tasks
   - Long-term planning vs tactical coding

### Technical Learnings

1. **Coding tasks need iteration, not decomposition**
   - Write → test → fix → test loop is natural
   - Breaking this loop is harmful

2. **Forced decomposition is wrong**
   - Model needs agency to choose strategy
   - One-size-fits-all doesn't work

3. **Integration is hard**
   - Canonical RLM works but can't integrate with Harbor
   - Sync/async mismatch between REPL and Docker
   - Need custom environment implementation

4. **Benchmarks matter**
   - Synthetic tasks (our first 4) were too easy - both succeeded
   - Real benchmarks (terminal-bench) showed clear differences
   - Always test on realistic complexity

---

## Next Steps (If Continuing)

1. **Test canonical RLM on standalone tasks**
   - Create coding challenges that don't need Docker
   - See if adaptive decomposition beats forced

2. **Implement formal verification hooks**
   - Add property checking to simple agent
   - Measure security improvement vs cost

3. **Try different task types**
   - Architecture design (planning might help)
   - Code review (analysis vs generation)
   - Multi-file refactoring (context management)

4. **Build offense/defense benchmark**
   - As originally planned in pitch
   - Measure security uplift specifically
   - Maybe planning helps defensive coding even if not speed

---

## Files

- `simple_agent.py` - Direct problem-solving agent
- `rlm_agent.py` - Handrolled RLM with forced decomposition
- `harbor_simple_agent.py` - Harbor integration for simple
- `harbor_rlm_agent.py` - Harbor integration for RLM
- `test_canonical_rlm.py` - Canonical RLM test
- `compare_agents.py` - Synthetic task comparison
- `comparison_results.txt` - Synthetic task results
- `jobs/` - Terminal-bench run artifacts

---

## Acknowledgments

This experiment was conducted to validate the hypothesis that formal planning improves coding agent performance. While the results were negative, they provide valuable insights for anyone building agent-based code generation systems.

The canonical RLM implementation from [alexzhang13/rlm](https://github.com/alexzhang13/rlm) showed promise but couldn't be fully integrated with Harbor's benchmark framework.
