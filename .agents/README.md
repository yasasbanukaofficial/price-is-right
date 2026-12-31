# Agent Coordination & Engineering Standards

Lightweight workflow for AI-assisted development on **The Price Is Right** (`price-prediction`).

---

## 1. Agents & Delegation

| Agent | File | When to Use | Expected Input | Expected Output |
|---|---|---|---|---|
| **Orchestrator** | [orchestrator.md](orchestrator.md) | Task planning, decomposition, status tracking | User goal, `PROJECT_STATUS.md` | Scoped task plan, assignments, verified summary |
| **Researcher** | [researcher.md](researcher.md) | Researching repos/docs before implementing a task | Task topic, open questions | Updated `references/BEST_PRACTICES.md` with cited patterns |
| **Data Engineer** | [data-engineer.md](data-engineer.md) | Dataset loading, cleaning, parsing, splits, features | Task spec, dataset schema | Clean pipeline code/notebooks, row-count & leakage report |
| **ML Engineer** | [ml-engineer.md](ml-engineer.md) | Classical ML baselines and PyTorch neural networks | Prepared splits, target metrics | Trained/evaluable model code, logged experiment results |
| **LLM Engineer** | [llm-engineer.md](llm-engineer.md) | Pretrained LLM baselines, prompts, LoRA/QLoRA | Prepared splits, compute budget | Fine-tuning/inference code, quantization & eval metrics |
| **Tester** | [tester.md](tester.md) | Writing/running unit, integration, data, and edge-case tests | Changed files, expected behavior | Tests, exact commands executed, actual pass/fail output |
| **Efficiency** | [efficiency.md](efficiency.md) | Auditing line count, complexity, and runtime/memory efficiency after every test run (pass or fail) | Diff, test results, relevant files | Concrete shorter/faster alternatives + `PASS`/`SIMPLIFY` verdict |
| **Reviewer** | [reviewer.md](reviewer.md) | Independent review before merge | Diff, relevant context | Structured `PR Review Summary` with `file:line` findings |
| **Documentation** | [documentation.md](documentation.md) | Updating status, decisions, setup, and experiment logs | Verified changes & results | Concise updates to `PROJECT_STATUS.md` / docs |

### Default Workflow
`Orchestrator → Researcher → Specialist → Tester → Efficiency → Reviewer → Documentation → Orchestrator`

- Invoke **only** the specialists relevant to the task.
- Handoffs must state: goal, files touched, verification evidence, and open risks/blockers.

---

## 2. Commit Conventions (Conventional Commits)

Format: `<type>(<scope>): <description>`

Supported types:
- `feat`: New functionality
- `fix`: Bug fixes
- `docs`: Documentation
- `refactor`: Code restructuring without intended behavior changes
- `test`: Tests
- `perf`: Performance improvements
- `build`: Dependencies and build configuration
- `ci`: CI/CD changes
- `chore`: Maintenance
- `revert`: Reverting changes

Examples:
- `feat(data): add amazon metadata loader`
- `fix(preprocessing): handle missing product prices`
- `feat(ml): implement ridge regression baseline`
- `feat(llm): add qlora training pipeline`
- `test(evaluation): add prediction metric tests`
- `docs(architecture): document model serving workflow`
- `chore(deps): update transformers dependency`

Rules:
- Imperative, concise, lowercase descriptions.
- No unnecessary punctuation.
- One logical change per commit.
- Use breaking-change notation (`!` or `BREAKING CHANGE:`) when applicable.

---

## 3. Code Comment Conventions

- Explain **WHY**, not **WHAT**.
- Avoid comments that repeat the code.
- Document non-obvious assumptions.
- Explain complex mathematical operations.
- Document important tensor shapes where useful.
- Explain workarounds and their reasons.
- Use docstrings for public functions and classes.
- Remove outdated comments.

```python
# Bad:
# Increment counter
counter += 1

# Good:
# Accumulate gradients to simulate a larger batch within GPU memory limits.
loss.backward()
```

---

## 4. Agentic Engineering Practices

- **A.** Plan before implementation.
- **B.** Maintain a single source of truth for project status (`PROJECT_STATUS.md`).
- **C.** Use small, independent tasks.
- **D.** Verify generated code through execution.
- **E.** Require tests for meaningful changes.
- **F.** Perform independent code reviews.
- **G.** Never auto-merge without explicit approval.
- **H.** Keep changes within task scope.
- **I.** Record experiment configurations and results.
- **J.** Use Git branches for isolated features.
- **K.** Never expose API keys or credentials.
- **L.** Preserve reproducibility through dependency and configuration management.
- **M.** **Branch hierarchy (`main` > `prod` > `dev`).** Never touch or merge into `main` or `prod`. Always create feature branches from `dev`; merging into `dev` is allowed.
- **N.** **Flag large/stacked PRs.** If a PR has more than 30 changed files, inform the user immediately before proceeding (avoid stacking PRs on top of previous unmerged PRs).
- **O.** **Chart layout & responsiveness.** Every dashboard chart (ECharts/Plotly/etc.) must: (1) use responsive auto-sizing margins (`grid.containLabel: true` — never hardcoded large offsets like `left: "36%"`) so bars/plots fill their card without clipping or dead space; (2) display a visible `legend` with clear spacing above the plot area (`grid.top >= 48`); (3) keep `markLine`/reference labels horizontal (`rotate: 0`) and offset so they never overlap bars or each other; and (4) use consistent `height` and `width="stretch"` across sibling cards.

---

## 5. Token Efficiency

- Read only relevant files.
- Avoid repeatedly scanning the entire repository.
- Reuse existing documentation.
- Avoid unnecessary explanations.
- Return concise structured reports.
- Do not regenerate working code without reason.
- Do not invoke other agents unnecessarily.
- Ask for clarification only when blocked by missing information.
