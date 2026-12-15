# Contributing an RSI task with RSI-Anything

> [!TIP]
>
> ### RSI-Anything: from idea to a ready RSI task <= 1h
>
> Bring the idea and our agents handle the rest. Review, validate, and have fun!

**RSI-Anything** is the OpenRSI-Index contribution pipeline. It turns your research idea into a private, ready-to-use RSI task repository through an automated workflow, asking for your input only when a task-defining choice genuinely needs it.

![Contributor and agent roles across five steps: share your idea while proposal-agent drafts (20 min); confirm the proposal for automatic Discussion submission and review (5 min); answer only if asked while agents build the private repo (25 min); provide compute resources and launch skills while agents validate, run, and recover (varies by task); request uploads and share feedback while agents upload logs (a few minutes).](assets/figures/rsi-anything-workflow.svg)

*Times are estimated elapsed durations, including agent work.*

## Task review and acceptance

This repository primarily collects AI for AI (AI4AI) tasks for **OpenRSI-Index**, our flagship paper spanning AI4AI, physics, robotics, and other fields. **We will include every task formally accepted through this repository in OpenRSI-Index and invite its contributors to co-author the paper.**

We review tasks in batches. Here is how a submission progresses through review.

1. **Proposal approval.** When the Discussion bot posts `ACCEPTED`, the proposal assumptions are resolved and task generation can proceed.
2. **Scientific review.** Uploading the completed experiment trajectory makes your task ready for review. We assess scientific significance, soundness, novelty, experimental rigor, and reproducibility. We independently reproduce submitted tasks.
3. **Final acceptance.** The OpenRSI-Index team confirms which tasks will appear in the paper and invites their contributors to co-author it.

We will consider tasks submitted after a selection window closes in subsequent review batches. We will announce publication timelines and contribution deadlines in this repository.

For questions about a domain-specific project or its publication plans, please contact the project's Domain Lead directly.

## How to submit a task

### 1. Create a proposal

Clone this repository:

```bash
git clone https://github.com/OpenRSI-Foundation/OpenRSI-Index.git
cd OpenRSI-Index
```

`main`'s history was rewritten in October 2026. If your clone or fork is
older, see [the history rewrite notes](assets/docs/history-rewrite-2026-10.md)
before you continue.

Open Codex or Claude Code (app or CLI), start a fresh session, and paste:

```text
Use the proposal-agent skill at OpenRSI-Index/.agents/skills/proposal-agent/SKILL.md in my local OpenRSI-Index repository. Locate the repository if needed, then follow the skill to complete setup and guide me step by step through creating and submitting an RSI proposal.
```

Run it on a frontier model at its maximum reasoning setting: at least **Codex
with GPT-5.6 Sol at max** or **Claude Code with Opus 5 at max**.
Use that one session for one proposal. The agent will help you define the
research question, baseline, evaluation, scope, and compute requirements, then
generate an RSI task proposal. Review the completed proposal before confirming
it.

### 2. Submit the proposal

After you confirm the proposal, `proposal-agent` creates the
[Task Ideas Discussion](https://github.com/OpenRSI-Foundation/OpenRSI-Index/discussions/categories/task-ideas)
from the confirmed file. Return to the original session when review feedback
arrives; the agent fetches the current Discussion, helps revise the proposal,
and updates the same Discussion. A new review runs on every edit.

### 3. Automatic task building

The standard contributor path is:

1. Submit or edit the Discussion.
2. Receive the PASS or REJECT initial check.
3. After PASS, task building starts automatically.
4. Send `/task <answer or correction>` only if asked a genuine task-defining
   question; the answer resumes building automatically.
5. The bot posts ACCEPTED when assumptions are resolved, then continues to the
   private task repository.

At ACCEPTED, keep the instruction with your original session:

> Keep this agent session to address any feedback or revisions that may arise.
> Once the private task repository is ready, return here and ask me to upload
> this session's required trajectory and Discussion record.

To discard an unpublished attempt, send `/reset`. Reset removes only that
attempt's private State; every Discussion comment, including `/reset`, remains
in the timeline. Wait for the bot's reset-complete reply, then send a plain
`/task` to start a fresh assumptions pass from the accepted proposal.

### 4. Use the private task repository

The generated private repository is a self-contained workspace containing:

- the generated Harbor task in its own directory;
- the bundled read-only `RSI-Harness`;
- the local `harbor-task-validator` / `rsi-task-runner` Skills and the
  `cluster-harbor-task-validator` / `cluster-rsi-task-runner` Skills.

The `$...` lines below are skill invocations for your coding agent, not shell
commands.

> [!IMPORTANT]
> **CPU-only tasks are welcome.** You must have access to the compute resources
> declared by your task; GPUs are needed only if the task requires them. Choose
> a task scope, experiment plan, and compute budget that fit those resources.

When your private task repository is available, return to the original
proposal-agent session and paste:

```text
Find this session's complete original trajectory and submit it, together with the Discussion record, to the generated private task repository using proposal-agent's upload format.
```

Keep the local session history until it is uploaded. After the agent reports
the private repository and upload
commit SHA, clone that repository on a machine with the required compute resources
and follow its README. Choose the local pair for Docker, or the cluster pair
for Slurm/LSF, including single-node allocations:

1. Invoke the bundled validator skill to perform real environment validation:

   ```text
   $harbor-task-validator ./<task-name>
   ```

   For Slurm/LSF, invoke `$cluster-harbor-task-validator` instead and provide
   the task path and site profile.

2. After validation passes, invoke the bundled runner skill to run, monitor,
   and recover the task through `RSI-Harness`:

   ```text
   $rsi-task-runner
   ```

   For Slurm/LSF, invoke `$cluster-rsi-task-runner` instead with the validated
   task and site profile.

3. Upload the separate completed experiment trajectory to the private task
   repository.

> [!CAUTION]
> Proposal approval and trajectory submission do not guarantee final acceptance. See [Task review and acceptance](#task-review-and-acceptance) for the criteria.

### 5. Share feedback

Please leave brief feedback on `proposal-agent` and the overall RSI-Anything pipeline in [this Discussion](https://github.com/OpenRSI-Foundation/OpenRSI-Index/discussions/7).

After pushing the completed experiment trajectory, your task is ready for review. Thank you for contributing to OpenRSI-Index! 🙏
