# Repository operating rules

## Scope and authorization

- Default to read-only inspection, explanation, and proposals. Questions about status or next steps do not authorize edits.
- Obtain an explicit user instruction for the current scope before changing files, running training or evaluation that writes artifacts, committing, pushing, or merging. Do not infer ongoing permission from an earlier project goal.
- An explicit instruction that already covers the action is sufficient; do not ask again within that scope. Permission for one change is not permission for later changes.
- Preserve the user's existing edits. Do not revert, overwrite, or expand their scope without authorization.
- Report the resulting changes and validation outcome when work is completed.

## Git and GitHub

- Make authorized changes on a separate branch and use a pull request to integrate them into `main`. Do not directly push to `main`.
- Merge only when the current user instruction covers integrating those changes; otherwise leave the pull request ready for the owner.
- Never bypass or weaken branch protection to finish a task. Changes to repository visibility, access, protection, or history require explicit authorization for that action.
- Do not force-push, delete protected branches, or rewrite published history.
- Push only to `origin` (`ll12c6/MatSci-EvalLab`). Keep `upstream` push disabled. Do not push or open pull requests against the upstream author's repository unless specifically requested.

## Project contents and evidence

- Keep repository content focused on implementation, reproducibility, experimental evidence, technical documentation, attribution, and collaboration rules.
- Keep personal presentation material outside this repository.
- Preserve original attribution and distinguish upstream work from local extensions.
- Do not change reported metrics or frozen evidence without a verified correction and an explanation.
- Keep credentials, environments, downloaded models, and full local run artifacts out of Git.

## Protection boundaries

These instructions govern assistant behavior; they are not a filesystem access control. When enabled, GitHub branch protection enforces the remote `main` workflow. It does not stop the owner from editing local files or changing repository settings.
