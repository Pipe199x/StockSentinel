---
name: ship-pr
description: Commit StockSentinel work and open a pull request with release notes, safely. Use for "commit", "open a PR", "ship it", "push this", "release notes", "what changed since the last merge".
---

# Ship a PR (with release notes)

## Steps

1. **Branch.** If on `main`, create `feat/…`, `fix/…`, `docs/…` or `web/…` first. PRs target `main`; for stacked work, target the parent branch.
2. **Test.**
   ```bash
   python -m pytest tests -q
   cd web && npm run lint && npm run build     # only if web/ changed
   ```
   If anything fails, stop and report the output. Don't weaken tests.
3. **Check what is staged** (`git status`, `git diff --cached --stat`). Refuse to commit, and unstage, any of:
   - `docs/data/**` (only CI publishes it);
   - `docs/` build output (only `web.yml` builds it);
   - `.env`, keys or tokens;
   - `quant_advisor*.md`, `/reports/`, `/data/`, `research/*/out/`.

   Stage files by name; never `git add -A`.
4. **Classify the change** for the PR body:
   - **Trial?** Did `quant:` in `stocks_etl/config.yaml` or `research/advisor/packages.py` change? If yes, it needs owner approval and the `new-trial` steps.
   - **Numbers moved?** If yes, the `numbers-moved` entry must be in `INTERNAL.md`.
   - **Docs**: if behaviour changed, the matching `documentation/*.md` is updated.
5. **Commit.** Conventional style (`feat:`, `fix:`, `docs:`, `web:`, `test:`). Subject ≤ 72 characters; the body says why. **No AI attribution**: no `Co-Authored-By`, no "Generated with" lines.
6. **Push and open the PR.**
   ```bash
   git push -u origin <branch>
   gh pr create --base main --title "<subject>" --body-file <file>
   ```
   Body sections: Summary · Trial (yes/no, hash old → new) · Numbers moved (yes/no, before → after) · Tests run · Release notes. No AI attribution here either.
7. **Release notes** (in the PR body, or on request):
   ```bash
   git log --oneline --no-merges origin/main..HEAD
   ```
   Group by type (Features, Fixes, Dashboard, Docs). Drop `[skip ci]` data commits. Put **Trials** and **Numbers moved** at the top. Keep it plain and short, and say what users of the dashboard will notice.

## Never
- Push to `main` directly or force-push shared branches.
- Skip hooks (`--no-verify`).
- Merge the PR: the owner merges.
