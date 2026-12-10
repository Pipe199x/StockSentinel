# Decision records

Short records of decisions that shape the system, and why they were made. They are numbered and never renumbered. To change a decision, add a new record that supersedes the old one, and set the old one's status to `Superseded by NNNN`.

Copy [0000-template.md](0000-template.md) to start a new one.

| # | Decision | Status |
|---|---|---|
| [0001](0001-massive-only-source.md) | Massive is the only data source | Superseded by 0010 |
| [0002](0002-ci-only-publisher.md) | CI is the only publisher of `docs/data` | Accepted |
| [0003](0003-momentum-only.md) | Trade momentum only (V4); mean reversion off | Accepted |
| [0004](0004-complete-sessions-only.md) | Use complete sessions only; re-walk paper positions from entry | Accepted |
| [0005](0005-dividends-in-returns.md) | Credit cash dividends in trade returns | Accepted |
| [0006](0006-advisor-packages-direct-to-live.md) | Advisor rules as nested pre-declared packages, straight to live | Accepted |
| [0007](0007-calibrated-circuit-breaker.md) | Statistically calibrated losing-streak circuit breaker | Accepted (opt-in, part of C1) |
| [0008](0008-paid-dashboard-server-side-paywall.md) | Sell dashboard access behind a server-side paywall | Accepted (supersedes the distribution part of 0001) |
| [0009](0009-commit-reveal.md) | Publish a fingerprint of each day's picks, reveal it after the holding period | Accepted (off until enabled) |
| [0010](0010-alpaca-data-source.md) | Alpaca is the live data source; Massive is research only | Accepted (forced trial) |
| [0011](0011-alpaca-paper-account.md) | Mirror the paper ledger into an Alpaca paper account | Accepted |
