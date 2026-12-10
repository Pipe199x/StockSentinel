"use client";

/**
 * Live Alpaca paper account that mirrors the paper ledger (decision 0011). Everyone sees the
 * account's real equity and return; open positions (tickers) are paid content.
 */
import { LineChart } from "@/components/charts/line-chart";
import { longDate, num, pct } from "@/lib/format";
import type { BrokerSummary } from "@/lib/data";
import { Panel, Pill, Stat } from "./panel";
import { compactMoney, money } from "./story";
import { Locked, usePaywall } from "./paywall";

export function LivePaper({ broker }: { broker: BrokerSummary | null }) {
  const { locked } = usePaywall();
  if (!broker) return null;
  const ret = broker.total_return ?? 0;
  const curve = (broker.equity_curve ?? []).map((p) => ({ date: p.date, value: p.equity }));
  const positions = broker.positions ?? [];
  return (
    <Panel
      id="live-paper"
      eyebrow="Live paper account · Alpaca"
      title="The picks, executed in a real brokerage paper account"
      aside={<Pill tone={broker.mode === "live" ? "good" : "warn"}>{broker.mode === "live" ? "Orders sent nightly" : "Dry run"}</Pill>}
    >
      <p className="max-w-2xl text-sm text-neutral-600 dark:text-neutral-300">
        Each new pick is sent to an Alpaca paper account (simulated money, real market prices) before the next open, with its target and stop attached, and closed on its exit date.
        Tracking since {longDate(broker.tracking_since)}. Paper fills are Alpaca&apos;s simulation, not real executions.
      </p>
      <div className="mt-5 grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Equity" value={money(broker.equity)} sub={`started at ${money(broker.start_equity)}`} />
        <Stat label="Return" value={`${ret >= 0 ? "+" : ""}${pct(ret)}`} tone={ret > 0 ? "good" : ret < 0 ? "bad" : undefined} />
        <Stat label="Open positions" value={num(broker.n_positions ?? positions.length, 0)} />
        <Stat label="Orders last run" value={num(broker.n_orders_today ?? 0, 0)} sub={`as of ${longDate(broker.as_of)}`} />
      </div>
      {curve.length > 1 && <LineChart label="Alpaca paper account equity" points={curve} format={compactMoney} area className="mt-5 max-w-2xl" />}
      {positions.length > 0 && (
        <ul className="mt-5 divide-y divide-neutral-200 text-sm dark:divide-white/[0.08]">
          {positions.map((p, i) => (
            <li key={`${p.symbol}-${i}`} className="flex items-center justify-between py-2">
              <span className="font-semibold">
                <Locked>{locked ? "XXXX" : p.symbol}</Locked>
              </span>
              <span className="text-neutral-500 tabular-nums">
                <Locked>{locked ? "00 sh" : `${num(Math.abs(p.qty), 0)} sh ${p.qty < 0 ? "short" : "long"}`}</Locked>
              </span>
              <span className={p.unrealized_pl >= 0 ? "text-emerald-600 tabular-nums dark:text-emerald-400" : "text-rose-600 tabular-nums dark:text-rose-400"}>
                <Locked>{locked ? "$000" : `${p.unrealized_pl >= 0 ? "+" : "-"}${money(p.unrealized_pl)}`}</Locked>
              </span>
            </li>
          ))}
        </ul>
      )}
    </Panel>
  );
}
