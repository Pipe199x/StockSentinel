"use client";

/**
 * The live paper account that follows every pick (decision 0011), shown in the hero. Everyone sees
 * its equity, return and curve; which stocks it holds is paid content. The broker is not named.
 */
import { LineChart } from "@/components/charts/line-chart";
import { longDate, num, pct } from "@/lib/format";
import type { BrokerSummary } from "@/lib/data";
import { compactMoney, money } from "./story";
import { Locked, usePaywall } from "./paywall";

export function LivePaper({ broker }: { broker: BrokerSummary }) {
  const { locked } = usePaywall();
  const ret = broker.total_return ?? 0;
  const tone = ret > 0 ? "text-emerald-600 dark:text-emerald-400" : ret < 0 ? "text-rose-600 dark:text-rose-400" : "text-(--folio-muted)";
  const curve = (broker.equity_curve ?? []).map((p) => ({ date: p.date, value: p.equity }));
  const positions = broker.positions ?? [];
  const open = broker.n_positions ?? positions.length;
  return (
    <div className="mt-4 w-full max-w-xl rounded-2xl border border-black/10 bg-white/70 p-5 text-left shadow-sm backdrop-blur dark:border-white/10 dark:bg-white/[0.04]">
      <div className="flex items-center justify-between gap-3">
        <span className="inline-flex items-center gap-2 text-xs font-semibold tracking-[0.16em] text-(--folio-muted) uppercase">
          <span className="relative flex size-2">
            <span className="absolute inline-flex size-full animate-ping rounded-full bg-emerald-500 opacity-60" />
            <span className="relative inline-flex size-2 rounded-full bg-emerald-500" />
          </span>
          Live account
        </span>
        <span className="text-xs text-(--folio-muted)">Updated {longDate(broker.as_of)}</span>
      </div>
      <div className="mt-3 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <span className="text-4xl font-semibold tracking-tight tabular-nums sm:text-5xl">{money(broker.equity)}</span>
        <span className={`text-lg font-medium tabular-nums ${tone}`}>
          {ret >= 0 ? "+" : ""}
          {pct(ret)}
        </span>
      </div>
      <p className="mt-1 text-sm text-(--folio-muted)">
        Started with {money(broker.start_equity)} on {longDate(broker.tracking_since)} · {num(open, 0)} open {open === 1 ? "trade" : "trades"}
      </p>
      {curve.length > 1 && <LineChart label="Live account value" points={curve} format={compactMoney} area className="mt-4" />}
      {positions.length > 0 && (
        <ul className="mt-4 divide-y divide-black/5 text-sm dark:divide-white/10">
          {positions.map((p, i) => (
            <li key={`${p.symbol}-${i}`} className="flex items-center justify-between py-1.5">
              <span className="font-semibold">
                <Locked>{locked ? "XXXX" : p.symbol}</Locked>
              </span>
              <span className={p.unrealized_pl >= 0 ? "text-emerald-600 tabular-nums dark:text-emerald-400" : "text-rose-600 tabular-nums dark:text-rose-400"}>
                <Locked>{locked ? "$000" : `${p.unrealized_pl >= 0 ? "+" : "-"}${money(p.unrealized_pl)}`}</Locked>
              </span>
            </li>
          ))}
        </ul>
      )}
      <p className="mt-4 text-xs text-(--folio-muted)">Paper account at a real brokerage: simulated money, real market prices. Not advice.</p>
    </div>
  );
}
