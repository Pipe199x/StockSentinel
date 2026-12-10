"use client";

/**
 * The live account that follows every pick (decision 0011), in the hero. Google Finance quote
 * layout (value + change pill, range tabs, chart with a dotted start line, stats grid) on the
 * Aceternity CardSpotlight. The broker is not named. Until the live account has a few days of
 * history, the chart shows the model portfolio followed live since Nov 11.
 */
import { useState } from "react";
import { IconArrowDownRight, IconArrowUpRight } from "@tabler/icons-react";
import { CardSpotlight } from "@/components/ui/card-spotlight";
import { QuoteChart, type Point } from "@/components/charts/line-chart";
import { cn } from "@/lib/utils";
import { longDate, num, pct, shortDate } from "@/lib/format";
import type { BrokerSummary, PaperSummary } from "@/lib/data";
import { compactMoney, money } from "./story";

const LIVE_CURVE_MIN = 5;
const RANGES = [
  { key: "5D", days: 7 },
  { key: "1M", days: 31 },
  { key: "Max", days: Infinity },
] as const;

export function LivePaper({ broker, paper }: { broker: BrokerSummary; paper?: PaperSummary | null }) {
  const [range, setRange] = useState<(typeof RANGES)[number]["key"]>("Max");
  const [hover, setHover] = useState<Point | null>(null);
  const start = broker.start_equity;
  const live = (broker.equity_curve ?? []).map((p) => ({ date: p.date, value: p.equity }));
  const model = (paper?.equity_curve ?? []).map((p) => ({ date: p.date, value: start * p.equity }));
  const useLive = live.length >= LIVE_CURVE_MIN || !model.length;
  const all = useLive ? live : model;
  const inRange = (days: number) => {
    if (!all.length || days === Infinity) return all;
    const cutoff = Date.parse(all[all.length - 1].date) - days * 864e5;
    return all.filter((p) => Date.parse(p.date) >= cutoff);
  };
  const points = inRange(RANGES.find((r) => r.key === range)!.days);

  const last = all.length ? all[all.length - 1] : { date: broker.as_of, value: broker.equity };
  const shown = hover ?? last;
  const change = shown.value - start;
  const up = change >= 0;
  const vals = all.map((p) => p.value);
  const closed = paper?.counts?.closed ?? 0;
  const stats: [string, string][] = [
    ["Start", money(start)],
    ["High", vals.length ? money(Math.max(...vals)) : "—"],
    ["Low", vals.length ? money(Math.min(...vals)) : "—"],
    ["Open trades", num(useLive ? (broker.n_positions ?? 0) : (paper?.counts?.open ?? 0), 0)],
    ["Closed trades", num(closed, 0)],
    ["Win rate", paper?.win_rate != null ? pct(paper.win_rate) : "—"],
    ["Updated", shortDate(broker.as_of)],
    ["Since", shortDate(all[0]?.date ?? broker.tracking_since)],
    ["Source", useLive ? "Live account" : "Model portfolio"],
  ];

  return (
    <CardSpotlight className="dark mt-6 w-full max-w-3xl rounded-3xl p-5 text-left sm:p-7">
      <div className="relative z-20 text-neutral-100">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
          <span className="text-4xl tracking-tight tabular-nums sm:text-5xl">
            {money(shown.value)} <span className="text-base text-neutral-400">USD</span>
          </span>
          <span className={cn("inline-flex items-center gap-0.5 rounded-md px-2 py-0.5 text-sm font-medium tabular-nums", up ? "bg-emerald-400/20 text-emerald-300" : "bg-rose-400/20 text-rose-300")}>
            {up ? <IconArrowUpRight className="size-4" /> : <IconArrowDownRight className="size-4" />}
            {pct(Math.abs(change / start))}
          </span>
          <span className={cn("text-sm tabular-nums", up ? "text-emerald-300" : "text-rose-300")}>
            {up ? "+" : "−"}
            {money(Math.abs(change))} since start
          </span>
        </div>
        <p className="mt-1 text-xs text-neutral-400">
          {hover ? longDate(hover.date) : `${longDate(last.date)}, close`} · {useLive ? "Live account" : "Model portfolio, followed live"} · Simulated money · Not advice
        </p>

        <div role="tablist" aria-label="Chart range" className="mt-5 flex gap-6 border-b border-white/10 text-sm">
          {RANGES.map((r) => {
            const enabled = inRange(r.days).length > 1;
            const active = r.key === range;
            return (
              <button
                key={r.key}
                type="button"
                role="tab"
                aria-selected={active}
                disabled={!enabled}
                onClick={() => setRange(r.key)}
                className={cn("-mb-px border-b-2 pb-2 transition", active ? "border-cyan-400 text-cyan-300" : "border-transparent text-neutral-400 hover:text-neutral-200", !enabled && "cursor-not-allowed opacity-40")}
              >
                {r.key}
              </button>
            );
          })}
        </div>

        <QuoteChart
          points={points}
          baseline={{ value: start, label: "Start" }}
          format={compactMoney}
          onHover={setHover}
          label={useLive ? "Live account value" : "Model portfolio value"}
          className="mt-4"
        />

        <dl className="mt-5 grid grid-cols-1 gap-x-8 gap-y-2 text-sm sm:grid-cols-3">
          {stats.map(([k, v]) => (
            <div key={k} className="flex items-center justify-between gap-4">
              <dt className="text-neutral-400">{k}</dt>
              <dd className="tabular-nums">{v}</dd>
            </div>
          ))}
        </dl>
      </div>
    </CardSpotlight>
  );
}
