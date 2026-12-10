"use client";

/**
 * The live account that follows every pick (decision 0011), in the hero. Google Finance layout in
 * plain words (readable without any stock knowledge), on the site's Aceternity GlowingEffect card,
 * so it follows the light/dark toggle. The broker is not named. Until the live account has a week
 * of history, the chart shows the practice portfolio followed since Nov 11.
 */
import { useState } from "react";
import { GlowingEffect } from "@/components/ui/glowing-effect";
import { QuoteChart, type Point } from "@/components/charts/line-chart";
import { cn } from "@/lib/utils";
import { num, pct, shortDate } from "@/lib/format";
import type { BrokerSummary, PaperSummary } from "@/lib/data";
import { compactMoney, money } from "./story";

const LIVE_CURVE_MIN = 5;
const RANGES = [
  { key: "Last week", days: 7 },
  { key: "Last month", days: 31 },
  { key: "Since the start", days: Infinity },
] as const;

export function LivePaper({ broker, paper }: { broker: BrokerSummary; paper?: PaperSummary | null }) {
  const [range, setRange] = useState<(typeof RANGES)[number]["key"]>("Since the start");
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
  const stats: [string, string][] = [
    ["Started with", money(start)],
    ["Highest", vals.length ? money(Math.max(...vals)) : "—"],
    ["Lowest", vals.length ? money(Math.min(...vals)) : "—"],
    ["Trades open now", num(useLive ? (broker.n_positions ?? 0) : (paper?.counts?.open ?? 0), 0)],
    ["Trades finished", num(paper?.counts?.closed ?? 0, 0)],
    ["Updated", shortDate(broker.as_of)],
  ];

  return (
    <div className="relative mt-6 w-full max-w-3xl rounded-3xl border border-neutral-200 bg-white p-5 text-left sm:p-7 dark:border-white/[0.1] dark:bg-[#1c1c1a]">
      <GlowingEffect spread={40} glow disabled={false} proximity={64} inactiveZone={0.01} borderWidth={2} />
      <div className="relative">
        <p className="text-5xl font-semibold tracking-tight tabular-nums sm:text-6xl">{money(shown.value)}</p>
        <p className={cn("mt-2 text-lg font-medium", up ? "text-emerald-600 dark:text-emerald-400" : "text-rose-600 dark:text-rose-400")}>
          {hover ? `On ${shortDate(hover.date)}: ` : ""}
          {up ? "Up" : "Down"} {money(Math.abs(change))} ({pct(Math.abs(change / start))})
          <span className="font-normal text-neutral-500"> since it started with {money(start)}</span>
        </p>
        <p className="mt-1 text-sm text-neutral-500">This is what {money(start)} became by following every pick. Practice money, real prices.</p>

        <div role="tablist" aria-label="Chart period" className="mt-6 flex flex-wrap gap-x-6 border-b border-neutral-200 text-sm dark:border-white/10">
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
                className={cn(
                  "-mb-px border-b-2 pb-2 transition",
                  active ? "border-cyan-500 text-cyan-700 dark:text-cyan-300" : "border-transparent text-neutral-500 hover:text-neutral-800 dark:hover:text-neutral-200",
                  !enabled && "cursor-not-allowed opacity-40",
                )}
              >
                {r.key}
              </button>
            );
          })}
        </div>

        <QuoteChart points={points} baseline={{ value: start, label: "Started with" }} format={compactMoney} onHover={setHover} label="What the account was worth each day" className="mt-4" />

        <dl className="mt-5 grid grid-cols-2 gap-x-8 gap-y-2 text-sm sm:grid-cols-3">
          {stats.map(([k, v]) => (
            <div key={k} className="flex items-center justify-between gap-4">
              <dt className="text-neutral-500">{k}</dt>
              <dd className="font-medium tabular-nums">{v}</dd>
            </div>
          ))}
        </dl>
        {!useLive && <p className="mt-4 text-xs text-neutral-500">Showing the practice portfolio until the live account has a week of history.</p>}
      </div>
    </div>
  );
}
