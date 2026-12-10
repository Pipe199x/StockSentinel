"use client";

/**
 * The live account that follows every pick (decision 0011), in the hero. Aceternity CardSpotlight
 * and TextGenerateEffect; the broker is not named. Google-style chart: the big number is the
 * readout (it follows the hovered day), with a dotted line at the starting value. Until the live
 * account has a few days of history, the chart shows the model portfolio followed since Nov 11.
 */
import { useState } from "react";
import { CardSpotlight } from "@/components/ui/card-spotlight";
import { TextGenerateEffect } from "@/components/ui/text-generate-effect";
import { LineChart, type Point } from "@/components/charts/line-chart";
import { longDate, num, pct, shortDate } from "@/lib/format";
import type { BrokerSummary } from "@/lib/data";
import { compactMoney, money } from "./story";
import { Locked, usePaywall } from "./paywall";

const LIVE_CURVE_MIN = 5;

export function LivePaper({ broker, model }: { broker: BrokerSummary; model?: { date: string; equity: number }[] }) {
  const { locked } = usePaywall();
  const [hover, setHover] = useState<Point | null>(null);
  const live = (broker.equity_curve ?? []).map((p) => ({ date: p.date, value: p.equity }));
  const useLive = live.length >= LIVE_CURVE_MIN || !model?.length;
  const points = useLive ? live : (model ?? []).map((p) => ({ date: p.date, value: broker.start_equity * p.equity }));
  const start = broker.start_equity;
  const shown = hover ?? (points.length ? points[points.length - 1] : { date: broker.as_of, value: broker.equity });
  const change = shown.value - start;
  const tone = change > 0 ? "text-emerald-400" : change < 0 ? "text-rose-400" : "text-neutral-400";
  const positions = broker.positions ?? [];
  const open = broker.n_positions ?? positions.length;
  return (
    <CardSpotlight className="dark mt-6 w-full max-w-2xl rounded-3xl p-6 text-left sm:p-8">
      <div className="relative z-20">
        <p className="text-xs font-medium tracking-[0.2em] text-neutral-400 uppercase">{useLive ? "Live account" : "Model portfolio · followed live"}</p>
        {hover ? (
          <p className="mt-4 text-5xl font-bold tracking-wide text-white tabular-nums sm:text-6xl">{money(shown.value)}</p>
        ) : (
          <TextGenerateEffect words={money(shown.value)} className="text-5xl sm:text-6xl [&_div]:text-5xl sm:[&_div]:text-6xl" />
        )}
        <p className="mt-2 text-sm tabular-nums">
          <span className={tone}>
            {change >= 0 ? "+" : "−"}
            {money(Math.abs(change))} ({change >= 0 ? "+" : "−"}
            {pct(Math.abs(change / start))})
          </span>
          <span className="text-neutral-400"> · {hover ? shortDate(hover.date) : `since ${shortDate(points[0]?.date ?? broker.tracking_since)}`}</span>
        </p>
        {points.length > 1 && (
          <LineChart
            label={useLive ? "Live account value" : "Model portfolio value"}
            points={points}
            format={compactMoney}
            area
            baseline={{ value: start, label: "Start" }}
            onHover={setHover}
            className="mt-6"
          />
        )}
        <p className="mt-4 text-sm text-neutral-400">
          Live account: {money(broker.equity)} · {num(open, 0)} open {open === 1 ? "trade" : "trades"} · updated {longDate(broker.as_of)}
        </p>
        {positions.length > 0 && (
          <ul className="mt-4 divide-y divide-white/10 text-sm text-neutral-200">
            {positions.map((p, i) => (
              <li key={`${p.symbol}-${i}`} className="flex items-center justify-between py-2">
                <span className="font-semibold">
                  <Locked>{locked ? "XXXX" : p.symbol}</Locked>
                </span>
                <span className={p.unrealized_pl >= 0 ? "text-emerald-400 tabular-nums" : "text-rose-400 tabular-nums"}>
                  <Locked>{locked ? "$000" : `${p.unrealized_pl >= 0 ? "+" : "-"}${money(p.unrealized_pl)}`}</Locked>
                </span>
              </li>
            ))}
          </ul>
        )}
        <p className="mt-4 text-xs text-neutral-500">Simulated money, real market prices. Not advice.</p>
      </div>
    </CardSpotlight>
  );
}
