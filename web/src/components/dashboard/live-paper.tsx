"use client";

/**
 * The live account that follows every pick (decision 0011), in the hero. Built on Aceternity's
 * CardSpotlight and TextGenerateEffect; the broker is not named. Until the live account has a few
 * days of history, the chart shows the model portfolio followed in real time since Nov 11.
 */
import { CardSpotlight } from "@/components/ui/card-spotlight";
import { TextGenerateEffect } from "@/components/ui/text-generate-effect";
import { LineChart } from "@/components/charts/line-chart";
import { longDate, num, pct, shortDate } from "@/lib/format";
import type { BrokerSummary } from "@/lib/data";
import { compactMoney, money } from "./story";
import { Locked, usePaywall } from "./paywall";

const LIVE_CURVE_MIN = 5;

export function LivePaper({ broker, model }: { broker: BrokerSummary; model?: { date: string; equity: number }[] }) {
  const { locked } = usePaywall();
  const ret = broker.total_return ?? 0;
  const live = (broker.equity_curve ?? []).map((p) => ({ date: p.date, value: p.equity }));
  const useLive = live.length >= LIVE_CURVE_MIN || !model?.length;
  const points = useLive ? live : (model ?? []).map((p) => ({ date: p.date, value: broker.start_equity * p.equity }));
  const positions = broker.positions ?? [];
  const open = broker.n_positions ?? positions.length;
  return (
    <CardSpotlight className="dark mt-6 w-full max-w-2xl rounded-3xl p-6 text-left sm:p-8">
      <div className="relative z-20">
        <p className="text-xs font-medium tracking-[0.2em] text-neutral-400 uppercase">Live account · updated {longDate(broker.as_of)}</p>
        <div className="flex flex-wrap items-end gap-x-4">
          <TextGenerateEffect words={money(broker.equity)} className="text-5xl sm:text-6xl [&_div]:text-5xl sm:[&_div]:text-6xl" />
          <span className={`pb-1 text-xl font-semibold tabular-nums ${ret > 0 ? "text-emerald-400" : ret < 0 ? "text-rose-400" : "text-neutral-400"}`}>
            {ret >= 0 ? "+" : ""}
            {pct(ret)}
          </span>
        </div>
        <p className="mt-2 text-sm text-neutral-400">
          Started with {money(broker.start_equity)} on {shortDate(broker.tracking_since)} · {num(open, 0)} open {open === 1 ? "trade" : "trades"}
        </p>
        {points.length > 1 && (
          <div className="mt-6">
            <p className="mb-2 text-xs text-neutral-500">{useLive ? "Live account value" : `Model portfolio, followed live since ${shortDate(model![0].date)}`}</p>
            <LineChart label={useLive ? "Live account value" : "Model portfolio value"} points={points} format={compactMoney} area />
          </div>
        )}
        {positions.length > 0 && (
          <ul className="mt-6 divide-y divide-white/10 text-sm text-neutral-200">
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
        <p className="mt-6 text-xs text-neutral-500">Simulated money, real market prices. Not advice.</p>
      </div>
    </CardSpotlight>
  );
}
