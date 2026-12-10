"use client";

/**
 * StockSentinel, kept simple: the live account first (it follows every pick), then today's picks,
 * three steps on how it works, a short FAQ and a call to unlock. Every number comes from the
 * published JSON (docs/data). Removed sections (headlines, backtest story, model portfolio,
 * technical details) still exist as components and can come back.
 */
import { useEffect, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { ReactLenis } from "lenis/react";
import { IconLock, IconMoon, IconSun } from "@tabler/icons-react";
import { cn } from "@/lib/utils";
import { LoaderTwo } from "@/components/ui/loader";
import { Watermark } from "@/components/brand/watermark";
import { Hero, ODG_URL } from "@/components/saas-landing-page/hero";
import { FOLIO_THEME, Section, SectionHeader } from "@/components/saas-landing-page/ui";
import { FAQ, type Question } from "@/components/saas-landing-page/faq";
import { CTA } from "@/components/saas-landing-page/cta";
import { Footer } from "@/components/saas-landing-page/footer";
import { TradeCards } from "@/components/dashboard/trade-cards";
import { HeadlineStrip } from "@/components/dashboard/headlines";
import { LivePaper } from "@/components/dashboard/live-paper";
import { ACCOUNT, money, Story } from "@/components/dashboard/story";
import { useDashboard } from "@/lib/data";
import { GUMROAD_URL, PaywallContext, UnlockDialog } from "@/components/dashboard/paywall";
import { diffVisit, readSnapshot, takeSnapshot, writeSnapshot, type VisitDiff } from "@/lib/last-visit";

const LINKS = [
  { href: "#top", label: "Live account" },
  { href: "#trades", label: "Today's picks" },
  { href: "#how", label: "How it works" },
  { href: "#faq", label: "FAQ" },
];
const NOTE = "Paper account: simulated money, real market prices. Not advice.";

const STEPS = [
  { n: "1", title: "It reads the market", text: "Every market day it reads prices, news and the mood of the whole market." },
  { n: "2", title: "It picks a few trades", text: "Each pick comes with a target, a stop and an exit date. Some days there are none." },
  { n: "3", title: "You follow, or just watch", text: "Each pick tells you exactly what to place in your own broker. The live account places the same orders every night." },
];

const iconBtn =
  "grid size-9 place-items-center rounded-full text-(--folio-ink) ring-1 ring-black/10 transition hover:bg-black/[0.04] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-(--folio-ink) dark:ring-white/12 dark:hover:bg-white/[0.06]";

function ThemeToggle() {
  const [dark, setDark] = useState(false);
  useEffect(() => setDark(document.documentElement.classList.contains("dark")), []);
  const flip = () => {
    const next = !dark;
    document.documentElement.classList.toggle("dark", next);
    try {
      localStorage.setItem("theme", next ? "dark" : "light");
    } catch {}
    setDark(next);
  };
  return (
    <button type="button" onClick={flip} aria-label={dark ? "Switch to light mode" : "Switch to dark mode"} className={iconBtn}>
      {dark ? <IconSun className="h-4 w-4" /> : <IconMoon className="h-4 w-4" />}
    </button>
  );
}

/** Sections rise into place as they scroll into view. */
function Reveal({ children }: { children: React.ReactNode }) {
  return (
    <motion.div initial={{ opacity: 0, y: 32 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, margin: "-80px" }} transition={{ duration: 0.6, ease: "easeOut" }}>
      {children}
    </motion.div>
  );
}

export default function Home() {
  const { data, error, loading, unlock, logout } = useDashboard();
  const [visit, setVisit] = useState<VisitDiff | null>(null);
  const [unlockOpen, setUnlockOpen] = useState(false);
  const locked = data?.locked ?? true;
  const paywall = { locked, openUnlock: () => setUnlockOpen(true) };
  const reduced = useReducedMotion();

  // Diff against the previous visit once per page load, then remember what was seen.
  useEffect(() => {
    if (!data || visit) return;
    const closed = data.paper?.recent_closed ?? [];
    setVisit(diffVisit(readSnapshot(), data.signals, closed));
    writeSnapshot(takeSnapshot(data.signals, closed));
  }, [data, visit]);

  const signals = data?.signals ?? [];
  const broker = data?.broker ?? null;
  const start = broker ? money(broker.start_equity) : "$100,000";

  const faq: Question[] = [
    {
      question: "What is StockSentinel?",
      answer: "A system that reads prices, news and the mood of the market every market day and picks a few trades, each with a target price, a stop and an exit date.",
    },
    {
      question: "What is the live account?",
      answer: `A paper account at a real brokerage (simulated money, real market prices). It started with ${start} and places every new pick before the next open, then closes it at its target, its stop or its exit date. It updates every night, wins and losses included.`,
    },
    {
      question: "How do I follow a pick?",
      answer: "Unlock, open today's pick and copy its plan into your own broker: buy (or sell short) at the next open, set the target and the stop, and close it on the exit date if neither was hit. That is exactly what the live account does.",
    },
    {
      question: "What do I get if I unlock?",
      answer: "Today's picks in full: the stock, long or short, the size, the target, the stop and the exit date, plus which stocks the live account holds right now.",
    },
    ...(data?.manifest?.commitments?.health === "ok"
      ? [{
          question: "How do I know the picks weren't changed later?",
          answer:
            "Each market day the site publishes a fingerprint of that day's picks in a public log (/data/commitments.json) and the Internet Archive keeps a dated copy. About a month later the picks themselves are added, so anyone can check they match the fingerprint.",
        }]
      : []),
    { question: "Is this advice?", answer: "No. It shows what StockSentinel's rules do. It is not a recommendation to buy or sell anything, and past results don't promise future ones." },
  ];

  const page = (
    <div className={cn("relative isolate min-h-screen w-full overflow-x-clip bg-(--folio-paper) text-(--folio-ink)", FOLIO_THEME)}>
      <Watermark variant="corner" fixed position="bottom-right" opacity={0.5} href={ODG_URL} className="z-50 origin-bottom-right scale-75 sm:scale-100" />

      <Hero
        links={LINKS}
        actions={
          <>
            <ThemeToggle />
            {data &&
              (locked ? (
                <button type="button" onClick={paywall.openUnlock} className="flex h-9 items-center gap-1.5 rounded-full bg-(--folio-ink) px-3.5 text-sm font-medium text-(--folio-paper)">
                  <IconLock className="h-4 w-4" /> Unlock
                </button>
              ) : (
                <button type="button" onClick={logout} className="flex h-9 items-center rounded-full px-3.5 text-sm text-(--folio-muted) ring-1 ring-black/10 hover:text-(--folio-ink) dark:ring-white/12">
                  Sign out
                </button>
              ))}
          </>
        }
        title="Every pick, traded live."
        lead={error ? error : `One account started with ${start} and follows every StockSentinel pick. No edits, no hindsight. Watch what happens.`}
        primary={{ href: "#trades", label: "See today's picks" }}
        secondary={locked ? { href: GUMROAD_URL, label: "Unlock the picks" } : undefined}
        extra={
          <>
            {loading && !data && <LoaderTwo />}
            {broker && <LivePaper broker={broker} paper={data?.paper} />}
          </>
        }
      />

      {data && (
        <main>
          <Section id="trades" tone="tinted">
            <Reveal>
              <SectionHeader title="Today's picks" description={locked ? "Unlock to see the stock, the target and the stop of each pick." : "Tap a pick for its chart and the reasons behind it. Not advice."} />
              <div className="mt-10">
                <TradeCards
                  signals={signals}
                  prices={data.prices}
                  news={data.news}
                  newTickers={visit?.newSignals ?? []}
                  universe={Object.values(data.universe?.sectors ?? {}).flat().sort()}
                />
              </div>
            </Reveal>
          </Section>

          <Section id="story">
            <SectionHeader title={`${money(ACCOUNT)} following StockSentinel`} description="A test on years of past market data the model had never seen. Not live trading." />
            <div className="mt-6">
              <Story report={data.report} />
            </div>
          </Section>

          <Section id="news">
            <SectionHeader title="What it is reading" description="The latest headlines behind today's decisions. The dot shows the tone of each one." />
            <div className="mt-10">
              <HeadlineStrip news={data.news} />
            </div>
          </Section>

          <Section id="how" tone="tinted">
            <Reveal>
              <SectionHeader title="How it works" description="Three steps, every market day." />
              <ol className="mt-10 grid gap-4 md:grid-cols-3">
                {STEPS.map((s) => (
                  <li key={s.n} className="rounded-2xl border border-black/10 p-5 dark:border-white/10">
                    <span className="grid size-8 place-items-center rounded-full bg-(--folio-ink) text-sm font-semibold text-(--folio-paper)">{s.n}</span>
                    <h3 className="mt-4 text-lg font-semibold">{s.title}</h3>
                    <p className="mt-1 text-sm text-(--folio-muted)">{s.text}</p>
                  </li>
                ))}
              </ol>
            </Reveal>
          </Section>

          <FAQ heading="Questions" subheading="The short version." questions={faq} locked={locked} onUnlock={paywall.openUnlock} className="bg-[#fafaf7] dark:bg-[#0e0e0c]" />

          <CTA
            title="Get today's picks"
            lead="New picks every market day, each with a target, a stop and an exit date."
            primary={locked ? { href: GUMROAD_URL, label: "Unlock the picks" } : { href: "#trades", label: "See today's picks" }}
            secondary={{ href: "#top", label: "Watch the live account" }}
          />
        </main>
      )}

      <Footer links={LINKS} note={NOTE} />
    </div>
  );

  const gated = (
    <PaywallContext.Provider value={paywall}>
      {page}
      <UnlockDialog open={unlockOpen} onClose={() => setUnlockOpen(false)} onUnlock={unlock} />
    </PaywallContext.Provider>
  );

  return reduced ? gated : <ReactLenis root options={{ anchors: { offset: -72 }, lerp: 0.1 }}>{gated}</ReactLenis>;
}
