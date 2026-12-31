/** The review page: the cases on the left, the picture with its question in the middle, remarks and
 * settings on the right. What the reviewer says lives in `useFeedback`; the rest is view state. */

import { frameRect, type Box, type Point, type StageHandle, type StageView, type StageViewChange } from "@vitavision/stage2d";
import {
  Button,
  Callout,
  DensityProvider,
  Dialog,
  ErrorBox,
  Select,
  ShortcutList,
  SkeletonRows,
  Slider,
  StatusDot,
  Switch,
  ThemeToggle,
  Toaster,
  TooltipProvider,
  toast,
} from "@vitavision/ui";
import { AppShell, StatusBar } from "@vitavision/workbench";
import { ArrowLeftRight, Keyboard } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { CaseList } from "./components/CaseList";
import { AboutPanel, LayersPanel, RemarksPanel, SettingsPanel, Summary } from "./components/Inspector";
import { ReviewStage } from "./components/ReviewStage";
import { api, message, type Result, type ResultLayer, type ReviewCase, type ServerState, type Settings, type Verdict } from "./model/api";
import { newRemark, record } from "./model/feedback";
import { actionFor, helpGroups, isTyping, type Command } from "./model/keymap";
import { byOperator, nearest, nextUnreviewed, pickRun } from "./model/review";
import { useFeedback, type SaveState } from "./model/useFeedback";

export function App() {
  const [state, setState] = useState<ServerState | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.state().then(setState, (e: unknown) => setError(message(e)));
  }, []);
  if (error) return <ErrorBox className="m-6">The server does not answer: {error}</ErrorBox>;
  if (!state) return <SkeletonRows rows={6} className="m-6" />;
  if (state.cases.length === 0) return <ErrorBox className="m-6">There are no cases.</ErrorBox>;
  return (
    <TooltipProvider>
      <Review initial={state} />
      <Toaster />
    </TooltipProvider>
  );
}

function SaveReadout({ save }: { save: SaveState }) {
  if (save.kind === "failed") return <StatusDot tone="defect">not saved: {save.error}. It is kept here; trying again.</StatusDot>;
  if (save.kind !== "saved") return <StatusDot tone="neutral">saving…</StatusDot>;
  return <StatusDot tone="normal">{save.at ? `saved at ${save.at.toLocaleTimeString()}` : "saved"}</StatusDot>;
}

const VERDICTS: readonly { value: Verdict; key: string }[] = [
  { value: "good", key: "1" },
  { value: "acceptable", key: "2" },
  { value: "wrong", key: "3" },
];

function Review({ initial }: { initial: ServerState }) {
  const cases = useMemo(() => byOperator(initial.cases, initial.operators), [initial]);
  const [runs, setRuns] = useState(initial.runs);
  const { feedback, dispatch, save } = useFeedback(initial.feedback, initial.versions, () =>
    toast({ title: "Another window changed this review", description: "Its remarks and yours are both kept.", tone: "info" }),
  );
  const [id, setId] = useState(() => {
    const wanted = decodeURIComponent(window.location.hash.slice(1));
    return (cases.find((c) => c.id === wanted) ?? cases.find((c) => !initial.feedback[c.id]?.verdict) ?? cases[0]!).id;
  });
  const reviewed = cases.find((c) => c.id === id)!;
  const said = record(feedback, id);

  const [wantA, setWantA] = useState<string | null>(null);
  const [wantB, setWantB] = useState<string | null>(null);
  const runA = pickRun(runs, id, wantA);
  const runB = pickRun(runs, id, wantB, runA);
  const [sideBySide, setSideBySide] = useState(false);
  const both = sideBySide && runB !== null;

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const selected = said.remarks.find((r) => r.id === selectedId) ?? null;
  const [toggled, setToggled] = useState<Record<string, boolean>>({});
  const [overlay, setOverlay] = useState(true);
  const [gain, setGain] = useState<number | null>(null);
  const [helpOpen, setHelpOpen] = useState(false);

  // -- results, kept by case and run ---------------------------------------------------------
  const [results, setResults] = useState<Record<string, Result | string>>({});
  const asked = useRef(new Set<string>());
  useEffect(() => {
    for (const run of [runA, runB]) {
      const key = `${id}/${run}`;
      if (run === null || asked.current.has(key)) continue;
      asked.current.add(key);
      api.result(id, run).then(
        (r) => setResults((all) => ({ ...all, [key]: r })),
        (e: unknown) => {
          asked.current.delete(key);
          setResults((all) => ({ ...all, [key]: message(e) }));
        },
      );
    }
  }, [id, runA, runB]);
  const resultOf = (run: string | null): Result | null => {
    const found = results[`${id}/${run}`];
    return typeof found === "object" ? found : null;
  };
  const otherImage = [runA, both ? runB : null].some((r) => (resultOf(r)?.image.sha256 ?? reviewed.sha256) !== reviewed.sha256);
  const failure = results[`${id}/${runA}`];
  const isShown = (l: ResultLayer) => toggled[l.id] ?? (reviewed.show ? reviewed.show.includes(l.id) : l.visible);
  const layersOf = (run: string | null) => (overlay ? (resultOf(run)?.layers.filter(isShown) ?? []) : []);

  // -- the view ------------------------------------------------------------------------------
  const [view, setView] = useState<StageView | null>(null);
  const stage = useRef<StageHandle>(null);
  /** The case whose area is still to be brought on screen. */
  const toFrame = useRef(true);
  const frameArea = (c: ReviewCase, box: Box, was: StageView) => {
    if (!c.size) return was;
    const [x, y, width, height] = c.area;
    return frameRect(box, { width: c.size[0], height: c.size[1] }, { x, y, width, height }, 0.03);
  };
  const onView = (next: StageView, change: StageViewChange) => {
    if (change.cause === "measure" && toFrame.current) {
      toFrame.current = false;
      setView(frameArea(reviewed, change.box, next));
    } else setView(next);
  };
  const toArea = () => {
    toFrame.current = true;
    setView(null);
  };

  /** The stages get another width, so the area is brought on screen again. */
  const showBoth = (on: boolean) => {
    setSideBySide(on);
    toArea();
  };

  // -- actions -------------------------------------------------------------------------------
  const goTo = (next: string) => {
    setId(next);
    setSelectedId(null);
    setToggled({});
    setOverlay(true);
    setGain(null);
    toFrame.current = true;
    setView(null);
    window.history.replaceState(null, "", `#${encodeURIComponent(next)}`);
  };
  const step = (by: number) => {
    const next = cases[cases.findIndex((c) => c.id === id) + by];
    if (next) goTo(next.id);
  };
  const setVerdict = (verdict: Verdict) => {
    if (runA === null) return;
    const again = said.verdict === verdict;
    dispatch({ case: id, type: "verdict", verdict, run: runA });
    if (verdict === "wrong" && !again && said.remarks.length === 0 && said.comment === "") {
      toast({ title: "Where is it wrong?", description: "Mark a place, then press 3 again. N goes on without a mark.", tone: "info" });
      return;
    }
    const next = nextUnreviewed(cases, feedback, id);
    if (next) goTo(next);
    else toast({ title: "Every case has a verdict", description: "tools/review/summarize.py prints what you said.", tone: "info" });
  };
  const mark = (run: string | null) => (from: Point, to: Point | null) => {
    if (run === null) return;
    const middle = to ? { x: (from.x + to.x) / 2, y: (from.y + to.y) / 2 } : from;
    const remark = newRemark(from, to, {
      id: crypto.randomUUID().slice(0, 8),
      run,
      at: new Date().toISOString(),
      nearest: nearest(resultOf(run)?.layers.filter(isShown) ?? [], middle.x, middle.y),
    });
    dispatch({ case: id, type: "add", remark });
    setSelectedId(remark.id);
  };
  const remove = (remark: string) => {
    dispatch({ case: id, type: "delete", id: remark });
    setSelectedId(null);
  };
  const swap = () => {
    if (runB === null) toast({ title: "This case has only one run", tone: "info" });
    setWantA(runB);
    setWantB(runA);
  };
  const runAgain = async (settings: Settings) => {
    try {
      const made = await api.rerun(id, settings);
      setRuns(made.runs);
      setWantB(runA);
      setWantA(made.run);
      toast({ title: `Shown: ${made.run}`, description: "Press X for the earlier run.", tone: "info" });
    } catch (e) {
      toast({ title: "The run failed", description: message(e), tone: "error" });
    }
  };

  const commands: Record<Command, () => void> = {
    good: () => setVerdict("good"),
    acceptable: () => setVerdict("acceptable"),
    wrong: () => setVerdict("wrong"),
    next: () => step(1),
    previous: () => step(-1),
    caseComment: () => document.getElementById("case-comment")?.focus(),
    remarkComment: () => document.getElementById("remark-comment")?.focus(),
    delete: () => selected && remove(selected.id),
    deselect: () => setSelectedId(null),
    overlay: () => setOverlay((o) => !o),
    swap,
    sideBySide: () => showBoth(!sideBySide),
    area: toArea,
    fit: () => stage.current?.fit(),
    zoomIn: () => view && stage.current?.zoomTo(view.scale * 1.25),
    zoomOut: () => view && stage.current?.zoomTo(view.scale / 1.25),
    help: () => setHelpOpen(true),
  };
  const onKey = (event: KeyboardEvent) => {
    if (event.defaultPrevented) return;
    if (isTyping(event.target)) {
      const leaves =
        event.key === "Escape" || (event.key === "Enter" && event.target instanceof HTMLElement && event.target.id === "remark-comment");
      if (leaves && event.target instanceof HTMLElement) event.target.blur();
      return;
    }
    // Enter and the arrows keep their meaning on a focused button.
    if (event.key === "Enter" && event.target instanceof HTMLButtonElement) return;
    const action = actionFor(event);
    if (!action) return;
    event.preventDefault();
    if ("command" in action) commands[action.command]();
    else if (selected) dispatch({ case: id, type: "edit", id: selected.id, patch: { category: action.category } });
    else toast({ title: "Click a place first, then choose what is wrong", tone: "info" });
  };
  // The listener is installed once and calls the latest handler.
  const latest = useRef(onKey);
  useEffect(() => {
    latest.current = onKey;
  });
  useEffect(() => {
    const listen = (event: KeyboardEvent) => latest.current(event);
    window.addEventListener("keydown", listen);
    return () => window.removeEventListener("keydown", listen);
  }, []);

  // -- layout --------------------------------------------------------------------------------
  const choices = runs.filter((r) => r.cases.includes(id)).map((r) => ({ value: r.name, label: r.name }));
  const header = (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 px-3 py-1.5">
      <span className="text-sm font-semibold">Review of results</span>
      <div className="flex items-center gap-1.5 text-xs text-fg-muted">
        Shown
        <Select aria-label="Run shown" value={runA ?? ""} options={choices} onValueChange={setWantA} className="w-44" />
        <Button
          size="sm"
          variant="ghost"
          aria-label="Show the other run (X)"
          title="Show the other run (X)"
          onClick={swap}
          icon={<ArrowLeftRight className="size-4" />}
        />
        other
        <Select
          aria-label="Other run"
          value={runB ?? ""}
          options={choices.filter((c) => c.value !== runA)}
          onValueChange={setWantB}
          className="w-44"
        />
      </div>
      <Switch checked={both} disabled={runB === null} onCheckedChange={showBoth} label="Side by side (V)" />
      <Switch checked={overlay} onCheckedChange={setOverlay} label="Results (H)" />
      <div className="flex w-52 items-center gap-2 text-xs text-fg-muted">
        Brightness
        <Slider
          aria-label="Brightness of the picture"
          min={0.5}
          max={12}
          step={0.5}
          value={gain ?? reviewed.gain ?? 1}
          onValueChange={setGain}
          readout={`×${gain ?? reviewed.gain ?? 1}`}
        />
      </div>
      <div className="ml-auto flex items-center gap-1.5">
        <Button
          size="sm"
          variant="ghost"
          aria-label="Keys (?)"
          title="Keys (?)"
          onClick={() => setHelpOpen(true)}
          icon={<Keyboard className="size-4" />}
        />
        <ThemeToggle />
      </div>
    </div>
  );

  const stageFor = (run: string | null, first: boolean) => (
    <div className="relative min-w-0 flex-1">
      <ReviewStage
        key={`${id}/${both}`}
        ref={first ? stage : undefined}
        reviewed={reviewed}
        size={reviewed.size!}
        layers={layersOf(run)}
        remarks={said.remarks}
        selected={selected}
        run={run}
        onMark={mark(run)}
        onSelect={setSelectedId}
        gain={gain ?? reviewed.gain ?? 1}
        view={view}
        onView={(next, change) => (first || change.cause !== "measure") && onView(next, change)}
        banner={both ? <span className="rounded-control bg-overlay/90 px-2 py-1 text-xs font-medium text-fg">{run}</span> : null}
      />
    </div>
  );

  const main = (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2 border-b border-line bg-surface px-4 py-3">
        <div className="grid min-w-72 flex-1 gap-1">
          <h1 className="text-lg font-semibold text-fg">{reviewed.question}</h1>
          <Summary result={resultOf(runA)} name={runA} />
          {typeof failure === "string" && <Callout tone="error">{failure}</Callout>}
          {otherImage && <Callout tone="warning">The case has another image now than this run was made on.</Callout>}
        </div>
        <div className="flex gap-1.5" role="group" aria-label="Verdict">
          {VERDICTS.map(({ value, key }) => (
            <Button
              key={value}
              variant={said.verdict === value ? "primary" : "secondary"}
              aria-pressed={said.verdict === value}
              disabled={runA === null}
              onClick={() => setVerdict(value)}
            >
              {value}
              <kbd className="ml-1.5 font-mono opacity-70">{key}</kbd>
            </Button>
          ))}
        </div>
      </div>
      <div className="flex min-h-0 flex-1 gap-px bg-line">
        {reviewed.size === null ? (
          <ErrorBox className="m-6">{reviewed.problem}</ErrorBox>
        ) : (
          <>
            {stageFor(runA, true)}
            {both && stageFor(runB, false)}
          </>
        )}
      </div>
    </div>
  );

  const shownResult = resultOf(runA);
  const right = (
    <DensityProvider value="compact">
      <div className="grid gap-2.5 p-2.5">
        <RemarksPanel
          said={said}
          selected={selected}
          categories={initial.categories}
          result={selected ? resultOf(selected.run) : null}
          onSelect={setSelectedId}
          onEdit={(remark, patch) => dispatch({ case: id, type: "edit", id: remark, patch })}
          onDelete={remove}
          onComment={(text) => dispatch({ case: id, type: "comment", text })}
        />
        {shownResult && (
          <>
            {shownResult.layers.length > 0 && (
              <LayersPanel
                layers={shownResult.layers}
                shown={isShown}
                onToggle={(l) => setToggled((t) => ({ ...t, [l.id]: !isShown(l) }))}
              />
            )}
            <SettingsPanel
              key={`${id}/${runA}`}
              used={shownResult.settings}
              defaults={initial.operators.find((o) => o.id === reviewed.operator)!.defaults}
              onRun={runAgain}
            />
          </>
        )}
        <AboutPanel reviewed={reviewed} result={shownResult} />
      </div>
    </DensityProvider>
  );

  return (
    <>
      <AppShell
        header={header}
        left={<CaseList cases={cases} operators={initial.operators} current={id} feedback={feedback} onSelect={goTo} />}
        leftLabel="Cases"
        leftSize={{ defaultSize: 310, minSize: 220, maxSize: "40%" }}
        main={main}
        right={right}
        rightSize={{ defaultSize: 330, minSize: 260, maxSize: "45%" }}
        storageKey="vm-review"
        bottom={
          <StatusBar
            live
            start={[{ value: <SaveReadout save={save} /> }]}
            end={[{ value: "Click to pin, drag for a box, hold space to move the picture" }]}
          />
        }
      />
      <Dialog open={helpOpen} onOpenChange={setHelpOpen} title="Keys" className="w-[min(56rem,calc(100vw-2rem))]">
        <ShortcutList groups={helpGroups()} />
      </Dialog>
    </>
  );
}
