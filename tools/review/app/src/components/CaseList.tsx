/** The cases by operator, with what the reviewer has said so far. */

import { Badge, Breakdown } from "@vitavision/ui";
import { useEffect, useRef } from "react";

import type { Feedback, ReviewCase, Verdict } from "../model/api";

export const TONE = { good: "normal", acceptable: "warning", wrong: "defect" } as const;

export interface CaseListProps {
  cases: readonly ReviewCase[];
  operators: readonly { id: string; label: string }[];
  current: string;
  feedback: Feedback;
  onSelect: (id: string) => void;
}

export function CaseList({ cases, operators, current, feedback, onSelect }: CaseListProps) {
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => {
    list.current?.querySelector("[aria-current=true]")?.scrollIntoView({ block: "nearest" });
  }, [current]);
  const count = (v: Verdict) => cases.filter((c) => feedback[c.id]?.verdict === v).length;
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="border-b border-line p-2.5">
        <Breakdown
          segments={[
            { label: "good", tone: "normal", value: count("good") },
            { label: "acceptable", tone: "warn", value: count("acceptable") },
            { label: "wrong", tone: "defect", value: count("wrong") },
          ]}
          total={cases.length}
          remainderLabel="to review"
        />
      </div>
      <div ref={list} className="min-h-0 flex-1 overflow-auto pb-4">
        {operators.map((o) => {
          const mine = cases.filter((c) => c.operator === o.id);
          if (mine.length === 0) return null;
          return (
            <section key={o.id}>
              <h2 className="px-3 pt-3 pb-1 text-xs font-semibold text-fg-muted">{o.label}</h2>
              {mine.map((c) => {
                const said = feedback[c.id];
                const remarks = said?.remarks.length ?? 0;
                return (
                  <button
                    key={c.id}
                    type="button"
                    aria-current={c.id === current}
                    onClick={() => onSelect(c.id)}
                    className="flex w-full items-center gap-1.5 px-3 py-1.5 text-left text-sm text-fg hover:bg-raised aria-[current=true]:bg-raised aria-[current=true]:font-medium"
                  >
                    <span className="min-w-0 flex-1">{c.title}</span>
                    {c.private && <Badge tone="neutral">private</Badge>}
                    {remarks > 0 && <Badge tone="info">{remarks}</Badge>}
                    {said?.verdict && <Badge tone={TONE[said.verdict]}>{said.verdict}</Badge>}
                  </button>
                );
              })}
            </section>
          );
        })}
      </div>
    </div>
  );
}
