/** One table that binds the keys and writes the help, so the two cannot disagree. */

import type { ShortcutGroup } from "@vitavision/ui";

/** The letter of each category; the server's list decides which exist. */
export const CATEGORY_KEYS: Readonly<Record<string, string>> = {
  missing: "m",
  false: "f",
  "wrong place": "w",
  broken: "b",
  merged: "g",
  "wrong size or angle": "s",
  "unclear picture": "u",
};

const COMMANDS = [
  ["Case", "good", ["1"], "Good, and on to the next case"],
  ["Case", "acceptable", ["2"], "Acceptable"],
  ["Case", "wrong", ["3"], "Wrong (mark where first)"],
  ["Case", "next", ["n", "ArrowDown", "ArrowRight"], "Next case"],
  ["Case", "previous", ["p", "ArrowUp", "ArrowLeft"], "Previous case"],
  ["Case", "caseComment", ["/"], "Write a comment on the case (Esc leaves it)"],
  ["Remark", "remarkComment", ["Enter"], "Write a comment on the selected remark"],
  ["Remark", "delete", ["Backspace", "Delete"], "Delete the selected remark"],
  ["Remark", "deselect", ["Escape"], "Select nothing"],
  ["Picture", "overlay", ["h"], "Hide or show the results"],
  ["Picture", "swap", ["x"], "Show the other run"],
  ["Picture", "sideBySide", ["v"], "Two runs side by side"],
  ["Picture", "area", ["a"], "Back to the area of the case"],
  ["Picture", "fit", ["0"], "The whole image"],
  ["Picture", "zoomIn", ["+", "="], "Zoom in (or the wheel)"],
  ["Picture", "zoomOut", ["-"], "Zoom out"],
  ["Picture", "help", ["?"], "This list"],
] as const;

export type Command = (typeof COMMANDS)[number][1];
export type KeyAction = { command: Command } | { category: string };

/** What a key press does, or null. Presses with ⌘, Ctrl or Alt belong to the browser. */
export function actionFor(event: Pick<KeyboardEvent, "key" | "metaKey" | "ctrlKey" | "altKey">): KeyAction | null {
  if (event.metaKey || event.ctrlKey || event.altKey) return null;
  const found = COMMANDS.find(([, , keys]) => (keys as readonly string[]).includes(event.key));
  if (found) return { command: found[1] };
  const category = Object.entries(CATEGORY_KEYS).find(([, key]) => key === event.key)?.[0];
  return category === undefined ? null : { category };
}

/** Whether a key press belongs to a field, a menu or a dialog. */
export function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return (
    target.isContentEditable ||
    ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) ||
    target.closest("[role=dialog], [role=menu], [role=listbox]") !== null
  );
}

const SHOWN: Readonly<Record<string, string>> = {
  ArrowDown: "↓",
  ArrowRight: "→",
  ArrowUp: "↑",
  ArrowLeft: "←",
  Escape: "Esc",
  Backspace: "⌫",
};
const shown = (key: string) => SHOWN[key] ?? (key.length === 1 ? key.toUpperCase() : key);

export function helpGroups(): ShortcutGroup[] {
  const of = (title: string) =>
    COMMANDS.filter(([group]) => group === title).map(([, , keys, description]) => ({ keys: keys.map(shown), description }));
  return [
    { title: "Case", shortcuts: of("Case") },
    {
      title: "Remark",
      shortcuts: [
        { keys: ["click"], description: "Pin a place, or select a remark" },
        { keys: ["drag"], description: "Draw a box" },
        ...Object.entries(CATEGORY_KEYS).map(([name, key]) => ({ keys: [shown(key)], description: `It is: ${name}` })),
        ...of("Remark"),
      ],
    },
    { title: "Picture", shortcuts: [{ keys: ["space + drag"], description: "Move the picture (or the right button)" }, ...of("Picture")] },
  ];
}
