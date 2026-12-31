import { expect, it } from "vitest";

import { actionFor, CATEGORY_KEYS, helpGroups, isTyping } from "./keymap";

const press = (key: string, held = {}) => actionFor({ key, metaKey: false, ctrlKey: false, altKey: false, ...held });

it("gives verdicts by number and categories by letter, and leaves the browser its own keys", () => {
  expect(["1", "2", "3"].map((k) => press(k))).toEqual([{ command: "good" }, { command: "acceptable" }, { command: "wrong" }]);
  expect(press("m")).toEqual({ category: "missing" });
  expect(press("1", { metaKey: true })).toBeNull();
  expect(press("q")).toBeNull();
});

it("gives every category a key that no command has", () => {
  for (const [category, key] of Object.entries(CATEGORY_KEYS)) expect(press(key)).toEqual({ category });
  expect(helpGroups().flatMap((g) => g.shortcuts).length).toBeGreaterThan(20);
});

it("leaves the keys to a field that is being typed in", () => {
  expect(isTyping(document.createElement("input"))).toBe(true);
  expect(isTyping(document.createElement("button"))).toBe(false);
});
