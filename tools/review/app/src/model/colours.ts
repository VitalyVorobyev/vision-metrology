/** Colours on the picture, from `styles.css`. They do not follow the theme: the picture does not. */

const CYCLE = ["orange", "blue", "green", "pink", "yellow", "violet"];
const COLOURS: Readonly<Record<string, string>> = {
  feature: "cyan",
  "series-1": "orange",
  "series-2": "blue",
  model: "magenta",
  warn: "yellow",
  label: "white",
  structure: "grey",
  defect: "red",
};
/** The reviewer's own marks: a colour no result has. */
export const REMARK_COLOUR = "var(--mark-lime)";

export const colourOf = (name: string, index: number): string => `var(--mark-${COLOURS[name] ?? CYCLE[index % CYCLE.length]})`;
