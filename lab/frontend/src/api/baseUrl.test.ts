import { expect, it } from "vitest";

import { DEFAULT_API_BASE_URL, resolveApiBaseUrl } from "./baseUrl";

it.each([
  ["the shell's address first", { injected: "http://127.0.0.1:54321", env: "http://localhost:9000" }, "http://127.0.0.1:54321"],
  ["then that of the build", { env: "http://localhost:9000" }, "http://localhost:9000"],
  ["then the documented port", {}, DEFAULT_API_BASE_URL],
  ["an empty address as none", { injected: "   ", env: "http://localhost:9000" }, "http://localhost:9000"],
  ["no trailing slash, which would double in every path", { injected: "http://127.0.0.1:8000//" }, "http://127.0.0.1:8000"],
])("takes %s", (_what, given, url) => {
  expect(resolveApiBaseUrl(given)).toBe(url);
});
