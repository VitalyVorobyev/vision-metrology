/** What the component tests share: a backend that has nothing, and the lab's providers. */

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { TooltipProvider } from "@vitavision/ui";
import { render } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter } from "react-router";

import type { LabBackend } from "./api/backend";
import { LabProvider } from "./state/LabContext";

const none = () => () => {};
const empty = () => Promise.resolve([]);

/** An empty library, and the methods that a test gives. */
export function fakeBackend(own: Partial<LabBackend>): LabBackend {
  return {
    canOpenFiles: () => false,
    health: () => Promise.resolve({ status: "ok" }),
    ...{ listImages: empty, listModels: empty, listCalibrations: empty, prewarmThumbnails: empty },
    imageUrl: () => Promise.resolve("data:image/png;base64,"),
    ...{ onProgress: none, onBatchProgress: none, onThumbReady: none },
    ...own,
  } as unknown as LabBackend;
}

export function renderInLab(page: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <MemoryRouter>
      <QueryClientProvider client={client}>
        <TooltipProvider>
          <LabProvider>{page}</LabProvider>
        </TooltipProvider>
      </QueryClientProvider>
    </MemoryRouter>,
  );
}
