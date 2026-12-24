import { expect, it } from "vitest";

import { allCamerasChosen, cameraPicksToRequest } from "./BirdsEyeTab";

it("wants an image for every camera, and for one at least", () => {
  expect(allCamerasChosen([])).toBe(false);
  expect(allCamerasChosen(["img-1", ""])).toBe(false);
  expect(allCamerasChosen(["img-1", "img-2"])).toBe(true);
});

it("keeps the camera of an image when another has none", () => {
  expect(cameraPicksToRequest(["img-1", "", "img-3"])).toEqual([
    { camera_index: 0, image_id: "img-1" },
    { camera_index: 2, image_id: "img-3" },
  ]);
});
