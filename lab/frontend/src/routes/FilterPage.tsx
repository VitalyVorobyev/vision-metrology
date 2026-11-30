/**
 * Image preprocessing & morphological filtering workspace (`Filter`).
 *
 * Exposes linear filters (`box_mean`, `binomial`, `gaussian`, `median`),
 * van Herk grayscale morphology, binary morphology over Otsu/manual masks,
 * thinning, and chamfer distance transform, with live canvas preview toggle
 * and one-click saving into the Library.
 */

import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  Badge,
  Button,
  Empty,
  ErrorBox,
  Field,
  NumberInput,
  Panel,
  ReadoutStrip,
  Section,
  SegmentedControl,
  Select,
  Switch,
} from "@vitavision/ui";
import { BookmarkPlus } from "lucide-react";
import { useEffect, useState } from "react";

import { getBackend } from "../api/backend";
import type { BorderKind, PreprocessOp, PreprocessResponse, SeShape } from "../api/backend";
import { AppShell } from "../shell/AppShell";
import { useLab } from "../state/LabContext";

type Family = "linear" | "gray_morph" | "binary";

const OP_OPTIONS: Record<Family, { value: PreprocessOp; label: string }[]> = {
  linear: [
    { value: "box_mean", label: "Box mean (exact integer)" },
    { value: "binomial", label: "Binomial kernel (order 2..12)" },
    { value: "gaussian", label: "Gaussian smooth (f32)" },
    { value: "median", label: "Median filter (O(1) exact)" },
  ],
  gray_morph: [
    { value: "erode_gray", label: "Grayscale erode" },
    { value: "dilate_gray", label: "Grayscale dilate" },
    { value: "open_gray", label: "Grayscale open" },
    { value: "close_gray", label: "Grayscale close" },
    { value: "morph_gradient", label: "Morphological gradient" },
    { value: "top_hat", label: "White top-hat" },
    { value: "black_hat", label: "Black top-hat" },
  ],
  binary: [
    { value: "erode_binary", label: "Binary erode" },
    { value: "dilate_binary", label: "Binary dilate" },
    { value: "open_binary", label: "Binary open" },
    { value: "close_binary", label: "Binary close" },
    { value: "thin_binary", label: "Zhang-Suen thinning" },
    { value: "chamfer_distance", label: "Chamfer distance map" },
  ],
};

function familyOf(op: PreprocessOp): Family {
  if (OP_OPTIONS.linear.some((o) => o.value === op)) return "linear";
  if (OP_OPTIONS.gray_morph.some((o) => o.value === op)) return "gray_morph";
  return "binary";
}

export function FilterPage() {
  const backend = getBackend();
  const queryClient = useQueryClient();
  const { selectedImage, selectImage, setPreviewUrl, setOverlay, setRoiMode } = useLab();

  const [family, setFamily] = useState<Family>("linear");
  const [op, setOp] = useState<PreprocessOp>("gaussian");
  const [radius, setRadius] = useState(2);
  const [sigma, setSigma] = useState(1.2);
  const [order, setOrder] = useState(4);
  const [border, setBorder] = useState<BorderKind>("clamp");
  const [constantValue, setConstantValue] = useState(0);
  const [seShape, setSeShape] = useState<SeShape>("square");
  const [autoOtsu, setAutoOtsu] = useState(true);
  const [threshold, setThreshold] = useState(128);
  const [showOriginal, setShowOriginal] = useState(false);

  const [result, setResult] = useState<{
    imageId: string;
    resp: PreprocessResponse;
    resolvedUrl: string;
  } | null>(null);
  const [savedFilename, setSavedFilename] = useState<string | null>(null);

  useEffect(() => {
    setRoiMode(false);
    setOverlay([]);
    return () => setPreviewUrl(null);
  }, [setRoiMode, setOverlay, setPreviewUrl]);

  const activeResult =
    selectedImage && result?.imageId === selectedImage.id ? result : null;

  useEffect(() => {
    if (activeResult && !showOriginal) {
      setPreviewUrl(activeResult.resolvedUrl);
    } else {
      setPreviewUrl(null);
    }
  }, [activeResult, showOriginal, setPreviewUrl]);

  const runMutation = useMutation({
    mutationFn: async () => {
      if (!selectedImage) throw new Error("Open an image first.");
      const resp = await backend.preprocess({
        image_id: selectedImage.id,
        op,
        radius,
        sigma,
        order,
        border,
        constant_value: constantValue,
        structuring_element: seShape,
        threshold: autoOtsu ? null : threshold,
      });
      const resolvedUrl = await backend.resolveCropUrl(resp.image_url);
      return { imageId: selectedImage.id, resp, resolvedUrl };
    },
    onSuccess: (next) => {
      setResult(next);
      setShowOriginal(false);
      setSavedFilename(null);
    },
  });

  const saveMutation = useMutation({
    mutationFn: async () => {
      if (!activeResult) throw new Error("Run a filter first.");
      return backend.savePreprocess(activeResult.resp.result_id);
    },
    onSuccess: (saved) => {
      setSavedFilename(saved.filename);
      void queryClient.invalidateQueries({ queryKey: ["images"] });
      selectImage(saved.id);
    },
  });

  const selectFamily = (next: Family) => {
    setFamily(next);
    if (familyOf(op) !== next) {
      setOp(OP_OPTIONS[next][0]!.value);
    }
  };

  const isBinary = family === "binary";
  const needsRadius =
    op === "box_mean" ||
    op === "median" ||
    family === "gray_morph" ||
    op === "erode_binary" ||
    op === "dilate_binary" ||
    op === "open_binary" ||
    op === "close_binary";
  const needsSe =
    op === "erode_binary" ||
    op === "dilate_binary" ||
    op === "open_binary" ||
    op === "close_binary";

  return (
    <AppShell
      inspector={
        selectedImage === null ? (
          <Empty>Open or snap a frame in Library first.</Empty>
        ) : (
          <div className="flex flex-col gap-4">
            <Panel
              title="Filter & Morphology"
              actions={
                activeResult ? (
                  <Badge tone="info">{activeResult.resp.elapsed_ms.toFixed(1)} ms</Badge>
                ) : null
              }
            >
              <div className="flex flex-col gap-3">
                <Field label="Operator family">
                  <SegmentedControl
                    value={family}
                    onValueChange={(v) => selectFamily(v as Family)}
                    options={[
                      { value: "linear", label: "Linear" },
                      { value: "gray_morph", label: "Gray morph" },
                      { value: "binary", label: "Binary" },
                    ]}
                  />
                </Field>

                <Field label="Operation">
                  <Select
                    value={op}
                    onValueChange={(v) => setOp(v as PreprocessOp)}
                    options={OP_OPTIONS[family]}
                  />
                </Field>

                <Section step={1} title="Parameters">
                  <div className="flex flex-col gap-2.5">
                    {op === "gaussian" && (
                      <Field label="Sigma (px)">
                        <NumberInput min={0.1} max={32} step={0.1} precision={2} value={sigma} onValueChange={setSigma} />
                      </Field>
                    )}

                    {op === "binomial" && (
                      <Field label="Order" annotation="even integer 2..12">
                        <NumberInput min={2} max={12} step={2} precision={0} value={order} onValueChange={setOrder} />
                      </Field>
                    )}

                    {needsRadius && (
                      <Field label="Radius (px)" annotation={`kernel ${2 * radius + 1}×${2 * radius + 1}`}>
                        <NumberInput min={0} max={64} step={1} precision={0} value={radius} onValueChange={setRadius} />
                      </Field>
                    )}

                    {needsSe && (
                      <Field label="Structuring element">
                        <SegmentedControl
                          value={seShape}
                          onValueChange={(v) => setSeShape(v as SeShape)}
                          options={[
                            { value: "square", label: "Square" },
                            { value: "disk", label: "Disk" },
                          ]}
                        />
                      </Field>
                    )}

                    {!isBinary ? (
                      <>
                        <Field label="Border mode">
                          <Select
                            value={border}
                            onValueChange={(v) => setBorder(v as BorderKind)}
                            options={[
                              { value: "clamp", label: "Clamp edge" },
                              { value: "reflect101", label: "Reflect 101" },
                              { value: "constant", label: "Constant fill" },
                            ]}
                          />
                        </Field>
                        {border === "constant" && (
                          <Field label="Fill value">
                            <NumberInput min={0} max={255} step={1} precision={0} value={constantValue} onValueChange={setConstantValue} />
                          </Field>
                        )}
                      </>
                    ) : (
                      <>
                        <Switch
                          checked={autoOtsu}
                          onCheckedChange={setAutoOtsu}
                          label="Auto Otsu threshold"
                          description="Compute optimal bimodal split before binary op"
                        />
                        {!autoOtsu && (
                          <Field label="Threshold (0..255)">
                            <NumberInput min={0} max={255} step={1} precision={0} value={threshold} onValueChange={setThreshold} />
                          </Field>
                        )}
                      </>
                    )}
                  </div>
                </Section>

                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <Button
                    variant="primary"
                    loading={runMutation.isPending}
                    onClick={() => runMutation.mutate()}
                  >
                    Run filter
                  </Button>
                  {activeResult && (
                    <Button
                      variant="secondary"
                      loading={saveMutation.isPending}
                      onClick={() => saveMutation.mutate()}
                    >
                      <BookmarkPlus className="size-3.5" aria-hidden />
                      Save to Library
                    </Button>
                  )}
                </div>

                {runMutation.isError && <ErrorBox>{runMutation.error.message}</ErrorBox>}
                {saveMutation.isError && <ErrorBox>{saveMutation.error.message}</ErrorBox>}
                {savedFilename && (
                  <p className="text-xs text-signal">Saved to Library as {savedFilename}.</p>
                )}
              </div>
            </Panel>

            {activeResult && (
              <Panel
                title="Output"
                actions={
                  <Switch
                    checked={!showOriginal}
                    onCheckedChange={(on) => setShowOriginal(!on)}
                    label="Preview result"
                  />
                }
              >
                <div className="flex flex-col gap-3">
                  <ReadoutStrip
                    items={[
                      { label: "Min", value: activeResult.resp.min_value.toFixed(1) },
                      { label: "Max", value: activeResult.resp.max_value.toFixed(1) },
                      { label: "Mean", value: activeResult.resp.mean_value.toFixed(1) },
                      ...(activeResult.resp.threshold_used != null
                        ? [{ label: "Threshold", value: String(activeResult.resp.threshold_used) }]
                        : []),
                    ]}
                  />
                </div>
              </Panel>
            )}
          </div>
        )
      }
    />
  );
}
