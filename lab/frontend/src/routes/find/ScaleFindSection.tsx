/**
 * Scale-invariant estimate-then-verify search disclosure for `FindPage`.
 */

import { useMutation } from "@tanstack/react-query";
import {
  Badge,
  Button,
  Disclosure,
  ErrorBox,
  Field,
  NumberInput,
  ReadoutStrip,
  Select,
  Switch,
} from "@vitavision/ui";
import { useState } from "react";

import { getBackend } from "../../api/backend";
import type { FindRequestFull, MatchOut, ScaleFindResponse } from "../../api/backend";

export function ScaleFindSection({
  imageId,
  modelId,
  minScore,
  maxMatches,
  roi,
  onMatches,
}: {
  imageId: string | null;
  modelId: string;
  minScore: number;
  maxMatches: string;
  roi: [number, number, number, number] | null;
  onMatches: (matches: MatchOut[], req: FindRequestFull) => void;
}) {
  const [method, setMethod] = useState<"moments" | "logpolar">("moments");
  const [polarity, setPolarity] = useState<"bright_on_dark" | "dark_on_bright">("bright_on_dark");
  const [angleMarginDeg, setAngleMarginDeg] = useState(45);
  const [verify, setVerify] = useState(true);

  const scaleSearch = useMutation({
    mutationFn: async () => {
      if (!imageId) throw new Error("Open an image first.");
      if (!modelId) throw new Error("Select a model first.");
      const maxM = maxMatches === "" ? null : Number(maxMatches);
      return getBackend().findScale({
        image_id: imageId,
        model_id: modelId,
        method,
        polarity,
        roi,
        center: roi ? [roi[0] + roi[2] * 0.5, roi[1] + roi[3] * 0.5] : null,
        angle_margin_deg: angleMarginDeg,
        verify,
        min_score: minScore,
        max_matches: maxM,
      });
    },
    onSuccess: (res: ScaleFindResponse) => {
      if (!imageId || !verify) return;
      onMatches(res.matches, {
        image_id: imageId,
        model_id: modelId,
        min_score: minScore,
        max_matches: maxMatches === "" ? null : Number(maxMatches),
        roi,
        angle_range: null,
        tuning: null,
      });
    },
  });

  const data = scaleSearch.data;

  return (
    <Disclosure summary="Scale-invariant search (estimate, then verify)">
      <div className="flex flex-col gap-3">
        <Field label="Estimator">
          <Select
            value={method}
            onValueChange={(v) => setMethod(v as "moments" | "logpolar")}
            options={[
              { value: "moments", label: "Blob moments (ROI / full frame)" },
              { value: "logpolar", label: "Log-polar ZNCC (center hint)" },
            ]}
          />
        </Field>
        {method === "moments" ? (
          <Field label="Foreground polarity">
            <Select
              value={polarity}
              onValueChange={(v) => setPolarity(v as "bright_on_dark" | "dark_on_bright")}
              options={[
                { value: "bright_on_dark", label: "Bright on dark" },
                { value: "dark_on_bright", label: "Dark on bright" },
              ]}
            />
          </Field>
        ) : (
          <Field label="Angle margin (deg)" annotation="0 = scale only">
            <NumberInput
              min={0}
              max={180}
              step={5}
              value={angleMarginDeg}
              onValueChange={setAngleMarginDeg}
            />
          </Field>
        )}
        <Switch label="Verify with narrow shape search" checked={verify} onCheckedChange={setVerify} />
        <Button
          disabled={modelId === "" || imageId === null}
          loading={scaleSearch.isPending}
          onClick={() => scaleSearch.mutate()}
        >
          Estimate scale & find
        </Button>
        {scaleSearch.isError && <ErrorBox>{scaleSearch.error.message}</ErrorBox>}
        {data && (
          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between text-[11px] text-fg-muted">
              <span>Scale estimate</span>
              <Badge tone="info">{data.elapsed_ms.toFixed(1)} ms</Badge>
            </div>
            <ReadoutStrip
              items={[
                { label: "Scale", value: `${data.scale.toFixed(3)}×` },
                {
                  label: "Angle",
                  value: data.angle != null ? `${((data.angle * 180) / Math.PI).toFixed(1)}°` : "—",
                },
                { label: "Score", value: data.estimate_score.toFixed(3) },
                { label: "Verified", value: String(data.matches.length) },
              ]}
            />
          </div>
        )}
      </div>
    </Disclosure>
  );
}
