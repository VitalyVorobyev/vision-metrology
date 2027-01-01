import React from "react";
import type {
  RibbonResult,
  BlobsResult,
  CaliperResult,
  EdgesContoursResult,
  FitResult,
  LaserResult,
  MatchResult,
  RecipeId,
} from "../types";

interface InspectorProps {
  recipe: RecipeId;
  elapsedMs: number;
  edgesRes: EdgesContoursResult | null;
  blobsRes: BlobsResult | null;
  fitRes: FitResult | null;
  caliperRes: CaliperResult | null;
  laserRes: LaserResult | null;
  ribbonRes: RibbonResult | null;
  matchRes: MatchResult | null;
}

const Metric: React.FC<{ label: string; value: string }> = ({ label, value }) => (
  <div className="rounded-lg border border-slate-800 bg-slate-900/90 px-3 py-2">
    <div className="text-[11px] uppercase tracking-wider text-slate-400">{label}</div>
    <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">{value}</div>
  </div>
);

export const Inspector: React.FC<InspectorProps> = ({
  recipe,
  elapsedMs,
  edgesRes,
  blobsRes,
  fitRes,
  caliperRes,
  laserRes,
  ribbonRes,
  matchRes,
}) => {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Measurements & Diagnostics
        </h3>
        <span className="rounded bg-emerald-500/10 px-2 py-0.5 font-mono text-xs text-emerald-300">
          WASM: {elapsedMs.toFixed(2)} ms
        </span>
      </div>

      {recipe === "filters" && (
        <p className="text-sm text-slate-300">
          Processed grayscale buffer rendered directly from safe Rust (`vm-primitives::filter`). Try adding
          synthetic noise or a smooth background gradient above and compare <code className="text-sky-300">median</code> vs{" "}
          <code className="text-sky-300">gaussian</code> or <code className="text-sky-300">top_hat</code>.
        </p>
      )}

      {recipe === "edges" && edgesRes && (
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
          <Metric label="Subpixel Edgels" value={String(edgesRes.edgel_count)} />
          <Metric label="Contour Edges" value={String(edgesRes.polylines.length)} />
          <Metric label="Junction Nodes" value={String(edgesRes.junctions.length)} />
          <Metric label="Line / Arc Primitives" value={String(edgesRes.primitives.length)} />
        </div>
      )}

      {recipe === "blobs" && blobsRes && (
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
            <Metric label="Blobs Kept" value={String(blobsRes.blobs.length)} />
            <Metric
              label="Otsu Threshold"
              value={blobsRes.threshold_used > 0 ? String(blobsRes.threshold_used) : "adaptive / edge"}
            />
            <Metric
              label="Total Foreground px"
              value={String(blobsRes.blobs.reduce((acc, b) => acc + b.pixel_count, 0))}
            />
          </div>
          {blobsRes.blobs.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs text-slate-300">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-1.5 pr-3">#</th>
                    <th className="py-1.5 pr-3">Area</th>
                    <th className="py-1.5 pr-3">Centroid</th>
                    <th className="py-1.5 pr-3">Elong.</th>
                    <th className="py-1.5 pr-3">Circ.</th>
                    <th className="py-1.5 pr-3">Solidity</th>
                    <th className="py-1.5">Rect.</th>
                  </tr>
                </thead>
                <tbody>
                  {blobsRes.blobs.slice(0, 8).map((b) => (
                    <tr key={b.label} className="border-b border-slate-800/60">
                      <td className="py-1 pr-3 text-amber-300">#{b.label}</td>
                      <td className="py-1 pr-3">{b.pixel_count}</td>
                      <td className="py-1 pr-3">
                        ({b.centroid[0].toFixed(1)}, {b.centroid[1].toFixed(1)})
                      </td>
                      <td className="py-1 pr-3">{b.elongation.toFixed(2)}</td>
                      <td className="py-1 pr-3">{b.circularity.toFixed(3)}</td>
                      <td className="py-1 pr-3">{b.solidity.toFixed(3)}</td>
                      <td className="py-1">{b.rectangularity.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {recipe === "fit" && fitRes && (
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
          <Metric label="Inliers / Edgels" value={`${fitRes.n_used} / ${fitRes.total_edgels}`} />
          <Metric label="RMS Residual" value={`${fitRes.rms.toFixed(4)} px`} />
          <Metric label="Max Dev" value={`${fitRes.max_dev.toFixed(3)} px`} />
          <Metric
            label="Fitted Model"
            value={
              fitRes.model?.shape === "circle"
                ? `r=${fitRes.model.radius.toFixed(2)}`
                : fitRes.model?.shape === "ellipse"
                  ? `a=${fitRes.model.a.toFixed(1)}, b=${fitRes.model.b.toFixed(1)}`
                  : fitRes.model?.shape === "line"
                    ? `d=${fitRes.model.d.toFixed(1)}`
                    : "none"
            }
          />
        </div>
      )}

      {recipe === "caliper" && caliperRes && (
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
            <Metric label="Profile Samples" value={String(caliperRes.profile.length)} />
            <Metric label="Edges Found" value={String(caliperRes.edges.length)} />
            <Metric
              label="Strongest t"
              // `t` is measured from the centre of the caliper.
              value={
                caliperRes.edges[0]
                  ? `${(caliperRes.edges[0].distance - ((caliperRes.profile.length - 1) * caliperRes.profile_spacing) / 2).toFixed(3)} px`
                  : "none"
              }
            />
            <Metric
              label="Amplitude"
              value={caliperRes.edges[0] ? caliperRes.edges[0].amplitude.toFixed(1) : "—"}
            />
          </div>
          {caliperRes.profile.length > 1 && <ProfilePlot profile={caliperRes.profile} response={caliperRes.response} />}
        </div>
      )}

      {recipe === "laser" && laserRes && (
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
          <Metric label="Valid Rows" value={`${laserRes.valid_count} / ${laserRes.scan_count}`} />
          <Metric label="Mean Width" value={`${(laserRes.mean_width ?? 0).toFixed(2)} px`} />
          <Metric
            label="Coverage"
            value={`${((laserRes.valid_count / Math.max(laserRes.scan_count, 1)) * 100).toFixed(1)}%`}
          />
        </div>
      )}

      {recipe === "ribbon" && ribbonRes && (
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
          <Metric label="Support" value={`${(ribbonRes.support * 100).toFixed(1)}%`} />
          <Metric label="Longest Gap" value={`${ribbonRes.longest_gap.toFixed(1)} px`} />
          <Metric
            label="Mean Width"
            value={ribbonRes.width_mean !== null ? `${ribbonRes.width_mean.toFixed(2)} ± ${(ribbonRes.width_std ?? 0).toFixed(2)} px` : "—"}
          />
          <Metric
            label="Center RMS"
            value={ribbonRes.center_rms !== null ? `${ribbonRes.center_rms.toFixed(3)} px` : "—"}
          />
        </div>
      )}

      {recipe === "matching" && matchRes && (
        <div className="space-y-2.5">
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
            <Metric label="Model Points (L0)" value={String(matchRes.model.points)} />
            <Metric label="Matches Found" value={String(matchRes.matches.length)} />
            <Metric
              label="Top Score"
              value={matchRes.matches[0] ? `${(matchRes.matches[0].score * 100).toFixed(1)}%` : "none"}
            />
          </div>
          {matchRes.matches.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs text-slate-300">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-1 pr-3">Match</th>
                    <th className="py-1 pr-3">Score</th>
                    <th className="py-1 pr-3">Position (x, y)</th>
                    <th className="py-1 pr-3">Angle</th>
                    <th className="py-1">Support</th>
                  </tr>
                </thead>
                <tbody>
                  {matchRes.matches.map((m, idx) => (
                    <tr key={idx} className="border-b border-slate-800/60">
                      <td className="py-1 pr-3 text-sky-300">#{idx + 1}</td>
                      <td className="py-1 pr-3">{(m.score * 100).toFixed(1)}%</td>
                      <td className="py-1 pr-3">
                        ({m.x.toFixed(2)}, {m.y.toFixed(2)})
                      </td>
                      <td className="py-1 pr-3">{((m.angle * 180) / Math.PI).toFixed(2)}°</td>
                      <td className="py-1">{m.support}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

const ProfilePlot: React.FC<{ profile: number[]; response: number[] }> = ({ profile, response }) => {
  const W = 600;
  const H = 110;
  const n = profile.length;
  const maxR = Math.max(1, ...response.map((v) => Math.abs(v)));

  const intensityPts = profile
    .map((v, i) => {
      const x = (i / Math.max(1, n - 1)) * W;
      const y = H - 8 - (Math.max(0, Math.min(255, v)) / 255) * (H - 16);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const derivPts = response
    .map((v, i) => {
      const x = (i / Math.max(1, response.length - 1)) * W;
      const y = H / 2 - (v / maxR) * (H / 2 - 10);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950/90 p-2">
      <div className="mb-1 flex items-center justify-between text-[11px] text-slate-400">
        <span>1-D Intensity Profile (sky) &amp; Derivative Response (amber)</span>
        <span>0–255 DN / normalized dI/dt</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="h-24 w-full">
        <line x1={0} y1={H / 2} x2={W} y2={H / 2} stroke="#1e293b" strokeWidth={1} strokeDasharray="3 3" />
        <polyline fill="none" stroke="#38bdf8" strokeWidth={1.6} points={intensityPts} />
        {response.length > 1 && <polyline fill="none" stroke="#f59e0b" strokeWidth={1.3} points={derivPts} />}
      </svg>
    </div>
  );
};
