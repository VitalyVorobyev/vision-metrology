import React, { useEffect, useRef, useState } from "react";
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

interface ViewportProps {
  width: number;
  height: number;
  displayPixels: Uint8Array;
  recipe: RecipeId;
  edgesRes: EdgesContoursResult | null;
  blobsRes: BlobsResult | null;
  fitRes: FitResult | null;
  caliperRes: CaliperResult | null;
  laserRes: LaserResult | null;
  ribbonRes: RibbonResult | null;
  matchRes: MatchResult | null;
  showMask: boolean;
  prior: [number, number][];
  onPickPoint?: (x: number, y: number) => void;
}

function arcPath(
  cx: number,
  cy: number,
  r: number,
  startAngle: number,
  endAngle: number
): string {
  const sweep = endAngle - startAngle;
  const clamped = Math.abs(sweep) >= Math.PI * 1.999 ? (sweep > 0 ? Math.PI * 1.999 : -Math.PI * 1.999) : sweep;
  const x0 = cx + r * Math.cos(startAngle);
  const y0 = cy + r * Math.sin(startAngle);
  const x1 = cx + r * Math.cos(startAngle + clamped);
  const y1 = cy + r * Math.sin(startAngle + clamped);
  const large = Math.abs(clamped) > Math.PI ? 1 : 0;
  const sweepFlag = clamped >= 0 ? 1 : 0;
  return `M ${x0.toFixed(2)} ${y0.toFixed(2)} A ${r.toFixed(2)} ${r.toFixed(2)} 0 ${large} ${sweepFlag} ${x1.toFixed(2)} ${y1.toFixed(2)}`;
}

export const Viewport: React.FC<ViewportProps> = ({
  width,
  height,
  displayPixels,
  recipe,
  edgesRes,
  blobsRes,
  fitRes,
  caliperRes,
  laserRes,
  ribbonRes,
  matchRes,
  showMask,
  prior,
  onPickPoint,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [cursor, setCursor] = useState<{ x: number; y: number; v: number } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || width === 0 || height === 0) return;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const imgData = ctx.createImageData(width, height);
    const data = imgData.data;
    const src =
      recipe === "blobs" && showMask && blobsRes?.mask_pixels.length === width * height
        ? blobsRes.mask_pixels
        : displayPixels;
    for (let i = 0; i < width * height; i++) {
      const g = src[i] ?? 0;
      const j = i * 4;
      data[j] = g;
      data[j + 1] = g;
      data[j + 2] = g;
      data[j + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }, [width, height, displayPixels, recipe, blobsRes, showMask]);

  const handlePointer = (e: React.MouseEvent<SVGSVGElement>, click: boolean) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = ((e.clientX - rect.left) / rect.width) * width - 0.5;
    const y = ((e.clientY - rect.top) / rect.height) * height - 0.5;
    const ix = Math.max(0, Math.min(width - 1, Math.round(x)));
    const iy = Math.max(0, Math.min(height - 1, Math.round(y)));
    setCursor({ x: Number(x.toFixed(1)), y: Number(y.toFixed(1)), v: displayPixels[iy * width + ix] ?? 0 });
    if (click && onPickPoint) {
      onPickPoint(Number(x.toFixed(1)), Number(y.toFixed(1)));
    }
  };

  return (
    <div className="relative flex flex-col items-center justify-center rounded-xl border border-slate-800 bg-slate-900/70 p-3 shadow-inner">
      <div className="relative w-full max-w-[768px]" style={{ aspectRatio: `${width} / ${height}` }}>
        <canvas
          ref={canvasRef}
          className="pixelated h-full w-full rounded-lg border border-slate-800 bg-black"
        />
        <svg
          viewBox={`-0.5 -0.5 ${width} ${height}`}
          className="absolute inset-0 h-full w-full cursor-crosshair rounded-lg"
          onMouseMove={(e) => handlePointer(e, false)}
          onMouseLeave={() => setCursor(null)}
          onClick={(e) => handlePointer(e, true)}
        >
          {/* Recipe 2: Edges & Contours */}
          {recipe === "edges" && edgesRes && (
            <g>
              {edgesRes.edgels.map((ed, i) => (
                <circle key={`ed-${i}`} cx={ed.x} cy={ed.y} r={0.55} fill="#38bdf8" fillOpacity={0.75} />
              ))}
              {edgesRes.polylines.map((poly, i) => (
                <polyline
                  key={`pl-${i}`}
                  fill="none"
                  stroke="#94a3b8"
                  strokeWidth={0.7}
                  strokeOpacity={0.65}
                  points={poly.map(([px, py]) => `${px},${py}`).join(" ")}
                />
              ))}
              {edgesRes.primitives.map((pr, i) =>
                pr.kind === "line" ? (
                  <line
                    key={`pr-${i}`}
                    x1={pr.p0[0]}
                    y1={pr.p0[1]}
                    x2={pr.p1[0]}
                    y2={pr.p1[1]}
                    stroke="#22d3ee"
                    strokeWidth={1.6}
                  />
                ) : (
                  <path
                    key={`pr-${i}`}
                    d={arcPath(
                      pr.cx,
                      pr.cy,
                      pr.radius,
                      (pr.start_angle_deg * Math.PI) / 180,
                      ((pr.start_angle_deg + pr.sweep_angle_deg) * Math.PI) / 180
                    )}
                    fill="none"
                    stroke="#f59e0b"
                    strokeWidth={1.6}
                  />
                )
              )}
              {edgesRes.unexplained.map((u, i) => (
                <polyline
                  key={`un-${i}`}
                  fill="none"
                  stroke="#c482ff"
                  strokeWidth={1.6}
                  points={u.points.map(([px, py]) => `${px},${py}`).join(" ")}
                />
              ))}
              {edgesRes.junctions.map(([jx, jy], i) => (
                <circle key={`jn-${i}`} cx={jx} cy={jy} r={2.3} fill="#f43f5e" stroke="#0f172a" strokeWidth={0.6} />
              ))}
            </g>
          )}

          {/* Recipe 3: Blobs */}
          {recipe === "blobs" && blobsRes && (
            <g>
              {blobsRes.blobs.map((b) => (
                <g key={b.label}>
                  <polygon
                    points={b.convex_hull.map(([x, y]) => `${x},${y}`).join(" ")}
                    fill="#38bdf8"
                    fillOpacity={0.08}
                    stroke="#38bdf8"
                    strokeWidth={1.1}
                  />
                  <polygon
                    points={b.min_area_rect_corners.map(([x, y]) => `${x},${y}`).join(" ")}
                    fill="none"
                    stroke="#fbbf24"
                    strokeWidth={1.2}
                    strokeDasharray="3 2"
                  />
                  <ellipse
                    cx={b.centroid[0]}
                    cy={b.centroid[1]}
                    rx={b.semi_major}
                    ry={b.semi_minor}
                    transform={`rotate(${(b.orientation * 180) / Math.PI} ${b.centroid[0]} ${b.centroid[1]})`}
                    fill="none"
                    stroke="#34d399"
                    strokeWidth={1.1}
                  />
                  <circle cx={b.centroid[0]} cy={b.centroid[1]} r={2.2} fill="#34d399" />
                  <text
                    x={b.centroid[0] + 5}
                    y={b.centroid[1] - 5}
                    fontSize={9}
                    fontWeight={700}
                    fill="#fef08a"
                  >
                    #{b.label}
                  </text>
                </g>
              ))}
            </g>
          )}

          {/* Recipe 4: Robust Fitting */}
          {recipe === "fit" && fitRes && (
            <g>
              {fitRes.points.map(([px, py], i) => (
                <circle
                  key={`fp-${i}`}
                  cx={px}
                  cy={py}
                  r={0.95}
                  fill={fitRes.inlier_flags[i] ? "#34d399" : "#f43f5e"}
                  fillOpacity={0.8}
                />
              ))}
              {fitRes.model?.shape === "circle" && (
                <circle
                  cx={fitRes.model.cx}
                  cy={fitRes.model.cy}
                  r={fitRes.model.radius}
                  fill="none"
                  stroke="#38bdf8"
                  strokeWidth={1.8}
                />
              )}
              {fitRes.model?.shape === "ellipse" && (
                <ellipse
                  cx={fitRes.model.cx}
                  cy={fitRes.model.cy}
                  rx={fitRes.model.a}
                  ry={fitRes.model.b}
                  transform={`rotate(${(fitRes.model.angle * 180) / Math.PI} ${fitRes.model.cx} ${fitRes.model.cy})`}
                  fill="none"
                  stroke="#38bdf8"
                  strokeWidth={1.8}
                />
              )}
              {fitRes.model?.shape === "line" && (
                <line
                  x1={fitRes.model.p0[0]}
                  y1={fitRes.model.p0[1]}
                  x2={fitRes.model.p1[0]}
                  y2={fitRes.model.p1[1]}
                  stroke="#38bdf8"
                  strokeWidth={1.8}
                />
              )}
            </g>
          )}

          {/* Recipe 5: Interactive Caliper */}
          {recipe === "caliper" && caliperRes && (
            <g>
              <polygon
                points={caliperRes.corners.map(([x, y]) => `${x},${y}`).join(" ")}
                fill="#38bdf8"
                fillOpacity={0.1}
                stroke="#38bdf8"
                strokeWidth={1.3}
              />
              {/* The scan axis joins the midpoints of the two short sides. */}
              <line
                x1={(caliperRes.corners[0][0] + caliperRes.corners[3][0]) / 2}
                y1={(caliperRes.corners[0][1] + caliperRes.corners[3][1]) / 2}
                x2={(caliperRes.corners[1][0] + caliperRes.corners[2][0]) / 2}
                y2={(caliperRes.corners[1][1] + caliperRes.corners[2][1]) / 2}
                stroke="#38bdf8"
                strokeWidth={0.9}
                strokeDasharray="3 2"
              />
              {caliperRes.edges.map((h, i) => (
                <g key={`ch-${i}`}>
                  <circle
                    cx={h.x}
                    cy={h.y}
                    r={2.8}
                    fill={h.polarity === "rising" ? "#34d399" : "#fb7185"}
                    stroke="#020617"
                    strokeWidth={0.7}
                  />
                </g>
              ))}
            </g>
          )}

          {/* Recipe 6: Laser Stripe */}
          {recipe === "laser" && laserRes && (
            <g>
              <polyline
                fill="none"
                stroke="#38bdf8"
                strokeWidth={0.9}
                strokeOpacity={0.85}
                points={laserRes.samples
                  .filter((s) => s.valid)
                  .map((s) => `${s.left},${s.scan}`)
                  .join(" ")}
              />
              <polyline
                fill="none"
                stroke="#38bdf8"
                strokeWidth={0.9}
                strokeOpacity={0.85}
                points={laserRes.samples
                  .filter((s) => s.valid)
                  .map((s) => `${s.right},${s.scan}`)
                  .join(" ")}
              />
              <polyline
                fill="none"
                stroke="#22c55e"
                strokeWidth={1.5}
                points={laserRes.samples
                  .filter((s) => s.valid)
                  .map((s) => `${s.center},${s.scan}`)
                  .join(" ")}
              />
            </g>
          )}

          {/* Recipe 7: Ribbon Tracker */}
          {recipe === "ribbon" && (
            <g>
              {prior.length > 1 && (
                <polyline
                  fill="none"
                  stroke="#94a3b8"
                  strokeWidth={1}
                  strokeDasharray="4 3"
                  points={prior.map(([x, y]) => `${x},${y}`).join(" ")}
                />
              )}
              {ribbonRes && (
                <>
                  <polyline
                    fill="none"
                    stroke="#22c55e"
                    strokeWidth={1.6}
                    points={ribbonRes.stations.map((s) => `${s.x},${s.y}`).join(" ")}
                  />
                  {ribbonRes.stations.map((s, i) =>
                    s.hit && s.left && s.right ? (
                      <g key={`bs-${i}`}>
                        <line x1={s.left[0]} y1={s.left[1]} x2={s.right[0]} y2={s.right[1]} stroke="#38bdf8" strokeWidth={0.55} strokeOpacity={0.45} />
                        <circle cx={s.left[0]} cy={s.left[1]} r={1.2} fill="#facc15" />
                        <circle cx={s.right[0]} cy={s.right[1]} r={1.2} fill="#facc15" />
                      </g>
                    ) : (
                      <circle key={`br-${i}`} cx={s.x} cy={s.y} r={2.2} fill="#ef4444" />
                    )
                  )}
                </>
              )}
            </g>
          )}

          {/* Recipe 8: Shape Matching */}
          {recipe === "matching" && matchRes && (
            <g>
              <rect
                x={matchRes.roi[0]}
                y={matchRes.roi[1]}
                width={matchRes.roi[2]}
                height={matchRes.roi[3]}
                fill="none"
                stroke="#f59e0b"
                strokeWidth={1.2}
                strokeDasharray="4 2"
              />
              {matchRes.matches.map((m, idx) => (
                <g key={`m-${idx}`}>
                  {m.contour.map(([px, py], i) => (
                    <circle key={`mc-${idx}-${i}`} cx={px} cy={py} r={1.0} fill="#22c55e" />
                  ))}
                  <circle cx={m.x} cy={m.y} r={3} fill="#38bdf8" />
                  <text x={m.x + 6} y={m.y - 6} fontSize={9} fontWeight={700} fill="#38bdf8">
                    {(m.score * 100).toFixed(1)}% ({m.angle_deg.toFixed(1)}°)
                  </text>
                </g>
              ))}
            </g>
          )}
        </svg>
      </div>

      <div className="mt-2 flex w-full max-w-[768px] items-center justify-between text-xs text-slate-400">
        <span>
          {recipe === "caliper"
            ? "Click anywhere on the image to reposition the caliper"
            : `Pixel-center grid: ${width}×${height} px`}
        </span>
        <span className="font-mono">
          {cursor ? `(${cursor.x}, ${cursor.y}) I=${cursor.v}` : "Hover image for coordinates"}
        </span>
      </div>
    </div>
  );
};
