# Run: python examples/python/contour_primitives_and_blobs.py
"""Subpixel edgels -> contour graph -> RDP & line/arc primitives + blob descriptors."""

import numpy as np
import vision_metrology as vm


def main() -> None:
    h, w = 220, 280
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Render an anti-aliased rounded slot (straight walls + semicircular ends) & a tilted bar.
    dx = np.maximum(np.abs(xx - 140.0) - 50.0, 0.0)
    dy = np.abs(yy - 95.0)
    d_slot = np.hypot(dx, dy) - 24.0
    img = np.clip(115.0 - 170.0 * d_slot, 30.0, 200.0).astype(np.uint8)

    edgels = vm.detect_edges(img, vm.Edge2DConfig(low_thresh=15.0, high_thresh=40.0))
    graph = vm.build_graph_from_edgels(w, h, edgels, connectivity=8, min_component_size=20)
    print(f"Graph: {graph.num_nodes} nodes, {graph.num_edges} edges, {graph.num_junctions} junctions")

    polylines = graph.polylines()
    assert len(polylines) == 1
    simplified_idx = vm.simplify_polyline_rdp(polylines[0], epsilon=0.6)
    (found,) = graph.segment_primitives()
    assert not found.unexplained
    prims = found.primitives

    lines = [p for p in prims if p.kind == "line"]
    arcs = [p for p in prims if p.kind == "arc"]
    print(f"RDP vertices: {len(simplified_idx)} | primitives: {len(lines)} line(s), {len(arcs)} arc(s)")
    assert len(lines) >= 2 and len(arcs) >= 2
    for a in arcs:
        assert a.circle is not None
        assert abs(a.circle.r - 24.0) < 0.35, f"expected slot end radius ~24, got {a.circle.r}"

    # Binary segmentation + geometric blob descriptors.
    t = vm.otsu_threshold(img)
    mask = vm.threshold_binary(img, t)
    labels, n_labels = vm.label_components(mask, connectivity=8)
    blobs = vm.blob_features(labels, n_labels, min_area=500)
    assert len(blobs) == 1
    b = blobs[0]
    print(
        f"Blob centroid=({b.cx:.2f}, {b.cy:.2f}), circ={b.circularity:.3f}, "
        f"solidity={b.solidity:.3f}, rect={b.rectangularity:.3f}, "
        f"box={b.min_area_rect.width:.1f}x{b.min_area_rect.height:.1f}"
    )
    assert abs(b.cx - 140.0) < 0.25 and abs(b.cy - 95.0) < 0.25
    assert b.solidity > 0.96
    print("All assertions passed.")


if __name__ == "__main__":
    main()
