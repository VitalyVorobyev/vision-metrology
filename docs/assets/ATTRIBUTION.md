# Showcase Source Attribution

All source photographs committed under `docs/assets/sources/` carry permissive open
licences (CC0, MIT, or CC-BY). They are normalized in resolution for fast,
reproducible local generation by `cargo run --release --example gen_showcase --all-features`.

| Source file | Subject | Original title & source | Creator / Citation | Licence | Resolution |
|---|---|---|---|---|---|
| `bearing.png` | Deep groove ball bearing (`FAG 6304 RSR`) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:1990s_FAG_6304_RSR_single_row_deep_groove_ball_bearing_made_in_Germany_view_1.jpg) | R. Henrik Nilsson | CC-BY-4.0 | 960×948 |
| `pico2_pcb.png` | Raspberry Pi Pico 2 board (rotated 90° CCW) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Top_view_of_a_Raspberry_Pi_Pico_2_microcontroller_board.jpg) | Profpcde | CC0-1.0 | 960×720 |
| `arduino_uno.png` | Microcontroller PCB top view | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Noname_clone_of_Arduino_Uno_-_top.jpg) | Retired electrician | CC0-1.0 | 960×720 |
| `pcb_traces.png` | Circuit board copper traces & solder pads | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Labyrinthine_circuit_board_lines_-_Flickr_-_quapan.jpg) | quapan | CC-BY-2.0 | 960×699 |
| `dam_crack.png` | Concrete crack surface (`Medium/M (1)`) | [DamSegment](https://doi.org/10.17632/z5z6gtt5t4.1) | V. Gharehbaghi, C. R. Bennett, R. Lequesne, H. Zhao & J. Li | CC-BY-4.0 | 640×640 |
| `dam_crack_mask.png` | Crack mask of the same image, 1 bit per pixel | The same dataset, `Medium/Labels/Mask` | The same | CC-BY-4.0 | 640×640 |
| `checker_teach.png`, `checker_low.png`, `checker_high.png` | Coded checkerboard at three heights, crops of one camera | The [table set](../evidence/physical.md#table-set), not published elsewhere | The maintainer of this repository | MIT OR Apache-2.0, as the repository | 411×348, 471×375, 437×421 |
| `hpatches_objects_1.png` | Tabletop scene (`i_objects`, frame 1) | [HPatches](https://github.com/hpatches/hpatches-dataset) | V. Balntas, K. Lenc, A. Vedaldi & K. Mikolajczyk | MIT | 960×636 |

- `showcase-laser.png` adds a simulated laser stripe, with speckle and a gap, to a darkened
  crop of `bearing.png` (CC-BY-4.0).
- `showcase-dimensions.png`, `showcase-regions.png`, `showcase-surface.png` and `showcase-profiles.png` show drawn
  scenes, not photographs. The charts `chart-*.svg` are drawn from measurements of this library.
- `lab-inspect.png` is a screenshot of the lab with drawn plates.
- `birdseye-mosaic.png` is rendered directly from a two-camera calibration fixture via
  `examples/birdseye_mosaic.rs`.
