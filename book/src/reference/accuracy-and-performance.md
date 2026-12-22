# Accuracy Envelopes & Performance Budgets

Use the [visual performance report](https://vitalyvorobyev.github.io/vision-metrology/performance/)
for example outputs, image sizes and timings. The
[measurement tables](https://github.com/VitalyVorobyev/vision-metrology/blob/main/docs/performance.md)
give the test conditions, accuracy limits and real-image results for each operation.

## Reading an accuracy result

**Bias** measures systematic displacement from known geometry. **Spread**
measures variation across repeated trials. Synthetic tests sweep positions,
noise and other parameters. Each envelope bounds the tested cases.

On a photograph, check feature identity and coverage first. A circle fitted to
the wrong rim can still have a small RMS residual. For repeated parts, count
missed and duplicate detections alongside the position error of correct matches.
For a tracker, include wrong locks and rejected stations.

## Estimating frame time

Measure the entire inspection on representative frames using an optimized
build. Include conversion, data transfer and any output that runs per frame.
Measure initial model creation separately from repeated search.

- Reuse detector and filter workspaces. Check allocations under the actual workload.
- In Python, supply C-contiguous arrays in a supported dtype. Each call copies the image once
  (twice for another memory layout); count that in the frame time.
- Restrict position and rotation only when the expected motion is bounded.
  Test recovery after the part leaves that range.
- Include cluttered and empty frames. More candidate poses or fragmented
  contours can make a smaller image slower than a larger one.
