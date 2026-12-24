//! A drawn plate with a hole and a slot, for surface inspection.

use vision_metrology::Image;

/// A photograph of a part at `at`, turned by `angle`; `seed` picks the noise and the light.
pub fn photo(seed: u32, at: (f32, f32), angle: f32, defects: bool) -> Image<u8> {
    let noise = |x: usize, y: usize| {
        let i = u64::from(seed) << 40 | (y << 20) as u64 | x as u64;
        let h = (i ^ (i >> 17)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h ^ (h >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40) as f32 / 1.7e7 - 0.5
    };
    let (sin, cos) = angle.sin_cos();
    let within = |d: f32| (d + 0.5).clamp(0.0, 1.0);
    Image::from_fn(320, 260, |x, y| {
        let (dx, dy) = (x as f32 - at.0, y as f32 - at.1);
        let (u, v) = (cos * dx + sin * dy, cos * dy - sin * dx);
        let plate = within(90.0 - u.abs()) * within(60.0 - v.abs());
        let hole = within(18.0 - (u - 50.0).hypot(v - 20.0));
        let slot = within(30.0 - (u + 35.0).abs()) * within(5.0 - (v + 30.0).abs());
        let mut level = 40.0 + 130.0 * plate - 90.0 * (hole + slot) + (seed % 5) as f32;
        if defects {
            level -= 45.0 * within(20.0 - (u + 30.0).abs()) * within(1.0 - (v - 15.0).abs());
            level += 30.0 * within(6.0 - (u - 45.0).hypot(v + 30.0));
        }
        (level + 8.0 * noise(x, y)).round() as u8
    })
}
