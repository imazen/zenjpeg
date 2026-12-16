//! Row costs for the proposed pixel API. No JPEG entropy coding or IDCT.
use std::hint::black_box;
use zenbench::prelude::*;
use zenpixels::{ColorSpace, FloatClaims, PixelFormat, PixelView, SampleClaims, SampleLayout};
use zenpixels_convert::{
    Accelerators, ConvertPolicy, GamutPolicy, PixelScanExt, RowPlan, SampleBounds,
};

const WIDTH: usize = 2048;
type LinearRgb = [f32; 3];
type LinearRgba = [f32; 4];

fn bounded(rgb: LinearRgb) -> LinearRgb {
    rgb.map(|x| x.clamp(0., 1.))
}

// Single active rows only. Never process the caller's stride padding.
fn pack<const CLIP: bool, const CHECK: bool>(src: &[LinearRgb], dst: &mut [LinearRgba]) -> bool {
    assert_eq!(src.len(), dst.len());
    let mut valid = true;
    for (&rgb, out) in src.iter().zip(dst) {
        if CHECK {
            for x in rgb {
                valid &= x.is_finite();
            }
        }
        let [r, g, b] = if CLIP { bounded(rgb) } else { rgb };
        *out = [r, g, b, 1.];
    }
    valid
}

fn split(src: &[LinearRgb], tmp: &mut [LinearRgb], dst: &mut [LinearRgba]) {
    assert_eq!(src.len(), tmp.len());
    for (&rgb, out) in src.iter().zip(tmp.iter_mut()) {
        *out = bounded(rgb);
    }
    pack::<false, false>(tmp, dst);
}

fn check_routes() {
    let src = [
        [-0.125, 1.25, 0.5],
        [-0., f32::from_bits(1), 1.],
        [1f32.next_up(), 0., 0.75],
    ];
    let mut reference = [[0.; 4]; 3];
    split(&src, &mut [[0.; 3]; 3], &mut reference);
    assert_eq!(reference[0], [0., 1., 0.5, 1.]);
    assert_eq!(
        reference[1].map(f32::to_bits),
        [-0., f32::from_bits(1), 1., 1.].map(f32::to_bits)
    );
    assert_eq!(reference[2], [1., 0., 0.75, 1.]);
    let mut actual = [[0.; 4]; 3];
    for checked in [false, true] {
        if checked {
            assert!(pack::<true, true>(&src, &mut actual));
        } else {
            assert!(pack::<true, false>(&src, &mut actual));
        }
        assert_eq!(
            actual.map(|p| p.map(f32::to_bits)),
            reference.map(|p| p.map(f32::to_bits))
        );
    }
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(!pack::<true, true>(&[[0., invalid, 0.]], &mut actual[..1]));
    }
    // A gamut preference alone cannot establish a sample bound on an identity route.
    let plan = RowPlan::build(
        &zenpixels::formats::RGBF32_LINEAR,
        &zenpixels::formats::RGBF32_LINEAR,
        &ConvertPolicy::lossless().with_gamut(GamutPolicy::Clip),
        None,
    )
    .unwrap();
    assert!(plan.is_identity());
    let mut copy = [[0f32; 3]; 3];
    plan.convert_row(
        bytemuck::cast_slice(&src),
        bytemuck::cast_slice_mut(&mut copy),
        3,
    )
    .unwrap();
    assert_eq!(
        copy.map(|p| p.map(f32::to_bits)),
        src.map(|p| p.map(f32::to_bits))
    );
}

fn suite_all(suite: &mut Suite) {
    check_routes();
    let mut state = 12345u32;
    let mut row = [[0.; 3]; WIDTH + 1];
    for rgb in &mut row[..WIDTH] {
        *rgb = std::array::from_fn(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / 16777216.
        });
    }
    row[WIDTH] = [f32::NAN; 3];
    // zenbench stores static closures. Keep one fixture for the process lifetime.
    let row: &'static [LinearRgb] = Box::leak(Box::new(row));
    let fmt = PixelFormat::RGBF32_LINEAR;
    let unit = SampleClaims::from_float(FloatClaims::UNIT_INTERVAL);
    let view = PixelView::new(
        bytemuck::cast_slice(row),
        WIDTH as u32,
        1,
        size_of_val(row),
        &zenpixels::formats::RGBF32_LINEAR,
    )
    .unwrap()
    .with_assumed_claims(unit);
    assert!(view.verify_claims(unit).is_ok());
    let view: &'static _ = Box::leak(Box::new(view));
    suite.group("claims", |g| {
        g.bench("read", move |b| {
            b.iter(|| {
                black_box(black_box(view).attached_claims());
            })
        });
        g.bench("measure_float", move |b| {
            b.iter(|| {
                black_box(black_box(view).measure_float_claims());
            })
        });
        g.bench("verify_unit", move |b| {
            b.iter(|| black_box(view).verify_claims(unit).unwrap())
        });
        g.bench("check_format", move |b| {
            b.iter(|| black_box(view).check_samples(SampleBounds::Format).unwrap())
        });
        g.bench("check_nominal", move |b| {
            b.iter(|| black_box(view).check_nominal_samples().unwrap())
        });
    });
    let src = &row[..WIDTH];
    let mut dst = [[0.; 4]; WIDTH];
    let mut tmp = [[0.; 3]; WIDTH];
    suite.group("linear_pack", |g| {
        g.bench("expand", move |b| {
            b.iter(|| {
                black_box(pack::<false, false>(black_box(src), black_box(&mut dst)));
            })
        });
        g.bench("clip_fused", move |b| {
            b.iter(|| {
                black_box(pack::<true, false>(black_box(src), black_box(&mut dst)));
            })
        });
        g.bench("check_clip_fused", move |b| {
            b.iter(|| {
                black_box(pack::<true, true>(black_box(src), black_box(&mut dst)));
            })
        });
        g.bench("check_then_clip", move |b| {
            b.iter(|| {
                black_box(view).check_samples(SampleBounds::Format).unwrap();
                black_box(pack::<true, false>(black_box(src), black_box(&mut dst)));
            })
        });
        g.bench("clip_split", move |b| {
            b.iter(|| split(black_box(src), black_box(&mut tmp), black_box(&mut dst)))
        });
    });
    let encoded = PixelFormat::new(SampleLayout::RGBF32, ColorSpace::SRGB).unwrap();
    let policy = ConvertPolicy::lossless();
    let build = move || {
        RowPlan::build(
            black_box(&encoded),
            black_box(&fmt),
            black_box(&policy),
            None,
        )
        .unwrap()
    };
    let reference = build();
    let mut expected = [[0f32; 3]; WIDTH];
    reference
        .convert_row(
            bytemuck::cast_slice(src),
            bytemuck::cast_slice_mut(&mut expected),
            WIDTH as u32,
        )
        .unwrap();
    suite.group("srgb_to_linear", |g| {
        g.bench("plan", move |b| {
            b.iter(|| {
                black_box(build());
            })
        });
        let policy = ConvertPolicy::lossless();
        let encoded = PixelFormat::new(SampleLayout::RGBF32, ColorSpace::SRGB).unwrap();
        for (label, policy) in [
            ("default", policy.clone()),
            ("unit", policy.clone().with_source_claims(unit)),
            (
                "web_sdr",
                policy.clone().with_accelerators(Accelerators::WEB_SDR),
            ),
            (
                "web_unit",
                policy
                    .with_accelerators(Accelerators::WEB_SDR)
                    .with_source_claims(unit),
            ),
        ] {
            let plan =
                RowPlan::build(&encoded, &PixelFormat::RGBF32_LINEAR, &policy, None).unwrap();
            plan.convert_row(
                bytemuck::cast_slice(src),
                bytemuck::cast_slice_mut(&mut tmp),
                WIDTH as u32,
            )
            .unwrap();
            let differing = tmp
                .iter()
                .flatten()
                .zip(expected.iter().flatten())
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            println!("{label} differs from default in {differing} samples");
            g.bench(label, move |b| {
                b.iter(|| {
                    plan.convert_row_at(
                        0,
                        black_box(bytemuck::cast_slice(src)),
                        black_box(bytemuck::cast_slice_mut(&mut tmp)),
                        WIDTH as u32,
                    )
                    .unwrap()
                })
            });
        }
    });
}
zenbench::main!(suite_all);
