//! Strategy implementations. Each module exposes a single `run_*`
//! function returning [`StrategyOutcome`].
//!
//! Every strategy is allowed to fail and the router will then route to
//! `Lossless` per the no-size-regression contract. Strategies that
//! return outputs ≥ source size also trigger that fallback at the API
//! layer (see [`crate::recompress::api::recompress`]).

pub mod deblock;
pub mod lossless;
pub mod preserve;
pub mod preserve_emit;
pub mod tuned;

/// Outcome shared by all recompression strategies.
///
/// `measured_zensim_a` is set by every strategy but only read by
/// `__recompress-expert` consumers of the `run_*` entry points; the in-crate
/// closed loop measures through `refine` instead (#143).
#[cfg_attr(not(feature = "__recompress-expert"), allow(dead_code))]
#[derive(Debug)]
pub struct StrategyOutcome {
    /// New JPEG bytes.
    pub bytes: Vec<u8>,
    /// Optional measured zensim-A vs source — populated only when the
    /// strategy ran an IQA pass.
    pub measured_zensim_a: Option<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout};
    use crate::recompress::{
        api::RecompressOptions, calibration::CellCi, router::StrategyParams, source::analyze_source,
    };

    #[test]
    fn pixel_strategies_decode_and_reencode_color() {
        let pixels = (0..32 * 24 * 3)
            .map(|n| (n * 31 + n / 13) as u8)
            .collect::<Vec<_>>();
        let jpeg = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .encode_bytes(&pixels, 32, 24, PixelLayout::Rgb8Srgb)
            .unwrap();
        let analysis = analyze_source(&jpeg).unwrap();
        let params = StrategyParams {
            target_ijg_q: 80,
            target_ba_distance: 1.5,
            ci: CellCi::Moderate,
            target_zensim_a: 80.,
            projected_zensim_a: 80.,
            dial_zensim_a: 80.,
        };
        let opts = RecompressOptions::new(80.);
        for run in [tuned::run_tuned, deblock::run_deblock] {
            let output = run(&jpeg, &analysis, &params, &opts).unwrap();
            let decoded = crate::decoder::DecodeConfig::new()
                .strict()
                .decode(&output.bytes, enough::Unstoppable)
                .unwrap();
            assert_eq!((decoded.width(), decoded.height()), (32, 24));
            assert_eq!(decoded.pixels_u8().unwrap().len(), 32 * 24 * 3);
        }
    }
}
