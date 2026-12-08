//! Bounded, restart-delimited native waves over newly arrived scan bytes.
use super::{
    IdctMethod, Strictness,
    fused_parallel::{NativeWaveScratch, WaveParallelState, build_huffman_tables_from_scan_data},
    parser::ParsedScanData,
    rst_scan::RstMarkerPos,
};
use crate::{
    color::planes::{Layout8, PlaneMatrix, RowKernel},
    error::{Error, Result},
};

pub(crate) struct IncrementalNativeWave {
    state: WaveParallelState,
    y: Vec<i16>,
    cb: Vec<i16>,
    cr: Vec<i16>,
    workers: Vec<std::sync::Mutex<NativeWaveScratch>>,
}
impl IncrementalNativeWave {
    pub fn new(
        scan: &ParsedScanData<'_>,
        threads: usize,
        idct: IdctMethod,
        strictness: Strictness,
    ) -> Result<Option<Self>> {
        let cols = (scan.width as usize).div_ceil(scan.h_samp[0] as usize * 8);
        let ri = scan.restart_interval as usize;
        if threads < 2 || ri == 0 || ri % cols != 0 || ri / cols > 8 {
            return Ok(None);
        }
        let comps: Vec<_> = (0..scan.num_components as usize)
            .map(|i| {
                let (dc, ac) = scan.table_mapping[i];
                (i, dc as u8, ac as u8)
            })
            .collect();
        let (dc, ac) = build_huffman_tables_from_scan_data(scan, &comps);
        let count = cols * (scan.height as usize).div_ceil(scan.v_samp[0] as usize * 8);
        let count = count.div_ceil(ri);
        let kernel = RowKernel::new(
            if scan.num_components == 1 {
                PlaneMatrix::Gray
            } else {
                PlaneMatrix::YCbCr {
                    turbo: idct == IdctMethod::Libjpeg,
                }
            },
            Layout8::Rgb,
        );
        let mut state = WaveParallelState::new(
            scan,
            zeroed(count)?,
            zeroed(count)?,
            comps,
            dc,
            ac,
            strictness,
            idct,
            kernel,
            threads,
        )?;
        state.scan_data_start = 0;
        #[cfg(test)]
        let planned_charge = Self::working_memory_bytes(scan, threads);
        let ys = cols * scan.h_samp[0] as usize * 8 * scan.v_samp[0] as usize * 8;
        let cs = if scan.num_components < 3 {
            0
        } else {
            cols * scan.h_samp[1] as usize * 8 * scan.v_samp[1] as usize * 8
        };
        let mut workers = Vec::new();
        workers.try_reserve_exact(threads).map_err(|_| {
            Error::allocation_failed(
                threads * core::mem::size_of::<NativeWaveScratch>(),
                "native workers",
            )
        })?;
        for _ in 0..threads {
            workers.push(std::sync::Mutex::new(NativeWaveScratch {
                y: zeroed(ys)?,
                cb: zeroed(cs)?,
                cr: zeroed(cs)?,
            }));
        }
        let y = zeroed(threads * state.pixel_rows_per_seg * state.width)?;
        let c_len = if scan.num_components < 3 {
            0
        } else {
            threads * state.chroma_rows_per_seg() * state.chroma_width()
        };
        let out = Self {
            state,
            y,
            cb: zeroed(c_len)?,
            cr: zeroed(c_len)?,
            workers,
        };
        #[cfg(test)]
        assert!(
            out.allocated_working_bytes() <= planned_charge,
            "wave allocation exceeded pre-admitted geometry model"
        );
        Ok(Some(out))
    }
    /// Upper bound for owned wave pixels, worker strips and geometry tables.
    /// Huffman ownership is charged by the incremental reader's common plan.
    pub fn working_memory_bytes(scan: &ParsedScanData<'_>, threads: usize) -> u64 {
        let cols = (scan.width as u64).div_ceil(scan.h_samp[0] as u64 * 8);
        let ri = scan.restart_interval as u64;
        if threads < 2 || ri == 0 || ri % cols != 0 || ri / cols > 8 {
            return 0;
        }
        let mcu_rows = (scan.height as u64).div_ceil(scan.v_samp[0] as u64 * 8);
        let segments = (cols * mcu_rows).div_ceil(ri);
        let samples: u64 = (0..scan.num_components as usize)
            .map(|i| cols * scan.h_samp[i] as u64 * scan.v_samp[i] as u64 * 64)
            .sum();
        samples * 2 * threads as u64 * (ri / cols + 1)
            + segments * 2 * core::mem::size_of::<usize>() as u64
            + threads as u64 * core::mem::size_of::<std::sync::Mutex<NativeWaveScratch>>() as u64
            + 4 * (128 + 6 * core::mem::size_of::<usize>() as u64)
    }
    #[cfg(test)]
    fn allocated_working_bytes(&self) -> u64 {
        let mut bytes = (self.y.capacity() + self.cb.capacity() + self.cr.capacity()) * 2;
        bytes += (self.state.seg_starts.capacity() + self.state.seg_ends.capacity())
            * core::mem::size_of::<usize>();
        bytes += self.state.quant_tables.capacity() * 128;
        bytes += self.state.scan_comps.capacity() * core::mem::size_of::<(usize, u8, u8)>();
        bytes += (self.state.comp_h_samps.capacity()
            + self.state.comp_v_samps.capacity()
            + self.state.actual_blocks_h.capacity()
            + self.state.actual_blocks_v.capacity())
            * core::mem::size_of::<usize>();
        bytes +=
            self.workers.capacity() * core::mem::size_of::<std::sync::Mutex<NativeWaveScratch>>();
        for w in &self.workers {
            let w = w.lock().unwrap();
            bytes += (w.y.capacity() + w.cb.capacity() + w.cr.capacity()) * 2;
        }
        bytes as u64
    }
    pub fn interval(&self) -> usize {
        self.state.ri
    }
    pub fn cols(&self) -> usize {
        self.state.mcu_cols
    }
    pub fn rows_per_segment(&self) -> usize {
        self.state.pixel_rows_per_seg
    }
    pub fn ready(
        &self,
        scan: &[u8],
        markers: &[RstMarkerPos],
        pos: usize,
        first_y: usize,
    ) -> Result<usize> {
        if first_y == self.state.height && !markers.iter().any(|m| m.offset > pos) {
            return Ok(0);
        }
        if first_y >= self.state.height || first_y % self.rows_per_segment() != 0 {
            return Err(Error::invalid_jpeg_data(
                "restart wave outside declared image",
            ));
        }
        let first = first_y / self.rows_per_segment();
        // An opening marker can have FF fill bytes: its recorded offset is
        // the final FF, while the serial cursor can point at the first FF.
        let opening = if first > 0 {
            let mut at = pos;
            if scan.get(at) != Some(&255) {
                return Ok(0); // serial restart handling owns incomplete boundaries
            }
            while scan.get(at + 1) == Some(&255) {
                at += 1;
            }
            if !scan.get(at + 1).is_some_and(|b| (208..=215).contains(b)) {
                return Ok(0);
            }
            at
        } else {
            pos
        };
        let ready = markers.iter().filter(|m| m.offset > opening).count();
        // Every parallel segment needs a closing RST; the last image segment
        // ends at EOI and remains serial. Extra boundaries are never table slots.
        if ready > self.state.num_segments.saturating_sub(first + 1) {
            return Err(Error::invalid_jpeg_data("surplus restart boundaries"));
        }
        Ok(ready)
    }
    fn validate_number(&self, observed: u8, expected: usize) -> Result<()> {
        if observed != (expected & 7) as u8 && !self.state.permissive_rst {
            return Err(Error::invalid_jpeg_data("restart marker sequence mismatch"));
        }
        Ok(())
    }
    pub fn decode(
        &mut self,
        scan: &[u8],
        markers: &[RstMarkerPos],
        pos: usize,
        first_y: usize,
        threads: usize,
        dst: &mut zenpixels::PlanarViewMut<'_>,
        stop: &dyn enough::Stop,
    ) -> Result<(usize, usize)> {
        let ready = self.ready(scan, markers, pos, first_y)?;
        if threads == 0 || threads > ready || threads > self.state.wave_size {
            return Err(Error::invalid_jpeg_data(
                "invalid restart wave segment count",
            ));
        }
        let first = first_y / self.state.pixel_rows_per_seg;
        let end = first
            .checked_add(threads)
            .filter(|&end| end <= self.state.num_segments)
            .ok_or_else(|| Error::invalid_jpeg_data("restart wave table range"))?;
        if end * self.rows_per_segment() > self.state.height {
            return Err(Error::invalid_jpeg_data(
                "restart wave exceeds declared height",
            ));
        }
        let mut start = pos;
        let mut opening = pos;
        if first > 0 {
            if scan.get(start) != Some(&255) {
                return Err(Error::invalid_jpeg_data("missing opening restart marker"));
            }
            while scan.get(start + 1) == Some(&255) {
                start += 1;
            }
            let code = scan
                .get(start + 1)
                .copied()
                .filter(|b| (208..=215).contains(b))
                .ok_or_else(|| Error::invalid_jpeg_data("missing opening restart marker"))?;
            self.validate_number(code - 208, first - 1)?;
            opening = start;
            start += 2;
        }
        // Validate the entire wave before changing segment tables or pixels.
        for (i, m) in markers
            .iter()
            .filter(|m| m.offset > opening)
            .take(threads)
            .enumerate()
        {
            if m.offset < start
                || scan.get(m.offset) != Some(&255)
                || scan.get(m.offset + 1) != Some(&(208 + m.rst_num))
            {
                return Err(Error::invalid_jpeg_data("invalid restart boundary offset"));
            }
            self.validate_number(m.rst_num, first + i)?;
            start = m.offset + 2;
        }
        start = if first > 0 {
            // opening marker may contain fill bytes
            let mut at = pos;
            while scan.get(at + 1) == Some(&255) {
                at += 1;
            }
            at + 2
        } else {
            pos
        };
        let mut last_offset = pos;
        for (i, m) in markers
            .iter()
            .filter(|m| m.offset > opening)
            .take(threads)
            .enumerate()
        {
            self.state.seg_starts[first + i] = start;
            self.state.seg_ends[first + i] = m.offset;
            start = m.offset + 2;
            last_offset = m.offset;
        }
        // Construction sized these buffers for wave_size and admission bounded
        // threads by it. The kernel fills the active prefixes and skips gray chroma.
        let (rows, crows) = self.state.decode_wave_planar_impl(
            scan,
            first,
            first + threads,
            &mut self.y,
            &mut self.cb,
            &mut self.cr,
            (Some(&self.workers), stop),
        )?;
        for role in [
            zenpixels::PlaneRole::Y,
            zenpixels::PlaneRole::Cb,
            zenpixels::PlaneRole::Cr,
        ] {
            let Some(p) = dst
                .planes_mut()
                .iter_mut()
                .find(|p| p.format().role() == role)
            else {
                continue;
            };
            let (src, stride, n) = match role {
                zenpixels::PlaneRole::Y => (&self.y, self.state.width, rows),
                zenpixels::PlaneRole::Cb => (&self.cb, self.state.chroma_width(), crows),
                _ => (&self.cr, self.state.chroma_width(), crows),
            };
            for y in 0..n {
                let row = p.row_mut(y as u32);
                let width = row.len();
                for (to, &from) in row.iter_mut().zip(&src[y * stride..y * stride + width]) {
                    *to = from.clamp(0, 255) as u8;
                }
            }
        }
        // Leave the closing RST in the prefix: a serial continuation consumes
        // it through the existing DC-reset/restart validation path.
        Ok((last_offset - pos, rows))
    }
}

fn zeroed<T: Default + Clone>(len: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        Error::allocation_failed(
            len.saturating_mul(core::mem::size_of::<T>()),
            "native wave storage",
        )
    })?;
    v.resize(len, T::default());
    Ok(v)
}

#[cfg(test)]
mod audit_tests {
    use super::*;
    use crate::decode::parser::JpegParser;
    use crate::decode::rst_scan::scan_rst_markers;
    use crate::encoder::{ChromaSubsampling, EncoderConfig, HuffmanStrategy, PixelLayout};
    pub(super) fn source(height: u32) -> Vec<u8> {
        let rgb: Vec<_> = (0..16 * height * 3)
            .map(|i| ((i * 73 + i / 11 * 19) % 256) as u8)
            .collect();
        EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .restart_mcu_rows_exact(1)
            .encode_bytes(&rgb, 16, height, PixelLayout::Rgb8Srgb)
            .unwrap()
    }
    pub(super) fn wave(
        bytes: &[u8],
        threads: usize,
        strict: Strictness,
    ) -> (IncrementalNativeWave, usize) {
        let mut p = JpegParser::new(bytes, u64::MAX, None).unwrap();
        p.read_header().unwrap();
        let scan = p.into_scan_data(false).unwrap();
        let start = scan.scan_data_start;
        (
            IncrementalNativeWave::new(&scan, threads, IdctMethod::Libjpeg, strict)
                .unwrap()
                .unwrap(),
            start,
        )
    }
    pub(super) fn output() -> zenpixels::PlanarBuf {
        use zenpixels::{PlaneFormat, PlaneRole, SampleType};
        zenpixels::PlanarBuf::new_zeroed(
            16,
            48,
            &[
                PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2),
                PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2),
            ],
            zenpixels::RowAlign::Tight,
        )
        .unwrap()
    }
    #[test]
    fn audit_surplus_wave_after_completed_wave_refuses_before_indexing() {
        let input = source(64);
        for threads in [2, 3, 6] {
            let (mut w, start) = wave(&input, threads, Strictness::Balanced);
            let mut scan = input[start..].to_vec();
            let markers = scan_rst_markers(&scan, 0).markers;
            let mut dst = output();
            let (pos, rows) = w
                .decode(
                    &scan,
                    &markers[..2],
                    0,
                    0,
                    2,
                    &mut dst.as_view_mut(),
                    &enough::Unstoppable,
                )
                .unwrap();
            assert_eq!(rows, 32);
            scan.splice(scan.len() - 2..scan.len() - 2, [255, 211, 255, 212]);
            let markers = scan_rst_markers(&scan, 0).markers;
            assert!(w.ready(&scan, &markers, pos, rows).is_err());
            assert!(
                w.decode(
                    &scan,
                    &markers,
                    pos,
                    rows,
                    3,
                    &mut dst.as_view_mut(),
                    &enough::Unstoppable
                )
                .is_err()
            );
        }
    }
    #[test]
    fn audit_restart_sequence_policy_covers_interior_closing_opening_and_wrap() {
        let input = source(208);
        for strict in [
            Strictness::Strict,
            Strictness::Balanced,
            Strictness::Lenient,
            Strictness::Permissive,
        ] {
            for (first, bad_index) in [(0, 0), (0, 1), (8, 7), (8, 8), (8, 9)] {
                let (mut w, start) = wave(&input, 3, strict);
                let mut scan = input[start..].to_vec();
                let marks = scan_rst_markers(&scan, 0).markers;
                scan[marks[bad_index].offset + 1] = 208 + ((marks[bad_index].rst_num + 3) & 7);
                let markers = scan_rst_markers(&scan, 0).markers;
                let pos = if first == 0 {
                    0
                } else {
                    markers[first - 1].offset
                };
                let mut dst = output();
                let result = w.decode(
                    &scan,
                    &markers,
                    pos,
                    first * 16,
                    2,
                    &mut dst.as_view_mut(),
                    &enough::Unstoppable,
                );
                assert_eq!(
                    result.is_ok(),
                    strict != Strictness::Strict,
                    "{strict:?} first={first}, bad={bad_index}"
                );
            }
            let (mut w, start) = wave(&input, 3, strict);
            let scan = &input[start..];
            let markers = scan_rst_markers(scan, 0).markers;
            let mut dst = output();
            assert!(
                w.decode(
                    scan,
                    &markers,
                    markers[7].offset,
                    128,
                    2,
                    &mut dst.as_view_mut(),
                    &enough::Unstoppable
                )
                .is_ok(),
                "modulo-eight wrap {strict:?}"
            );
        }
    }
}

#[cfg(test)]
mod restart_coverage_tests {
    use super::audit_tests::{output, source, wave};
    use super::*;
    use crate::decode::parser::JpegParser;
    use crate::decode::rst_scan::scan_rst_markers;
    use crate::encoder::{ChromaSubsampling, EncoderConfig, HuffmanStrategy, PixelLayout};
    use crate::error::ErrorKind;

    fn checked_source(height: u32) -> Vec<u8> {
        let bytes = source(height);
        independent_read(&bytes, 16, height);
        bytes
    }
    fn independent_read(bytes: &[u8], width: u32, height: u32) -> Vec<u8> {
        let mut oracle = jpeg_decoder::Decoder::new(std::io::Cursor::new(bytes));
        let pixels = oracle
            .decode()
            .expect("independent jpeg-decoder must accept the fixture");
        let info = oracle.info().unwrap();
        assert_eq!(
            (u32::from(info.width), u32::from(info.height)),
            (width, height)
        );
        pixels
    }
    fn snapshot(dst: &zenpixels::PlanarBuf) -> Vec<Vec<u8>> {
        dst.as_view()
            .planes()
            .iter()
            .map(|p| p.as_strided().expect("contiguous plane").0.to_vec())
            .collect()
    }
    fn invalid(error: Error, reason: &'static str) {
        assert!(
            matches!(error.kind(), ErrorKind::InvalidJpegData { reason: actual } if *actual == reason),
            "{error}"
        );
    }

    #[test]
    fn ineligible_restart_geometry_falls_back_before_wave_allocation() {
        for (width, height, rows, threads) in [(16, 64, 1, 1), (16, 64, 0, 2), (16, 160, 9, 2)] {
            let bytes = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
                .progressive(false)
                .huffman(HuffmanStrategy::Fixed)
                .restart_mcu_rows_exact(rows)
                .encode_bytes(
                    &vec![128; (width * height * 3) as usize],
                    width,
                    height,
                    PixelLayout::Rgb8Srgb,
                )
                .unwrap();
            independent_read(&bytes, width, height);
            let mut parser = JpegParser::new(&bytes, u64::MAX, None).unwrap();
            parser.read_header().unwrap();
            let scan = parser.into_scan_data(false).unwrap();
            assert!(
                IncrementalNativeWave::new(&scan, threads, IdctMethod::Libjpeg, Strictness::Strict)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(
                IncrementalNativeWave::working_memory_bytes(&scan, threads),
                0
            );
        }
        // A real, parsed DRI declaration can be non-row-aligned. Entropy is not
        // decoded here: this deliberately altered header must select serial handling.
        let mut bytes = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .restart_mcu_rows_exact(1)
            .encode_bytes(&vec![128; 32 * 64 * 3], 32, 64, PixelLayout::Rgb8Srgb)
            .unwrap();
        independent_read(&bytes, 32, 64);
        let dri = bytes
            .windows(4)
            .position(|w| w == [255, 221, 0, 4])
            .unwrap();
        bytes[dri + 4..dri + 6].copy_from_slice(&3u16.to_be_bytes());
        let mut parser = JpegParser::new(&bytes, u64::MAX, None).unwrap();
        parser.read_header().unwrap();
        let scan = parser.into_scan_data(false).unwrap();
        assert_eq!(scan.restart_interval, 3);
        assert!(
            IncrementalNativeWave::new(&scan, 2, IdctMethod::Libjpeg, Strictness::Strict)
                .unwrap()
                .is_none()
        );
        assert_eq!(IncrementalNativeWave::working_memory_bytes(&scan, 2), 0);
    }

    #[test]
    fn completed_misaligned_and_partial_opening_windows_keep_their_distinct_results() {
        let input = checked_source(64);
        let (w, start) = wave(&input, 2, Strictness::Strict);
        let scan = &input[start..];
        let markers = scan_rst_markers(scan, 0).markers;
        assert_eq!(w.ready(scan, &markers, scan.len(), 64).unwrap(), 0);
        invalid(
            w.ready(scan, &markers, 0, 64).unwrap_err(),
            "restart wave outside declared image",
        );
        assert_eq!(w.interval(), 1);
        assert_eq!(w.cols(), 1);
        assert_eq!(w.ready(&[], &[], 0, 64).unwrap(), 0);
        invalid(
            w.ready(&[], &[], 0, 65).unwrap_err(),
            "restart wave outside declared image",
        );
        invalid(
            w.ready(&[], &[], 0, 1).unwrap_err(),
            "restart wave outside declared image",
        );
        for bytes in [
            &[][..],
            &[1],
            &[255],
            &[255, 255],
            &[255, 0],
            &[255, 255, 0],
        ] {
            assert_eq!(w.ready(bytes, &[], 0, 16).unwrap(), 0, "{bytes:?}");
        }
    }

    #[test]
    fn zero_unready_and_oversized_worker_counts_refuse_without_writes() {
        let input = checked_source(64);
        for (available, threads) in [(3, 0), (1, 2), (3, 3)] {
            let (mut w, start) = wave(&input, 2, Strictness::Strict);
            let scan = &input[start..];
            let markers = scan_rst_markers(scan, 0).markers;
            let mut dst = output();
            let before = snapshot(&dst);
            let starts = w.state.seg_starts.clone();
            let ends = w.state.seg_ends.clone();
            let error = w
                .decode(
                    scan,
                    &markers[..available],
                    0,
                    0,
                    threads,
                    &mut dst.as_view_mut(),
                    &enough::Unstoppable,
                )
                .unwrap_err();
            invalid(error, "invalid restart wave segment count");
            assert_eq!(snapshot(&dst), before);
            assert_eq!(w.state.seg_starts, starts);
            assert_eq!(w.state.seg_ends, ends);
        }
    }

    #[test]
    fn stale_boundaries_and_corrupt_chunk_bytes_refuse_before_tables_or_pixels() {
        let input = checked_source(64);
        let (_, start) = wave(&input, 2, Strictness::Balanced);
        let original = &input[start..];
        let markers = scan_rst_markers(original, 0).markers;
        // Keep genuine marker records, then offer a truncated/replaced chunk or
        // reordered boundary slice at this private seam. No internal state is forged.
        for case in 0..4 {
            let (mut w, _) = wave(&input, 2, Strictness::Balanced);
            let mut scan = original.to_vec();
            let mut selected = markers[..2].to_vec();
            match case {
                0 => scan.truncate(markers[0].offset),
                1 => scan[markers[0].offset] = 0,
                2 => scan[markers[0].offset + 1] = 217,
                _ => selected.reverse(),
            }
            let mut dst = output();
            let before = snapshot(&dst);
            let starts = w.state.seg_starts.clone();
            let ends = w.state.seg_ends.clone();
            let error = w
                .decode(
                    &scan,
                    &selected,
                    0,
                    0,
                    2,
                    &mut dst.as_view_mut(),
                    &enough::Unstoppable,
                )
                .unwrap_err();
            invalid(error, "invalid restart boundary offset");
            assert_eq!(snapshot(&dst), before, "case={case}");
            assert_eq!(w.state.seg_starts, starts);
            assert_eq!(w.state.seg_ends, ends);
        }
    }

    #[test]
    fn opening_fill_bytes_preserve_independent_pixels_and_native_wave_boundaries() {
        let input = checked_source(64);
        let (mut baseline, start) = wave(&input, 2, Strictness::Strict);
        let scan = &input[start..];
        let markers = scan_rst_markers(scan, 0).markers;
        let mut expected = output();
        let (_, rows) = baseline
            .decode(
                scan,
                &markers,
                markers[0].offset,
                16,
                2,
                &mut expected.as_view_mut(),
                &enough::Unstoppable,
            )
            .unwrap();
        assert_eq!(rows, 32);

        // JPEG permits FF fill before the opening RST. The scanner retains the
        // final FF, while serial continuation still points at the first FF.
        let mut filled = input.clone();
        filled.insert(start + markers[0].offset, 255);
        assert_eq!(
            independent_read(&filled, 16, 64),
            independent_read(&input, 16, 64),
        );
        let (mut w, start) = wave(&filled, 2, Strictness::Strict);
        let scan = &filled[start..];
        let markers = scan_rst_markers(scan, 0).markers;
        let pos = markers[0].offset - 1;
        assert_eq!(&scan[pos..pos + 3], &[255, 255, 208]);
        assert_eq!(w.ready(scan, &markers, pos, 16).unwrap(), 2);
        let mut actual = output();
        let result = w
            .decode(
                scan,
                &markers,
                pos,
                16,
                2,
                &mut actual.as_view_mut(),
                &enough::Unstoppable,
            )
            .unwrap();
        assert_eq!(result, (markers[2].offset - pos, 32));
        assert_eq!(snapshot(&actual), snapshot(&expected));
    }

    #[test]
    fn corrupt_restart_number_refuses_before_segment_tables_and_pixels() {
        let input = checked_source(64);
        let (mut w, start) = wave(&input, 2, Strictness::Strict);
        let mut scan = input[start..].to_vec();
        let original = scan_rst_markers(&scan, 0).markers;
        scan[original[0].offset + 1] = 211;
        let markers = scan_rst_markers(&scan, 0).markers;
        assert_eq!(markers[0].rst_num, 3);
        let mut dst = output();
        let before = snapshot(&dst);
        let starts = w.state.seg_starts.clone();
        let ends = w.state.seg_ends.clone();
        let error = w
            .decode(
                &scan,
                &markers,
                0,
                0,
                2,
                &mut dst.as_view_mut(),
                &enough::Unstoppable,
            )
            .unwrap_err();
        invalid(error, "restart marker sequence mismatch");
        assert_eq!(snapshot(&dst), before);
        assert_eq!(w.state.seg_starts, starts);
        assert_eq!(w.state.seg_ends, ends);
    }

    #[test]
    fn gray_native_wave_matches_independent_constant_samples_without_chroma_planes() {
        let bytes = EncoderConfig::grayscale(90.0)
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .restart_mcu_rows_exact(1)
            .encode_bytes(&vec![128; 16 * 64], 16, 64, PixelLayout::Gray8Srgb)
            .unwrap();
        let oracle = independent_read(&bytes, 16, 64);
        assert_eq!(oracle, vec![128; 16 * 64]);
        let mut parser = JpegParser::new(&bytes, u64::MAX, None).unwrap();
        parser.read_header().unwrap();
        let parsed = parser.into_scan_data(true).unwrap();
        let start = parsed.scan_data_start;
        let mut w = IncrementalNativeWave::new(&parsed, 2, IdctMethod::Libjpeg, Strictness::Strict)
            .unwrap()
            .unwrap();
        let scan = &bytes[start..];
        let markers = scan_rst_markers(scan, 0).markers;
        let mut dst = zenpixels::PlanarBuf::new_zeroed(
            16,
            16,
            &[zenpixels::PlaneFormat::new(
                zenpixels::PlaneRole::Y,
                zenpixels::SampleType::U8,
            )],
            zenpixels::RowAlign::Tight,
        )
        .unwrap();
        let (consumed, rows) = w
            .decode(
                scan,
                &markers[..2],
                0,
                0,
                2,
                &mut dst.as_view_mut(),
                &enough::Unstoppable,
            )
            .unwrap();
        assert_eq!((consumed, rows), (markers[1].offset, 16));
        assert_eq!(dst.planes().len(), 1);
        let plane = dst.plane_by_role(zenpixels::PlaneRole::Y).unwrap();
        let actual: Vec<u8> = (0..16).flat_map(|y| plane.row(y).iter().copied()).collect();
        assert_eq!(actual, oracle[..16 * 16]);
    }

    #[test]
    fn parsed_header_without_quantization_tables_propagates_constructor_error() {
        let mut bytes = checked_source(64);
        // Walk the encoder's actual header and remove DQT segments. Parsing the
        // resulting malformed header, rather than editing ParsedScanData, reaches
        // the constructor's missing-table defense through its real input seam.
        let mut at = 2;
        let mut removed = 0;
        while bytes[at + 1] != 218 {
            assert_eq!(bytes[at], 255);
            let len = u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]) as usize;
            if bytes[at + 1] == 219 {
                bytes.drain(at..at + 2 + len);
                removed += 1;
            } else {
                at += 2 + len;
            }
        }
        assert!(removed > 0);
        assert!(
            jpeg_decoder::Decoder::new(std::io::Cursor::new(&bytes))
                .decode()
                .is_err()
        );
        let mut parser = JpegParser::new(&bytes, u64::MAX, None).unwrap();
        parser.read_header().unwrap();
        let parsed = parser.into_scan_data(false).unwrap();
        let result =
            IncrementalNativeWave::new(&parsed, 2, IdctMethod::Libjpeg, Strictness::Strict);
        let Err(error) = result else {
            panic!("missing DQT must refuse native wave construction")
        };
        assert!(matches!(
            error.kind(),
            ErrorKind::InternalError {
                reason: "missing quantization table"
            }
        ));
    }

    #[test]
    fn capacity_overflow_is_reported_without_large_allocation() {
        let error = zeroed::<u64>(usize::MAX).unwrap_err();
        assert!(
            matches!(error.kind(), ErrorKind::AllocationFailed { bytes, context: "native wave storage" } if *bytes == usize::MAX)
        );
    }
}
