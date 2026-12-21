//! SIMD-accelerated restart marker scanner.
//!
//! Scans raw JPEG entropy-coded data for RST markers (0xFF 0xD0-0xD7) using
//! AVX2 vectorized 0xFF detection, then validates marker bytes at each hit.
//!
//! This enables parallel decode by finding all restart boundaries upfront
//! without sequential entropy decoding.

/// A restart marker location in the entropy-coded data.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub(crate) struct RstMarkerPos {
    /// Byte offset of the 0xFF byte within the scan data slice.
    pub offset: usize,
    /// RST marker number (0-7), extracted from the second byte (0xD0-0xD7).
    pub rst_num: u8,
}

/// How many markers break the RST0..RST7 cycle: the n-th marker of a scan
/// must be RST(n mod 8). The sequential decoder refuses the first such marker
/// under `Strictness::Strict` and accepts it with a `RestartMarkerResync`
/// warning otherwise; paths that split the scan at markers must agree.
#[cfg(feature = "parallel")]
pub(crate) fn misnumbered(markers: &[RstMarkerPos]) -> u32 {
    let wrong = markers
        .iter()
        .enumerate()
        .filter(|(i, m)| usize::from(m.rst_num) != i & 7)
        .count();
    u32::try_from(wrong).unwrap_or(u32::MAX)
}

/// Result of scanning entropy-coded data for RST markers.
pub(crate) struct RstScanResult {
    /// All RST marker positions found, in order.
    pub markers: Vec<RstMarkerPos>,
    /// Byte offset where entropy-coded data ends (position of first non-RST
    /// marker like EOI, or end of data if no terminating marker found).
    pub entropy_end: usize,
}

/// Build just the two pre-admitted offset tables. Surplus, incomplete,
/// or disallowed restart sequences are left to the strip decoder.
#[cfg(feature = "parallel")]
pub(super) fn wave_segments(
    data: &[u8],
    count: usize,
    recover: bool,
) -> crate::error::Result<Option<(Vec<usize>, Vec<usize>)>> {
    use crate::foundation::alloc::try_alloc_vec;
    let mut starts = try_alloc_vec(count, "wave starts")?;
    let mut ends = try_alloc_vec(count, "wave ends")?;
    let mut segment = 0;
    for at in memchr::memchr_iter(255, data) {
        match data.get(at + 1).copied() {
            Some(0 | 255) => continue, // stuffed byte or fill
            Some(code @ 208..=215) => {
                if segment + 1 == count || (!recover && usize::from(code - 208) != segment & 7) {
                    return Ok(None);
                }
                ends[segment] = at + 2;
                segment += 1;
                starts[segment] = at + 2;
            }
            Some(_) => {
                ends[segment] = at + 2;
                break;
            }
            None => break,
        }
    }
    if segment + 1 != count {
        return Ok(None);
    }
    if ends[segment] == 0 {
        if !recover {
            return Ok(None);
        }
        ends[segment] = data.len();
    }
    Ok(Some((starts, ends)))
}

/// Incremental cursor over an append-only entropy prefix. Only a trailing FF
/// may be re-examined when the marker code arrives in the next HTTP chunk.
#[cfg(any(feature = "zencodec", test))]
#[derive(Default, Debug)]
pub(crate) struct IncrementalRstScanner {
    scanned_up_to: usize,
    pub markers: Vec<RstMarkerPos>,
    pub entropy_end: Option<usize>,
    scratch: Vec<RstMarkerPos>,
    total_markers: usize,
    marker_limit: Option<usize>,
}
#[cfg(any(feature = "zencodec", test))]
impl IncrementalRstScanner {
    pub fn set_marker_limit(&mut self, limit: usize) {
        self.marker_limit = Some(limit);
    }
    pub fn memory_bytes(&self) -> u64 {
        ((self.markers.capacity() + self.scratch.capacity()) * core::mem::size_of::<RstMarkerPos>())
            as u64
    }
    #[cfg(test)]
    pub fn update(&mut self, bytes: &[u8]) {
        self.update_bounded(bytes, 0, u64::MAX).unwrap();
    }
    pub fn update_bounded(
        &mut self,
        bytes: &[u8],
        other: u64,
        max_memory: u64,
    ) -> crate::error::Result<()> {
        use crate::error::Error;
        if self.entropy_end.is_some() {
            return Ok(());
        }
        let start = self.scanned_up_to;
        assert!(start <= bytes.len(), "append-only scan prefix required");
        if start == bytes.len() {
            return Ok(());
        }
        // Count before reserving so malformed input cannot grow either SIMD
        // result storage or retained marker tables past geometry or budget.
        let mut n = 0usize;
        let mut i = start;
        while i + 1 < bytes.len() {
            let Some(at) = memchr::memchr(255, &bytes[i..]) else {
                break;
            };
            i += at;
            let Some(&code) = bytes.get(i + 1) else {
                break;
            };
            match code {
                208..=215 => {
                    n += 1;
                    i += 2;
                }
                0 => i += 2,
                255 => i += 1,
                _ => break,
            }
        }
        if self
            .marker_limit
            .is_some_and(|limit| n > limit.saturating_sub(self.total_markers))
        {
            return Err(Error::invalid_jpeg_data(
                "surplus restart markers for declared image",
            ));
        }
        let target = checked_marker_target(self.markers.len(), n)?;
        let marker_cap = self.markers.capacity().max(target);
        let scratch_cap = self.scratch.capacity().max(n);
        let projected = other.saturating_add(
            ((marker_cap + scratch_cap) as u64)
                .saturating_mul(core::mem::size_of::<RstMarkerPos>() as u64),
        );
        check_marker_memory(projected, max_memory)?;
        self.markers
            .try_reserve_exact(target.saturating_sub(self.markers.len()))
            .map_err(|_| {
                Error::allocation_failed(
                    target * core::mem::size_of::<RstMarkerPos>(),
                    "restart markers",
                )
            })?;
        self.scratch
            .try_reserve_exact(n.saturating_sub(self.scratch.len()))
            .map_err(|_| {
                Error::allocation_failed(
                    n * core::mem::size_of::<RstMarkerPos>(),
                    "restart scan scratch",
                )
            })?;
        let actual = other.saturating_add(self.memory_bytes());
        check_marker_memory(actual, max_memory)?;
        self.total_markers += n;
        let mut scan =
            scan_rst_markers_reusing(&bytes[start..], core::mem::take(&mut self.scratch));
        self.markers
            .extend(scan.markers.drain(..).map(|m| RstMarkerPos {
                offset: start + m.offset,
                rst_num: m.rst_num,
            }));
        self.scratch = scan.markers;
        if scan.entropy_end < bytes.len() - start {
            self.entropy_end = Some(start + scan.entropy_end);
            self.scanned_up_to = bytes.len();
        } else {
            self.scanned_up_to = bytes.len() - usize::from(bytes.last() == Some(&0xff));
        }
        Ok(())
    }
    /// Discard a consumed prefix while retaining the unfinished marker carry.
    pub fn discard_prefix(&mut self, n: usize) {
        self.scanned_up_to = self.scanned_up_to.saturating_sub(n);
        self.markers.retain_mut(|m| {
            if m.offset < n {
                false
            } else {
                m.offset -= n;
                true
            }
        });
        self.entropy_end = self.entropy_end.and_then(|end| end.checked_sub(n));
    }
}

/// Scan entropy-coded data for all RST markers.
///
/// Returns marker positions and the entropy data boundary. The scan data
/// should be the slice starting after the SOS header (entropy-coded segment).
///
/// `capacity_hint` pre-allocates the markers vector when the expected count
/// is known from DRI (restart interval) and total MCU count.
///
/// This function handles JPEG byte stuffing: 0xFF 0x00 is a stuffed byte
/// (not a marker), while 0xFF 0xD0-0xD7 are restart markers.
#[cfg(any(feature = "parallel", test))]
pub(crate) fn scan_rst_markers(scan_data: &[u8], capacity_hint: usize) -> RstScanResult {
    scan_rst_markers_reusing(scan_data, Vec::with_capacity(capacity_hint))
}

fn scan_rst_markers_reusing(scan_data: &[u8], mut markers: Vec<RstMarkerPos>) -> RstScanResult {
    markers.clear();
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        if let Some(token) = archmage::X64V3Token::summon() {
            return scan_rst_markers_avx2_reusing(token, scan_data, markers);
        }
    }

    scan_rst_markers_scalar_reusing(scan_data, markers)
}

/// Scalar fallback: simple byte-by-byte scan for 0xFF markers.
fn scan_rst_markers_scalar_reusing(data: &[u8], mut markers: Vec<RstMarkerPos>) -> RstScanResult {
    let mut i = 0;
    let len = data.len();
    // No terminating marker (a truncated stream): every byte is entropy data.
    // The loop below cannot examine the last byte as a marker prefix, but
    // that byte still carries coded bits — reporting `len - 1` made the
    // fused-parallel path stop one block short of the sequential one (#92).
    let mut entropy_end = len;

    while i + 1 < len {
        if data[i] == 0xFF {
            let next = data[i + 1];
            if (0xD0..=0xD7).contains(&next) {
                markers.push(RstMarkerPos {
                    offset: i,
                    rst_num: next - 0xD0,
                });
                i += 2;
                continue;
            }
            // 0xFF 0x00 = stuffed byte — skip both
            if next == 0x00 {
                i += 2;
                continue;
            }
            // 0xFF 0xFF = fill byte: any run of 0xFF may precede a marker
            // (T.81 B.1.1.2), so re-examine the second 0xFF as a prefix.
            if next == 0xFF {
                i += 1;
                continue;
            }
            // Any other marker (EOI, SOS, etc.) — stop scanning
            // RST markers only appear within entropy-coded segments
            entropy_end = i;
            break;
        }
        i += 1;
    }

    RstScanResult {
        markers,
        entropy_end,
    }
}

/// AVX2 vectorized RST marker scanner.
///
/// Uses `_mm256_cmpeq_epi8` to find all 0xFF bytes in 32-byte chunks,
/// then checks the byte after each 0xFF for RST marker range 0xD0-0xD7.
#[cfg(target_arch = "x86_64")]
#[archmage::arcane]
fn scan_rst_markers_avx2_reusing(
    _token: archmage::X64V3Token,
    data: &[u8],
    markers: Vec<RstMarkerPos>,
) -> RstScanResult {
    let mut markers = markers;
    use core::arch::x86_64::*;
    use safe_unaligned_simd::x86_64 as safe_simd;

    let len = data.len();
    if len < 2 {
        return RstScanResult {
            markers,
            entropy_end: len,
        };
    }

    let chunk_size = 32;
    let simd_end = len.saturating_sub(chunk_size);
    let mut i = 0;

    // Broadcast 0xFF for comparison
    let ff_vec = _mm256_set1_epi8(-1i8); // 0xFF as i8

    while i < simd_end {
        // Load 32 bytes and reinterpret as 16 i16s for _mm256_loadu_si256.
        // Copy to stack first: bytemuck::cast on owned values handles alignment,
        // while cast_ref would panic on unaligned source data.
        let bytes: [u8; 32] = data[i..i + 32].try_into().unwrap();
        let bytes_as_i16: [i16; 16] = bytemuck::cast(bytes);
        let chunk = safe_simd::_mm256_loadu_si256(&bytes_as_i16);

        // Compare each byte to 0xFF
        let cmp = _mm256_cmpeq_epi8(chunk, ff_vec);
        let mut mask = _mm256_movemask_epi8(cmp) as u32;

        // Process each 0xFF position
        while mask != 0 {
            let bit_pos = mask.trailing_zeros() as usize;
            let ff_offset = i + bit_pos;

            // Check the byte after 0xFF
            if ff_offset + 1 < len {
                let next = data[ff_offset + 1];
                if (0xD0..=0xD7).contains(&next) {
                    markers.push(RstMarkerPos {
                        offset: ff_offset,
                        rst_num: next - 0xD0,
                    });
                } else if next != 0x00 && next != 0xFF {
                    // Non-RST, non-stuffing marker — end of entropy data
                    return RstScanResult {
                        markers,
                        entropy_end: ff_offset,
                    };
                }
            }

            // Clear the lowest set bit
            mask &= mask - 1;
        }

        i += chunk_size;
    }

    // Handle remaining bytes with scalar (same rules as the scalar scanner:
    // a stream with no terminating marker is entropy data to the last byte,
    // and a run of 0xFF fill bytes may precede a marker).
    let mut entropy_end = len;
    while i + 1 < len {
        if data[i] == 0xFF {
            let next = data[i + 1];
            if (0xD0..=0xD7).contains(&next) {
                markers.push(RstMarkerPos {
                    offset: i,
                    rst_num: next - 0xD0,
                });
                i += 2;
                continue;
            }
            if next == 0x00 {
                i += 2;
                continue;
            }
            if next == 0xFF {
                i += 1;
                continue;
            }
            // Other marker — stop
            entropy_end = i;
            break;
        }
        i += 1;
    }

    RstScanResult {
        markers,
        entropy_end,
    }
}

/// Given RST marker positions, compute segment byte ranges for parallel decode.
///
/// Each segment is a byte range `[start, end)` within the scan data. The
/// first starts at offset 0, each later one after the previous RST marker.
/// Each range ends after the marker that terminates it (the next RSTn, or the
/// marker at `entropy_end` for the last), so a segment decoder meets that
/// marker as the sequential decoder does: a short segment ends `EndOfScan`,
/// not `Truncated`. With no marker at `entropy_end` (a cut scan) the last
/// range ends at `data_len`.
///
/// Returns `(segment_starts, segment_ends)` where both have `markers.len() + 1` entries.
#[cfg(any(feature = "parallel", test))]
pub(crate) fn compute_segments(
    markers: &[RstMarkerPos],
    entropy_end: usize,
    data_len: usize,
) -> (Vec<usize>, Vec<usize>) {
    let n = markers.len() + 1;
    let mut starts = Vec::with_capacity(n);
    let mut ends = Vec::with_capacity(n);

    // First segment: from start of scan data to first RST marker
    starts.push(0);

    for m in markers {
        ends.push(m.offset + 2);
        starts.push(m.offset + 2);
    }
    ends.push((entropy_end + 2).min(data_len));

    (starts, ends)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "parallel")]
    #[test]
    fn wave_index_is_bounded_by_the_frame() {
        let scan = [
            255, 0, 1, 255, 255, 208, 10, 255, 209, 20, 255, 217, 255, 210,
        ];
        assert_eq!(
            wave_segments(&scan, 3, false).unwrap().unwrap(),
            (vec![0, 6, 9], vec![6, 9, 12])
        );
        for count in [2, 4] {
            assert!(wave_segments(&scan, count, true).unwrap().is_none());
        }
        for end in [10, 11] {
            assert!(wave_segments(&scan[..end], 3, false).unwrap().is_none());
            assert_eq!(
                wave_segments(&scan[..end], 3, true).unwrap().unwrap().1[2],
                end
            );
        }
        let mut wrong = scan;
        wrong[5] = 211;
        assert!(wave_segments(&wrong, 3, false).unwrap().is_none());
        assert!(wave_segments(&wrong, 3, true).unwrap().is_some());
    }

    #[test]
    fn test_no_markers() {
        let data = [0x00, 0x01, 0x02, 0x03];
        let result = scan_rst_markers(&data, 0);
        assert!(result.markers.is_empty());
        // No terminating marker: every byte is entropy data (the last byte
        // cannot start a marker, but it still carries coded bits).
        assert_eq!(result.entropy_end, 4);
    }

    #[test]
    fn test_single_rst0() {
        let data = [0x12, 0x34, 0xFF, 0xD0, 0x56, 0x78];
        let result = scan_rst_markers(&data, 0);
        assert_eq!(result.markers.len(), 1);
        assert_eq!(result.markers[0].offset, 2);
        assert_eq!(result.markers[0].rst_num, 0);
        // After RST at offset 2, 0x56 0x78 run to the end with no marker.
        assert_eq!(result.entropy_end, 6);
    }

    /// A run of 0xFF fill bytes may precede a marker (T.81 B.1.1.2); the
    /// marker after the run must still be found, as the bit reader does.
    #[test]
    fn test_fill_bytes_before_rst() {
        let data = [0x11, 0xFF, 0xFF, 0xD0, 0x22, 0xFF, 0xFF, 0xFF, 0xD9, 0x33];
        let result = scan_rst_markers(&data, 0);
        assert_eq!(result.markers.len(), 1);
        assert_eq!(result.markers[0].offset, 2);
        assert_eq!(result.markers[0].rst_num, 0);
        // entropy_end is the last 0xFF before EOI (the one the bit reader
        // would rewind to); the fill bytes before it carry no data.
        assert_eq!(result.entropy_end, 7);
    }

    /// Truncated streams end mid-segment with no marker at all: the last
    /// byte belongs to the last segment.
    #[test]
    fn test_truncated_stream_keeps_last_byte() {
        let data = [0x11, 0xFF, 0xD0, 0x22, 0x33, 0x44, 0x55];
        let result = scan_rst_markers(&data, 0);
        assert_eq!(result.markers.len(), 1);
        assert_eq!(result.entropy_end, data.len());
        let (_, ends) = compute_segments(&result.markers, result.entropy_end, data.len());
        assert_eq!(*ends.last().unwrap(), data.len());
    }

    #[test]
    fn test_multiple_rst_markers() {
        let mut data = Vec::new();
        data.extend_from_slice(&[0x11, 0x22, 0x33]);
        data.extend_from_slice(&[0xFF, 0xD0]);
        data.extend_from_slice(&[0x44, 0x55]);
        data.extend_from_slice(&[0xFF, 0xD1]);
        data.extend_from_slice(&[0x66]);

        let result = scan_rst_markers(&data, 0);
        assert_eq!(result.markers.len(), 2);
        assert_eq!(result.markers[0].offset, 3);
        assert_eq!(result.markers[0].rst_num, 0);
        assert_eq!(result.markers[1].offset, 7);
        assert_eq!(result.markers[1].rst_num, 1);
    }

    #[test]
    fn test_stuffed_bytes_ignored() {
        let data = [0xFF, 0x00, 0x12, 0xFF, 0xD0, 0x34];
        let result = scan_rst_markers(&data, 0);
        assert_eq!(result.markers.len(), 1);
        assert_eq!(result.markers[0].offset, 3);
        assert_eq!(result.markers[0].rst_num, 0);
    }

    #[test]
    fn test_stops_at_non_rst_marker() {
        let data = [0x11, 0xFF, 0xD0, 0x22, 0xFF, 0xD9];
        let result = scan_rst_markers(&data, 0);
        assert_eq!(result.markers.len(), 1);
        assert_eq!(result.markers[0].offset, 1);
        // entropy_end should be at the 0xFF of EOI marker
        assert_eq!(result.entropy_end, 4);
    }

    #[test]
    fn test_compute_segments() {
        let markers = vec![
            RstMarkerPos {
                offset: 100,
                rst_num: 0,
            },
            RstMarkerPos {
                offset: 250,
                rst_num: 1,
            },
        ];
        let (starts, ends) = compute_segments(&markers, 400, 402);
        assert_eq!(starts, vec![0, 102, 252]);
        assert_eq!(ends, vec![102, 252, 402]);
    }

    #[test]
    fn test_rst_cycling() {
        let mut data = Vec::new();
        for i in 0..10u8 {
            data.push(0x11);
            data.extend_from_slice(&[0xFF, 0xD0 + (i & 7)]);
        }
        let result = scan_rst_markers(&data, 0);
        assert_eq!(result.markers.len(), 10);
        for (i, m) in result.markers.iter().enumerate() {
            assert_eq!(m.rst_num, (i as u8) & 7);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_avx2_matches_scalar() {
        // Build data with markers at various positions including crossing
        // 32-byte boundaries
        let mut data = vec![0u8; 200];
        data[10] = 0xFF;
        data[11] = 0xD0;
        data[31] = 0xFF;
        data[32] = 0xD1;
        data[63] = 0xFF;
        data[64] = 0xD2;
        data[100] = 0xFF;
        data[101] = 0x00; // stuffed byte
        data[150] = 0xFF;
        data[151] = 0xD3;

        let scalar = scan_rst_markers_scalar_reusing(&data, Vec::new());
        let simd = scan_rst_markers(&data, 0);

        assert_eq!(scalar.markers.len(), simd.markers.len());
        assert_eq!(scalar.entropy_end, simd.entropy_end);
        for (s, v) in scalar.markers.iter().zip(simd.markers.iter()) {
            assert_eq!(s.offset, v.offset);
            assert_eq!(s.rst_num, v.rst_num);
        }
    }
}

#[cfg(test)]
mod incremental_tests {
    use super::*;
    #[test]
    fn every_chunk_boundary_matches_whole_scan_including_ff_carry() {
        let bytes = [
            1, 255, 0, 2, 255, 255, 208, 3, 255, 209, 4, 255, 255, 217, 9,
        ];
        let oracle = scan_rst_markers(&bytes, 0);
        for chunk in 1..=bytes.len() {
            let mut s = IncrementalRstScanner::default();
            for end in (chunk..bytes.len())
                .step_by(chunk)
                .chain(core::iter::once(bytes.len()))
            {
                s.update(&bytes[..end]);
                s.update(&bytes[..end]); // repeated poll must not duplicate RST
            }
            assert_eq!(
                s.markers
                    .iter()
                    .map(|m| (m.offset, m.rst_num))
                    .collect::<Vec<_>>(),
                oracle
                    .markers
                    .iter()
                    .map(|m| (m.offset, m.rst_num))
                    .collect::<Vec<_>>()
            );
            assert_eq!(s.entropy_end, Some(oracle.entropy_end));
        }
    }
    #[test]
    fn discarded_prefix_does_not_rescan_or_duplicate_segments() {
        let mut s = IncrementalRstScanner::default();
        s.update(&[1, 255, 208, 2, 255]);
        s.discard_prefix(3);
        s.update(&[2, 255, 209, 7, 255, 217]);
        assert_eq!(s.markers.len(), 1);
        assert_eq!((s.markers[0].offset, s.markers[0].rst_num), (1, 1));
        assert_eq!(s.entropy_end, Some(4));
    }
}

#[cfg(test)]
mod audit_budget_tests {
    use super::*;
    #[test]
    fn audit_marker_growth_is_bounded_before_reserve_and_counts_across_discard() {
        let mut scan = IncrementalRstScanner::default();
        scan.set_marker_limit(2);
        scan.update_bounded(&[1, 255, 208], 0, 64).unwrap();
        scan.discard_prefix(3);
        scan.update_bounded(&[2, 255, 209], 0, 64).unwrap();
        scan.discard_prefix(3);
        let cap = scan.memory_bytes();
        assert!(scan.update_bounded(&[3, 255, 210], 0, 64).is_err());
        assert_eq!(scan.memory_bytes(), cap);
        let mut scan = IncrementalRstScanner::default();
        scan.set_marker_limit(2);
        assert!(scan.update_bounded(&[1, 255, 208], 60, 64).is_err());
        assert_eq!(scan.memory_bytes(), 0);
    }
}

#[cfg(test)]
mod restart_coverage_tests {
    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn split_simd_boundary_fill_stuffing_and_terminator_keep_exact_offsets() {
        let mut bytes = vec![0x11; 96];
        bytes[30..33].copy_from_slice(&[255, 255, 210]);
        bytes[63..65].copy_from_slice(&[255, 0]);
        bytes[80..82].copy_from_slice(&[255, 211]);
        bytes[94..96].copy_from_slice(&[255, 217]);
        for result in [
            scan_rst_markers_scalar_reusing(&bytes, Vec::new()),
            scan_rst_markers(&bytes, 0),
        ] {
            assert_eq!(
                result
                    .markers
                    .iter()
                    .map(|m| (m.offset, m.rst_num))
                    .collect::<Vec<_>>(),
                [(31, 2), (80, 3)]
            );
            assert_eq!(result.entropy_end, 94);
            assert_eq!(
                compute_segments(&result.markers, result.entropy_end, bytes.len()),
                (vec![0, 33, 82], vec![33, 82, 96])
            );
        }
        for chunk in [1, 2, 7, 31, 32, 33, 64, 96] {
            let mut scanner = IncrementalRstScanner::default();
            for end in (chunk..bytes.len())
                .step_by(chunk)
                .chain(core::iter::once(bytes.len()))
            {
                scanner.update_bounded(&bytes[..end], 0, 4096).unwrap();
            }
            assert_eq!(
                scanner
                    .markers
                    .iter()
                    .map(|m| (m.offset, m.rst_num))
                    .collect::<Vec<_>>(),
                [(31, 2), (80, 3)]
            );
            assert_eq!(scanner.entropy_end, Some(94));
            let charge = scanner.memory_bytes();
            bytes.extend_from_slice(&[255, 212]);
            scanner.update_bounded(&bytes, 0, 0).unwrap();
            assert_eq!(scanner.entropy_end, Some(94));
            assert_eq!(scanner.markers.len(), 2);
            assert_eq!(scanner.memory_bytes(), charge);
            bytes.truncate(96);
        }
    }

    #[test]
    fn declared_zero_markers_and_memory_refuse_before_retained_growth() {
        let mut scanner = IncrementalRstScanner::default();
        scanner.set_marker_limit(0);
        scanner.update_bounded(&[], 0, 0).unwrap();
        let error = scanner.update_bounded(&[255, 208], 0, 4096).unwrap_err();
        assert!(matches!(
            error.kind(),
            ErrorKind::InvalidJpegData {
                reason: "surplus restart markers for declared image"
            }
        ));
        assert_eq!(scanner.memory_bytes(), 0);
        assert!(scanner.markers.is_empty());
        assert_eq!(scanner.total_markers, 0);
        let mut scanner = IncrementalRstScanner::default();
        let charge = 2 * core::mem::size_of::<RstMarkerPos>() as u64;
        let error = scanner
            .update_bounded(&[255, 208], 0, charge - 1)
            .unwrap_err();
        assert!(
            matches!(error.kind(), ErrorKind::ResourceLimitExceeded { kind: zencodec::errors::LimitKind::Memory, actual, limit } if *actual == charge && *limit == charge - 1)
        );
        assert_eq!(scanner.memory_bytes(), 0);
        assert!(scanner.markers.is_empty());
        scanner.update_bounded(&[255, 208], 0, charge).unwrap();
        assert_eq!(scanner.markers[0].offset, 0);
    }

    #[test]
    #[should_panic(expected = "append-only scan prefix required")]
    fn an_unfinished_prefix_cannot_shrink() {
        let mut scanner = IncrementalRstScanner::default();
        scanner.update(&[1, 2, 3]);
        scanner.update(&[1, 2]);
    }

    #[test]
    fn checked_marker_target_rejects_overflow() {
        assert_eq!(checked_marker_target(4, 3).unwrap(), 7);
        let err = checked_marker_target(usize::MAX, 1).unwrap_err();
        assert!(matches!(
            err.kind(),
            ErrorKind::InvalidJpegData {
                reason: "restart marker count overflow"
            }
        ));
    }
}

#[cfg(any(feature = "zencodec", test))]
fn checked_marker_target(current: usize, added: usize) -> crate::error::Result<usize> {
    current
        .checked_add(added)
        .ok_or_else(|| crate::error::Error::invalid_jpeg_data("restart marker count overflow"))
}

#[cfg(any(feature = "zencodec", test))]
fn check_marker_memory(actual: u64, max_memory: u64) -> crate::error::Result<()> {
    if actual > max_memory {
        return Err(crate::error::Error::resource_limit_exceeded(
            zencodec::errors::LimitKind::Memory,
            actual,
            max_memory,
        ));
    }
    Ok(())
}
