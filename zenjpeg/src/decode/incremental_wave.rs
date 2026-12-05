//! Bounded, restart-delimited native waves over newly arrived scan bytes.
use super::{
    IdctMethod, Strictness,
    fused_parallel::{WaveParallelState, build_huffman_tables_from_scan_data},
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
            vec![0; count],
            vec![0; count],
            comps,
            dc,
            ac,
            strictness,
            idct,
            kernel,
            threads,
        )?;
        state.scan_data_start = 0;
        Ok(Some(Self {
            state,
            y: Vec::new(),
            cb: Vec::new(),
            cr: Vec::new(),
        }))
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
    pub fn ready(&self, markers: &[RstMarkerPos], pos: usize) -> usize {
        markers.iter().filter(|m| m.offset > pos).count()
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
    ) -> Result<(usize, usize, u8)> {
        let first = first_y / self.state.pixel_rows_per_seg;
        let mut start = pos;
        if scan.get(start) == Some(&255)
            && scan.get(start + 1).is_some_and(|b| (208..=215).contains(b))
        {
            start += 2;
        }
        let mut last = None;
        for (i, m) in markers
            .iter()
            .filter(|m| m.offset > pos)
            .take(threads)
            .enumerate()
        {
            self.state.seg_starts[first + i] = start;
            self.state.seg_ends[first + i] = m.offset;
            start = m.offset + 2;
            last = Some(*m);
        }
        let last = last.ok_or_else(|| Error::invalid_state("no complete restart wave"))?;
        let y_len = threads * self.state.pixel_rows_per_seg * self.state.width;
        let c_len = threads * self.state.chroma_rows_per_seg() * self.state.chroma_width();
        for (v, len) in [
            (&mut self.y, y_len),
            (&mut self.cb, c_len),
            (&mut self.cr, c_len),
        ] {
            v.try_reserve(len.saturating_sub(v.len()))
                .map_err(|_| Error::allocation_failed(len * 2, "native wave"))?;
            v.resize(len, 0);
        }
        let (rows, crows) = self.state.decode_wave_planar(
            scan,
            first,
            first + threads,
            &mut self.y,
            &mut self.cb,
            &mut self.cr,
            stop,
        )?;
        for role in [
            zenpixels::PlaneRole::Y,
            zenpixels::PlaneRole::Cb,
            zenpixels::PlaneRole::Cr,
        ] {
            let Some(p) = dst.plane_by_role_mut(role) else {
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
        Ok((last.offset - pos, rows, last.rst_num))
    }
}
