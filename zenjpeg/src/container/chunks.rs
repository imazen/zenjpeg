//! JPEG ICC chunk validation shared by native decoding and metadata inspection.
use alloc::{borrow::Cow, vec::Vec};

#[derive(Debug)]
#[cfg_attr(not(feature = "extended-metadata"), allow(dead_code))]
pub(crate) enum Error {
    IccZeroChunkCount,
    IccChunkCountMismatch { expected: u8, found: u8 },
    IccSequenceOutOfRange { sequence: u8, count: u8 },
    IccDuplicateChunk { sequence: u8 },
    IccMissingChunk { sequence: u8 },
    IccEmptyProfile,
    TooLarge { size: usize, limit: usize },
    OutOfMemory,
}

/// Borrowed, one-based APP2 sequence shared by assembly and verification.
pub(crate) struct IccChunks<'a> {
    by_seq: [Option<&'a [u8]>; 256],
    count: u8,
}

impl<'a> IccChunks<'a> {
    pub(crate) fn new() -> Self {
        Self {
            by_seq: [None; 256],
            count: 0,
        }
    }

    pub(crate) fn push(&mut self, sequence: u8, count: u8, data: &'a [u8]) -> Result<(), Error> {
        if self.count == 0 {
            if count == 0 {
                return Err(Error::IccZeroChunkCount);
            }
            self.count = count;
        } else if count != self.count {
            return Err(Error::IccChunkCountMismatch {
                expected: self.count,
                found: count,
            });
        }
        if sequence == 0 || sequence > count {
            return Err(Error::IccSequenceOutOfRange { sequence, count });
        }
        let slot = &mut self.by_seq[usize::from(sequence)];
        if slot.is_some() {
            return Err(Error::IccDuplicateChunk { sequence });
        }
        *slot = Some(data);
        Ok(())
    }

    pub(crate) fn parts(&self) -> Result<&[Option<&'a [u8]>], Error> {
        if let Some(sequence) = (1..=self.count).find(|&s| self.by_seq[usize::from(s)].is_none()) {
            return Err(Error::IccMissingChunk { sequence });
        }
        Ok(&self.by_seq[1..1 + usize::from(self.count)])
    }
}

/// Chunks are `(sequence, count, payload)`, excluding APP2 framing.
pub(crate) fn icc_profile<'a>(
    chunks: impl Iterator<Item = (u8, u8, &'a [u8])>,
    limit: usize,
) -> Result<Option<Cow<'a, [u8]>>, Error> {
    let mut ordered = IccChunks::new();
    let mut total = 0usize;
    for (sequence, count, data) in chunks {
        ordered.push(sequence, count, data)?;
        total = total.checked_add(data.len()).ok_or(Error::TooLarge {
            size: usize::MAX,
            limit,
        })?;
    }
    let parts = ordered.parts()?;
    if parts.is_empty() {
        return Ok(None);
    }
    // jpeg_read_icc_profile rejects a total length of 0 (JWRN_BOGUS_ICC).
    if total == 0 {
        return Err(Error::IccEmptyProfile);
    }
    if total > limit {
        return Err(Error::TooLarge { size: total, limit });
    }
    if parts.len() == 1 {
        return Ok(parts[0].map(Cow::Borrowed));
    }
    let mut profile = Vec::new();
    profile
        .try_reserve_exact(total)
        .map_err(|_| Error::OutOfMemory)?;
    for data in parts.iter().flatten() {
        profile.extend_from_slice(data);
    }
    Ok(Some(Cow::Owned(profile)))
}

/// A short carrier invalidates the sequence even alongside valid chunks.
/// Only callers that already identified the APP2 signature supply segments.
pub(crate) fn owned_icc_profile<'a>(segments: impl Iterator<Item = &'a [u8]>) -> Option<Vec<u8>> {
    let chunks = segments.map(|segment| {
        match segment.strip_prefix(crate::color::icc::ICC_PROFILE_SIGNATURE) {
            Some([sequence, count, data @ ..]) => (*sequence, *count, data),
            _ => (0, 0, &[][..]),
        }
    });
    match icc_profile_for_decode(chunks, crate::foundation::alloc::MAX_ICC_PROFILE_SIZE).ok()?? {
        Cow::Owned(bytes) => Some(bytes),
        Cow::Borrowed(bytes) => {
            let mut owned = Vec::new();
            owned.try_reserve_exact(bytes.len()).ok()?;
            owned.extend_from_slice(bytes);
            Some(owned)
        }
    }
}

/// Native compatibility for a complete ICC carried as a single chunk 0 of 1.
/// Structural inspection retains the canonical 1-based contract above.
pub(crate) fn icc_profile_for_decode<'a>(
    chunks: impl Iterator<Item = (u8, u8, &'a [u8])>,
    limit: usize,
) -> Result<Option<Cow<'a, [u8]>>, Error> {
    let mut chunks = chunks.peekable();
    if chunks.peek().is_some_and(|&(sequence, count, data)| {
        sequence == 0
            && count == 1
            && data.len() >= 132
            && data.get(36..40) == Some(b"acsp")
            && u32::from_be_bytes(data[..4].try_into().unwrap()) as usize == data.len()
    }) {
        let first = chunks.next().unwrap();
        if chunks.peek().is_none() {
            return icc_profile(core::iter::once((1, 1, first.2)), limit);
        }
        return icc_profile(core::iter::once(first).chain(chunks), limit);
    }
    icc_profile(chunks, limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_numbering_never_weakens_chunk_or_size_limits() {
        let mut profile = [0u8; 132];
        profile[..4].copy_from_slice(&132u32.to_be_bytes());
        profile[36..40].copy_from_slice(b"acsp");
        assert_eq!(
            icc_profile_for_decode([(0, 1, profile.as_slice())].into_iter(), 132)
                .unwrap()
                .unwrap()
                .as_ref(),
            profile
        );
        assert!(matches!(
            icc_profile_for_decode([(0, 1, profile.as_slice())].into_iter(), 131),
            Err(Error::TooLarge { .. })
        ));
        for second in [0, 1] {
            assert!(
                icc_profile_for_decode(
                    [(0, 1, profile.as_slice()), (second, 1, profile.as_slice())].into_iter(),
                    264
                )
                .is_err()
            );
        }
        profile[3] = 131;
        assert!(icc_profile_for_decode([(0, 1, profile.as_slice())].into_iter(), 132).is_err());
        assert!(icc_profile([(0, 1, profile.as_slice())].into_iter(), 132).is_err());
    }
}
