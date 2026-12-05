# Legacy test oracle dependency isolation

Implementation copied from `imazen/ultrahdr` commit
`78cfd831ee8a27645413e4a775b059974a8be217`, `ultrahdr-rs/src` (Apache-2.0).
The standalone manifest pins the oracle's original zenmeta/zenpixels 0.5 cohort
for gain-map math. Its core dependency is explicitly git-pinned to that same
original revision, independently of the production crates.io patch. Seven container boundaries convert exact ISO wire fractions
to/from production 0.6 types; pixel and gain-map math implementations are unchanged. This preserves existing zenjpeg dev tests while the production
codec uses zenpixels 0.6. It is a dev dependency, excluded from the workspace and
published zenjpeg package. Remove after the upstream oracle migrates to 0.6.
