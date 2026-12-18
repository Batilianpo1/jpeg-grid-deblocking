# Candidate screen and novelty review

The project used the modular Codex instructions in ARIS (wanshuiyin/Auto-claude-code-research-in-sleep, cc50a8d9471dc39dbda1c6487ffcb65deeda3e96). The choice of a CVPR-style course paper sets the format. No venue submission is implied.

## Decision

1. **Grid origin in frozen JPEG deblockers.** A testable prediction goes beyond shift sensitivity. The preferred padding should move with a physically meaningful and independently measurable grid. An identical-input comparison and two different kinds of control are feasible without fitting a network. Selected.
2. Subpixel registration under JPEG. Peak locking from interpolation and biases from the displacement estimator itself would require a separate metrology study. Deferred.
3. Multi-view JPEG fusion by moving the encoder grid. It depends on creating new encodings, so a fair alternative would need a full bitrate analysis. Deferred.

## Search and boundary of the claim

Search included single vs double JPEG, post-decode cropping, JPEG block origin estimation, stride and shift equivariance, padding, position maps and the specific checkpoint families. Lookups used the open web, arXiv and publisher pages. Closest neighbors are listed below.

- Jiang et al., ICCV 2021, [FBCNN](https://arxiv.org/abs/2109.14573). A shift search involving recompression targets double-JPEG quality. The proposed diagnostic holds a single decoded crop fixed.
- Mo et al., ECCV 2024, [OAPT](https://arxiv.org/abs/2408.11480). Learned recovery for two grids. Here there is one deliberately applied encoding, with a crop after decoding.
- [Mandelli et al.](https://arxiv.org/abs/2009.12088) study JPEG alignment in learning for classification and multimedia forensics.
- [Terris et al.](https://openaccess.thecvf.com/content/CVPR2024/papers/Terris_Equivariant_Plug-and-Play_Image_Reconstruction_CVPR_2024_paper.pdf) compare equivariance in denoisers. Generic sensitivity to a translation is established.
- [ZERO](https://www.ipol.im/pub/art/2021/390/) and related detectors recover JPEG block origin. The global DCT count here is a simplified heuristic, with no local voting or significance test. No priority claim for the detector.

## ARIS review

Fresh native Codex novelty review, same-family, provisional, 2026-12-18. Verdict was to proceed with a diagnostic paper. It requested a permuted-phase comparison, same-phase pads eight pixels apart, a fixed quality intervention, and separate reporting of label-based alignment and retrospectively best restoration. The analysis must not claim total absence of border effects. An interior trim cannot eliminate the global quality head. These checks are in the protocol. No cross-family or human review is claimed.
