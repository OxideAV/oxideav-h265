# oxideav-h265

[![CI](https://github.com/OxideAV/oxideav-h265/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-h265/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-h265.svg)](https://crates.io/crates/oxideav-h265) [![docs.rs](https://docs.rs/oxideav-h265/badge.svg)](https://docs.rs/oxideav-h265) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A pure-Rust H.265 / HEVC video codec for the
[oxideav](https://github.com/OxideAV/oxideav) framework, built
clean-room against ITU-T Recommendation H.265 | ISO/IEC 23008-2.

[Engineering notes](ENGINEERING.md) cover decoder coverage, encoder modes, conformance streams and timing.

`register` installs a raw HEVC reader and writer for `.hevc`, `.h265`
and `.265`. The reader reports the initial SPS crop, pixel format,
colour signal and timing. It buffers one access unit at a time (up to
256 MiB) and leaves PTS unset because the file has no timestamps.
The writer preserves Annex B packets and converts length-prefixed
samples with an `hvcC` record to Annex B.

## Decode an Annex B stream

```toml
[dependencies]
oxideav-h265 = "0.0.19"
```

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stream = std::fs::read("video.hevc")?;
    let pictures = oxideav_h265::decode_annexb_sequence(&stream)?;
    println!("{} pictures", pictures.len());
    Ok(())
}
```

Use `SequenceDecoder` for incremental decoding. For framework decoding
and encoding, call `oxideav_h265::register(&mut ctx)` on an
`oxideav_core::RuntimeContext`. The registry recognises `h265` and
`hevc`.

A picture whose reference picture is missing (a lost or damaged packet)
is refused with an error, and so are the pictures after it up to the
next random access point. The decoder option
`conceal_missing_references=true`
(`H265DecoderOptions::with_conceal_missing_references`,
`SequenceDecoder::set_conceal_missing_references`) makes it go on
instead, with the nearest picture it holds standing in for the missing
one; it is off by default.

## Not yet implemented

* Encoder tools beyond the current set: SCC-tool (palette / IBC /
  ACT) encoding; the wavefront fans out single-tile pictures only
  (tiled pictures fan out per tile), not under CTU-level rate
  feedback, and under RDOQ only for `wpp` streams; CTU-level rate feedback and the quantization / hierarchy
  tools ride only the quadtree coder. (Intra `PART_NxN`
  above `MinCbSizeY` is not a gap: §7.3.8.5 codes `part_mode` for
  intra CUs only at `MinCbLog2SizeY`, and the quadtree's split-CU
  path covers that geometry.)
* Multi-layer corners: Annex I 3D-HEVC (depth /
  `sps_3d_extension( )`) stays opaque; `alt_output_layer_flag` and the
  independent non-base layer rewriting process (F.10.2) are not
  applied. Auxiliary layers (alpha, depth) decode as ordinary layers:
  an output layer set outputs them when it selects them, the
  layer-set target outputs them with their primary layer. The alpha
  channel information SEI message is decoded
  (`sei::AlphaChannelInfo`, with the F.14.3.8 interpretation value of
  a sample) but blending is the display's job; the depth
  representation and overlay SEI messages stay opaque payloads. A lower output layer's size / format is not stated
  anywhere at the stream level (core's `LayerInfo` carries no
  per-layer shape): `output_params` describes the highest output
  layer only.
* 16-bit grey is PCM-only (the 16-bit RExt rows need the
  extended-precision tools); the lossy coders take 8..=12-bit
  samples. An odd-sized 4:2:0 / 4:2:2 picture crops to its even
  rounding in the subsampled dimension (the container's clean
  aperture carries the odd last column / row). The historical
  one-CU-per-CTB inter coder (no `ctb` option) stays 8-bit 4:2:0;
  every deeper layout routes through the quadtree coder.
* Still-picture encoder speed (see [performance measurements](ENGINEERING.md)): a 12 MP
  still at the level-2 mode decision takes about 6 s on one worker
  and about 1.1 s on eight, against ~1 s for the third-party
  encoder's multi-threaded default preset; the kernels are plain
  auto-vectorised Rust, and the rough mode search still predicts and
  measures all 35 modes of every candidate block. Encoder memory:
  each wavefront worker holds a **row window** (the CTB row it
  decides plus the row above), and the 12 MP encode peaks at 184 MiB
  on one worker and 210 MiB on eight; what remains is the picture's
  decided CU plans with their non-zero coefficient levels (32-bit),
  the widened input and the output planes. RDOQ streams fan out only
  with `wpp` or tiles.
* Inter encoder speed: under one picture per second at 1920x1080 on
  one worker (see [performance measurements](ENGINEERING.md)).
* Decoder parallelism is frame-level for sequences (tolerant and
  multi-layer decodes stay per picture); a picture referencing itself
  (SCC current-picture referencing) filters after its last CTU. In
  place (a still, the last picture of a flush) it covers WPP pictures
  (wavefront), tiled pictures (per tile) and the in-loop filters;
  pictures with WPP inside tiles, SCC palette / current-picture
  referencing or chroma QP offset lists parse serially there (parallel
  filters only). Each picture in flight keeps a copy of its published
  rows while a picture in flight still reads it ; the 1080p clip
  peaks at about 305 MB on 8 threads against 95 MB serial.
* Known corner: on the §8.7.3.2 SAO cross-slice neighbour rule with
  heterogeneous per-slice flags, a black-box reference decoder
  consults the current sample's slice flag where the spec text (both
  08/2021 and 01/2026 editions) names the later (decode-order)
  slice's flag; this implementation follows the spec text.
* Known corner (RDPCM, spec text followed): §8.4.4.2.6 sets
  `disableIntraBoundaryFilter` when implicit RDPCM combines with
  transquant bypass, suppressing the mode-10/26 edge filters — a
  black-box reference decoder applies those filters regardless.
  (The r413/r437 "±1 chroma artifact under investigation" notes are
  retired: the divergence was the round-444 §8.5.4.3 phantom
  stacked-half bug, and `ExplicitRdpcm_A` is now byte-exact.)

## License

MIT — see [LICENSE](./LICENSE).
