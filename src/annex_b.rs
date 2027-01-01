//! Raw HEVC input and output with in-band parameter sets.

use crate::hvcc::{coded_nals, parse_hvcc};
use crate::nal::{NalHeader, NalIter};
use crate::out_shape::OutShape;
use crate::sps::SeqParameterSet;
use oxideav_core::{
    CodecId, CodecResolver, ContainerRegistry, Demuxer, Error, MediaType, Muxer, Packet, ProbeData,
    ProbeScore, ReadSeek, Result, SharedPacket, StreamInfo, TimeBase, WriteSeek,
};
use std::io::{BufRead, BufReader, Read, Write};

const NAME: &str = "h265";
const EXTENSIONS: &[&str] = &["hevc", "265", "h265"];
const PREFIX: [u8; 4] = [0, 0, 0, 1];
const MAX_UNIT: usize = 256 * 1024 * 1024;

pub(super) fn register(reg: &mut ContainerRegistry) {
    reg.register_probe(NAME, probe);
    reg.register_demuxer(NAME, open);
    reg.register_muxer(NAME, open_writer);
    for ext in EXTENSIONS {
        reg.register_extension(ext, NAME);
    }
}

fn annex_b(data: &[u8]) -> bool {
    let zeros = data.iter().take_while(|&&b| b == 0).count();
    zeros >= 2 && data.get(zeros) == Some(&1)
}

fn first_sps(data: &[u8]) -> Option<SeqParameterSet> {
    for n in NalIter::new(data) {
        let nal = n.ok()?;
        if nal.header.is_vcl() {
            break;
        }
        if nal.header.nal_unit_type == 33 && nal.header.nuh_layer_id == 0 {
            return SeqParameterSet::parse(&nal.rbsp).ok();
        }
    }
    None
}

fn probe(p: &ProbeData) -> ProbeScore {
    if !annex_b(p.buf) || first_sps(p.buf).is_none() {
        return 0;
    }
    if p.ext.is_some_and(|ext| EXTENSIONS.contains(&ext)) {
        75
    } else {
        50
    }
}

struct Units<R> {
    input: R,
    // Start code, two header bytes and (for a slice) one payload byte.
    lookahead: Vec<u8>,
}

impl<R: BufRead> Units<R> {
    fn new(input: R) -> Self {
        Self {
            input,
            lookahead: Vec::new(),
        }
    }

    // Find a prefix across arbitrary buffer boundaries. Retain both
    // prefix lengths and all escaped payload bytes during stream copy.
    fn read_prefix(&mut self, data: &mut Vec<u8>) -> Result<Option<usize>> {
        let from = data.len();
        loop {
            // Include headroom for the prefix of the next unit.
            let left = (MAX_UNIT + 4).saturating_sub(data.len());
            if left == 0 {
                return Err(Error::resource_exhausted("h265: access unit over 256 MiB"));
            }
            let n = self.input.by_ref().take(left as u64).read_until(1, data)?;
            if n == 0 {
                return Ok(None);
            }
            let tail = &data[from..];
            if tail.ends_with(&[0, 0, 1]) {
                let len = if tail.ends_with(&PREFIX) { 4 } else { 3 };
                return Ok(Some(data.len() - len));
            }
        }
    }

    fn read_header(&mut self, data: &mut Vec<u8>) -> Result<(NalHeader, bool)> {
        let mut bytes = [0; 2];
        self.input.read_exact(&mut bytes)?;
        data.extend_from_slice(&bytes);
        let h = NalHeader::parse(&bytes).map_err(|e| Error::invalid(format!("h265: {e}")))?;
        // Only base-layer NAL units delimit access units. A second
        // slice segment and additional layers belong to this picture.
        let begins = if h.is_vcl() {
            let mut first = [0u8];
            self.input.read_exact(&mut first)?;
            data.push(first[0]);
            first[0] & 0x80 != 0
        } else {
            matches!(h.nal_unit_type,32..=35|39|41..=44|48..=55)
        };
        Ok((h, h.nuh_layer_id == 0 && begins))
    }

    fn next(&mut self) -> Result<(Vec<u8>, bool)> {
        let mut data = std::mem::take(&mut self.lookahead);
        let mut header = if data.is_empty() {
            let Some(offset) = self.read_prefix(&mut data)? else {
                return if data.is_empty() {
                    Err(Error::Eof)
                } else {
                    Err(Error::invalid("h265: missing start code"))
                };
            };
            if data[..offset].iter().any(|&b| b != 0) {
                return Err(Error::invalid("h265: bytes before initial prefix"));
            }
            self.read_header(&mut data)?.0
        } else {
            let prefix = if data.starts_with(&PREFIX) { 4 } else { 3 };
            NalHeader::parse(&data[prefix..]).map_err(|e| Error::invalid(format!("h265: {e}")))?
        };
        let mut keyframe = None;
        loop {
            if header.is_vcl() && header.nuh_layer_id == 0 {
                keyframe.get_or_insert(matches!(header.nal_unit_type, 16..=21));
            }
            let Some(offset) = self.read_prefix(&mut data)? else {
                break;
            };
            let (next, begins) = self.read_header(&mut data)?;
            if keyframe.is_some() && begins {
                self.lookahead = data.split_off(offset);
                break;
            }
            header = next;
        }
        if data.len() > MAX_UNIT {
            return Err(Error::resource_exhausted("h265: access unit over 256 MiB"));
        }
        Ok((
            data,
            keyframe.ok_or_else(|| Error::invalid("h265: missing base-layer picture"))?,
        ))
    }
}

fn open(input: Box<dyn ReadSeek>, _: &dyn CodecResolver) -> Result<Box<dyn Demuxer>> {
    let mut units = Units::new(BufReader::with_capacity(32 * 1024, input));
    let first = units.next().map_err(|e| {
        if e.is_eof() {
            Error::invalid("h265: empty stream")
        } else {
            e
        }
    })?;
    let sps = first_sps(&first.0).ok_or_else(|| Error::invalid("h265: missing initial SPS"))?;
    let params = OutShape::of_sps(&sps).to_params(&CodecId::new(NAME));
    let time_base = params
        .frame_rate
        .map_or(TimeBase::new(1, 1), |r| TimeBase::new(r.den, r.num));
    let streams = [StreamInfo {
        index: 0,
        params,
        time_base,
        duration: None,
        start_time: None,
    }];
    Ok(Box::new(RawHevc {
        streams,
        units,
        first: Some(first),
        dts: 0,
    }))
}

struct RawHevc {
    streams: [StreamInfo; 1],
    units: Units<BufReader<Box<dyn ReadSeek>>>,
    first: Option<(Vec<u8>, bool)>,
    dts: i64,
}

impl Demuxer for RawHevc {
    fn streams(&self) -> &[StreamInfo] {
        &self.streams
    }
    fn format_name(&self) -> &str {
        NAME
    }
    fn next_packet(&mut self) -> Result<Packet> {
        let (data, key) = match self.first.take() {
            Some(first) => first,
            None => self.units.next()?,
        };
        let mut p = Packet::new(0, self.streams[0].time_base, data).with_keyframe(key);
        // PTS is unknown until picture reordering in the decoder.
        p.dts = Some(self.dts);
        p.duration = Some(1);
        self.dts += 1;
        Ok(p)
    }
}

fn open_writer(output: Box<dyn WriteSeek>, streams: &[StreamInfo]) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Writer::new(output, streams)?))
}

struct Writer<W> {
    output: W,
    index: u32,
    header: Vec<u8>,
    length_size: Option<usize>,
}

impl<W: Write> Writer<W> {
    fn new(output: W, streams: &[StreamInfo]) -> Result<Self> {
        let [s] = streams else {
            return Err(Error::unsupported(
                "h265: expected a single HEVC video stream",
            ));
        };
        if !matches!(s.params.codec_id.as_str(), "h265" | "hevc")
            || s.params.media_type != MediaType::Video
        {
            return Err(Error::unsupported("h265: expected HEVC video"));
        }
        let config = &s.params.extradata;
        let mut header = Vec::new();
        let mut length_size = None;
        if annex_b(config) {
            header.extend_from_slice(config);
        } else if !config.is_empty() {
            let record = parse_hvcc(config).map_err(|e| Error::invalid(format!("h265: {e}")))?;
            length_size = Some(record.length_size);
            for nal in record.nal_units {
                let h = nal.header;
                header.extend_from_slice(&PREFIX);
                header.push((h.nal_unit_type << 1) | (h.nuh_layer_id >> 5));
                header.push((h.nuh_layer_id << 3) | (h.temporal_id + 1));
                header.extend_from_slice(&nal.escaped);
            }
        }
        Ok(Self {
            output,
            index: s.index,
            header,
            length_size,
        })
    }
    fn write_data(&mut self, index: u32, data: &[u8]) -> Result<()> {
        if index != self.index || data.is_empty() {
            return Err(Error::invalid("h265: wrong stream or empty packet"));
        }
        if self.length_size.is_none() && annex_b(data) {
            self.output.write_all(data)?;
        } else {
            // Validate the entire sample before writing any of it. No
            // emulation-prevention removal or payload copies are needed.
            let nals = coded_nals(data, self.length_size.unwrap_or(4))
                .map(|n| {
                    let n = n.map_err(|e| Error::invalid(format!("h265: {e}")))?;
                    NalHeader::parse(n).map_err(|e| Error::invalid(format!("h265: {e}")))?;
                    Ok(n)
                })
                .collect::<Result<Vec<_>>>()?;
            for nal in nals {
                self.output.write_all(&PREFIX)?;
                self.output.write_all(nal)?;
            }
        }
        Ok(())
    }
}

impl<W: Write + Send> Muxer for Writer<W> {
    fn format_name(&self) -> &str {
        NAME
    }
    fn write_header(&mut self) -> Result<()> {
        self.output.write_all(&self.header)?;
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        self.write_data(p.stream_index, &p.data)
    }
    fn write_shared_packet(&mut self, p: SharedPacket) -> Result<()> {
        self.write_data(p.stream_index, p.data.as_slice())
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.output.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxideav_core::{PixelFormat, Rational, RuntimeContext};
    use std::io::Cursor;

    const CLIP: &[u8] = include_bytes!("../tests/fixtures/output_params/yuv420p_70x46_25.hevc");

    #[test]
    fn probe_crop_and_copy() {
        let mut ctx = RuntimeContext::new();
        crate::register(&mut ctx);
        for ext in EXTENSIONS {
            assert_eq!(ctx.containers.container_for_extension(ext), Some(NAME));
            assert!(
                probe(&ProbeData {
                    buf: CLIP,
                    ext: Some(ext)
                }) > probe(&ProbeData {
                    buf: CLIP,
                    ext: None
                })
            );
        }
        let mut source = Cursor::new(CLIP);
        assert_eq!(ctx.containers.probe_input(&mut source, None).unwrap(), NAME);
        let mut reader = ctx
            .containers
            .open_demuxer(NAME, Box::new(source), &ctx.codecs)
            .unwrap();
        let s = &reader.streams()[0];
        assert_eq!(reader.format_name(), NAME);
        assert_eq!((s.params.width, s.params.height), (Some(70), Some(46)));
        assert_eq!(s.params.pixel_format, Some(PixelFormat::Yuv420P));
        assert_eq!(s.params.frame_rate, Some(Rational::new(25, 1)));
        assert_eq!(s.time_base, TimeBase::new(1, 25));
        let mut w = Writer::new(Vec::new(), reader.streams()).unwrap();
        assert_eq!(w.format_name(), NAME);
        w.write_header().unwrap();
        for i in 0..5 {
            let p = reader.next_packet().unwrap();
            assert_eq!(p.is_keyframe(), i == 0);
            assert_eq!((p.dts, p.pts, p.duration), (Some(i), None, Some(1)));
            w.write_packet(&p).unwrap();
        }
        assert!(reader.next_packet().unwrap_err().is_eof());
        w.write_trailer().unwrap();
        assert_eq!(w.output, CLIP);
    }

    #[test]
    fn short_reads_multislice_and_multilayer() {
        let a = [
            0, 0, 0, 1, 38, 1, 128, 0, 0, 1, 2, 1, 32, 0, 0, 1, 2, 9, 128, 0, 0, 1, 80, 1, 128,
        ];
        let b = [0, 0, 1, 78, 1, 128, 0, 0, 1, 2, 1, 128];
        let data = [a.as_slice(), b.as_slice(), a.as_slice()].concat();
        for size in 1..=data.len() {
            let mut r = Units::new(BufReader::with_capacity(size, Cursor::new(&data)));
            assert_eq!(r.next().unwrap(), (a.to_vec(), true));
            assert_eq!(r.next().unwrap(), (b.to_vec(), false));
            assert_eq!(r.next().unwrap(), (a.to_vec(), true));
            assert!(r.next().unwrap_err().is_eof());
        }
    }

    #[test]
    fn reject_other_formats_and_incomplete_headers() {
        for data in [
            &[][..],
            &[0, 0, 1],
            &[0, 0, 1, 0x67, 1],
            &[0, 0, 1, 0x42, 1, 128],
            &[0, 0, 1, 0x26, 1],
            &[0, 0, 1, 0x26, 1, 128],
            &[0, 0, 1, 0xba, 0],
            &[0, 0, 1, 0, 121, 128],
            &[7, 0, 0, 1, 38, 1, 128],
        ] {
            assert_eq!(
                probe(&ProbeData {
                    buf: data,
                    ext: Some("hevc")
                }),
                0
            );
            assert!(
                open(
                    Box::new(Cursor::new(data.to_vec())),
                    &oxideav_core::NullCodecResolver
                )
                .is_err()
            );
        }
    }

    #[test]
    fn write_length_prefixed_samples_without_unescaping() {
        let mk_stream = || StreamInfo {
            index: 7,
            time_base: TimeBase::new(1, 25),
            duration: None,
            start_time: None,
            params: oxideav_core::CodecParameters::video(CodecId::new("hevc")),
        };
        let slice = [38, 1, 128, 0, 0, 3, 1, 4];
        for n in [1, 2, 4] {
            let mut s = mk_stream();
            let mut config = vec![0; 23];
            config[0] = 1;
            config[21] = n as u8 - 1;
            config[22] = 1;
            config.extend_from_slice(&[33, 0, 1, 0, 3, 66, 1, 128]);
            s.params.extradata = config;
            let mut w = Writer::new(Vec::new(), std::slice::from_ref(&s)).unwrap();
            w.write_header().unwrap();
            let mut bytes = vec![0; n];
            bytes[n - 1] = slice.len() as u8;
            bytes.extend_from_slice(&slice);
            w.write_shared_packet(SharedPacket::new(7, s.time_base, bytes))
                .unwrap();
            assert_eq!(
                w.output,
                [PREFIX.as_slice(), &[66, 1, 128], &PREFIX, &slice].concat()
            );
        }
        let mut w = Writer::new(Vec::new(), &[mk_stream()]).unwrap();
        assert!(w.write_data(0, CLIP).is_err());
        assert!(w.write_data(7, &[0, 0, 0, 4, 38, 1]).is_err());
        assert!(w.write_data(7, &[255; 6]).is_err());
        assert!(w.output.is_empty());
        assert!(Writer::new(Vec::new(), &[]).is_err());
        assert!(crate::hvcc::split_length_prefixed(&[1], 0).is_err());
    }
}
