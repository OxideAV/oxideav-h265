//! What playback sees of a damaged stream: one lost picture costs that
//! picture, not the ones after it, and the others keep their own
//! timestamps. (The strict [`SequenceDecoder`] entry points still refuse
//! a picture whose reference is missing — see `missing_reference.rs`.)

use oxideav_core::{
    CodecId, CodecParameters, Decoder, Error, ExecutionContext, Frame, Packet, TimeBase,
};
use oxideav_h265::encoder::inter::{LowDelayPEncoder, YuvFrame};
use oxideav_h265::make_decoder;

const W: usize = 64;
const H: usize = 32;
const PICTURES: usize = 8;

/// One Annex B access unit per picture: an IDR, then P pictures each
/// predicted from the one before.
fn access_units() -> Vec<Vec<u8>> {
    let mut enc = LowDelayPEncoder::new(W, H, 30, 0).unwrap();
    (0..PICTURES)
        .map(|f| {
            let y: Vec<u8> = (0..W * H).map(|i| ((i * 3 + f * 5) % 251) as u8).collect();
            let cb = vec![120u8; W * H / 4];
            let cr = vec![136u8; W * H / 4];
            enc.encode_frame(&YuvFrame {
                y: &y,
                cb: &cb,
                cr: &cr,
            })
            .unwrap()
            .au
        })
        .collect()
}

/// Send one packet per access unit (`pts` = 10 × its index) the way a
/// player does — a refused packet is noted and playback goes on — and
/// return the timestamps of the pictures that came out, with the number
/// of refusals.
fn play(units: &[(usize, Vec<u8>)], threads: usize) -> (Vec<i64>, usize) {
    let params = CodecParameters::video(CodecId::new("h265"));
    let mut dec = make_decoder(&params).unwrap();
    dec.set_execution_context(&ExecutionContext::with_threads(threads));
    let mut shown = Vec::new();
    let mut refused = 0;
    let drain = |dec: &mut dyn Decoder, shown: &mut Vec<i64>| loop {
        match dec.receive_frame() {
            Ok(Frame::Video(v)) => shown.push(v.pts.expect("every packet has a timestamp")),
            Ok(_) => {}
            Err(Error::NeedMore | Error::Eof) => break,
            Err(e) => panic!("receive_frame: {e}"),
        }
    };
    for (i, unit) in units {
        let packet = Packet::new(0, TimeBase::new(1, 1000), unit.clone()).with_pts(*i as i64 * 10);
        refused += usize::from(dec.send_packet(&packet).is_err());
        drain(&mut *dec, &mut shown);
    }
    refused += usize::from(dec.flush().is_err());
    drain(&mut *dec, &mut shown);
    (shown, refused)
}

fn all_but(lost: usize) -> Vec<i64> {
    (0..PICTURES)
        .filter(|&i| i != lost)
        .map(|i| i as i64 * 10)
        .collect()
}

#[test]
fn a_dropped_packet_costs_one_picture() {
    let units: Vec<_> = access_units().into_iter().enumerate().collect();
    for threads in [1, 2, 4] {
        for lost in 1..PICTURES {
            let mut kept = units.clone();
            kept.remove(lost);
            let (shown, _) = play(&kept, threads);
            assert_eq!(shown, all_but(lost), "packet {lost}, {threads} thread(s)");
        }
    }
}

/// The slice header parses and the slice data does not decode: the
/// error only surfaces once the next access unit shows the picture to be
/// complete, and must not take that access unit with it.
#[test]
fn a_picture_that_fails_to_decode_costs_itself_only() {
    let lost = 3;
    let mut units: Vec<_> = access_units().into_iter().enumerate().collect();
    let len = units[lost].1.len();
    units[lost].1.truncate(len - len / 3);
    for threads in [1, 2, 4] {
        let (shown, refused) = play(&units, threads);
        assert_eq!(shown, all_but(lost), "{threads} thread(s)");
        assert_eq!(refused, 1, "{threads} thread(s): the loss is reported once");
    }
}

/// A packet cut inside its first slice header starts no picture; its
/// timestamp must not be handed to a later one.
#[test]
fn a_packet_without_a_picture_keeps_its_timestamp() {
    let lost = 4;
    let mut units: Vec<_> = access_units().into_iter().enumerate().collect();
    units[lost].1.truncate(6);
    for threads in [1, 2] {
        let (shown, _) = play(&units, threads);
        assert_eq!(shown, all_but(lost), "{threads} thread(s)");
    }
}

/// Entered after its IDR picture, a stream has nothing to stand in for
/// the references: still no picture, and an error saying so.
#[test]
fn nothing_is_invented_before_the_first_random_access_point() {
    let units: Vec<_> = access_units().into_iter().enumerate().skip(1).collect();
    let (shown, refused) = play(&units, 1);
    assert!(shown.is_empty(), "{shown:?}");
    assert!(refused > 0);
}
