//! What playback sees of a damaged stream. With the
//! `conceal_missing_references` option, one lost picture costs that
//! picture, not the ones after it, and the others keep their own
//! timestamps. Without it (the default) a picture whose reference is
//! missing is refused with an error, up to the next random access point
//! (see also `missing_reference.rs`).

use oxideav_core::{
    CodecId, CodecParameters, Decoder, Error, ExecutionContext, Frame, Packet, TimeBase,
};
use oxideav_h265::encoder::inter::{LowDelayPEncoder, YuvFrame};
use oxideav_h265::{H265DecoderOptions, make_decoder, make_decoder_with_options};

const W: usize = 64;
const H: usize = 32;
const PICTURES: usize = 8;

/// The registry option that turns loss concealment on.
const CONCEAL: &str = "conceal_missing_references";

/// One Annex B access unit per picture: an IDR, then P pictures each
/// predicted from the one before.
fn access_units() -> Vec<Vec<u8>> {
    access_units_with_idr_at(None)
}

/// [`access_units`] with picture `idr` (if any) coded as a second IDR
/// picture.
fn access_units_with_idr_at(idr: Option<usize>) -> Vec<Vec<u8>> {
    let mut enc = LowDelayPEncoder::new(W, H, 30, 0).unwrap();
    (0..PICTURES)
        .map(|f| {
            if idr == Some(f) {
                enc.force_keyframe();
            }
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

/// [`play_on`] a decoder made with loss concealment on.
fn play(units: &[(usize, Vec<u8>)], threads: usize) -> (Vec<i64>, usize) {
    let mut params = CodecParameters::video(CodecId::new("h265"));
    params.options = params.options.set(CONCEAL, "true");
    let (shown, refusals) = play_on(make_decoder(&params).unwrap(), units, threads);
    (shown, refusals.len())
}

/// Send one packet per access unit (`pts` = 10 × its index) the way a
/// player does — a refused packet is noted and playback goes on — and
/// return the timestamps of the pictures that came out, with the
/// refusals.
fn play_on(
    mut dec: Box<dyn Decoder>,
    units: &[(usize, Vec<u8>)],
    threads: usize,
) -> (Vec<i64>, Vec<String>) {
    dec.set_execution_context(&ExecutionContext::with_threads(threads));
    let mut shown = Vec::new();
    let mut refused = Vec::new();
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
        refused.extend(dec.send_packet(&packet).err().map(|e| e.to_string()));
        drain(&mut *dec, &mut shown);
    }
    refused.extend(dec.flush().err().map(|e| e.to_string()));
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

/// The default is strict: a picture whose reference picture was lost is
/// refused with the missing-reference error, and so is every later one
/// up to the next IDR picture, from which decoding goes on. Concealment
/// has to be asked for, by the registry option or the typed one.
#[test]
fn concealment_is_opt_in() {
    let (lost, idr) = (2, 5);
    let mut units: Vec<_> = access_units_with_idr_at(Some(idr))
        .into_iter()
        .enumerate()
        .collect();
    units.remove(lost);
    let plain = CodecParameters::video(CodecId::new("h265"));

    // Unset, and explicitly off: pictures `lost + 1 .. idr` are refused.
    let strict: Vec<i64> = (0..PICTURES)
        .filter(|i| !(lost..idr).contains(i))
        .map(|i| i as i64 * 10)
        .collect();
    let mut off = plain.clone();
    off.options = off.options.set(CONCEAL, "false");
    let typed_off = H265DecoderOptions::new().with_conceal_missing_references(false);
    for dec in [
        make_decoder(&plain).unwrap(),
        make_decoder(&off).unwrap(),
        make_decoder_with_options(&plain, &typed_off).unwrap(),
    ] {
        let (shown, refused) = play_on(dec, &units, 1);
        assert_eq!(shown, strict);
        assert_eq!(refused.len(), idr - lost - 1, "{refused:?}");
        for e in &refused {
            assert!(e.contains("RefPicList"), "not a missing reference: {e}");
        }
    }

    // On: only the lost picture is missing, and nothing is refused.
    let mut on = plain.clone();
    on.options = on.options.set(CONCEAL, "true");
    let typed_on = H265DecoderOptions::new().with_conceal_missing_references(true);
    for dec in [
        make_decoder(&on).unwrap(),
        make_decoder_with_options(&plain, &typed_on).unwrap(),
    ] {
        let (shown, refused) = play_on(dec, &units, 1);
        assert_eq!(shown, all_but(lost));
        assert!(refused.is_empty(), "{refused:?}");
    }

    // A malformed value is an error, as for every option.
    let mut bad = plain.clone();
    bad.options = bad.options.set(CONCEAL, "maybe");
    assert!(make_decoder(&bad).is_err());
}
