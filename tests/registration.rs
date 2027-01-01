use oxideav_core::{CodecId, CodecParameters, MediaType, PixelFormat, RuntimeContext};

#[test]
fn both_names_are_video_and_expose_the_default_encoder_layouts() {
    let mut ctx = RuntimeContext::new();
    oxideav_h265::register(&mut ctx);
    for name in ["h265", "hevc"] {
        let id = CodecId::new(name);
        let [imp] = ctx.codecs.implementations(&id) else {
            panic!("expected one implementation of {name}")
        };
        let caps = &imp.caps;
        assert_eq!(caps.media_type, MediaType::Video);
        assert!(caps.encode && caps.decode && caps.lossy && caps.lossless);
        assert_eq!(
            caps.accepted_pixel_formats.first(),
            Some(&PixelFormat::Yuv420P)
        );
        let mut params = CodecParameters::video(id);
        params.width = Some(64);
        params.height = Some(64);
        for &fmt in &caps.accepted_pixel_formats {
            params.pixel_format = Some(fmt);
            ctx.codecs
                .first_encoder(&params)
                .unwrap_or_else(|e| panic!("{name} {fmt:?}: {e}"));
        }
    }
}
