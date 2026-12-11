//! A saved clip read back for playing in the app: GIF frames, or an MP4's
//! H.264 track decoded with OpenH264.

use std::io::BufReader;
use std::path::Path;

use image::AnimationDecoder;
use openh264::OpenH264API;
use openh264::decoder::{DecodedYUV, Decoder, DecoderConfig};
use openh264::formats::YUVSource;

/// Frames past this many are left out (about 25 s at 24 fps): each frame of
/// a 720p clip takes 3.6 MB in memory.
pub const MAX_FRAMES: usize = 600;

/// A clip's frames, ready to show.
#[derive(Clone, Debug)]
pub struct Playback {
    pub fps: f32,
    pub width: u32,
    pub height: u32,
    /// RGBA, `width × height × 4` bytes each.
    pub frames: Vec<Vec<u8>>,
}

/// An animated GIF's frames; its speed from the first frame's delay.
pub fn read_gif(path: &Path) -> Result<Playback, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let decoder =
        image::codecs::gif::GifDecoder::new(BufReader::new(file)).map_err(|e| e.to_string())?;
    let mut fps = 16.0;
    let mut frames = Vec::new();
    let (mut width, mut height) = (0, 0);
    for (index, frame) in decoder.into_frames().take(MAX_FRAMES).enumerate() {
        let frame = frame.map_err(|e| e.to_string())?;
        if index == 0 {
            let (n, d) = frame.delay().numer_denom_ms();
            if n > 0 {
                #[allow(clippy::cast_precision_loss)] // small delays
                let ms = n as f32 / d.max(1) as f32;
                fps = 1000.0 / ms;
            }
        }
        let buffer = frame.into_buffer();
        (width, height) = buffer.dimensions();
        frames.push(buffer.into_raw());
    }
    finish(fps, width, height, frames)
}

/// An MP4's H.264 track, decoded frame by frame.
pub fn read_mp4(path: &Path, h264: OpenH264API) -> Result<Playback, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    let mut mp4 =
        mp4::Mp4Reader::read_header(BufReader::new(file), size).map_err(|e| e.to_string())?;
    let track = mp4
        .tracks()
        .values()
        .find(|t| matches!(t.media_type(), Ok(mp4::MediaType::H264)))
        .ok_or("the video has no H.264 track")?;
    let id = track.track_id();
    #[allow(clippy::cast_possible_truncation)] // frame rates are small
    let fps = track.frame_rate() as f32;
    let mut setup = Vec::new();
    for unit in [
        track.sequence_parameter_set(),
        track.picture_parameter_set(),
    ] {
        setup.extend_from_slice(&START);
        setup.extend_from_slice(unit.map_err(|e| e.to_string())?);
    }
    let count = mp4.sample_count(id).map_err(|e| e.to_string())?;
    let mut decoder =
        Decoder::with_api_config(h264, DecoderConfig::new()).map_err(|e| e.to_string())?;
    let mut frames = Vec::new();
    let (mut width, mut height) = (0, 0);
    let mut keep = |yuv: &DecodedYUV<'_>, frames: &mut Vec<Vec<u8>>| {
        let (w, h) = yuv.dimensions();
        let mut rgba = vec![0; w * h * 4];
        yuv.write_rgba8(&mut rgba);
        #[allow(clippy::cast_possible_truncation)] // video sides fit u32
        {
            (width, height) = (w as u32, h as u32);
        }
        frames.push(rgba);
    };
    for sample_id in 1..=count {
        if frames.len() >= MAX_FRAMES {
            break;
        }
        let Some(sample) = mp4.read_sample(id, sample_id).map_err(|e| e.to_string())? else {
            continue;
        };
        let mut packet = if sample_id == 1 {
            setup.clone()
        } else {
            Vec::new()
        };
        annex_b(&sample.bytes, &mut packet);
        if let Some(yuv) = decoder.decode(&packet).map_err(|e| e.to_string())? {
            keep(&yuv, &mut frames);
        }
    }
    for yuv in decoder.flush_remaining().map_err(|e| e.to_string())? {
        if frames.len() < MAX_FRAMES {
            keep(&yuv, &mut frames);
        }
    }
    finish(fps, width, height, frames)
}

const START: [u8; 4] = [0, 0, 0, 1];

/// MP4 keeps NAL units behind 4-byte lengths; the decoder wants them behind
/// start codes.
fn annex_b(mut avcc: &[u8], out: &mut Vec<u8>) {
    while avcc.len() >= 4 {
        let len = u32::from_be_bytes([avcc[0], avcc[1], avcc[2], avcc[3]]) as usize;
        let unit = &avcc[4..];
        let Some(unit) = unit.get(..len) else {
            break;
        };
        out.extend_from_slice(&START);
        out.extend_from_slice(unit);
        avcc = &avcc[4 + len..];
    }
}

fn finish(fps: f32, width: u32, height: u32, frames: Vec<Vec<u8>>) -> Result<Playback, String> {
    if frames.is_empty() {
        return Err("the video has no frames".to_owned());
    }
    let fps = if fps.is_finite() && fps > 0.0 {
        fps.min(120.0)
    } else {
        16.0
    };
    Ok(Playback {
        fps,
        width,
        height,
        frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use picasso_engine::{Clip, Image};

    fn clip(frames: usize) -> Clip {
        Clip {
            frames: (0..frames)
                .map(|i| {
                    #[allow(clippy::cast_possible_truncation)]
                    let shade = (i * 40) as u8;
                    Image {
                        width: 64,
                        height: 48,
                        channels: 3,
                        pixels: vec![shade; 64 * 48 * 3],
                    }
                })
                .collect(),
            fps: 8,
            audio: None,
        }
    }

    #[test]
    fn lengths_become_start_codes() {
        let mut out = Vec::new();
        annex_b(&[0, 0, 0, 2, 9, 8, 0, 0, 0, 1, 7], &mut out);
        assert_eq!(out, [0, 0, 0, 1, 9, 8, 0, 0, 0, 1, 7]);
    }

    #[test]
    fn a_saved_gif_plays_back_every_frame() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("clip.gif");
        super::super::gif::write(&path, &clip(5)).unwrap();
        let played = read_gif(&path).unwrap();
        assert_eq!(played.frames.len(), 5);
        assert_eq!((played.width, played.height), (64, 48));
        assert!((played.fps - 8.0).abs() < 0.5);
    }

    /// An MP4 we saved plays back with every frame, size and speed.
    #[test]
    #[ignore = "needs Cisco's OpenH264 build"]
    fn a_saved_mp4_plays_back_every_frame() {
        let lib = std::env::var("PICASSO_TEST_OPENH264").unwrap();
        let open = || OpenH264API::from_blob_path(&lib).unwrap();
        let mut clip = clip(33);
        for f in &mut clip.frames {
            f.width = 320;
            f.height = 192;
            f.pixels.resize(320 * 192 * 3, 0);
        }
        clip.fps = 16;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("clip.mp4");
        super::super::mp4::write(&path, &clip, open()).unwrap();
        let played = read_mp4(&path, open()).unwrap();
        assert_eq!(played.frames.len(), 33);
        assert_eq!((played.width, played.height), (320, 192));
        assert!((played.fps - 16.0).abs() < 0.5);
        assert_eq!(played.frames[0].len(), 320 * 192 * 4);
    }
}
