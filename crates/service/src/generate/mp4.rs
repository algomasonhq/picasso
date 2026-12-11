//! A clip → H.264 MP4 that every player opens.

use std::io::{BufWriter, Write};
use std::path::Path;

use muxide::api::{MuxerBuilder, VideoCodec};
use openh264::OpenH264API;
use openh264::encoder::{BitRate, Encoder, EncoderConfig, FrameRate, FrameType};
use openh264::formats::{RgbSliceU8, YUVBuffer};
use picasso_engine::{Clip, Image};

/// Bits per second per pixel per frame: high enough that motion stays clean.
const BITS_PER_PIXEL: f64 = 0.15;

/// Writes `clip` to `path` as an MP4, encoded with `h264`.
pub fn write(path: &Path, clip: &Clip, h264: OpenH264API) -> Result<(), String> {
    let first = clip.frames.first().ok_or("the clip has no frames")?;
    // H.264 wants even sides; the models make multiples of 16 anyway.
    let (width, height) = (first.width & !1, first.height & !1);
    let fps = clip.fps.max(1);
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut muxer = MuxerBuilder::new(BufWriter::new(file))
        .video(VideoCodec::H264, width, height, f64::from(fps))
        .with_fast_start(true)
        .build()
        .map_err(|e| e.to_string())?;
    let mut encoder = encoder(h264, width, height, fps)?;
    let mut bytes = Vec::new();
    for (index, frame) in clip.frames.iter().enumerate() {
        let rgb = rgb(frame, width, height);
        let yuv =
            YUVBuffer::from_rgb8_source(RgbSliceU8::new(&rgb, (width as usize, height as usize)));
        let stream = encoder.encode(&yuv).map_err(|e| e.to_string())?;
        let keyframe = matches!(stream.frame_type(), FrameType::IDR | FrameType::I);
        bytes.clear();
        stream.write_vec(&mut bytes);
        if bytes.is_empty() {
            return Err(format!("the encoder dropped frame {index}"));
        }
        #[allow(clippy::cast_precision_loss)]
        let pts = index as f64 / f64::from(fps);
        muxer
            .write_video(pts, &bytes, keyframe)
            .map_err(|e| e.to_string())?;
    }
    muxer.finish_in_place().map_err(|e| e.to_string())?;
    muxer.into_writer().flush().map_err(|e| e.to_string())
}

fn encoder(h264: OpenH264API, width: u32, height: u32, fps: u32) -> Result<Encoder, String> {
    let bits = f64::from(width) * f64::from(height) * f64::from(fps) * BITS_PER_PIXEL;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    // Rate control may otherwise drop frames on fast motion, which makes
    // the clip shorter than the one rendered.
    let config = EncoderConfig::new()
        .bitrate(BitRate::from_bps(bits as u32))
        .max_frame_rate(FrameRate::from_hz(fps as f32))
        .skip_frames(false);
    Encoder::with_api_config(h264, config).map_err(|e| e.to_string())
}

/// The frame as tightly packed RGB, cropped to `width`×`height`.
fn rgb(frame: &Image, width: u32, height: u32) -> Vec<u8> {
    let channels = usize::from(frame.channels.max(1));
    let row = frame.width as usize * channels;
    let mut out = Vec::with_capacity(width as usize * height as usize * 3);
    for y in 0..height as usize {
        let line = &frame.pixels[y * row..y * row + width as usize * channels];
        for px in line.chunks_exact(channels) {
            out.extend_from_slice(&match px {
                [g] | [g, _] => [*g, *g, *g],
                [r, g, b, ..] => [*r, *g, *b],
                [] => [0; 3],
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs Cisco's build: `PICASSO_TEST_OPENH264=/path/to/libopenh264…`.
    #[test]
    #[ignore = "needs Cisco's OpenH264 build"]
    fn a_short_clip_becomes_an_mp4() {
        let lib = std::env::var("PICASSO_TEST_OPENH264").unwrap();
        let h264 = OpenH264API::from_blob_path(lib).unwrap();
        let frames = (0..8u8)
            .map(|i| Image {
                width: 64,
                height: 48,
                channels: 3,
                pixels: vec![i * 30; 64 * 48 * 3],
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("clip.mp4");
        write(
            &path,
            &Clip {
                frames,
                fps: 8,
                audio: None,
            },
            h264,
        )
        .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[4..8], b"ftyp");
        assert!(bytes.windows(4).any(|w| w == b"moov"));
    }

    /// Fast motion at a tight bitrate: every frame is still written.
    #[test]
    #[ignore = "needs Cisco's OpenH264 build"]
    fn fast_motion_keeps_every_frame() {
        let lib = std::env::var("PICASSO_TEST_OPENH264").unwrap();
        let h264 = OpenH264API::from_blob_path(lib).unwrap();
        let mut seed = 1u32;
        let frames = (0..33)
            .map(|_| Image {
                width: 832,
                height: 480,
                channels: 3,
                pixels: (0..832 * 480 * 3)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 24) as u8
                    })
                    .collect(),
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("noise.mp4");
        write(
            &path,
            &Clip {
                frames,
                fps: 16,
                audio: None,
            },
            h264,
        )
        .unwrap();
    }
}
