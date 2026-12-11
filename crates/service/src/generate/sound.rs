//! Sound files: WAV read and written here; other formats, and putting sound
//! into an MP4, go through ffmpeg when it is installed (it is optional).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use picasso_engine::Audio;

/// Rate ffmpeg converts other formats to: what the voice encoders hear.
const DECODE_RATE: u32 = 16_000;

/// ffmpeg on the `PATH`, if installed.
#[must_use]
pub fn ffmpeg() -> Option<PathBuf> {
    let name = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(name))
        .find(|p| p.is_file())
}

/// A sound file's samples: WAV directly, anything else with ffmpeg.
pub fn read(path: &Path, ffmpeg: Option<&Path>) -> Result<Audio, String> {
    let is_wav = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if is_wav {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        return parse_wav(&bytes).map_err(|e| format!("{}: {e}", path.display()));
    }
    let ffmpeg = ffmpeg.ok_or_else(|| {
        format!(
            "{}: only WAV can be read without ffmpeg; install ffmpeg or convert it to WAV",
            path.display()
        )
    })?;
    decode(ffmpeg, path)
}

/// Any sound (or video's sound) as mono floats at [`DECODE_RATE`].
fn decode(ffmpeg: &Path, path: &Path) -> Result<Audio, String> {
    let rate = DECODE_RATE.to_string();
    let out = Command::new(ffmpeg)
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-vn", "-f", "f32le", "-ac", "1", "-ar", &rate, "pipe:1"])
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("ffmpeg: {e}"))?;
    if !out.status.success() {
        let why = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "ffmpeg can't read {}: {}",
            path.display(),
            why.trim()
        ));
    }
    let samples: Vec<f32> = out
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if samples.is_empty() {
        return Err(format!("{} has no sound", path.display()));
    }
    Ok(Audio {
        sample_rate: DECODE_RATE,
        channels: 1,
        samples,
    })
}

/// PCM 8/16/24/32-bit and 32-bit float WAV.
fn parse_wav(bytes: &[u8]) -> Result<Audio, String> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let mut format = None;
    let mut data = None;
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let len = u32::from_le_bytes([bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]])
            as usize;
        let body = &bytes[at + 8..(at + 8 + len).min(bytes.len())];
        match id {
            b"fmt " if body.len() >= 16 => format = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        at += 8 + len + (len & 1);
    }
    let format = format.ok_or("the WAV has no format")?;
    let data = data.ok_or("the WAV has no sound")?;
    let u16_at = |i: usize| u16::from_le_bytes([format[i], format[i + 1]]);
    let mut tag = u16_at(0);
    let channels = u16_at(2);
    let sample_rate = u32::from_le_bytes([format[4], format[5], format[6], format[7]]);
    let bits = u16_at(14);
    if tag == 0xFFFE && format.len() >= 26 {
        // WAVE_FORMAT_EXTENSIBLE: the real format leads the sub-format GUID.
        tag = u16_at(24);
    }
    let samples: Vec<f32> = match (tag, bits) {
        (1, 8) => data
            .iter()
            .map(|&b| (f32::from(b) - 128.0) / 128.0)
            .collect(),
        (1, 16) => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
            .collect(),
        (1, 24) => data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|b| {
                #[allow(clippy::cast_precision_loss)] // 24-bit fits f32's mantissa
                let v = (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32;
                v / 8_388_608.0
            })
            .collect(),
        (1, 32) => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| {
                #[allow(clippy::cast_precision_loss)]
                let v = i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32;
                v / 2_147_483_648.0
            })
            .collect(),
        (3, 32) => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        _ => return Err(format!("WAV format {tag} at {bits} bits isn't supported")),
    };
    if channels == 0 || sample_rate == 0 || samples.is_empty() {
        return Err("the WAV has no sound".into());
    }
    let whole = samples.len() - samples.len() % usize::from(channels);
    let mut samples = samples;
    samples.truncate(whole);
    Ok(Audio {
        sample_rate,
        channels,
        samples,
    })
}

/// Writes 16-bit PCM WAV, which every player opens.
pub fn write_wav(path: &Path, audio: &Audio) -> Result<(), String> {
    let channels = audio.channels.max(1);
    let data_len = u32::try_from(audio.samples.len() * 2).map_err(|_| "the sound is too long")?;
    let block = channels * 2;
    let mut out = Vec::with_capacity(44 + audio.samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&audio.sample_rate.to_le_bytes());
    out.extend_from_slice(&(audio.sample_rate * u32::from(block)).to_le_bytes());
    out.extend_from_slice(&block.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in &audio.samples {
        #[allow(clippy::cast_possible_truncation)] // clamped to i16's range
        let v = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    let mut file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    file.write_all(&out)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Puts `sound` into `video` (an MP4 without sound), in place.
pub fn mux(ffmpeg: &Path, video: &Path, sound: &Path) -> Result<(), String> {
    let joined = video.with_extension("sound.mp4");
    let out = Command::new(ffmpeg)
        .args(["-v", "error", "-nostdin", "-y", "-i"])
        .arg(video)
        .arg("-i")
        .arg(sound)
        .args([
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
        ])
        .args(["-shortest", "-movflags", "+faststart"])
        .arg(&joined)
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("ffmpeg: {e}"))?;
    if !out.status.success() {
        let _ = std::fs::remove_file(&joined);
        let why = String::from_utf8_lossy(&out.stderr);
        return Err(format!("ffmpeg couldn't add the sound: {}", why.trim()));
    }
    std::fs::rename(&joined, video).map_err(|e| format!("{}: {e}", video.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone() -> Audio {
        Audio {
            sample_rate: 8_000,
            channels: 2,
            samples: (0..1_600)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let t = i as f32;
                    (t / 10.0).sin() * 0.5
                })
                .collect(),
        }
    }

    #[test]
    fn a_written_wav_reads_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tone.wav");
        let audio = tone();
        write_wav(&path, &audio).unwrap();
        let back = read(&path, None).unwrap();
        assert_eq!((back.sample_rate, back.channels), (8_000, 2));
        assert_eq!(back.samples.len(), audio.samples.len());
        let worst = audio
            .samples
            .iter()
            .zip(&back.samples)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(worst < 1e-3, "{worst}");
    }

    #[test]
    fn other_formats_need_ffmpeg() {
        let err = read(Path::new("/no/such/voice.mp3"), None).unwrap_err();
        assert!(err.contains("ffmpeg"), "{err}");
    }

    #[test]
    fn float_wavs_read() {
        let mut bytes = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&3u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&16_000u32.to_le_bytes());
        bytes.extend_from_slice(&64_000u32.to_le_bytes());
        bytes.extend_from_slice(&4u16.to_le_bytes());
        bytes.extend_from_slice(&32u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&0.25f32.to_le_bytes());
        bytes.extend_from_slice(&(-0.5f32).to_le_bytes());
        let audio = parse_wav(&bytes).unwrap();
        assert_eq!(audio.samples, vec![0.25, -0.5]);
    }

    /// With ffmpeg installed: an MP3 is read, and sound goes into an MP4.
    #[test]
    #[ignore = "needs ffmpeg"]
    fn ffmpeg_reads_and_muxes() {
        let ffmpeg = ffmpeg().expect("ffmpeg on PATH");
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("tone.wav");
        write_wav(&wav, &tone()).unwrap();
        let mp3 = dir.path().join("tone.mp3");
        let made = Command::new(&ffmpeg)
            .args(["-v", "error", "-y", "-i"])
            .arg(&wav)
            .arg(&mp3)
            .status()
            .unwrap();
        assert!(made.success());
        let audio = read(&mp3, Some(&ffmpeg)).unwrap();
        assert_eq!((audio.sample_rate, audio.channels), (DECODE_RATE, 1));
        assert!((audio.seconds() - 0.1).abs() < 0.05, "{}", audio.seconds());
    }
}
