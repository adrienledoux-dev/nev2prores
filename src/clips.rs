//! Finding and describing clips: directory listing, inspection, and proxy/RAW time mapping.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::api_error::{ApiError, ApiResult};
use crate::decoder::{NativeLayout, NativeTicoRawDecoder};
use crate::demuxer::{demux_nev_file, NevDemuxedContainer};

/// Opens a clip, turning failures into structured errors that name the file.
pub fn open_clip(path: &Path) -> ApiResult<NevDemuxedContainer> {
    let with_path = |mut e: ApiError| {
        e.message = format!("{}: {}", path.display(), e.message);
        e
    };
    if path.is_dir() {
        return Err(with_path(ApiError::new(
            "invalid_argument",
            "expected a file, got a directory",
        )));
    }
    demux_nev_file(path).map_err(|e| with_path(ApiError::from(&e)))
}

// ---------------------------------------------------------------------------------------------
// Listing
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct ClipSummary {
    pub path: PathBuf,
    pub size_bytes: u64,
    pub duration_seconds: Option<f64>,
    pub fps: Option<f64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub frame_count: Option<usize>,
    pub proxy_path: Option<PathBuf>,
    /// Set when the clip could not be read; the other clips are still listed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ApiError>,
}

/// Lists every `.nev` in `dir`, sorted by path. Reads only container headers.
pub fn list_clips(dir: &Path, recursive: bool) -> ApiResult<Vec<ClipSummary>> {
    let mut clips = Vec::new();
    // Only the requested folder has to be readable; unreadable subfolders are skipped.
    let entries = std::fs::read_dir(dir).map_err(|e| {
        let mut err = ApiError::from(&e);
        err.message = format!("{}: {}", dir.display(), err.message);
        err
    })?;
    let mut pending = vec![entries];
    while let Some(entries) = pending.pop() {
        for entry in entries.flatten() {
            let path = entry.path();
            // Skips macOS `._NAME.NEV` sidecars and folders such as `.Trashes`.
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                if recursive {
                    pending.extend(std::fs::read_dir(&path));
                }
            } else if has_extension(&path, "nev") {
                clips.push(summarize(path));
            }
        }
    }
    clips.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(clips)
}

fn summarize(path: PathBuf) -> ClipSummary {
    let size_bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
    let proxy_path = find_sibling(&path, "mp4");
    let (clip, error) = match open_clip(&path) {
        Ok(c) => (Some(c), None),
        Err(e) => (None, Some(e)),
    };
    ClipSummary {
        size_bytes,
        duration_seconds: clip.as_ref().map(|c| c.duration_seconds()),
        fps: clip.as_ref().map(|c| c.frame_rate().2),
        width: clip.as_ref().map(|c| c.width),
        height: clip.as_ref().map(|c| c.height),
        frame_count: clip.as_ref().map(|c| c.frames.len()),
        proxy_path,
        error,
        path,
    }
}

fn has_extension(path: &Path, ext: &str) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// Finds the file next to `path` with the same name and extension `ext` in any letter case.
fn find_sibling(path: &Path, ext: &str) -> Option<PathBuf> {
    [ext.to_uppercase(), ext.to_lowercase()]
        .iter()
        .map(|e| path.with_extension(e))
        .find(|p| p.is_file())
}

// ---------------------------------------------------------------------------------------------
// Inspection
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Decodable {
    Native,
    Plugin,
    Unsupported,
}

#[derive(Debug, Clone, Serialize)]
pub struct WhiteBalance {
    pub kelvin: u32,
    /// `camera` (recorded), `estimated` (derived from the recorded gains) or `default` (not in file).
    pub kelvin_source: &'static str,
    /// Recorded `[R, G1, G2, B]` multipliers, or null if the file has none.
    pub gains_rggb: Option<[f32; 4]>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AudioInfo {
    pub fourcc: String,
    pub channels: u16,
    pub bits: u16,
    pub sample_rate: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClipDetails {
    pub path: PathBuf,
    pub size_bytes: u64,
    pub fourcc: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub fps_rational: String,
    pub frame_count: usize,
    pub duration_seconds: f64,
    pub timecode: Option<String>,
    pub timecode_fps: Option<f64>,
    pub bit_depth: u16,
    /// `container`, or `assumed` when the file does not state the sensor bit depth.
    pub bit_depth_source: &'static str,
    pub white_balance: WhiteBalance,
    pub iso: Option<u32>,
    pub shutter: Option<String>,
    pub camera_model: Option<String>,
    pub lens_model: Option<String>,
    pub audio: Option<AudioInfo>,
    pub proxy_path: Option<PathBuf>,
    pub decodable: Decodable,
    pub decodable_reason: String,
    pub warnings: Vec<String>,
}

fn fourcc_string(fourcc: [u8; 4]) -> String {
    String::from_utf8_lossy(&fourcc).into_owned()
}

/// Reports whether the first frame can be decoded, from its header and size alone.
pub fn probe_decodable(path: &Path, clip: &NevDemuxedContainer) -> ApiResult<(Decodable, String)> {
    let Some(frame) = clip.frames.first() else {
        return Ok((Decodable::Unsupported, "The clip has no frames.".into()));
    };
    let mut header = vec![0u8; frame.byte_size.min(16) as usize];
    let mut file = File::open(path).map_err(|e| ApiError::from(&e))?;
    file.seek(SeekFrom::Start(frame.file_offset))
        .and_then(|_| file.read_exact(&mut header))
        .map_err(|e| {
            ApiError::new(
                "invalid_container",
                format!("{}: cannot read the first frame: {e}", path.display()),
            )
            .hint("The file is probably truncated or still being copied.")
        })?;

    let (w, h) = (clip.width as usize, clip.height as usize);
    if let Some(layout) = NativeLayout::identify(&header, frame.byte_size as usize, w, h) {
        return Ok((
            Decodable::Native,
            format!("Frames use the {layout:?} layout, which nev2prores unpacks itself."),
        ));
    }
    if NativeTicoRawDecoder::new().has_external_plugin() {
        return Ok((
            Decodable::Plugin,
            "Compressed camera bitstream; an external libticoraw_bridge.dylib is loaded.".into(),
        ));
    }
    Ok((
        Decodable::Unsupported,
        format!(
            "Compressed camera bitstream ('{}', {} bytes per {w}x{h} frame) and no decoder library \
             is installed.",
            fourcc_string(clip.video_codec_fourcc),
            frame.byte_size
        ),
    ))
}

pub fn inspect_clip(path: &Path) -> ApiResult<ClipDetails> {
    let clip = open_clip(path)?;
    let (decodable, decodable_reason) = probe_decodable(path, &clip)?;
    let (num, den, fps) = clip.frame_rate();
    let meta = &clip.metadata;

    let has_gains = meta.has_tag(&[0x000C]);
    let kelvin_source = if meta.has_tag(&[0x0045]) {
        "camera"
    } else if has_gains {
        "estimated"
    } else {
        "default"
    };
    let mut warnings = Vec::new();
    if !has_gains {
        warnings.push(
            "No white balance found in the file: colour uses built-in defaults, so check the result \
             or pass kelvin/tint."
                .to_string(),
        );
    }
    if !meta.has_tag(&[0x003D]) {
        warnings.push("No sensor black level found in the file: a default is used.".to_string());
    }

    Ok(ClipDetails {
        size_bytes: std::fs::metadata(path).map_or(0, |m| m.len()),
        fourcc: fourcc_string(clip.video_codec_fourcc),
        width: clip.width,
        height: clip.height,
        fps,
        fps_rational: format!("{num}/{den}"),
        frame_count: clip.frames.len(),
        duration_seconds: clip.duration_seconds(),
        timecode: clip.timecode_track.as_ref().map(|t| t.timecode_str.clone()),
        timecode_fps: clip.timecode_track.as_ref().map(|t| t.frames_per_second()),
        bit_depth: clip.bit_depth,
        bit_depth_source: if clip.bit_depth_recorded {
            "container"
        } else {
            "assumed"
        },
        white_balance: WhiteBalance {
            kelvin: meta.color_temperature_kelvin,
            kelvin_source,
            gains_rggb: has_gains.then(|| meta.rggb_wb_gains()),
        },
        iso: meta.has_tag(&[0x0002, 0x8827]).then_some(meta.iso_speed),
        shutter: meta.has_tag(&[0x829A]).then(|| meta.shutter_display()),
        camera_model: meta.has_tag(&[0x0110]).then(|| meta.camera_model.clone()),
        lens_model: meta
            .has_tag(&[0x0084, 0xA434])
            .then(|| meta.lens_model.clone()),
        audio: clip.audio_track.as_ref().map(|a| AudioInfo {
            fourcc: fourcc_string(a.codec_fourcc),
            channels: a.channels,
            bits: a.sample_bits,
            sample_rate: a.sample_rate,
        }),
        proxy_path: find_sibling(path, "mp4"),
        decodable,
        decodable_reason,
        warnings,
        path: path.to_path_buf(),
    })
}

// ---------------------------------------------------------------------------------------------
// Proxy -> RAW time mapping
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MappingBasis {
    /// Same frame count and rate: proxy frame N is RAW frame N.
    FrameIndex,
    /// Different lengths, aligned by both files' timecode.
    Timecode,
    /// Nothing else to go on: both files are assumed to start at the same instant.
    ElapsedTime,
}

#[derive(Debug, Clone, Serialize)]
pub struct TrackComparison {
    pub proxy_frames: usize,
    pub source_frames: usize,
    pub proxy_fps: f64,
    pub source_fps: f64,
    pub proxy_timecode: Option<String>,
    pub source_timecode: Option<String>,
    /// Null when either file has no timecode track.
    pub timecode_match: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProxyMapping {
    pub source_path: PathBuf,
    pub proxy_frame: usize,
    pub source_frame: usize,
    /// Exact start time of `source_frame`; pass it on as an in/out point.
    pub source_seconds: f64,
    pub source_timecode: Option<String>,
    pub basis: MappingBasis,
    /// `exact` or `approximate`.
    pub confidence: &'static str,
    pub comparison: TrackComparison,
    pub warnings: Vec<String>,
}

/// Maps a time on the camera proxy to the matching frame of the `.nev` next to it.
pub fn proxy_to_source_time(proxy_path: &Path, seconds: f64) -> ApiResult<ProxyMapping> {
    let proxy = open_clip(proxy_path)?;
    let source_path = find_sibling(proxy_path, "nev").ok_or_else(|| {
        ApiError::new(
            "source_not_found",
            format!(
                "No .nev with the same name next to {}",
                proxy_path.display()
            ),
        )
        .hint("The proxy and the RAW clip must be in the same folder and share a file name.")
    })?;
    let source = open_clip(&source_path)?;
    map_time(source_path, &proxy, &source, seconds)
}

fn map_time(
    source_path: PathBuf,
    proxy: &NevDemuxedContainer,
    source: &NevDemuxedContainer,
    seconds: f64,
) -> ApiResult<ProxyMapping> {
    let proxy_frame = proxy.frame_at_seconds(seconds)?;
    if source.frames.is_empty() {
        return Err(ApiError::new("invalid_container", "The .nev has no frames"));
    }
    let (proxy_fps, source_fps) = (proxy.frame_rate().2, source.frame_rate().2);
    let timecodes = proxy
        .timecode_track
        .as_ref()
        .zip(source.timecode_track.as_ref());
    let tc_offset = timecodes.map(|(p, s)| p.start_seconds() - s.start_seconds());
    // One count of the coarser timecode track is the best either can resolve.
    let tc_step = timecodes.map_or(0.0, |(p, s)| {
        1.0 / p.frames_per_second().min(s.frames_per_second())
    });
    let timecode_match = tc_offset.map(|d| d.abs() < tc_step);

    let same_frames =
        proxy.frames.len() == source.frames.len() && (proxy_fps / source_fps - 1.0).abs() < 0.001;
    let mut warnings = Vec::new();
    let mut confidence = "approximate";
    let proxy_seconds = proxy.ticks_to_seconds(proxy.frames[proxy_frame].pts);

    let (basis, source_frame) = if same_frames {
        if timecode_match == Some(false) {
            warnings.push(
                "Frame counts match but start timecodes differ; mapped by frame number.".into(),
            );
        } else {
            confidence = "exact";
        }
        (MappingBasis::FrameIndex, proxy_frame)
    } else {
        let aligned = tc_offset
            .map(|d| proxy_seconds + d)
            .filter(|t| *t > -tc_step)
            .and_then(|t| source.frame_at_seconds(t.max(0.0)).ok());
        warnings.push(format!(
            "Proxy and RAW differ in length or rate ({} frames at {proxy_fps:.3} fps, {} frames at \
             {source_fps:.3} fps).",
            proxy.frames.len(),
            source.frames.len()
        ));
        match aligned {
            Some(frame) => (MappingBasis::Timecode, frame),
            None => {
                warnings.push(
                    "No usable timecode in both files; assumed both start at the same instant."
                        .into(),
                );
                let frame = source.frame_at_seconds(proxy_seconds).map_err(|e| {
                    ApiError::from(e).hint("This proxy time is past the end of the RAW clip.")
                })?;
                (MappingBasis::ElapsedTime, frame)
            }
        }
    };

    let source_seconds = source.ticks_to_seconds(source.frames[source_frame].pts);
    let start_tc =
        |c: &NevDemuxedContainer| c.timecode_track.as_ref().map(|t| t.timecode_str.clone());
    Ok(ProxyMapping {
        source_path,
        proxy_frame,
        source_frame,
        source_seconds,
        source_timecode: source
            .timecode_track
            .as_ref()
            .map(|t| t.advanced_by(source_seconds).timecode_str),
        basis,
        confidence,
        comparison: TrackComparison {
            proxy_frames: proxy.frames.len(),
            source_frames: source.frames.len(),
            proxy_fps,
            source_fps,
            proxy_timecode: start_tc(proxy),
            source_timecode: start_tc(source),
            timecode_match,
        },
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demuxer::{build_synthetic_nev, build_synthetic_nev_with_bit_depth};
    use tempfile::tempdir;

    fn nev_bytes(frames: usize) -> Vec<u8> {
        let frame = vec![1000u16; 128 * 72];
        build_synthetic_nev(
            128,
            72,
            &vec![frame; frames],
            [1.9, 1.4, 1.0, 1.0],
            [150; 4],
            800,
        )
    }

    /// Makes a container look like a camera clip by breaking the synthetic frame headers.
    fn make_opaque(mut bytes: Vec<u8>) -> Vec<u8> {
        while let Some(at) = bytes.windows(4).position(|w| w == b"TICO") {
            bytes[at..at + 4].copy_from_slice(b"\xAB\xCD\xEF\x01");
        }
        bytes
    }

    #[test]
    fn lists_clips_with_proxies_and_survives_broken_files() {
        let dir = tempdir().unwrap();
        let sub = dir.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(dir.path().join("B.NEV"), nev_bytes(3)).unwrap();
        std::fs::write(dir.path().join("B.MP4"), b"proxy").unwrap();
        std::fs::write(dir.path().join("A.nev"), b"garbage!!").unwrap();
        std::fs::write(dir.path().join("._B.NEV"), b"appledouble").unwrap();
        std::fs::write(sub.join("C.nev"), nev_bytes(2)).unwrap();

        let flat = list_clips(dir.path(), false).unwrap();
        assert_eq!(flat.len(), 2);
        assert!(flat[0].error.is_some() && flat[0].fps.is_none());
        assert_eq!(flat[1].frame_count, Some(3));
        assert_eq!(flat[1].proxy_path, Some(dir.path().join("B.MP4")));
        assert_eq!(list_clips(dir.path(), true).unwrap().len(), 3);
        assert_eq!(
            list_clips(&dir.path().join("nope"), false)
                .unwrap_err()
                .code,
            "file_not_found"
        );
    }

    #[test]
    fn inspects_native_and_camera_bitstreams() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("A.nev");
        let frame = vec![1000u16; 128 * 72];
        for bits in [12, 14] {
            let bytes = build_synthetic_nev_with_bit_depth(
                128,
                72,
                bits,
                std::slice::from_ref(&frame),
                [1.9, 1.4, 1.0, 1.0],
                [150; 4],
                800,
            );
            std::fs::write(&path, bytes).unwrap();
            let info = inspect_clip(&path).unwrap();
            assert_eq!(info.decodable, Decodable::Native);
            assert_eq!((info.bit_depth, info.bit_depth_source), (bits, "container"));
            assert_eq!(info.iso, Some(800));
            assert_eq!(info.white_balance.kelvin_source, "estimated");
            assert_eq!(info.camera_model, None, "defaults are not camera data");
            assert_eq!(info.timecode.as_deref(), Some("01:00:00:00"));
        }

        std::fs::write(&path, make_opaque(nev_bytes(2))).unwrap();
        let info = inspect_clip(&path).unwrap();
        assert_eq!(info.decodable, Decodable::Unsupported);
        assert!(info.decodable_reason.contains("no decoder library"));
    }

    fn map(proxy: &NevDemuxedContainer, source: &NevDemuxedContainer, s: f64) -> ProxyMapping {
        map_time("X.NEV".into(), proxy, source, s).unwrap()
    }

    fn clip(frames: usize) -> NevDemuxedContainer {
        crate::demuxer::demux_nev_reader(&mut std::io::Cursor::new(nev_bytes(frames))).unwrap()
    }

    #[test]
    fn proxy_mapping_picks_the_strongest_evidence() {
        let source = clip(48);
        let m = map(&source, &source, 1.0);
        assert_eq!((m.basis, m.confidence), (MappingBasis::FrameIndex, "exact"));
        assert_eq!((m.proxy_frame, m.source_frame), (23, 23));
        assert_eq!(m.comparison.timecode_match, Some(true));
        assert_eq!(m.source_timecode.as_deref(), Some("01:00:00:23"));

        // Same frames, conflicting timecode: still by frame, but flagged.
        let mut shifted = source.clone();
        shifted.timecode_track = Some(source.timecode_track.as_ref().unwrap().advanced_by(5.0));
        let m = map(&shifted, &source, 1.0);
        assert_eq!((m.source_frame, m.confidence), (23, "approximate"));
        assert_eq!(m.warnings.len(), 1);

        // The proxy starts 10 frames into the RAW clip.
        let late = source.trimmed(10..40);
        let m = map(&late, &source, 0.0);
        assert_eq!((m.basis, m.source_frame), (MappingBasis::Timecode, 10));

        let mut no_tc = late.clone();
        no_tc.timecode_track = None;
        let m = map(&no_tc, &source, 0.0);
        assert_eq!((m.basis, m.source_frame), (MappingBasis::ElapsedTime, 0));

        assert_eq!(
            map_time("X".into(), &source, &source, 99.0)
                .unwrap_err()
                .code,
            "invalid_range"
        );
    }

    #[test]
    fn proxy_without_raw_clip_is_reported() {
        let dir = tempdir().unwrap();
        let proxy = dir.path().join("A.MP4");
        std::fs::write(&proxy, nev_bytes(1)).unwrap();
        assert_eq!(
            proxy_to_source_time(&proxy, 0.0).unwrap_err().code,
            "source_not_found"
        );
    }
}
