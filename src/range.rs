//! Frame-accurate time lookup and range trimming on a demuxed clip.
//!
//! All times are seconds from the first frame of the clip (not timecode). Everything is resolved
//! from the sample tables, so no frame outside the requested range is ever read or decoded.

use std::ops::Range;

use thiserror::Error;

use crate::demuxer::{
    format_timecode, AudioChunkDescriptor, AudioTrackInfo, NevDemuxedContainer, TimecodeTrackInfo,
};

/// Slack for callers that round times to milliseconds.
const TIME_TOLERANCE_SECS: f64 = 0.0005;

#[derive(Debug, Clone, PartialEq, Error)]
pub enum RangeError {
    #[error("Time {seconds}s is outside the clip (0 to {duration:.3}s)")]
    OutsideClip { seconds: f64, duration: f64 },
    #[error("Range {start}s to {end}s contains no frames")]
    Empty { start: f64, end: f64 },
}

impl NevDemuxedContainer {
    /// Clip duration in seconds, from the video sample table.
    pub fn duration_seconds(&self) -> f64 {
        self.frames
            .last()
            .map_or(0.0, |f| self.ticks_to_seconds(f.pts + f.duration as u64))
    }

    pub fn ticks_to_seconds(&self, ticks: u64) -> f64 {
        ticks as f64 / self.timescale.max(1) as f64
    }

    /// Index of the frame on screen at `seconds`.
    pub fn frame_at_seconds(&self, seconds: f64) -> Result<usize, RangeError> {
        let duration = self.duration_seconds();
        if !(seconds >= 0.0 && seconds <= duration + TIME_TOLERANCE_SECS) || self.frames.is_empty()
        {
            return Err(RangeError::OutsideClip { seconds, duration });
        }
        let after = self
            .frames
            .partition_point(|f| self.ticks_to_seconds(f.pts) <= seconds + TIME_TOLERANCE_SECS);
        Ok(after.saturating_sub(1))
    }

    /// Resolves an in/out pair to frame indices (`end` is exclusive). Both points snap to the nearest
    /// frame boundary, so back-to-back ranges neither overlap nor leave a gap. An out point past the
    /// end of the clip means "until the end".
    pub fn frame_range(
        &self,
        in_seconds: Option<f64>,
        out_seconds: Option<f64>,
    ) -> Result<Range<usize>, RangeError> {
        let duration = self.duration_seconds();
        let start_s = in_seconds.unwrap_or(0.0);
        let end_s = out_seconds.unwrap_or(duration);
        for seconds in [start_s, end_s] {
            if !seconds.is_finite() || seconds < 0.0 {
                return Err(RangeError::OutsideClip { seconds, duration });
            }
        }
        if start_s >= duration {
            return Err(RangeError::OutsideClip {
                seconds: start_s,
                duration,
            });
        }
        // Boundary `i` is the start of frame `i`; it is nearest to `t` once `t` passes the middle of
        // frame `i - 1`.
        let nearest_boundary = |t: f64| {
            self.frames.partition_point(|f| {
                self.ticks_to_seconds(f.pts) + self.ticks_to_seconds(f.duration as u64) / 2.0 <= t
            })
        };
        let range = nearest_boundary(start_s)..nearest_boundary(end_s);
        if range.is_empty() {
            return Err(RangeError::Empty {
                start: start_s,
                end: end_s,
            });
        }
        Ok(range)
    }

    /// Returns a container describing only `range`: frames re-based to time zero, audio cut to the
    /// same span, and the start timecode moved forward. Downstream stages need no range logic.
    pub fn trimmed(&self, range: Range<usize>) -> Self {
        let mut out = self.clone();
        if range == (0..self.frames.len()) {
            return out;
        }
        out.frames = self.frames[range].to_vec();
        let (Some(first), Some(last)) = (out.frames.first(), out.frames.last()) else {
            return out;
        };
        let start_ticks = first.pts;
        let end_ticks = last.pts + last.duration as u64;
        for f in &mut out.frames {
            f.pts -= start_ticks;
        }
        out.duration = end_ticks - start_ticks;

        out.audio_track = self.audio_track.as_ref().and_then(|audio| {
            trim_audio(
                audio,
                self.ticks_to_seconds(start_ticks),
                self.ticks_to_seconds(end_ticks),
            )
        });
        out.timecode_track = self
            .timecode_track
            .as_ref()
            .map(|tc| tc.advanced_by(self.ticks_to_seconds(start_ticks)));
        if let Some(ref tc) = out.timecode_track {
            out.metadata.timecode = Some(tc.timecode_str.clone());
        }
        out
    }
}

impl TimecodeTrackInfo {
    /// Nominal counting rate of the timecode track (which may differ from the video frame rate).
    pub fn frames_per_second(&self) -> f64 {
        self.timescale.max(1) as f64 / self.frame_duration.max(1) as f64
    }

    /// Real elapsed seconds represented by the first timecode value.
    pub fn start_seconds(&self) -> f64 {
        self.frame_number as f64 / self.frames_per_second()
    }

    /// The timecode `seconds` after this one.
    pub fn advanced_by(&self, seconds: f64) -> Self {
        let mut out = self.clone();
        // The small bias keeps exact frame boundaries from rounding down.
        out.frame_number += (seconds * self.frames_per_second() + 0.01).floor() as u32;
        out.timecode_str = format_timecode(out.frame_number, out.num_frames as u32, out.flags);
        out
    }
}

/// Cuts a PCM track to `[start, end)` seconds. Returns `None` if nothing remains or the track is not
/// plain PCM (and so cannot be cut at an arbitrary sample).
fn trim_audio(audio: &AudioTrackInfo, start: f64, end: f64) -> Option<AudioTrackInfo> {
    const PCM: [&[u8; 4]; 7] = [
        b"in24", b"in32", b"sowt", b"twos", b"lpcm", b"raw ", b"fl32",
    ];
    if !PCM.contains(&&audio.codec_fourcc) {
        return None;
    }
    let frame_bytes = audio.channels.max(1) as u64 * (audio.sample_bits as u64 / 8).max(1);
    let rate = audio.sample_rate.max(1) as f64;
    let (from, to) = (
        (start * rate).round() as u64,
        (end * rate).round().max(0.0) as u64,
    );

    let mut chunks = Vec::new();
    let mut cursor = 0u64;
    for chunk in &audio.chunks {
        let len = chunk.byte_size as u64 / frame_bytes;
        let lo = from.clamp(cursor, cursor + len) - cursor;
        let hi = to.clamp(cursor, cursor + len) - cursor;
        if hi > lo {
            chunks.push(AudioChunkDescriptor {
                file_offset: chunk.file_offset + lo * frame_bytes,
                byte_size: ((hi - lo) * frame_bytes) as u32,
                sample_count: (hi - lo) as u32,
            });
        }
        cursor += len;
    }
    if chunks.is_empty() {
        return None;
    }
    Some(AudioTrackInfo {
        total_samples: chunks.iter().map(|c| c.sample_count as u64).sum(),
        chunks,
        ..audio.clone()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demuxer::{build_synthetic_nev, demux_nev_reader, FrameDescriptor};
    use std::io::Cursor;

    /// A Z8-like clip: `n` frames at 120000/1001 fps.
    fn clip(n: usize) -> NevDemuxedContainer {
        let bytes = build_synthetic_nev(8, 8, &[vec![200u16; 64]], [1.0; 4], [150; 4], 800);
        let mut c = demux_nev_reader(&mut Cursor::new(bytes)).unwrap();
        c.timescale = 120_000;
        c.frames = (0..n)
            .map(|i| FrameDescriptor {
                frame_index: i as u32,
                file_offset: i as u64 * 100,
                byte_size: 100,
                pts: i as u64 * 1001,
                duration: 1001,
            })
            .collect();
        c
    }

    #[test]
    fn two_seconds_at_120_fps_is_240_frames() {
        let c = clip(1000);
        assert_eq!(c.frame_range(Some(1.0), Some(3.0)).unwrap(), 120..360);
        assert_eq!(c.frame_range(None, None).unwrap(), 0..1000);
        assert_eq!(c.frame_range(Some(8.0), Some(99.0)).unwrap(), 959..1000);
    }

    #[test]
    fn adjacent_ranges_share_a_boundary() {
        let c = clip(1000);
        for i in 1..700 {
            let t = i as f64 * 0.0113;
            let left = c.frame_range(None, Some(t)).unwrap();
            let right = c.frame_range(Some(t), None).unwrap();
            assert_eq!(left.end, right.start, "at {t}s");
        }
    }

    #[test]
    fn frame_times_round_trip_even_when_rounded_to_milliseconds() {
        let c = clip(500);
        for i in 0..500 {
            let exact = c.ticks_to_seconds(c.frames[i].pts);
            let rounded = (exact * 1000.0).round() / 1000.0;
            assert_eq!(c.frame_at_seconds(exact).unwrap(), i);
            assert_eq!(c.frame_at_seconds(rounded).unwrap(), i);
            assert_eq!(c.frame_range(Some(rounded), None).unwrap().start, i);
        }
    }

    #[test]
    fn bad_ranges_are_rejected() {
        let c = clip(195); // 1.627 s, the length of a real Z8 test clip
        for (a, b) in [
            (Some(-1.0), None),
            (Some(2.0), None),
            (Some(f64::NAN), None),
            (None, Some(f64::INFINITY)),
            (Some(1.0), Some(0.5)),
            (Some(1.0), Some(1.0)),
        ] {
            assert!(c.frame_range(a, b).is_err(), "{a:?}..{b:?}");
        }
        assert!(c.frame_at_seconds(1.7).is_err());
        assert!(c.frame_at_seconds(f64::NAN).is_err());
        assert_eq!(c.frame_at_seconds(c.duration_seconds()).unwrap(), 194);
    }

    #[test]
    fn trimming_moves_audio_and_timecode_with_the_video() {
        let mut c = clip(480);
        c.audio_track = Some(AudioTrackInfo {
            codec_fourcc: *b"in24",
            channels: 2,
            sample_bits: 24,
            sample_rate: 48_000,
            timescale: 48_000,
            total_samples: 192_000,
            chunks: (0..4)
                .map(|i| AudioChunkDescriptor {
                    file_offset: 1_000_000 * (i + 1),
                    byte_size: 48_000 * 6,
                    sample_count: 48_000,
                })
                .collect(),
        });
        // Timecode counting at 30 while the video runs at 120.
        c.timecode_track = Some(TimecodeTrackInfo {
            flags: 0,
            timescale: 30_000,
            frame_duration: 1001,
            num_frames: 30,
            frame_number: 108_000,
            timecode_str: "01:00:00:00".into(),
        });

        let t = c.trimmed(120..360);
        assert_eq!(t.frames.len(), 240);
        assert_eq!(t.frames[0].pts, 0);
        assert_eq!(
            t.frames[0].file_offset, 12_000,
            "still points at the source"
        );
        let audio = t.audio_track.unwrap();
        // 120 frames = 1.001 s = 48048 samples in; 240 frames = 96096 samples long.
        assert_eq!(audio.total_samples, 96_096);
        assert_eq!(audio.chunks[0].file_offset, 2_000_000 + 48 * 6);
        let tc = t.timecode_track.unwrap();
        assert_eq!(tc.frame_number, 108_030);
        assert_eq!(tc.timecode_str, "01:00:01:00");
    }
}
