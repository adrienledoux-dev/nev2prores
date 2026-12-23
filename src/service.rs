//! Transcode jobs and frame rendering behind the MCP server and the CLI `--json` mode.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use half::f16;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::api_error::{ApiError, ApiResult};
use crate::clips::{open_clip, probe_decodable, Decodable};
use crate::decoder::{DecoderError, NativeTicoRawDecoder, TicoRawDecoder};
use crate::demuxer::DemuxError;
use crate::encoder::{EncoderError, ProResCodec};
use crate::jobs::{JobQueue, ProgressFn};
use crate::lut::CubeLut3D;
use crate::metadata::nlog_to_display_gamma;
use crate::metal_pipeline::{
    ColorPipelineParams, MetalColorPipeline, MetalPipelineError, ScaleMode,
};
use crate::range::RangeError;
use crate::{transcode_nev_file_with_progress, TranscodeError, TranscodeOptions, TranscodeReport};

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum CodecName {
    /// 12-bit 4:4:4, highest ProRes data rate.
    Prores4444xq,
    /// 12-bit 4:4:4.
    Prores4444,
    /// 10-bit 4:2:2, the usual choice for editing.
    Prores422hq,
    /// Uncompressed 16-bit (b64a). Very large files.
    Raw16,
}

impl From<CodecName> for ProResCodec {
    fn from(c: CodecName) -> Self {
        match c {
            CodecName::Prores4444xq => ProResCodec::ProRes4444XQ,
            CodecName::Prores4444 => ProResCodec::ProRes4444,
            CodecName::Prores422hq => ProResCodec::ProRes422HQ,
            CodecName::Raw16 => ProResCodec::Uncompressed16Bit,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ScaleName {
    #[default]
    Full,
    Half,
}

impl From<ScaleName> for ScaleMode {
    fn from(s: ScaleName) -> Self {
        match s {
            ScaleName::Full => ScaleMode::Full,
            ScaleName::Half => ScaleMode::Half,
        }
    }
}

/// One clip to transcode.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TranscodeRequest {
    /// Path of the .nev clip.
    pub path: PathBuf,
    /// Folder for the output files; created if missing.
    pub out_dir: PathBuf,
    pub codec: CodecName,
    /// In point in seconds from the first frame. Default: start of the clip.
    #[serde(default)]
    pub in_seconds: Option<f64>,
    /// Out point in seconds from the first frame, exclusive. Default: end of the clip.
    #[serde(default)]
    pub out_seconds: Option<f64>,
    /// Target white balance in Kelvin (1667 to 25000). Default: as shot.
    #[serde(default)]
    pub kelvin: Option<u32>,
    /// Green/magenta shift (-50 to 50).
    #[serde(default)]
    pub tint: Option<f32>,
    /// Exposure change in stops (-10 to 10).
    #[serde(default)]
    pub ev: Option<f32>,
    /// Output resolution. Default: full.
    #[serde(default)]
    pub scale: ScaleName,
    /// N-Log to Rec.709 3D .cube LUT to bake into the picture. The output is then tagged Rec.709
    /// instead of N-Log. Leave out to keep gradable N-Log.
    #[serde(default)]
    pub lut_path: Option<PathBuf>,
    /// Also write a Final Cut Pro .fcpxml next to the .mov.
    #[serde(default)]
    pub fcpxml: bool,
}

/// A validated request, ready to queue.
#[derive(Debug, Clone)]
pub struct PreparedTranscode {
    pub input: PathBuf,
    pub out_dir: PathBuf,
    pub opts: TranscodeOptions,
    pub output_mov_path: PathBuf,
    /// Source frames to convert, end exclusive.
    pub start_frame: usize,
    pub end_frame: usize,
}

/// Expands a leading `~/` and makes the path absolute, since an MCP client's working directory is
/// not visible to the user.
pub fn resolve_path(path: &Path) -> PathBuf {
    let expanded = match (path.strip_prefix("~"), std::env::var_os("HOME")) {
        (Ok(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => path.to_path_buf(),
    };
    std::path::absolute(&expanded).unwrap_or(expanded)
}

fn check_limit(name: &str, value: Option<f64>, min: f64, max: f64) -> ApiResult<()> {
    match value {
        Some(v) if !(min..=max).contains(&v) => Err(ApiError::new(
            "invalid_argument",
            format!("{name} is {v}, but must be between {min} and {max}"),
        )),
        _ => Ok(()),
    }
}

impl TranscodeRequest {
    /// Checks everything that can be checked without decoding, so mistakes surface immediately.
    pub fn prepare(&self) -> ApiResult<PreparedTranscode> {
        check_limit("kelvin", self.kelvin.map(f64::from), 1667.0, 25000.0)?;
        check_limit("tint", self.tint.map(f64::from), -50.0, 50.0)?;
        check_limit("ev", self.ev.map(f64::from), -10.0, 10.0)?;

        let input = resolve_path(&self.path);
        let out_dir = resolve_path(&self.out_dir);
        let clip = open_clip(&input)?;
        let range = clip.frame_range(self.in_seconds, self.out_seconds)?;
        ensure_decodable(&input, &clip)?;

        let lut = match &self.lut_path {
            None => None,
            Some(p) => {
                let p = resolve_path(p);
                let lut = CubeLut3D::from_file(&p).map_err(|e| {
                    ApiError::new("invalid_lut", format!("{}: {e}", p.display()))
                        .hint("lut_path must be a 3D .cube file.")
                })?;
                Some(Arc::new(lut))
            }
        };
        let opts = TranscodeOptions {
            codec: self.codec.into(),
            kelvin: self.kelvin,
            tint: self.tint,
            ev: self.ev,
            scale: self.scale.into(),
            emit_fcpxml: self.fcpxml,
            in_seconds: self.in_seconds,
            out_seconds: self.out_seconds,
            lut,
            overwrite: false,
            ..TranscodeOptions::default()
        };
        let output_mov_path = opts.output_mov_path(&input, &out_dir, &range, clip.frames.len());
        opts.check_outputs(&output_mov_path)
            .map_err(|e| ApiError::from_anyhow(&e.into()))?;
        Ok(PreparedTranscode {
            input,
            out_dir,
            opts,
            output_mov_path,
            start_frame: range.start,
            end_frame: range.end,
        })
    }
}

fn ensure_decodable(path: &Path, clip: &crate::demuxer::NevDemuxedContainer) -> ApiResult<()> {
    match probe_decodable(path, clip)? {
        (Decodable::Unsupported, reason) => Err(ApiError::unsupported_bitstream(format!(
            "{}: {reason}",
            path.display()
        ))),
        _ => Ok(()),
    }
}

impl ApiError {
    /// Finds the most specific known cause in an `anyhow` error chain.
    pub fn from_anyhow(err: &anyhow::Error) -> Self {
        let full_message = format!("{err:#}");
        for cause in err.chain() {
            if let Some(e) = cause.downcast_ref::<ApiError>() {
                return e.clone();
            }
            let mut known = if let Some(e) = cause.downcast_ref::<TranscodeError>() {
                match e {
                    TranscodeError::Cancelled => Self::cancelled(),
                    TranscodeError::OutputExists(_) => Self::new("output_exists", "").hint(
                        "Existing files are never replaced. Use another out_dir, or ask the user \
                             before removing the old file.",
                    ),
                }
            } else if let Some(e) = cause.downcast_ref::<DecoderError>() {
                e.into()
            } else if let Some(e) = cause.downcast_ref::<DemuxError>() {
                e.into()
            } else if let Some(e) = cause.downcast_ref::<RangeError>() {
                e.clone().into()
            } else if let Some(EncoderError::Io(e)) = cause.downcast_ref::<EncoderError>() {
                e.into()
            } else if cause.is::<MetalPipelineError>() {
                Self::new("gpu_error", "")
            } else if let Some(e) = cause.downcast_ref::<EncoderError>() {
                match e {
                    EncoderError::Metal(_) => Self::new("gpu_error", ""),
                    _ => Self::new("encode_failed", ""),
                }
            } else if let Some(e) = cause.downcast_ref::<std::io::Error>() {
                e.into()
            } else {
                continue;
            };
            known.message = full_message;
            return known;
        }
        Self::internal(full_message)
    }
}

/// Starts the queue that runs transcodes one after another on a single GPU pipeline.
pub fn start_transcode_queue() -> JobQueue<PreparedTranscode> {
    JobQueue::start(|| {
        let mut gpu: Option<MetalColorPipeline> = None;
        move |job: PreparedTranscode, cancel, progress: ProgressFn| {
            if gpu.is_none() {
                gpu = Some(new_gpu()?);
            }
            let Some(gpu) = gpu.as_mut() else {
                return Err(ApiError::internal("GPU pipeline is missing"));
            };
            transcode_nev_file_with_progress(
                &job.input,
                &job.out_dir,
                &job.opts,
                gpu,
                Some(cancel),
                progress,
            )
            .map(|report| output_paths(&report))
            .map_err(|e| ApiError::from_anyhow(&e))
        }
    })
}

pub fn output_paths(report: &TranscodeReport) -> Vec<PathBuf> {
    std::iter::once(report.output_mov_path.clone())
        .chain(report.output_fcpxml_path.clone())
        .collect()
}

fn new_gpu() -> ApiResult<MetalColorPipeline> {
    MetalColorPipeline::new().map_err(|e| ApiError::new("gpu_error", e.to_string()))
}

// ---------------------------------------------------------------------------------------------
// Still frames
// ---------------------------------------------------------------------------------------------

/// How a rendered still is displayed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum FrameView {
    /// Normal contrast for looking at the picture (approximate Rec.709 preview, as in the app).
    #[default]
    Rec709,
    /// The flat N-Log signal exactly as it is written to the .mov.
    Nlog,
}

pub struct RenderedFrame {
    pub png: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub frame_index: usize,
    /// Exact start time of the frame.
    pub seconds: f64,
    pub timecode: Option<String>,
}

/// Decodes the single frame on screen at `seconds` to PNG. `max_width` shrinks it by a whole factor.
pub fn render_frame(
    path: &Path,
    seconds: f64,
    scale: ScaleMode,
    view: FrameView,
    max_width: Option<u32>,
) -> ApiResult<RenderedFrame> {
    let clip = open_clip(path)?;
    let frame_index = clip.frame_at_seconds(seconds)?;
    ensure_decodable(path, &clip)?;
    let frame = &clip.frames[frame_index];

    let mut reader = BufReader::new(File::open(path).map_err(|e| ApiError::from(&e))?);
    let bitstream = clip
        .read_frame_bytes(&mut reader, frame)
        .map_err(|e| ApiError::from(&e))?;
    let bayer = NativeTicoRawDecoder::new()
        .decode_frame(&bitstream, clip.width as usize, clip.height as usize)
        .map_err(|e| ApiError::from(&e))?;

    let params = ColorPipelineParams::from_metadata(
        clip.width,
        clip.height,
        &clip.metadata,
        scale,
        None,
        None,
        None,
    );
    let rgba = new_gpu()?
        .process_frame_to_rgba16f_vec(&bayer, &params)
        .map_err(|e| ApiError::new("gpu_error", e.to_string()))?;
    let (w, h) = scale.output_dimensions(clip.width, clip.height);

    let factor = max_width.map_or(1, |max| w.div_ceil(max.max(1)).max(1));
    let (rgb, width, height) = to_rgb8(&rgba, w as usize, h as usize, factor as usize, view);
    let png = encode_png(&rgb, width as u32, height as u32)
        .map_err(|e| ApiError::internal(format!("PNG encoding failed: {e}")))?;

    let exact_seconds = clip.ticks_to_seconds(frame.pts);
    Ok(RenderedFrame {
        png,
        width: width as u32,
        height: height as u32,
        frame_index,
        seconds: exact_seconds,
        timecode: clip
            .timecode_track
            .as_ref()
            .map(|t| t.advanced_by(exact_seconds).timecode_str),
    })
}

/// Averages `factor` x `factor` blocks and converts to 8-bit RGB.
fn to_rgb8(
    rgba: &[f16],
    w: usize,
    h: usize,
    factor: usize,
    view: FrameView,
) -> (Vec<u8>, usize, usize) {
    let (out_w, out_h) = ((w / factor).max(1), (h / factor).max(1));
    let mut rgb = Vec::with_capacity(out_w * out_h * 3);
    for y in 0..out_h {
        for x in 0..out_w {
            let mut sum = [0.0f32; 3];
            for sy in 0..factor {
                for sx in 0..factor {
                    let px = ((y * factor + sy).min(h - 1) * w + (x * factor + sx).min(w - 1)) * 4;
                    for (c, total) in sum.iter_mut().enumerate() {
                        *total += rgba[px + c].to_f32();
                    }
                }
            }
            rgb.extend(sum.map(|total| {
                let v = (total / (factor * factor) as f32).clamp(0.0, 1.0);
                let v = match view {
                    FrameView::Rec709 => nlog_to_display_gamma(v),
                    FrameView::Nlog => v,
                };
                (v * 255.0).round() as u8
            }));
        }
    }
    (rgb, out_w, out_h)
}

fn encode_png(rgb: &[u8], width: u32, height: u32) -> Result<Vec<u8>, png::EncodingError> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(rgb)?;
    writer.finish()?;
    Ok(out)
}
