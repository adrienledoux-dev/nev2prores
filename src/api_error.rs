//! Machine-readable errors shared by the MCP server and the CLI `--json` mode.

use serde::Serialize;

use crate::decoder::DecoderError;
use crate::demuxer::DemuxError;
use crate::range::RangeError;

/// An error with a stable `code` to branch on, a readable `message`, and a `hint` on what to do next.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ApiError {
    pub code: &'static str,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

pub type ApiResult<T> = Result<T, ApiError>;

impl ApiError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            hint: None,
        }
    }

    pub fn hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    pub fn cancelled() -> Self {
        Self::new("cancelled", "Transcode cancelled by user")
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new("internal_error", message)
    }

    pub fn unsupported_bitstream(reason: impl Into<String>) -> Self {
        Self::new("unsupported_bitstream", reason).hint(
            "This clip uses Nikon's compressed N-RAW bitstream, which needs a licensed decoder. Point \
             NEV2PRORES_TICORAW_DYLIB at a libticoraw_bridge.dylib, or convert the clip in DaVinci \
             Resolve or REDCINE-X PRO. The camera's proxy .MP4 can still be viewed and edited.",
        )
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for ApiError {}

impl From<&std::io::Error> for ApiError {
    fn from(e: &std::io::Error) -> Self {
        let code = match e.kind() {
            std::io::ErrorKind::NotFound => "file_not_found",
            std::io::ErrorKind::PermissionDenied => "permission_denied",
            std::io::ErrorKind::StorageFull => "disk_full",
            _ => "io_error",
        };
        Self::new(code, e.to_string())
    }
}

impl From<&DemuxError> for ApiError {
    fn from(e: &DemuxError) -> Self {
        match e {
            DemuxError::Io(io) if io.kind() != std::io::ErrorKind::UnexpectedEof => io.into(),
            _ => Self::new("invalid_container", e.to_string())
                .hint("The file is truncated or is not a QuickTime/N-RAW clip."),
        }
    }
}

impl From<&DecoderError> for ApiError {
    fn from(e: &DecoderError) -> Self {
        match e {
            DecoderError::Io(io) => io.into(),
            DecoderError::UnsupportedCameraBitstream { .. } => {
                Self::unsupported_bitstream(e.to_string())
            }
            DecoderError::Cancelled => Self::cancelled(),
            _ => Self::new("decode_failed", e.to_string()),
        }
    }
}

impl From<RangeError> for ApiError {
    fn from(e: RangeError) -> Self {
        Self::new("invalid_range", e.to_string()).hint(
            "Times are seconds from the first frame of the clip, not timecode. inspect_clip reports \
             the duration.",
        )
    }
}
