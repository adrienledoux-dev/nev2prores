//! `nev2prores-mcp`: MCP server over stdio, so Claude can list, inspect, preview and transcode N-RAW
//! clips through the nev2prores library. Stdout carries only protocol messages.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerConfig};
use rmcp::{tool, tool_handler, tool_router, ServerHandler, ServiceExt};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use nev2prores::api_error::{ApiError, ApiResult};
use nev2prores::clips;
use nev2prores::jobs::JobQueue;
use nev2prores::service::{
    self, resolve_path, FrameView, PreparedTranscode, ScaleName, TranscodeRequest,
};

/// Inline images are shrunk to this width; larger ones cost tokens without helping Claude see more.
const INLINE_MAX_WIDTH: u32 = 1280;
/// How long `cancel_job` waits for a running job to stop.
const CANCEL_WAIT: Duration = Duration::from_secs(15);

const INSTRUCTIONS: &str = "Converts Nikon N-RAW (.nev) clips to ProRes. Typical flow: list_clips, \
inspect_clip (check `decodable`), transcode, then job_status until the state is completed, failed or \
cancelled. All times are seconds from the first frame, not timecode. To use an in/out point chosen on \
the camera's proxy .MP4, pass it through proxy_to_source_time first. Errors carry a `code`, a `message` \
and often a `hint`. Jobs run one at a time and stop when this server exits.";

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ListClipsParams {
    /// Folder to search.
    dir: PathBuf,
    /// Also search subfolders. Default: false.
    #[serde(default)]
    recursive: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct InspectClipParams {
    /// Path of the .nev clip.
    path: PathBuf,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct TranscodeBatchParams {
    /// Clips to convert, in order. Each takes the same fields as `transcode`.
    items: Vec<TranscodeRequest>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct JobParams {
    /// Id returned by transcode or transcode_batch.
    job_id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct RenderFrameParams {
    /// Path of the .nev clip.
    path: PathBuf,
    /// Time in seconds from the first frame.
    seconds: f64,
    /// Decode resolution. Default: full.
    #[serde(default)]
    scale: ScaleName,
    /// Default: rec709 (normal contrast).
    #[serde(default)]
    view: FrameView,
    /// Write the PNG here at the chosen scale and return its path. If left out, the image is returned
    /// inline, at most 1280 pixels wide.
    #[serde(default)]
    out_path: Option<PathBuf>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ProxyTimeParams {
    /// Path of the camera proxy (.MP4). The .nev must sit next to it with the same name.
    proxy_path: PathBuf,
    /// Time on the proxy, in seconds from its first frame.
    seconds: f64,
}

#[derive(Clone)]
struct NevServer {
    jobs: Arc<JobQueue<PreparedTranscode>>,
}

fn error_result(e: ApiError) -> CallToolResult {
    CallToolResult::structured_error(json!({ "error": e }))
}

fn to_json(value: impl Serialize) -> ApiResult<Value> {
    serde_json::to_value(value).map_err(|e| ApiError::internal(e.to_string()))
}

/// Runs blocking work off the protocol thread. A panic becomes an `internal_error` result.
async fn run<F>(work: F) -> CallToolResult
where
    F: FnOnce() -> ApiResult<CallToolResult> + Send + 'static,
{
    match tokio::task::spawn_blocking(work).await {
        Ok(Ok(result)) => result,
        Ok(Err(e)) => error_result(e),
        Err(e) => error_result(ApiError::internal(format!("The tool crashed: {e}"))),
    }
}

async fn run_json<T: Serialize>(
    work: impl FnOnce() -> ApiResult<T> + Send + 'static,
) -> CallToolResult {
    run(move || Ok(CallToolResult::structured(to_json(work()?)?))).await
}

fn queued(jobs: &JobQueue<PreparedTranscode>, p: PreparedTranscode) -> Value {
    let summary = json!({
        "path": p.input,
        "start_frame": p.start_frame,
        "end_frame": p.end_frame,
        "frames_total": p.end_frame - p.start_frame,
        "output_path": p.output_mov_path,
    });
    let id = jobs.submit(p.input.clone(), p.end_frame - p.start_frame, p);
    let mut out = json!({ "job_id": id });
    if let (Value::Object(out), Value::Object(summary)) = (&mut out, summary) {
        out.extend(summary);
    }
    out
}

#[tool_router]
impl NevServer {
    #[tool(
        description = "List every .nev clip in a folder with size, duration, fps, resolution and the path of its camera proxy .MP4.",
        annotations(read_only_hint = true)
    )]
    async fn list_clips(&self, Parameters(p): Parameters<ListClipsParams>) -> CallToolResult {
        run_json(move || {
            let clips = clips::list_clips(&resolve_path(&p.dir), p.recursive)?;
            Ok(json!({ "count": clips.len(), "clips": clips }))
        })
        .await
    }

    #[tool(
        description = "Read a clip's metadata (codec fourcc, size, fps, frame count, timecode, bit depth, white balance) and whether it can be decoded: native, plugin or unsupported. Values the file does not contain are null or marked as defaults.",
        annotations(read_only_hint = true)
    )]
    async fn inspect_clip(&self, Parameters(p): Parameters<InspectClipParams>) -> CallToolResult {
        run_json(move || clips::inspect_clip(&resolve_path(&p.path))).await
    }

    #[tool(
        description = "Convert a clip, or only in_seconds to out_seconds of it, to a ProRes or 16-bit .mov. Returns a job_id at once; follow it with job_status. Never replaces existing files.",
        annotations(read_only_hint = false, destructive_hint = false)
    )]
    async fn transcode(&self, Parameters(p): Parameters<TranscodeRequest>) -> CallToolResult {
        let jobs = self.jobs.clone();
        run_json(move || Ok(queued(&jobs, p.prepare()?))).await
    }

    #[tool(
        description = "Queue several transcodes, run one after another. Returns one job_id per item, in order; an item that cannot start gets a job that has already failed.",
        annotations(read_only_hint = false, destructive_hint = false)
    )]
    async fn transcode_batch(
        &self,
        Parameters(p): Parameters<TranscodeBatchParams>,
    ) -> CallToolResult {
        let jobs = self.jobs.clone();
        run_json(move || {
            if p.items.is_empty() {
                return Err(ApiError::new("invalid_argument", "items is empty"));
            }
            let queued: Vec<Value> = p
                .items
                .iter()
                .map(|item| match item.prepare() {
                    Ok(prepared) => queued(&jobs, prepared),
                    Err(e) => {
                        let path = resolve_path(&item.path);
                        let id = jobs.submit_failed(path.clone(), e.clone());
                        json!({ "job_id": id, "path": path, "error": e })
                    }
                })
                .collect();
            Ok(json!({ "jobs": queued }))
        })
        .await
    }

    #[tool(
        description = "Progress of a transcode job: state, percent, frames done, ETA, output paths and error.",
        annotations(read_only_hint = true)
    )]
    async fn job_status(&self, Parameters(p): Parameters<JobParams>) -> CallToolResult {
        let jobs = self.jobs.clone();
        run_json(move || jobs.status(&p.job_id)).await
    }

    #[tool(
        description = "Cancel a queued or running job and remove its partial .mov. Files from finished jobs are kept. Returns the job's status.",
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = true
        )
    )]
    async fn cancel_job(&self, Parameters(p): Parameters<JobParams>) -> CallToolResult {
        let jobs = self.jobs.clone();
        run_json(move || jobs.cancel(&p.job_id, CANCEL_WAIT)).await
    }

    #[tool(
        description = "Decode one frame of a .nev to PNG so you can look at it. Returned inline, or written to out_path.",
        annotations(read_only_hint = false, destructive_hint = false)
    )]
    async fn render_frame(&self, Parameters(p): Parameters<RenderFrameParams>) -> CallToolResult {
        run(move || {
            let out_path = p.out_path.as_deref().map(resolve_path);
            if let Some(out) = out_path.as_ref().filter(|out| out.exists()) {
                return Err(ApiError::new(
                    "output_exists",
                    format!("{} already exists", out.display()),
                )
                .hint("Existing files are never replaced. Choose another out_path."));
            }
            let max_width = out_path.is_none().then_some(INLINE_MAX_WIDTH);
            let frame = service::render_frame(
                &resolve_path(&p.path),
                p.seconds,
                p.scale.into(),
                p.view,
                max_width,
            )?;
            let mut info = json!({
                "frame_index": frame.frame_index,
                "seconds": frame.seconds,
                "timecode": frame.timecode,
                "width": frame.width,
                "height": frame.height,
            });
            if let Some(out) = out_path {
                std::fs::write(&out, &frame.png).map_err(|e| {
                    let mut err = ApiError::from(&e);
                    err.message = format!("{}: {}", out.display(), err.message);
                    err
                })?;
                info["png_path"] = to_json(&out)?;
                return Ok(CallToolResult::structured(info));
            }
            let data = base64::engine::general_purpose::STANDARD.encode(&frame.png);
            let mut result = CallToolResult::structured(info);
            result.content.push(ContentBlock::image(data, "image/png"));
            Ok(result)
        })
        .await
    }

    #[tool(
        description = "Map a time on the camera proxy .MP4 to the matching frame and time in the .nev next to it. Says how the match was made and whether it is exact.",
        annotations(read_only_hint = true)
    )]
    async fn proxy_to_source_time(
        &self,
        Parameters(p): Parameters<ProxyTimeParams>,
    ) -> CallToolResult {
        run_json(move || clips::proxy_to_source_time(&resolve_path(&p.proxy_path), p.seconds)).await
    }
}

#[tool_handler]
impl ServerHandler for NevServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("nev2prores", env!("CARGO_PKG_VERSION")))
            .with_instructions(INSTRUCTIONS)
    }
}

async fn serve(jobs: Arc<JobQueue<PreparedTranscode>>) -> anyhow::Result<()> {
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let session = async {
        let running = NevServer { jobs }.serve(rmcp::transport::stdio()).await?;
        running.waiting().await?;
        anyhow::Ok(())
    };
    let mut session = std::pin::pin!(session);
    let mut interrupt = std::pin::pin!(tokio::signal::ctrl_c());
    // Finishes on the first of: client disconnected, SIGTERM, SIGINT.
    std::future::poll_fn(|cx| {
        use std::future::Future;
        if let std::task::Poll::Ready(result) = session.as_mut().poll(cx) {
            return std::task::Poll::Ready(result);
        }
        if terminate.poll_recv(cx).is_ready() || interrupt.as_mut().poll(cx).is_ready() {
            return std::task::Poll::Ready(Ok(()));
        }
        std::task::Poll::Pending
    })
    .await
}

fn main() {
    if std::env::args().any(|a| a == "--version" || a == "-V") {
        println!("nev2prores-mcp {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    let jobs = Arc::new(service::start_transcode_queue());
    let result = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(anyhow::Error::from)
        .and_then(|rt| {
            let result = rt.block_on(serve(jobs.clone()));
            // A blocked stdin read must not delay the exit.
            rt.shutdown_background();
            result
        });
    // Stops a running transcode and removes its partial file.
    jobs.shutdown();
    if let Err(e) = result {
        eprintln!("nev2prores-mcp: {e:#}");
        std::process::exit(1);
    }
    std::process::exit(0);
}
