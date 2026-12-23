//! Drives the real `nev2prores-mcp` binary over stdio, the way Claude does.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use base64::Engine as _;
use nev2prores::demuxer::{build_synthetic_nev_with_bit_depth, demux_nev_file};
use nev2prores::encoder::{decode_prores_frame_to_rgba16f, ProResCodec};
use nev2prores::metal_pipeline::{ColorPipelineParams, MetalColorPipeline, ScaleMode};
use serde_json::{json, Value};
use tempfile::tempdir;

const W: usize = 128;
const H: usize = 72;
const TIMEOUT: Duration = Duration::from_secs(60);

struct Server {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: mpsc::Receiver<String>,
    next_id: u64,
}

impl Server {
    fn start() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_nev2prores-mcp"))
            .env_remove("NEV2PRORES_TICORAW_DYLIB")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("start nev2prores-mcp");
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let (tx, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in stdout.lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut server = Self {
            stdin: child.stdin.take(),
            child,
            lines,
            next_id: 0,
        };
        let init = server.request(
            "initialize",
            json!({
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "test", "version": "0" },
            }),
        );
        assert_eq!(init["result"]["serverInfo"]["name"], "nev2prores");
        server.send(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }));
        server
    }

    fn send(&mut self, message: Value) {
        let stdin = self.stdin.as_mut().expect("stdin open");
        writeln!(stdin, "{message}").unwrap();
        stdin.flush().unwrap();
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        self.send(json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }));
        loop {
            let line = self.lines.recv_timeout(TIMEOUT).expect("server reply");
            let reply: Value = serde_json::from_str(&line).expect("stdout must be pure JSON-RPC");
            if reply["id"] == id {
                return reply;
            }
        }
    }

    fn call(&mut self, tool: &str, arguments: Value) -> Value {
        self.request(
            "tools/call",
            json!({ "name": tool, "arguments": arguments }),
        )
    }

    fn ok(&mut self, tool: &str, arguments: Value) -> Value {
        let reply = self.call(tool, arguments);
        assert_ne!(reply["result"]["isError"], true, "{tool}: {reply}");
        reply["result"]["structuredContent"].clone()
    }

    /// The `error` object of a call that must fail.
    fn err(&mut self, tool: &str, arguments: Value) -> Value {
        let reply = self.call(tool, arguments);
        assert_eq!(reply["result"]["isError"], true, "{tool}: {reply}");
        reply["result"]["structuredContent"]["error"].clone()
    }

    fn wait_job(&mut self, id: &Value) -> Value {
        let start = Instant::now();
        loop {
            let status = self.ok("job_status", json!({ "job_id": id }));
            if status["state"] != "queued" && status["state"] != "running" {
                return status;
            }
            assert!(start.elapsed() < TIMEOUT, "job stuck: {status}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Closes stdin like a disconnecting client and expects a clean exit.
    fn disconnect(mut self) {
        self.stdin.take();
        let start = Instant::now();
        while start.elapsed() < TIMEOUT {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert!(status.success(), "{status}");
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("server did not exit after stdin closed");
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Flat grey frames that get brighter over time, so every frame is identifiable.
fn frame(index: usize, bit_depth: u16) -> Vec<u16> {
    let step = if bit_depth == 14 { 160 } else { 40 };
    vec![(700 + index * step) as u16; W * H]
}

fn sample_bytes(frames: usize, bit_depth: u16) -> Vec<u8> {
    let frames: Vec<_> = (0..frames).map(|i| frame(i, bit_depth)).collect();
    let black = if bit_depth == 14 { 600 } else { 150 };
    build_synthetic_nev_with_bit_depth(
        W as u16,
        H as u16,
        bit_depth,
        &frames,
        [1.9, 1.4, 1.0, 1.0],
        [black; 4],
        800,
    )
}

fn write_sample(dir: &Path, name: &str, frames: usize, bit_depth: u16) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, sample_bytes(frames, bit_depth)).unwrap();
    path
}

/// Replaces the header of every frame from `first` on, so those frames look like (undecodable)
/// compressed camera data.
fn make_opaque(path: &Path, first: usize) {
    let clip = demux_nev_file(path).unwrap();
    let mut bytes = fs::read(path).unwrap();
    for f in &clip.frames[first..] {
        let at = f.file_offset as usize;
        bytes[at..at + 4].copy_from_slice(b"\xAB\xCD\xEF\x01");
    }
    fs::write(path, bytes).unwrap();
}

fn file_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

#[test]
fn advertises_all_tools_with_schemas() {
    let mut s = Server::start();
    let reply = s.request("tools/list", json!({}));
    let tools = reply["result"]["tools"].as_array().unwrap().clone();
    let mut names: Vec<_> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    names.sort();
    assert_eq!(
        names,
        [
            "cancel_job",
            "inspect_clip",
            "job_status",
            "list_clips",
            "proxy_to_source_time",
            "render_frame",
            "transcode",
            "transcode_batch"
        ]
    );
    let transcode = tools.iter().find(|t| t["name"] == "transcode").unwrap();
    let required = &transcode["inputSchema"]["required"];
    assert_eq!(*required, json!(["path", "out_dir", "codec"]));
    s.disconnect();
}

#[test]
fn full_flow_on_12_and_14_bit_samples() {
    let mut gpu = MetalColorPipeline::new().unwrap();
    for bits in [12u16, 14] {
        let dir = tempdir().unwrap();
        let out = dir.path().join("out");
        let nev = write_sample(dir.path(), "CLIP.NEV", 72, bits);
        // Any demuxable file works as the proxy.
        let proxy = write_sample(dir.path(), "CLIP.MP4", 72, 12);
        let mut s = Server::start();

        let list = s.ok("list_clips", json!({ "dir": dir.path() }));
        assert_eq!(list["count"], 1);
        assert_eq!(list["clips"][0]["path"], json!(nev));
        assert_eq!(list["clips"][0]["proxy_path"], json!(proxy));
        assert_eq!(list["clips"][0]["frame_count"], 72);

        let info = s.ok("inspect_clip", json!({ "path": nev }));
        assert_eq!(info["decodable"], "native");
        assert_eq!(info["bit_depth"], bits);
        assert_eq!(info["timecode"], "01:00:00:00");

        let mapped = s.ok(
            "proxy_to_source_time",
            json!({ "proxy_path": proxy, "seconds": 1.001 }),
        );
        assert_eq!(mapped["source_frame"], 24);
        assert_eq!(mapped["confidence"], "exact");

        // Two seconds from that point: 48 frames at 23.976 fps.
        let start = mapped["source_seconds"].as_f64().unwrap();
        let job = s.ok(
            "transcode",
            json!({
                "path": nev, "out_dir": out, "codec": "raw16",
                "in_seconds": start, "out_seconds": start + 2.0, "fcpxml": true,
            }),
        );
        assert_eq!(job["frames_total"], 48);
        let status = s.wait_job(&job["job_id"]);
        assert_eq!(status["state"], "completed", "{status}");
        assert_eq!(status["frames_done"], 48);
        assert_eq!(status["progress_percent"], 100.0);
        assert_eq!(status["output_paths"][0], job["output_path"]);
        assert_eq!(
            file_names(&out),
            ["CLIP_f000024-000072.fcpxml", "CLIP_f000024-000072.mov"]
        );

        // The first output frame must be source frame 24, with timecode to match.
        let mov_path = out.join("CLIP_f000024-000072.mov");
        let mov = demux_nev_file(&mov_path).unwrap();
        assert_eq!(mov.frames.len(), 48);
        assert_eq!(mov.metadata.timecode.as_deref(), Some("01:00:01:00"));
        let source = demux_nev_file(&nev).unwrap();
        let params = ColorPipelineParams::from_metadata(
            W as u32,
            H as u32,
            &source.metadata,
            ScaleMode::Full,
            None,
            None,
            None,
        );
        let bytes = fs::read(&mov_path).unwrap();
        for (out_idx, src_idx) in [(0usize, 24usize), (47, 71)] {
            let at = mov.frames[out_idx].file_offset as usize;
            let got = decode_prores_frame_to_rgba16f(
                ProResCodec::Uncompressed16Bit,
                W as u32,
                H as u32,
                &bytes[at..at + mov.frames[out_idx].byte_size as usize],
            )
            .unwrap();
            let want = gpu
                .process_frame_to_rgba16f_vec(&frame(src_idx, bits), &params)
                .unwrap();
            let centre = (H / 2 * W + W / 2) * 4;
            let diff = (got[centre].to_f32() - want[centre].to_f32()).abs();
            assert!(
                diff < 0.001,
                "output frame {out_idx} is not source {src_idx}"
            );
        }

        // The same job again must not replace the file.
        let again = s.err(
            "transcode",
            json!({
                "path": nev, "out_dir": out, "codec": "raw16",
                "in_seconds": start, "out_seconds": start + 2.0,
            }),
        );
        assert_eq!(again["code"], "output_exists");
        s.disconnect();
    }
}

#[test]
fn render_frame_inline_and_to_file() {
    let dir = tempdir().unwrap();
    let nev = write_sample(dir.path(), "R.NEV", 30, 12);
    let mut s = Server::start();

    let reply = s.call(
        "render_frame",
        json!({ "path": nev, "seconds": 1.001, "scale": "half" }),
    );
    let result = &reply["result"];
    assert_eq!(result["structuredContent"]["frame_index"], 24, "{reply}");
    assert_eq!(result["structuredContent"]["width"], 64);
    let image = result["content"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["type"] == "image")
        .expect("inline image");
    assert_eq!(image["mimeType"], "image/png");
    let png = base64::engine::general_purpose::STANDARD
        .decode(image["data"].as_str().unwrap())
        .unwrap();
    assert!(png.starts_with(b"\x89PNG"));

    // Later frames are brighter, so the right frame was decoded.
    let mut level = |name: &str, seconds: f64| {
        let out = dir.path().join(name);
        let args = json!({ "path": nev, "seconds": seconds, "view": "nlog", "out_path": out });
        assert_eq!(s.ok("render_frame", args)["png_path"], json!(out));
        let file = BufReader::new(fs::File::open(&out).unwrap());
        let mut reader = png::Decoder::new(file).read_info().unwrap();
        let mut buf = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        assert_eq!((info.width, info.height), (W as u32, H as u32));
        buf[(H / 2 * W + W / 2) * 3 + 1]
    };
    let (early, late) = (level("early.png", 0.0), level("late.png", 1.2));
    assert!(late > early, "{late} vs {early}");

    let args = json!({ "path": nev, "seconds": 0, "out_path": dir.path().join("early.png") });
    assert_eq!(s.err("render_frame", args)["code"], "output_exists");
    let args = json!({ "path": nev, "seconds": 50 });
    assert_eq!(s.err("render_frame", args)["code"], "invalid_range");
}

#[test]
fn batch_runs_in_order_and_reports_bad_items() {
    let dir = tempdir().unwrap();
    let out = dir.path().join("out");
    let a = write_sample(dir.path(), "A.NEV", 10, 12);
    let b = write_sample(dir.path(), "B.NEV", 10, 14);
    let mut s = Server::start();
    let batch = s.ok(
        "transcode_batch",
        json!({ "items": [
            { "path": a, "out_dir": out, "codec": "prores422hq", "scale": "half" },
            { "path": dir.path().join("MISSING.NEV"), "out_dir": out, "codec": "prores4444" },
            { "path": b, "out_dir": out, "codec": "prores4444xq", "kelvin": 5000, "ev": 0.5 },
        ]}),
    );
    let jobs = batch["jobs"].as_array().unwrap().clone();
    assert_eq!(jobs.len(), 3);
    let states: Vec<_> = jobs.iter().map(|j| s.wait_job(&j["job_id"])).collect();
    assert_eq!(states[0]["state"], "completed", "{}", states[0]);
    assert_eq!(states[1]["state"], "failed");
    assert_eq!(states[1]["error"]["code"], "file_not_found");
    assert_eq!(states[2]["state"], "completed", "{}", states[2]);
    assert_eq!(file_names(&out), ["A.mov", "B.mov"]);
}

#[test]
fn camera_bitstream_returns_unsupported_bitstream() {
    let dir = tempdir().unwrap();
    let nev = write_sample(dir.path(), "Z8.NEV", 195, 12);
    make_opaque(&nev, 0);
    let out = dir.path().join("out");
    let mut s = Server::start();

    let info = s.ok("inspect_clip", json!({ "path": nev }));
    assert_eq!(info["decodable"], "unsupported");
    let args = json!({ "path": nev, "out_dir": out, "codec": "prores422hq" });
    let error = s.err("transcode", args);
    assert_eq!(error["code"], "unsupported_bitstream");
    assert!(error["hint"].as_str().unwrap().contains("DaVinci Resolve"));
    let args = json!({ "path": nev, "seconds": 0.5 });
    assert_eq!(s.err("render_frame", args)["code"], "unsupported_bitstream");
    assert!(
        !out.exists(),
        "a refused job must not create the output folder"
    );
}

#[test]
fn range_never_decodes_frames_outside_it() {
    let dir = tempdir().unwrap();
    let nev = write_sample(dir.path(), "PART.NEV", 48, 12);
    make_opaque(&nev, 24);
    let out = dir.path().join("out");
    let mut s = Server::start();

    let mut args = json!({
        "path": nev, "out_dir": out, "codec": "prores422hq", "out_seconds": 1.001,
    });
    let job = s.ok("transcode", args.clone());
    let status = s.wait_job(&job["job_id"]);
    assert_eq!(status["state"], "completed", "{status}");
    assert_eq!(status["frames_total"], 24);

    // Reaching the undecodable half fails that job and leaves nothing behind.
    args["out_seconds"] = json!(2.0);
    let job = s.ok("transcode", args);
    let status = s.wait_job(&job["job_id"]);
    assert_eq!(status["error"]["code"], "unsupported_bitstream", "{status}");
    assert_eq!(file_names(&out), ["PART_f000000-000024.mov"]);
}

#[test]
fn baked_lut_is_named_and_tagged_rec709() {
    let dir = tempdir().unwrap();
    let nev = write_sample(dir.path(), "L.NEV", 3, 12);
    let cube = dir.path().join("black.cube");
    fs::write(&cube, "LUT_3D_SIZE 2\n".to_string() + &"0 0 0\n".repeat(8)).unwrap();
    let out = dir.path().join("out");
    let mut s = Server::start();
    let mut args = json!({
        "path": nev, "out_dir": out, "codec": "raw16", "lut_path": cube, "fcpxml": true,
    });
    let job = s.ok("transcode", args.clone());
    let status = s.wait_job(&job["job_id"]);
    assert_eq!(status["state"], "completed", "{status}");

    let mov = fs::read(out.join("L_LUT.mov")).unwrap();
    let has = |needle: &[u8]| mov.windows(needle.len()).any(|w| w == needle);
    assert!(has(b"nclc\0\x01\0\x01\0\x01"));
    assert!(!has(b"nclc\0\x09\0\x01\0\x09"));
    let clip = demux_nev_file(out.join("L_LUT.mov")).unwrap();
    let at = clip.frames[0].file_offset as usize;
    assert_eq!(
        mov[at..at + 8],
        [0xFF, 0xFF, 0, 0, 0, 0, 0, 0],
        "ARGB black"
    );
    let xml = fs::read_to_string(out.join("L_LUT.fcpxml")).unwrap();
    assert!(xml.contains(r#"colorSpaceOverride="1-1-1 (Rec. 709)""#));
    assert!(!xml.contains(r#"value="Nikon N-Log""#));

    args["lut_path"] = json!(nev);
    assert_eq!(s.err("transcode", args)["code"], "invalid_lut");
}

#[test]
fn cancel_and_disconnect_leave_no_partial_files() {
    let dir = tempdir().unwrap();
    // One valid first frame, repeated: long enough that it cannot finish before the cancel.
    let nev = dir.path().join("LONG.NEV");
    let still = vec![1000u16; 640 * 360];
    let bytes = build_synthetic_nev_with_bit_depth(
        640,
        360,
        12,
        &vec![still; 400],
        [1.9, 1.4, 1.0, 1.0],
        [150; 4],
        800,
    );
    fs::write(&nev, bytes).unwrap();
    let out = dir.path().join("out");
    let mut s = Server::start();
    let args = json!({ "path": nev, "out_dir": out, "codec": "prores4444xq" });

    let job = s.ok("transcode", args.clone());
    while s.ok("job_status", json!({ "job_id": job["job_id"] }))["frames_done"] == 0 {}
    let status = s.ok("cancel_job", json!({ "job_id": job["job_id"] }));
    assert_eq!(status["state"], "cancelled", "{status}");
    assert!(file_names(&out).is_empty(), "{:?}", file_names(&out));

    let job = s.ok("transcode", args);
    while s.ok("job_status", json!({ "job_id": job["job_id"] }))["frames_done"] == 0 {}
    s.disconnect();
    assert!(file_names(&out).is_empty(), "{:?}", file_names(&out));
}

#[test]
fn mistakes_return_structured_errors() {
    let dir = tempdir().unwrap();
    let nev = write_sample(dir.path(), "E.NEV", 5, 12);
    let garbage = dir.path().join("BAD.NEV");
    fs::write(&garbage, b"not a movie at all").unwrap();
    let mut s = Server::start();
    let t = |extra: Value| {
        let mut args = json!({ "path": nev, "out_dir": dir.path(), "codec": "prores4444" });
        args.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        args
    };
    for (tool, args, code) in [
        (
            "list_clips",
            json!({ "dir": "/no/such/dir" }),
            "file_not_found",
        ),
        (
            "inspect_clip",
            json!({ "path": garbage }),
            "invalid_container",
        ),
        (
            "inspect_clip",
            json!({ "path": dir.path() }),
            "invalid_argument",
        ),
        (
            "transcode",
            t(json!({ "in_seconds": 9.0 })),
            "invalid_range",
        ),
        (
            "transcode",
            t(json!({ "in_seconds": 0.1, "out_seconds": 0.1 })),
            "invalid_range",
        ),
        ("transcode", t(json!({ "kelvin": 10 })), "invalid_argument"),
        ("transcode", t(json!({ "ev": 99 })), "invalid_argument"),
        (
            "transcode_batch",
            json!({ "items": [] }),
            "invalid_argument",
        ),
        ("job_status", json!({ "job_id": "job-42" }), "job_not_found"),
        ("cancel_job", json!({ "job_id": "job-42" }), "job_not_found"),
        (
            "proxy_to_source_time",
            json!({ "proxy_path": dir.path().join("X.MP4"), "seconds": 0 }),
            "file_not_found",
        ),
    ] {
        let error = s.err(tool, args.clone());
        assert_eq!(error["code"], code, "{tool} {args}: {error}");
        assert!(!error["message"].as_str().unwrap().is_empty());
    }
    // Malformed arguments must not take the server down.
    s.call("transcode", t(json!({ "codec": "h264" })));
    s.call("transcode", json!({ "nope": 1 }));
    assert_eq!(s.ok("list_clips", json!({ "dir": dir.path() }))["count"], 2);
}

#[test]
fn cli_json_inspect_progress_and_errors() {
    let dir = tempdir().unwrap();
    let nev = write_sample(dir.path(), "C.NEV", 12, 14);
    let run = |extra: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_nev2prores"))
            .env_remove("NEV2PRORES_TICORAW_DYLIB")
            .arg("--input")
            .arg(&nev)
            .arg("--output")
            .arg(dir.path().join("out"))
            .arg("--json")
            .args(extra)
            .output()
            .unwrap();
        let events: Vec<Value> = String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).expect("every line is JSON"))
            .collect();
        (output.status.success(), events)
    };

    let (ok, docs) = run(&["--inspect-only"]);
    assert!(ok);
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0]["clips"][0]["bit_depth"], 14);

    let (ok, events) = run(&["--codec", "prores422hq"]);
    assert!(ok);
    assert_eq!(events[0]["event"], "started");
    let progress: Vec<_> = events.iter().filter(|e| e["event"] == "progress").collect();
    assert_eq!(progress.last().unwrap()["frames_done"], 12);
    assert_eq!(events.last().unwrap()["event"], "completed");
    assert_eq!(events.last().unwrap()["frames"], 12);

    make_opaque(&nev, 0);
    let (ok, events) = run(&[]);
    assert!(!ok);
    let last = events.last().unwrap();
    assert_eq!(last["event"], "error");
    assert_eq!(last["error"]["code"], "unsupported_bitstream");
}
