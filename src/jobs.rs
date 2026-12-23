//! Background job queue: one worker thread runs jobs strictly one after another.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::api_error::{ApiError, ApiResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum JobState {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl JobState {
    pub fn is_finished(self) -> bool {
        !matches!(self, Self::Queued | Self::Running)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct JobStatus {
    pub job_id: String,
    pub state: JobState,
    pub source_path: PathBuf,
    pub progress_percent: f64,
    pub frames_done: usize,
    pub frames_total: usize,
    pub elapsed_seconds: Option<f64>,
    /// Estimated seconds left while running; null while queued or before the first frame.
    pub eta_seconds: Option<f64>,
    /// Finished files. Empty until the job has completed.
    pub output_paths: Vec<PathBuf>,
    pub error: Option<ApiError>,
}

struct Job {
    state: JobState,
    source_path: PathBuf,
    frames_done: usize,
    frames_total: usize,
    started: Option<Instant>,
    elapsed: Option<Duration>,
    output_paths: Vec<PathBuf>,
    error: Option<ApiError>,
    cancel: Arc<AtomicBool>,
}

impl Job {
    fn status(&self, job_id: &str) -> JobStatus {
        let elapsed = self.elapsed.or_else(|| self.started.map(|s| s.elapsed()));
        let eta_seconds = match (self.state, elapsed) {
            (JobState::Running, Some(t)) if self.frames_done > 0 => {
                let left = self.frames_total.saturating_sub(self.frames_done);
                Some(t.as_secs_f64() / self.frames_done as f64 * left as f64)
            }
            _ => None,
        };
        JobStatus {
            job_id: job_id.to_string(),
            state: self.state,
            source_path: self.source_path.clone(),
            progress_percent: 100.0 * self.frames_done as f64 / self.frames_total.max(1) as f64,
            frames_done: self.frames_done,
            frames_total: self.frames_total,
            elapsed_seconds: elapsed.map(|t| t.as_secs_f64()),
            eta_seconds,
            output_paths: self.output_paths.clone(),
            error: self.error.clone(),
        }
    }

    fn finish(&mut self, result: ApiResult<Vec<PathBuf>>) {
        self.elapsed = self.started.map(|s| s.elapsed());
        match result {
            Ok(paths) => {
                self.state = JobState::Completed;
                self.output_paths = paths;
            }
            Err(e) => {
                self.state = if e.code == "cancelled" {
                    JobState::Cancelled
                } else {
                    JobState::Failed
                };
                self.error = Some(e);
            }
        }
    }
}

#[derive(Default)]
struct Shared {
    jobs: Mutex<(u64, HashMap<String, Job>)>,
    finished: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, (u64, HashMap<String, Job>)> {
        // Every update is a plain field write, so the data stays usable after a panic elsewhere.
        self.jobs.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn with_job<T>(&self, id: &str, f: impl FnOnce(&mut Job) -> T) -> Option<T> {
        self.lock().1.get_mut(id).map(f)
    }
}

/// Reports `(frames_done, frames_total)`.
pub type ProgressFn<'a> = &'a mut dyn FnMut(usize, usize);

/// Queue of jobs carrying a payload `P`.
pub struct JobQueue<P> {
    shared: Arc<Shared>,
    sender: Mutex<Option<mpsc::Sender<(String, P)>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl<P: Send + 'static> JobQueue<P> {
    /// Starts the worker. `make_runner` is called on the worker thread, so the runner may own
    /// thread-bound state such as a GPU pipeline.
    pub fn start<R>(make_runner: impl FnOnce() -> R + Send + 'static) -> Self
    where
        R: FnMut(P, Arc<AtomicBool>, ProgressFn) -> ApiResult<Vec<PathBuf>>,
    {
        let shared = Arc::new(Shared::default());
        let (tx, rx) = mpsc::channel::<(String, P)>();
        let worker_shared = shared.clone();
        let worker = thread::spawn(move || {
            let mut runner = make_runner();
            for (id, payload) in rx {
                let cancel = worker_shared.with_job(&id, |job| {
                    (job.state == JobState::Queued).then(|| {
                        job.state = JobState::Running;
                        job.started = Some(Instant::now());
                        job.cancel.clone()
                    })
                });
                // `None` inside means the job was cancelled while it was queued.
                let Some(Some(cancel)) = cancel else { continue };

                let mut progress = |done, total| {
                    worker_shared.with_job(&id, |job| {
                        job.frames_done = done;
                        job.frames_total = total;
                    });
                };
                let result =
                    catch_unwind(AssertUnwindSafe(|| runner(payload, cancel, &mut progress)))
                        .unwrap_or_else(|_| {
                            Err(ApiError::internal("The transcode crashed unexpectedly"))
                        });
                worker_shared.with_job(&id, |job| job.finish(result));
                worker_shared.finished.notify_all();
            }
        });
        Self {
            shared,
            sender: Mutex::new(Some(tx)),
            worker: Mutex::new(Some(worker)),
        }
    }

    fn insert(&self, source_path: PathBuf, frames_total: usize) -> String {
        let mut guard = self.shared.lock();
        guard.0 += 1;
        let id = format!("job-{}", guard.0);
        let job = Job {
            state: JobState::Queued,
            source_path,
            frames_done: 0,
            frames_total,
            started: None,
            elapsed: None,
            output_paths: Vec::new(),
            error: None,
            cancel: Arc::default(),
        };
        guard.1.insert(id.clone(), job);
        id
    }

    /// Queues a job and returns its id immediately.
    pub fn submit(&self, source_path: PathBuf, frames_total: usize, payload: P) -> String {
        let id = self.insert(source_path, frames_total);
        let sender = self.sender.lock().unwrap_or_else(|e| e.into_inner());
        let sent = sender
            .as_ref()
            .is_some_and(|tx| tx.send((id.clone(), payload)).is_ok());
        if !sent {
            let stopped = Err(ApiError::internal("The job worker has stopped"));
            self.shared.with_job(&id, |job| job.finish(stopped));
        }
        id
    }

    /// Records a job that failed validation, so every batch item gets an id.
    pub fn submit_failed(&self, source_path: PathBuf, error: ApiError) -> String {
        let id = self.insert(source_path, 0);
        self.shared.with_job(&id, |job| job.finish(Err(error)));
        id
    }

    pub fn status(&self, id: &str) -> ApiResult<JobStatus> {
        self.shared
            .with_job(id, |job| job.status(id))
            .ok_or_else(|| {
                ApiError::new("job_not_found", format!("No job with id '{id}'"))
                    .hint("Job ids are only valid until the server restarts.")
            })
    }

    /// Cancels a job and waits up to `wait` for a running one to stop and remove its partial file.
    /// Cancelling a finished job changes nothing.
    pub fn cancel(&self, id: &str, wait: Duration) -> ApiResult<JobStatus> {
        self.shared.with_job(id, |job| {
            job.cancel.store(true, Ordering::Relaxed);
            if job.state == JobState::Queued {
                job.finish(Err(ApiError::cancelled()));
            }
        });
        let still_running = |s: &mut (u64, HashMap<String, Job>)| {
            s.1.get(id).is_some_and(|job| !job.state.is_finished())
        };
        drop(
            self.shared
                .finished
                .wait_timeout_while(self.shared.lock(), wait, still_running),
        );
        self.status(id)
    }

    /// Cancels everything and waits for the worker, so no partial file is left behind.
    pub fn shutdown(&self) {
        let sender = self.sender.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(sender);
        for job in self.shared.lock().1.values_mut() {
            job.cancel.store(true, Ordering::Relaxed);
            if job.state == JobState::Queued {
                job.finish(Err(ApiError::cancelled()));
            }
        }
        let worker = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(worker) = worker {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WAIT: Duration = Duration::from_secs(20);

    /// Payload = frames to "encode", 1 ms each; 0 panics.
    fn queue(log: Arc<Mutex<Vec<usize>>>) -> JobQueue<usize> {
        JobQueue::start(move || {
            move |frames: usize, cancel: Arc<AtomicBool>, progress: ProgressFn| {
                assert!(frames > 0, "simulated crash");
                for i in 0..frames {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(ApiError::cancelled());
                    }
                    thread::sleep(Duration::from_millis(1));
                    progress(i + 1, frames);
                }
                log.lock().unwrap().push(frames);
                Ok(vec![PathBuf::from(format!("{frames}.mov"))])
            }
        })
    }

    fn wait_finished(q: &JobQueue<usize>, id: &str) -> JobStatus {
        let start = Instant::now();
        loop {
            let s = q.status(id).unwrap();
            if s.state.is_finished() {
                return s;
            }
            assert!(start.elapsed() < WAIT, "job {id} did not finish");
            thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn jobs_run_in_order_and_a_crash_does_not_stop_the_queue() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let q = queue(log.clone());
        let a = q.submit("a".into(), 5, 5);
        let crash = q.submit("x".into(), 1, 0);
        let bad = q.submit_failed("y".into(), ApiError::new("file_not_found", "y"));
        let b = q.submit("b".into(), 3, 3);

        let done = wait_finished(&q, &b);
        assert_eq!(done.state, JobState::Completed);
        assert_eq!((done.frames_done, done.progress_percent), (3, 100.0));
        assert_eq!(done.output_paths, [PathBuf::from("3.mov")]);
        assert_eq!(q.status(&a).unwrap().state, JobState::Completed);
        assert_eq!(*log.lock().unwrap(), [5, 3]);
        let code = |id| q.status(id).unwrap().error.unwrap().code;
        assert_eq!(code(&crash), "internal_error");
        assert_eq!(code(&bad), "file_not_found");
        assert_eq!(q.status("job-99").unwrap_err().code, "job_not_found");
    }

    #[test]
    fn cancel_stops_running_and_queued_jobs() {
        let q = queue(Arc::default());
        let running = q.submit("a".into(), 60_000, 60_000);
        let queued = q.submit("b".into(), 5, 5);
        while q.status(&running).unwrap().frames_done == 0 {
            thread::sleep(Duration::from_millis(1));
        }
        assert!(q.status(&running).unwrap().eta_seconds.unwrap() > 0.0);
        assert_eq!(q.cancel(&queued, WAIT).unwrap().state, JobState::Cancelled);
        assert_eq!(q.cancel(&running, WAIT).unwrap().state, JobState::Cancelled);
        assert_eq!(q.cancel("nope", WAIT).unwrap_err().code, "job_not_found");

        let next = q.submit("c".into(), 2, 2);
        assert_eq!(wait_finished(&q, &next).state, JobState::Completed);
        assert_eq!(q.cancel(&next, WAIT).unwrap().state, JobState::Completed);
    }

    #[test]
    fn shutdown_cancels_everything() {
        let q = queue(Arc::default());
        let a = q.submit("a".into(), 60_000, 60_000);
        let b = q.submit("b".into(), 5, 5);
        q.shutdown();
        assert_eq!(q.status(&a).unwrap().state, JobState::Cancelled);
        assert_eq!(q.status(&b).unwrap().state, JobState::Cancelled);
        let late = q.submit("c".into(), 1, 1);
        assert_eq!(q.status(&late).unwrap().state, JobState::Failed);
    }
}
