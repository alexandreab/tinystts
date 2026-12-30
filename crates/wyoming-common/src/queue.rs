//! Bounded inference queue backed by a dedicated worker thread.
//!
//! CPU-bound inference (TinyASR, ONNX Runtime, espeak-ng) must never run on tokio worker
//! threads, and the number of waiting requests must stay bounded. Requests are handed to a
//! single dedicated std thread through a bounded channel; callers wait for the result with a
//! deadline shared between queue-wait and execution.

use std::time::{Duration, Instant};

#[derive(Debug, PartialEq, Eq)]
pub enum QueueError {
    /// Queue is full (more than `depth` requests already waiting).
    Busy,
    /// Deadline expired while waiting for a slot or for the result.
    Timeout,
    /// Worker thread is gone.
    Closed,
}

impl std::fmt::Display for QueueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QueueError::Busy => write!(f, "inference queue is full"),
            QueueError::Timeout => write!(f, "inference timed out"),
            QueueError::Closed => write!(f, "inference worker unavailable"),
        }
    }
}

struct Job<Req, Resp> {
    req: Req,
    reply: tokio::sync::oneshot::Sender<Resp>,
}

pub struct InferenceQueue<Req, Resp> {
    tx: Option<tokio::sync::mpsc::Sender<Job<Req, Resp>>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl<Req: Send + 'static, Resp: Send + 'static> InferenceQueue<Req, Resp> {
    /// Spawn the dedicated worker thread. `depth` bounds how many jobs may wait in the queue.
    pub fn spawn(depth: usize, mut work: impl FnMut(Req) -> Resp + Send + 'static) -> Self {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<Job<Req, Resp>>(depth.max(1));
        let worker = std::thread::Builder::new()
            .name("inference-worker".to_string())
            .spawn(move || {
                while let Some(job) = rx.blocking_recv() {
                    let result = work(job.req);
                    let _ = job.reply.send(result);
                }
            })
            .expect("failed to spawn inference worker thread");
        InferenceQueue {
            tx: Some(tx),
            worker: Some(worker),
        }
    }

    /// Enqueue a request and wait up to `timeout` for queue admission *and* the result.
    pub async fn submit(&self, req: Req, timeout: Duration) -> Result<Resp, QueueError> {
        let deadline = Instant::now() + timeout;
        let remaining = || {
            deadline
                .checked_duration_since(Instant::now())
                .filter(|d| !d.is_zero())
                .ok_or(QueueError::Timeout)
        };
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        let tx = self.tx.as_ref().ok_or(QueueError::Closed)?;
        let send = tx.send(Job {
            req,
            reply: reply_tx,
        });
        match tokio::time::timeout(remaining()?, send).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) => return Err(QueueError::Closed),
            Err(_) => return Err(QueueError::Timeout),
        }
        match tokio::time::timeout(remaining()?, reply_rx).await {
            Ok(Ok(resp)) => Ok(resp),
            Ok(Err(_)) => Err(QueueError::Closed),
            Err(_) => Err(QueueError::Timeout),
        }
    }
}

impl<Req, Resp> Drop for InferenceQueue<Req, Resp> {
    fn drop(&mut self) {
        // Close the channel first so the worker's blocking_recv returns, then join it.
        drop(self.tx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn processes_in_order() {
        let q = InferenceQueue::spawn(4, |x: u32| x * 2);
        assert_eq!(q.submit(3, Duration::from_secs(1)).await, Ok(6));
        assert_eq!(q.submit(5, Duration::from_secs(1)).await, Ok(10));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn busy_when_queue_is_full() {
        // Depth 1: worker holds one job for 500ms; the sender holds one slot (buffered), so
        // a third request finds the channel full while the first is executing.
        let q = std::sync::Arc::new(InferenceQueue::spawn(1, |ms: u64| {
            std::thread::sleep(Duration::from_millis(ms));
            ms
        }));
        let q1 = q.clone();
        let t1 = tokio::spawn(async move { q1.submit(400u64, Duration::from_secs(2)).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let q2 = q.clone();
        let t2 = tokio::spawn(async move { q2.submit(50u64, Duration::from_secs(2)).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let third = q.submit(10u64, Duration::from_millis(100)).await;
        assert_eq!(third, Err(QueueError::Timeout));
        assert_eq!(t1.await.unwrap(), Ok(400));
        assert_eq!(t2.await.unwrap(), Ok(50));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn timeout_on_long_work() {
        let q = InferenceQueue::spawn(2, |ms: u64| {
            std::thread::sleep(Duration::from_millis(ms));
            ms
        });
        let res = q.submit(500u64, Duration::from_millis(100)).await;
        assert_eq!(res, Err(QueueError::Timeout));
    }
}
