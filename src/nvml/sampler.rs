//! Background `Condvar`-driven NVML [`PowerSampler`].

use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::error::{CoreWeirError, Result};
use crate::nvml::live::NvmlMonitor;
use crate::nvml::snapshot::{compute_energy_window_with_bounds, EnergyWindow, GpuSnapshot};

struct SamplerState {
    samples: Vec<GpuSnapshot>,
    first_error: Option<CoreWeirError>,
}

/// Background telemetry sampler with pre-allocated storage and `Condvar` teardown.
pub struct PowerSampler {
    monitor: Arc<NvmlMonitor>,
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    state: Arc<Mutex<SamplerState>>,
    thread: Option<JoinHandle<()>>,
    start_instant: Instant,
    start_energy_mj: Option<u64>,
}

impl PowerSampler {
    /// Starts sampling `monitor` every `interval_ms` with pre-allocated capacity for `expected_window_ms`.
    pub fn start(
        monitor: Arc<NvmlMonitor>,
        expected_window_ms: u64,
        interval_ms: u64,
    ) -> Result<Self> {
        let interval = Duration::from_millis(interval_ms.max(1));
        let cap = (expected_window_ms / interval_ms.max(1)) as usize + 32;

        let start_instant = Instant::now();
        let s0 = monitor.snapshot()?;
        let start_energy_mj = s0.energy_mj;

        let mut samples = Vec::with_capacity(cap);
        samples.push(s0);

        let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));
        let state = Arc::new(Mutex::new(SamplerState {
            samples,
            first_error: None,
        }));

        let mon_bg = Arc::clone(&monitor);
        let stop_bg = Arc::clone(&stop_signal);
        let state_bg = Arc::clone(&state);

        let thread = thread::spawn(move || {
            let (lock, cvar) = &*stop_bg;
            let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !*stopped {
                let (next_guard, wait_res) = cvar
                    .wait_timeout(stopped, interval)
                    .unwrap_or_else(|e| e.into_inner());
                stopped = next_guard;
                if *stopped {
                    break;
                }
                if wait_res.timed_out() {
                    drop(stopped);
                    match mon_bg.snapshot() {
                        Ok(snap) => {
                            let mut st = state_bg.lock().unwrap_or_else(|e| e.into_inner());
                            st.samples.push(snap);
                        }
                        Err(err) => {
                            let mut st = state_bg.lock().unwrap_or_else(|e| e.into_inner());
                            if st.first_error.is_none() {
                                st.first_error = Some(err);
                            }
                            break;
                        }
                    }
                    stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            }
        });

        Ok(Self {
            monitor,
            stop_signal,
            state,
            thread: Some(thread),
            start_instant,
            start_energy_mj,
        })
    }

    /// Returns the most recent live [`GpuSnapshot`] already captured by the background
    /// sampling thread without blocking or issuing an extra NVML ioctl.
    #[must_use]
    pub fn latest_snapshot(&self) -> Option<GpuSnapshot> {
        self.state
            .try_lock()
            .ok()
            .and_then(|st| st.samples.last().cloned())
    }

    /// Signals immediate sampler stop via `Condvar`, joins the thread, and computes [`EnergyWindow`].
    pub fn stop(mut self) -> Result<EnergyWindow> {
        self.finish_internal()
    }

    fn finish_internal(&mut self) -> Result<EnergyWindow> {
        {
            let (lock, cvar) = &*self.stop_signal;
            let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
            *stopped = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            if let Err(payload) = handle.join() {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown panic".to_string()
                };
                return Err(CoreWeirError::Nvml(format!(
                    "PowerSampler background thread panicked: {msg}"
                )));
            }
        }

        let s_end = self.monitor.snapshot()?;
        let wall_duration_s = self.start_instant.elapsed().as_secs_f64().max(1e-6);

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = guard.first_error.take() {
            return Err(err);
        }
        guard.samples.push(s_end);
        let duration_s = guard
            .samples
            .last()
            .zip(guard.samples.first())
            .map(|(b, a)| b.timestamp_s - a.timestamp_s)
            .filter(|dt| dt.is_finite() && *dt > 1e-6)
            .unwrap_or(wall_duration_s);

        let max_bound_w = self
            .monitor
            .power_limit_bounds_w()
            .ok()
            .flatten()
            .map(|(_, hi)| hi);
        compute_energy_window_with_bounds(
            &guard.samples,
            duration_s,
            self.start_energy_mj,
            "nvml",
            max_bound_w,
        )
    }
}

impl Drop for PowerSampler {
    fn drop(&mut self) {
        if self.thread.is_some() {
            let (lock, cvar) = &*self.stop_signal;
            let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
            *stopped = true;
            cvar.notify_all();
            drop(stopped);
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }
}
