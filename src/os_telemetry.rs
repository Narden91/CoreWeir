//! Cross-platform OS host, network interface, and loopback fabric telemetry.
//!
//! Zero external crate dependencies beyond `serde` and `std` — compiles under
//! `--no-default-features`, default (`cli,driver,nvml`), and `--features full`.
//!
//! - **Windows:** queries `kernel32` (`GetSystemTimes`, `GetSystemInfo`,
//!   `GlobalMemoryStatusEx`, `GetProcessTimes`), `psapi` (`GetProcessMemoryInfo`),
//!   and `iphlpapi` (`GetIfTable2`, `FreeMibTable`).
//! - **Linux:** reads `/proc/stat`, `/proc/meminfo`, `/proc/self/{stat,status}`,
//!   `/proc/net/dev`, and `/sys/class/net/<iface>/{operstate,mtu,speed}`.
//! - **Loopback fabric probe:** binds `127.0.0.1:0` with `std::net::{TcpListener, TcpStream}`
//!   to measure real ping-pong RTT percentiles and bulk TCP throughput.

use std::cmp::Ordering;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::_internal::stats::linear_quantile;
use crate::error::{CoreWeirError, Result};

/// Snapshot of a single active OS network adapter (`OperStatus == Up`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NicSnapshot {
    /// Interface description or kernel device name (e.g. `"eth0"`, `"Intel(R) Wi-Fi ..."`).
    pub name: String,
    /// Human-readable adapter alias (e.g. `"Wi-Fi"`, `"Loopback Pseudo-Interface 1"`).
    pub alias: String,
    /// Maximum transmission unit in bytes.
    pub mtu: u32,
    /// Nominal transmit link speed in bits per second (`0` if unknown).
    pub tx_link_bps: u64,
    /// Nominal receive link speed in bits per second (`0` if unknown).
    pub rx_link_bps: u64,
    /// Cumulative received octets.
    pub in_octets: u64,
    /// Cumulative transmitted octets.
    pub out_octets: u64,
    /// Cumulative inbound packet errors.
    pub in_errors: u64,
    /// Cumulative outbound packet errors.
    pub out_errors: u64,
    /// Cumulative inbound discarded packets.
    pub in_discards: u64,
    /// Cumulative outbound discarded packets.
    pub out_discards: u64,
}

/// Measured host OS CPU, memory, process, and active network adapter snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OsHostSnapshot {
    /// Seconds elapsed since [`OsTelemetryProvider::new`].
    pub timestamp_s: f64,
    /// Host-wide CPU utilization percentage across all logical CPUs in `[0.0, 100.0]`.
    pub cpu_util_pct: f64,
    /// Logical processor count exposed to the OS.
    pub logical_cpus: u32,
    /// Total physical RAM in bytes.
    pub ram_total_bytes: u64,
    /// Currently available physical RAM in bytes.
    pub ram_avail_bytes: u64,
    /// Percentage of physical RAM in use in `[0.0, 100.0]`.
    pub ram_used_pct: f64,
    /// Current process resident set size (working set) in bytes.
    pub proc_rss_bytes: u64,
    /// Current process CPU utilization percentage normalized by total host capacity in `[0.0, 100.0]`.
    pub proc_cpu_pct: f64,
    /// Active (`Up`) OS network interfaces.
    pub nics: Vec<NicSnapshot>,
}

/// Measured local TCP loopback fabric latency and throughput probe metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopbackProbeMetrics {
    /// Median (`p50`) 64-byte TCP ping-pong round-trip latency in milliseconds.
    pub rtt_p50_ms: f64,
    /// Tail (`p95`) 64-byte TCP ping-pong round-trip latency in milliseconds.
    pub rtt_p95_ms: f64,
    /// Measured bulk TCP loopback throughput in Gigabits per second (Gbps).
    pub throughput_gbps: f64,
    /// Total bulk payload bytes transferred during the throughput phase.
    pub payload_bytes: usize,
    /// Number of ping-pong iterations executed for RTT percentiles.
    pub rtt_iters: usize,
}

#[derive(Debug, Clone, Copy)]
struct CpuSampleState {
    host_idle: u64,
    host_total: u64,
    proc_cpu: u64,
    wall: Instant,
}

/// Thread-safe live OS host and network adapter telemetry reader.
pub struct OsTelemetryProvider {
    origin: Instant,
    prev: Mutex<CpuSampleState>,
}

impl OsTelemetryProvider {
    /// Initializes an OS telemetry provider and captures an initial CPU/process baseline.
    ///
    /// Takes a short 25 ms baseline spacing so the very first [`Self::snapshot`] call yields
    /// an immediately valid CPU utilization delta without blocking callers thereafter.
    pub fn new() -> Result<Self> {
        let origin = Instant::now();
        let (host_idle, host_total) = platform::read_host_cpu_ticks()?;
        let proc_cpu = platform::read_proc_cpu_ticks()?;
        thread::sleep(Duration::from_millis(25));
        Ok(Self {
            origin,
            prev: Mutex::new(CpuSampleState {
                host_idle,
                host_total,
                proc_cpu,
                wall: Instant::now() - Duration::from_millis(25),
            }),
        })
    }

    /// Captures a live [`OsHostSnapshot`] with host CPU, RAM, process RSS/CPU, and active NICs.
    pub fn snapshot(&self) -> Result<OsHostSnapshot> {
        self.snapshot_inner(true)
    }

    /// Captures a lightweight [`OsHostSnapshot`] with host CPU, RAM, and process RSS/CPU,
    /// skipping OS network adapter enumeration (returns empty `nics`).
    pub fn snapshot_basic(&self) -> Result<OsHostSnapshot> {
        self.snapshot_inner(false)
    }

    fn snapshot_inner(&self, include_nics: bool) -> Result<OsHostSnapshot> {
        let now = Instant::now();
        let logical_cpus = platform::read_logical_cpus()?;
        let (ram_total_bytes, ram_avail_bytes) = platform::read_ram_bytes()?;
        let ram_used_pct = if ram_total_bytes > 0 {
            let used = ram_total_bytes.saturating_sub(ram_avail_bytes) as f64;
            (used / (ram_total_bytes as f64) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let proc_rss_bytes = platform::read_proc_rss_bytes()?;
        let nics = if include_nics {
            platform::read_active_nics()?
        } else {
            Vec::new()
        };

        let (host_idle, host_total) = platform::read_host_cpu_ticks()?;
        let proc_cpu = platform::read_proc_cpu_ticks()?;

        let mut guard = self.prev.lock().unwrap_or_else(|e| e.into_inner());
        let d_total = host_total.saturating_sub(guard.host_total);
        let d_idle = host_idle.saturating_sub(guard.host_idle);
        let cpu_util_pct = if d_total > 0 {
            let busy = d_total.saturating_sub(d_idle) as f64;
            (busy / (d_total as f64) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };

        let d_proc = proc_cpu.saturating_sub(guard.proc_cpu);
        let proc_cpu_pct = if d_total > 0 {
            ((d_proc as f64) / (d_total as f64) * 100.0).clamp(0.0, 100.0)
        } else {
            let dt_ticks = now
                .saturating_duration_since(guard.wall)
                .as_secs_f64()
                .max(1e-6)
                * f64::from(logical_cpus.max(1))
                * (platform::TICKS_PER_SEC as f64);
            ((d_proc as f64) / dt_ticks * 100.0).clamp(0.0, 100.0)
        };

        // Only advance the baseline if enough time/ticks elapsed to compute a stable delta.
        if d_total > 0 || now.saturating_duration_since(guard.wall) >= Duration::from_millis(5) {
            guard.host_idle = host_idle;
            guard.host_total = host_total;
            guard.proc_cpu = proc_cpu;
            guard.wall = now;
        }

        Ok(OsHostSnapshot {
            timestamp_s: self.origin.elapsed().as_secs_f64(),
            cpu_util_pct,
            logical_cpus,
            ram_total_bytes,
            ram_avail_bytes,
            ram_used_pct,
            proc_rss_bytes,
            proc_cpu_pct,
            nics,
        })
    }
}

/// Probes real local TCP loopback latency (`rtt_p50_ms`, `rtt_p95_ms`) and bulk throughput
/// (`throughput_gbps`) over `127.0.0.1:0` using `std::net::{TcpListener, TcpStream}`.
pub fn probe_loopback_fabric(payload_bytes: usize, rtt_iters: usize) -> Result<LoopbackProbeMetrics> {
    if payload_bytes == 0 || rtt_iters == 0 {
        return Err(CoreWeirError::Routing(format!(
            "Loopback probe requires payload_bytes > 0 and rtt_iters > 0 (got payload_bytes={payload_bytes}, rtt_iters={rtt_iters})"
        )));
    }

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;

    let server_handle = thread::spawn(move || -> std::io::Result<()> {
        // Phase 1: Ping-pong RTT echo connection.
        let (mut rtt_stream, _) = listener.accept()?;
        let _ = rtt_stream.set_nodelay(true);
        let mut ping_buf = [0u8; 64];
        for _ in 0..rtt_iters {
            rtt_stream.read_exact(&mut ping_buf)?;
            rtt_stream.write_all(&ping_buf)?;
        }
        drop(rtt_stream);

        // Phase 2: Bulk throughput sink + 1-byte completion ACK.
        let (mut bulk_stream, _) = listener.accept()?;
        let _ = bulk_stream.set_nodelay(true);
        let mut sink = vec![0u8; 64 * 1024];
        let mut remaining = payload_bytes;
        while remaining > 0 {
            let to_read = remaining.min(sink.len());
            let n = bulk_stream.read(&mut sink[..to_read])?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "Loopback bulk stream closed before payload_bytes received",
                ));
            }
            remaining -= n;
        }
        bulk_stream.write_all(&[0xAC])?;
        Ok(())
    });

    // Phase 1 client: measure `rtt_iters` 64-byte ping-pong round trips.
    let mut rtt_client = TcpStream::connect(addr)?;
    rtt_client.set_nodelay(true)?;
    let _ = rtt_client.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = rtt_client.set_write_timeout(Some(Duration::from_secs(5)));

    let mut ping = [0x5Au8; 64];
    let mut pong = [0u8; 64];
    let mut rtts_ms = Vec::with_capacity(rtt_iters);
    for i in 0..rtt_iters {
        ping[0] = (i & 0xff) as u8;
        let t0 = Instant::now();
        rtt_client.write_all(&ping)?;
        rtt_client.read_exact(&mut pong)?;
        rtts_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    drop(rtt_client);

    rtts_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let rtt_p50_ms = linear_quantile(&rtts_ms, 0.50);
    let rtt_p95_ms = linear_quantile(&rtts_ms, 0.95);

    // Phase 2 client: send `payload_bytes` and await 1-byte completion ACK.
    let mut bulk_client = TcpStream::connect(addr)?;
    bulk_client.set_nodelay(true)?;
    let _ = bulk_client.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = bulk_client.set_write_timeout(Some(Duration::from_secs(10)));

    let chunk = vec![0xA5u8; payload_bytes.min(64 * 1024)];
    let t_bulk = Instant::now();
    let mut sent = 0usize;
    while sent < payload_bytes {
        let n = (payload_bytes - sent).min(chunk.len());
        bulk_client.write_all(&chunk[..n])?;
        sent += n;
    }
    let mut ack = [0u8; 1];
    bulk_client.read_exact(&mut ack)?;
    let elapsed_s = t_bulk.elapsed().as_secs_f64().max(1e-6);
    drop(bulk_client);

    match server_handle.join() {
        Ok(Ok(())) => {}
        Ok(Err(err)) => return Err(CoreWeirError::Io(format!("Loopback probe server I/O error: {err}"))),
        Err(_) => {
            return Err(CoreWeirError::Io(
                "Loopback probe server thread panicked".to_string(),
            ))
        }
    }

    let throughput_gbps = (payload_bytes as f64 * 8.0) / (elapsed_s * 1e9);

    Ok(LoopbackProbeMetrics {
        rtt_p50_ms,
        rtt_p95_ms,
        throughput_gbps,
        payload_bytes,
        rtt_iters,
    })
}

/// Resolves an OS process basename for `pid` when accessible to the current user.
pub fn resolve_process_name(pid: u32) -> Option<String> {
    platform::resolve_process_name(pid)
}

/// Reads the current process resident set size (working set) in bytes.
pub fn read_current_proc_rss_bytes() -> Result<u64> {
    platform::read_proc_rss_bytes()
}

#[cfg(target_os = "windows")]
mod platform {
    use std::ffi::c_void;

    use crate::error::{CoreWeirError, Result};
    use crate::os_telemetry::NicSnapshot;

    /// Windows `FILETIME` uses 100-nanosecond intervals (10_000_000 ticks per second).
    pub const TICKS_PER_SEC: u64 = 10_000_000;

    #[repr(C)]
    #[derive(Copy, Clone, Default)]
    struct FileTime {
        dw_low_date_time: u32,
        dw_high_date_time: u32,
    }

    impl FileTime {
        fn to_u64(self) -> u64 {
            (u64::from(self.dw_high_date_time) << 32) | u64::from(self.dw_low_date_time)
        }
    }

    #[repr(C)]
    #[derive(Copy, Clone, Default)]
    struct SystemInfo {
        dw_oem_id: u32,
        dw_page_size: u32,
        lp_min_app_addr: usize,
        lp_max_app_addr: usize,
        dw_active_processor_mask: usize,
        dw_number_of_processors: u32,
        dw_processor_type: u32,
        dw_allocation_granularity: u32,
        w_processor_level: u16,
        w_processor_revision: u16,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    impl Default for MemoryStatusEx {
        fn default() -> Self {
            Self {
                dw_length: std::mem::size_of::<Self>() as u32,
                dw_memory_load: 0,
                ull_total_phys: 0,
                ull_avail_phys: 0,
                ull_total_page_file: 0,
                ull_avail_page_file: 0,
                ull_total_virtual: 0,
                ull_avail_virtual: 0,
                ull_avail_extended_virtual: 0,
            }
        }
    }

    #[repr(C)]
    #[derive(Copy, Clone, Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    const IF_MAX_STRING_SIZE: usize = 256;
    const IF_MAX_PHYS_ADDRESS_LENGTH: usize = 32;
    const IF_OPER_STATUS_UP: i32 = 1;

    #[repr(C)]
    #[derive(Copy, Clone)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    /// Exact Windows SDK `MIB_IF_ROW2` layout (`netioapi.h`).
    #[repr(C)]
    #[derive(Copy, Clone)]
    struct MibIfRow2 {
        interface_luid: u64,
        interface_index: u32,
        interface_guid: Guid,
        alias: [u16; IF_MAX_STRING_SIZE + 1],
        description: [u16; IF_MAX_STRING_SIZE + 1],
        physical_address_length: u32,
        physical_address: [u8; IF_MAX_PHYS_ADDRESS_LENGTH],
        permanent_physical_address: [u8; IF_MAX_PHYS_ADDRESS_LENGTH],
        mtu: u32,
        if_type: u32,
        tunnel_type: u32,
        media_type: u32,
        physical_medium_type: u32,
        access_type: u32,
        direction_type: u32,
        interface_and_oper_status_flags: u8,
        oper_status: i32,
        admin_status: i32,
        media_connect_state: i32,
        network_guid: Guid,
        connection_type: i32,
        transmit_link_speed: u64,
        receive_link_speed: u64,
        in_octets: u64,
        in_ucast_pkts: u64,
        in_nucast_pkts: u64,
        in_discards: u64,
        in_errors: u64,
        in_unknown_protos: u64,
        in_ucast_octets: u64,
        in_multicast_octets: u64,
        in_broadcast_octets: u64,
        out_octets: u64,
        out_ucast_pkts: u64,
        out_nucast_pkts: u64,
        out_discards: u64,
        out_errors: u64,
        out_ucast_octets: u64,
        out_multicast_octets: u64,
        out_broadcast_octets: u64,
        out_q_len: u64,
    }

    const _: () = assert!(std::mem::size_of::<MibIfRow2>() == 1352);

    #[repr(C)]
    struct MibIfTable2 {
        num_entries: u32,
        table: [MibIfRow2; 1],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetSystemTimes(
            lp_idle_time: *mut FileTime,
            lp_kernel_time: *mut FileTime,
            lp_user_time: *mut FileTime,
        ) -> i32;
        fn GetSystemInfo(lp_system_info: *mut SystemInfo);
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessTimes(
            h_process: *mut c_void,
            lp_creation_time: *mut FileTime,
            lp_exit_time: *mut FileTime,
            lp_kernel_time: *mut FileTime,
            lp_user_time: *mut FileTime,
        ) -> i32;
        fn OpenProcess(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_process_id: u32,
        ) -> *mut c_void;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn QueryFullProcessImageNameW(
            h_process: *mut c_void,
            dw_flags: u32,
            lp_exe_name: *mut u16,
            lpdw_size: *mut u32,
        ) -> i32;
    }

    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;

    struct HandleGuard(*mut c_void);

    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Valid Win32 `HANDLE` opened by `OpenProcess`.
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    #[link(name = "iphlpapi")]
    extern "system" {
        fn GetIfTable2(table: *mut *mut MibIfTable2) -> u32;
        fn FreeMibTable(memory: *mut c_void);
    }

    struct MibTableGuard(*mut MibIfTable2);

    impl Drop for MibTableGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Pointer returned by `GetIfTable2` must be freed via `FreeMibTable`.
                unsafe { FreeMibTable(self.0.cast::<c_void>()) };
            }
        }
    }

    fn utf16_z_to_string(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len]).trim().to_string()
    }

    pub fn read_logical_cpus() -> Result<u32> {
        let mut info = SystemInfo::default();
        // SAFETY: `info` is a valid stack `SYSTEM_INFO` struct.
        unsafe { GetSystemInfo(&mut info) };
        if info.dw_number_of_processors == 0 {
            return Err(CoreWeirError::TelemetryUnavailable(
                "Win32 GetSystemInfo reported 0 logical processors".to_string(),
            ));
        }
        Ok(info.dw_number_of_processors)
    }

    pub fn read_host_cpu_ticks() -> Result<(u64, u64)> {
        let mut idle = FileTime::default();
        let mut kernel = FileTime::default();
        let mut user = FileTime::default();
        // SAFETY: Valid mutable `FILETIME` pointers.
        let ok = unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) };
        if ok == 0 {
            return Err(CoreWeirError::TelemetryUnavailable(format!(
                "Win32 GetSystemTimes failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        // In Win32 `GetSystemTimes`, `kernel` includes `idle`.
        let idle_ticks = idle.to_u64();
        let total_ticks = kernel.to_u64().saturating_add(user.to_u64());
        Ok((idle_ticks, total_ticks))
    }

    pub fn read_ram_bytes() -> Result<(u64, u64)> {
        let mut mem = MemoryStatusEx::default();
        // SAFETY: `dw_length` is initialized to `size_of::<MemoryStatusEx>()`.
        let ok = unsafe { GlobalMemoryStatusEx(&mut mem) };
        if ok == 0 || mem.ull_total_phys == 0 {
            return Err(CoreWeirError::TelemetryUnavailable(format!(
                "Win32 GlobalMemoryStatusEx failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok((mem.ull_total_phys, mem.ull_avail_phys))
    }

    pub fn read_proc_rss_bytes() -> Result<u64> {
        let mut pmc = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            ..Default::default()
        };
        // SAFETY: `GetCurrentProcess()` returns the pseudo-handle for the current process.
        let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
        if ok == 0 {
            return Err(CoreWeirError::TelemetryUnavailable(format!(
                "Win32 GetProcessMemoryInfo failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(pmc.working_set_size as u64)
    }

    pub fn read_proc_cpu_ticks() -> Result<u64> {
        let mut creation = FileTime::default();
        let mut exit = FileTime::default();
        let mut kernel = FileTime::default();
        let mut user = FileTime::default();
        // SAFETY: `GetCurrentProcess()` and stack `FILETIME` structs are valid.
        let ok = unsafe {
            GetProcessTimes(
                GetCurrentProcess(),
                &mut creation,
                &mut exit,
                &mut kernel,
                &mut user,
            )
        };
        if ok == 0 {
            return Err(CoreWeirError::TelemetryUnavailable(format!(
                "Win32 GetProcessTimes failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(kernel.to_u64().saturating_add(user.to_u64()))
    }

    pub fn read_active_nics() -> Result<Vec<NicSnapshot>> {
        let mut raw_table: *mut MibIfTable2 = std::ptr::null_mut();
        // SAFETY: `raw_table` receives a system-allocated `MIB_IF_TABLE2` freed by `MibTableGuard`.
        let status = unsafe { GetIfTable2(&mut raw_table) };
        if status != 0 || raw_table.is_null() {
            return Err(CoreWeirError::TelemetryUnavailable(format!(
                "Win32 GetIfTable2 failed with status {status}"
            )));
        }
        let _guard = MibTableGuard(raw_table);

        // SAFETY: `raw_table` is non-null and initialized by `GetIfTable2`.
        // Use `addr_of!` so we never form a `&[MibIfRow2; 1]` reference that shrinks provenance past index 0.
        let num_entries = unsafe { std::ptr::addr_of!((*raw_table).num_entries).read() } as usize;
        let table_ptr = unsafe { std::ptr::addr_of!((*raw_table).table) }.cast::<MibIfRow2>();
        // SAFETY: `table_ptr` points to `num_entries` contiguous `MibIfRow2` entries allocated by `GetIfTable2`.
        let rows = unsafe { std::slice::from_raw_parts(table_ptr, num_entries) };

        let mut nics = Vec::new();
        for row in rows {
            if row.oper_status != IF_OPER_STATUS_UP {
                continue;
            }
            // Skip NDIS lightweight filter / unconfigured virtual entries with no name and 0 MTU.
            let alias = utf16_z_to_string(&row.alias);
            let name = utf16_z_to_string(&row.description);
            if alias.is_empty() && name.is_empty() {
                continue;
            }
            // Skip Win32 `ULONG64_MAX` unknown link-speed sentinel.
            let tx_link_bps = if row.transmit_link_speed == u64::MAX {
                0
            } else {
                row.transmit_link_speed
            };
            let rx_link_bps = if row.receive_link_speed == u64::MAX {
                0
            } else {
                row.receive_link_speed
            };
            nics.push(NicSnapshot {
                name: if name.is_empty() { alias.clone() } else { name },
                alias,
                mtu: row.mtu,
                tx_link_bps,
                rx_link_bps,
                in_octets: row.in_octets,
                out_octets: row.out_octets,
                in_errors: row.in_errors,
                out_errors: row.out_errors,
                in_discards: row.in_discards,
                out_discards: row.out_discards,
            });
        }
        Ok(nics)
    }

    pub fn resolve_process_name(pid: u32) -> Option<String> {
        if pid == 0 {
            return None;
        }
        // SAFETY: `OpenProcess` returns NULL on failure or a handle closed via `HandleGuard`.
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return None;
        }
        let _guard = HandleGuard(handle);

        let mut buf = [0u16; 1024];
        let mut size = buf.len() as u32;
        // SAFETY: `handle` is valid and `buf` holds `size` UTF-16 code units.
        let ok = unsafe { QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut size) };
        if ok == 0 || size == 0 {
            return None;
        }
        let n = (size as usize).min(buf.len());
        let path_str = String::from_utf16_lossy(&buf[..n]);
        let trimmed = path_str.trim_end_matches('\0').trim();
        if trimmed.is_empty() {
            return None;
        }
        let name = std::path::Path::new(trimmed)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(trimmed)
            .trim()
            .to_string();
        if name.is_empty() {
            None
        } else {
            Some(name)
        }
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use std::fs;
    use std::path::Path;

    use crate::error::{CoreWeirError, Result};
    use crate::os_telemetry::NicSnapshot;

    /// Linux `USER_HZ` is universally 100 jiffies per second on x86_64/aarch64.
    pub const TICKS_PER_SEC: u64 = 100;

    pub fn read_logical_cpus() -> Result<u32> {
        let count = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(0);
        if count == 0 {
            return Err(CoreWeirError::TelemetryUnavailable(
                "Unable to determine logical CPU count on Linux".to_string(),
            ));
        }
        Ok(count)
    }

    pub fn read_host_cpu_ticks() -> Result<(u64, u64)> {
        let raw = fs::read_to_string("/proc/stat").map_err(|e| {
            CoreWeirError::TelemetryUnavailable(format!("Failed to read /proc/stat: {e}"))
        })?;
        let first = raw.lines().next().ok_or_else(|| {
            CoreWeirError::TelemetryUnavailable("/proc/stat is empty".to_string())
        })?;
        let mut fields = first.split_whitespace();
        let tag = fields.next().unwrap_or("");
        if tag != "cpu" {
            return Err(CoreWeirError::TelemetryUnavailable(format!(
                "Unexpected /proc/stat header: {tag}"
            )));
        }
        let vals: Vec<u64> = fields.filter_map(|s| s.parse::<u64>().ok()).collect();
        if vals.len() < 4 {
            return Err(CoreWeirError::TelemetryUnavailable(
                "/proc/stat cpu line has fewer than 4 fields".to_string(),
            ));
        }
        // user, nice, system, idle, iowait, irq, softirq, steal...
        let idle = vals[3].saturating_add(vals.get(4).copied().unwrap_or(0));
        let total: u64 = vals.iter().copied().sum();
        Ok((idle, total))
    }

    pub fn read_ram_bytes() -> Result<(u64, u64)> {
        let raw = fs::read_to_string("/proc/meminfo").map_err(|e| {
            CoreWeirError::TelemetryUnavailable(format!("Failed to read /proc/meminfo: {e}"))
        })?;
        let mut total_kib = None;
        let mut avail_kib = None;
        let mut free_kib = None;
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total_kib = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok());
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kib = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok());
            } else if let Some(rest) = line.strip_prefix("MemFree:") {
                free_kib = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok());
            }
        }
        let total = total_kib
            .ok_or_else(|| {
                CoreWeirError::TelemetryUnavailable(
                    "MemTotal missing from /proc/meminfo".to_string(),
                )
            })?
            .saturating_mul(1024);
        let avail = avail_kib.or(free_kib).unwrap_or(0).saturating_mul(1024);
        Ok((total, avail))
    }

    pub fn read_proc_rss_bytes() -> Result<u64> {
        let raw = fs::read_to_string("/proc/self/status").map_err(|e| {
            CoreWeirError::TelemetryUnavailable(format!("Failed to read /proc/self/status: {e}"))
        })?;
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kib) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    return Ok(kib.saturating_mul(1024));
                }
            }
        }
        Err(CoreWeirError::TelemetryUnavailable(
            "VmRSS missing from /proc/self/status".to_string(),
        ))
    }

    pub fn read_proc_cpu_ticks() -> Result<u64> {
        let raw = fs::read_to_string("/proc/self/stat").map_err(|e| {
            CoreWeirError::TelemetryUnavailable(format!("Failed to read /proc/self/stat: {e}"))
        })?;
        // Field 2 is `(comm)` which may contain spaces; slice after the final `)`.
        let after_comm = raw
            .rfind(')')
            .and_then(|idx| raw.get(idx + 1..))
            .ok_or_else(|| {
                CoreWeirError::TelemetryUnavailable(
                    "Malformed /proc/self/stat comm field".to_string(),
                )
            })?;
        let fields: Vec<&str> = after_comm.split_whitespace().collect();
        // After `(comm)`, index 0 is state (field 3), so utime (field 14) is idx 11 and stime (field 15) is idx 12.
        let utime = fields
            .get(11)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let stime = fields
            .get(12)
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        Ok(utime.saturating_add(stime))
    }

    pub fn read_active_nics() -> Result<Vec<NicSnapshot>> {
        let raw = fs::read_to_string("/proc/net/dev").map_err(|e| {
            CoreWeirError::TelemetryUnavailable(format!("Failed to read /proc/net/dev: {e}"))
        })?;
        let mut nics = Vec::new();
        for line in raw.lines().skip(2) {
            let Some((iface_raw, stats_raw)) = line.split_once(':') else {
                continue;
            };
            let iface = iface_raw.trim();
            if iface.is_empty() {
                continue;
            }
            let sys_dir = Path::new("/sys/class/net").join(iface);
            let oper = fs::read_to_string(sys_dir.join("operstate"))
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            // Loopback often reports `unknown` on Linux even when UP.
            let is_up = oper.eq_ignore_ascii_case("up")
                || (iface == "lo" && oper.eq_ignore_ascii_case("unknown"));
            if !is_up {
                continue;
            }
            let cols: Vec<u64> = stats_raw
                .split_whitespace()
                .filter_map(|s| s.parse::<u64>().ok())
                .collect();
            if cols.len() < 12 {
                continue;
            }
            let mtu = fs::read_to_string(sys_dir.join("mtu"))
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .unwrap_or(1500);
            let speed_mbps = fs::read_to_string(sys_dir.join("speed"))
                .ok()
                .and_then(|s| s.trim().parse::<i64>().ok())
                .filter(|&sp| sp > 0)
                .map(|sp| (sp as u64).saturating_mul(1_000_000))
                .unwrap_or(0);

            nics.push(NicSnapshot {
                name: iface.to_string(),
                alias: iface.to_string(),
                mtu,
                tx_link_bps: speed_mbps,
                rx_link_bps: speed_mbps,
                in_octets: cols[0],
                in_errors: cols[2],
                in_discards: cols[3],
                out_octets: cols[8],
                out_errors: cols[10],
                out_discards: cols[11],
            });
        }
        Ok(nics)
    }

    pub fn resolve_process_name(pid: u32) -> Option<String> {
        if pid == 0 {
            return None;
        }
        let raw = fs::read_to_string(format!("/proc/{pid}/comm")).ok()?;
        let name = raw.trim().to_string();
        if name.is_empty() {
            None
        } else {
            Some(name)
        }
    }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
mod platform {
    use crate::error::{CoreWeirError, Result};
    use crate::os_telemetry::NicSnapshot;

    pub const TICKS_PER_SEC: u64 = 100;

    fn unsupported() -> CoreWeirError {
        CoreWeirError::TelemetryUnavailable(
            "OS host telemetry is supported on Windows and Linux".to_string(),
        )
    }

    pub fn read_logical_cpus() -> Result<u32> {
        Err(unsupported())
    }

    pub fn read_host_cpu_ticks() -> Result<(u64, u64)> {
        Err(unsupported())
    }

    pub fn read_ram_bytes() -> Result<(u64, u64)> {
        Err(unsupported())
    }

    pub fn read_proc_rss_bytes() -> Result<u64> {
        Err(unsupported())
    }

    pub fn read_proc_cpu_ticks() -> Result<u64> {
        Err(unsupported())
    }

    pub fn read_active_nics() -> Result<Vec<NicSnapshot>> {
        Err(unsupported())
    }

    pub fn resolve_process_name(_pid: u32) -> Option<String> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_fabric_probe_measures_real_rtt_and_throughput() {
        let metrics = probe_loopback_fabric(512 * 1024, 16).expect("loopback fabric probe");
        assert_eq!(metrics.payload_bytes, 512 * 1024);
        assert_eq!(metrics.rtt_iters, 16);
        assert!(metrics.rtt_p50_ms.is_finite() && metrics.rtt_p50_ms > 0.0);
        assert!(metrics.rtt_p95_ms.is_finite() && metrics.rtt_p95_ms >= metrics.rtt_p50_ms);
        assert!(
            metrics.throughput_gbps.is_finite() && metrics.throughput_gbps > 0.05,
            "unexpected loopback throughput_gbps={}",
            metrics.throughput_gbps
        );
    }

    #[test]
    fn loopback_fabric_probe_rejects_zero_args() {
        assert!(probe_loopback_fabric(0, 8).is_err());
        assert!(probe_loopback_fabric(4096, 0).is_err());
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    #[test]
    fn os_telemetry_provider_measures_real_host_cpu_ram_process_and_nics() {
        let prov = OsTelemetryProvider::new().expect("init OsTelemetryProvider");
        let snap1 = prov.snapshot().expect("first OS snapshot");
        assert!(snap1.logical_cpus >= 1);
        assert!(snap1.ram_total_bytes > 64 * 1024 * 1024);
        assert!(snap1.ram_avail_bytes <= snap1.ram_total_bytes);
        assert!((0.0..=100.0).contains(&snap1.ram_used_pct));
        assert!((0.0..=100.0).contains(&snap1.cpu_util_pct));
        assert!((0.0..=100.0).contains(&snap1.proc_cpu_pct));
        assert!(snap1.proc_rss_bytes > 0);
        assert!(
            !snap1.nics.is_empty(),
            "expected at least one active OS network adapter (including loopback)"
        );
        for nic in &snap1.nics {
            assert!(!nic.name.is_empty());
            assert!(nic.mtu > 0);
        }

        // Second snapshot after brief work verifies delta tracking stays bounded and monotonic.
        std::thread::sleep(Duration::from_millis(20));
        let snap2 = prov.snapshot().expect("second OS snapshot");
        assert!(snap2.timestamp_s > snap1.timestamp_s);
        assert!((0.0..=100.0).contains(&snap2.cpu_util_pct));
        assert!((0.0..=100.0).contains(&snap2.proc_cpu_pct));
    }

    #[test]
    fn resolve_process_name_and_current_proc_rss_match_host_contract() {
        assert_eq!(resolve_process_name(0), None);
        let self_pid = std::process::id();

        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            let name = resolve_process_name(self_pid).expect("current process name");
            assert!(!name.is_empty());
            let rss = read_current_proc_rss_bytes().expect("current process RSS");
            assert!(rss > 0);
        }

        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            assert_eq!(resolve_process_name(self_pid), None);
            assert!(matches!(
                read_current_proc_rss_bytes(),
                Err(CoreWeirError::TelemetryUnavailable(_))
            ));
        }
    }
}
