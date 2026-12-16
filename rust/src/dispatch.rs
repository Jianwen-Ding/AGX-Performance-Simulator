//! Dispatch-level model: one compute dispatch on the whole GPU.
//!
//! * Occupancy (playground novel-results/2026-10-11-occupancy): resident SIMD groups per core =
//!   min(96, 2 * floor(3328 / (2 * register halves))); 32-lane workgroups cap near 55 groups and 64-lane
//!   ones near 84; whole workgroups only. Threadgroup memory: `tg_capacity`
//!   = 64 KiB per core, measured: floor(65536 / declared bytes) workgroups (playground occupancy finding).
//! * Workgroups are split evenly over the GPU clusters (38 cores: 10, 9, 9, 10) and then over the cores of
//!   each cluster, so the busiest core gets ceil(ceil(n / 4) / 9) workgroups (wg_placement.py: exact for
//!   38..608 workgroups of 64 and 256 lanes). That core sets the time.
//! * That core runs its workgroups in waves of `wgs_per_core`; each simulated wave traces every SIMD group
//!   with its own geometry (`cost::trace_group`) and runs `cost::simulate_groups` with the memory model.
//!   With many waves, `max_waves` of them are simulated (the first, the last, the middle, then 1, 3, 7, ...) and
//!   the others interpolated linearly between the nearest simulated full waves: a grid whose work is concentrated
//!   in its first workgroups (threads past a data-dependent count exit at once: for example keypoint sorting,
//!   compute_keypoints, nonmax_suppression) is not taken to cost its first wave every time.
//! * Launching costs the busiest core max(`wg_launch_ns` per workgroup, `group_launch_ns` per SIMD group)
//!   (empty kernels over 4M-16M threads); it overlaps execution, so the core time is the larger of the two.
//! * time = core time + `launch_ns` (fixed per-dispatch overhead, 5.6 us for a 32-thread empty dispatch).

use crate::cost::{self, GroupCtx, MemModel, Params, Trace};

/// Dynamic paths of every SIMD group of one workgroup (by workgroup id), in place of the cost model's own emulation;
/// `func::trace_workgroups` supplies them for code that reads real memory (driver preambles, root tables, data).
pub type Tracer<'a> = dyn Fn([u32; 3]) -> Result<Vec<Trace>, String> + Sync + 'a;

#[derive(Clone, Debug)]
pub struct Launch {
    /// global size in threads (x, y, z)
    pub grid: [u32; 3],
    /// workgroup size in threads
    pub wg: [u32; 3],
    /// declared registers in 16-bit halves
    pub regs: u32,
    pub tg_bytes: u32,
    pub tg_capacity: u32,
    pub cores: u32,
    /// Optional measured peak workgroup count on one core. This controls the
    /// representative core's waves; it does not prescribe workgroup identities,
    /// simultaneous residency, active cores or a full placement map.
    pub busiest_core_wgs_override: Option<u64>,
    /// set by `simulate_placed`: busy cores by list position (entry k: cores that run a k-th workgroup)
    pub placed_busy: Option<std::sync::Arc<Vec<u64>>>,
    pub clock_mhz: f64,
    pub launch_ns: f64,
    pub wg_launch_ns: f64,
    pub group_launch_ns: f64,
    /// per distinct 64-byte line of code the busiest core's first wave executes: the instruction fetch of a command
    /// whose caches start cold, overlapping execution (0 in the direct-DRM profile, whose calibration includes it; 104 ns for the CUDA driver's
    /// commands: straight-line code 294 -> 4134 bytes, +6.25 us, playground novel-results/2026-11-01-code-fetch)
    pub fetch_line_ns: f64,
    /// the same for a line the first wave's group 0 enters by a taken jump (not prefetched; 0: `fetch_line_ns`).
    /// Runtime profile 300 with 70 for the others (playground novel-results/2026-11-07-uncached-jump-fetch: straight
    /// lines ~70 ns, jumped-to one-line blocks 235-325 ns): llama.cpp's token-generation kernels median 11 -> 9%
    /// (Q8_0 matrix-vector -26 -> -19%, quantize_q8_1 +23 -> +9%), held-out 159 unchanged (results/2026-11-10-sim-accuracy)
    pub fetch_jump_line_ns: f64,
    /// stack (scratch) per thread the kernel uses, and the fixed cost of a command whose kernel has one (the scratch
    /// set up by the launch's helper program: 0 in the drm profile; 5.0 us for the CUDA driver's: real one-group stack kernels
    /// take 7.7-8.9 us in all at a warm clock (results/2026-11-07-stack-slots), while an empty kernel over 38 to
    /// 15,200 workgroups +7.1-8.1 us with --stack 64, playground novel-results/2026-11-01-stack-launch)
    pub stack_bytes: u32,
    pub stack_launch_ns: f64,
    /// per SIMD-group slot of the busiest core that a stack-using kernel occupies in a command (resident workgroups x
    /// groups): the first stack use of each slot costs this, one slot at a time per core, before its group runs (bfs
    /// Kernel2 at 1-1954 workgroups of 512 threads: +1.0-1.3 us per slot up to the 96 resident; 0 in the drm profile;
    /// runtime 1150 ns; results/2026-11-07-stack-slots). AGX_STACK_SLOT_NS overrides
    pub stack_slot_ns: f64,
    /// instruction-cache refetch for kernels whose executed code exceeds the cache: when a wave's distinct 64-byte
    /// lines exceed `icache_lines`, the simulation fetches through a per-core LRU of that many lines (a fall-through
    /// miss `refetch_line_ns`, a taken jump's `fetch_jump_ns`, the group waiting) in place of `fetch_line_ns` per
    /// distinct line. 0: off (drm profile). runtime: 168 lines (12 KiB with the 8-byte-crossing loss of 6-byte streams,
    /// playground novel-results/2026-10-20-icache), 64 / 200 ns (2026-11-07-uncached-jump-fetch). AGX_ICACHE_LINES overrides
    pub icache_lines: usize,
    /// the instruction cache's replacement: one of this many least recently used lines (`cost::MemModel::icache_victims`)
    pub icache_victims: usize,
    pub refetch_line_ns: f64,
    pub fetch_jump_ns: f64,
    /// with `icache_lines`: a cold line run into, streamed through the cache (0: `fetch_line_ns`). Runtime 64: one
    /// group's straight-line code beyond the cache is 70.4 ns per line on the hardware, and the simulation adds ~6 ns of
    /// its own per line to the fetch cost (64 -> 70.3; 70 gave 76.3, +8%); results/2026-11-25-jump-fetch
    pub fetch_cold_stream_ns: f64,
    /// GPU-wide store bandwidth (GB/s), a floor on the time of a dispatch's writes (0: none, the drm profile): stores
    /// that fit the system-level cache went at no cost in the model, measured at ~280-340 GB/s whatever their size
    /// (1520 x 256 threads writing 1.5 / 6 / 24 MB: 9.9 / 22.0 / 72.1 us, after the workgroups' launch; runtime profile
    /// 365, playground novel-results/2026-11-01-store-bandwidth)
    pub store_gbps: f64,
    /// fixed cost of a command whose kernel stores to device memory (the writes reaching memory before the command
    /// ends): 0 in drm; 700 ns in runtime (one workgroup storing 1 KB: 3.0 us against the empty kernel's 2.3)
    pub store_launch_ns: f64,
    /// the waves after the first start with their accesses cached when the dispatch's data fits the system-level cache
    /// (false in drm, whose calibration it would change; true in runtime: the captured launches' median 9% -> 8%, llama.cpp's
    /// within 10% 7 -> 9 of 11)
    pub later_waves_warm: bool,
    /// with `later_waves_warm`: only the first wave's data is warm for later waves; the rest of the data a previous
    /// command left behind is at L2 latency but its first touch in the dispatch goes at the DRAM rate (reads back to
    /// back never exceed ~380 GB/s; results/2026-11-01-fft-shared-captures). The runtime profile sets it
    /// (AGX_PARTIAL_WARM=0 / 1 overrides)
    pub partial_warm: bool,
    /// simulate each wave chained with the next in every slot (`sim_wave`); the runtime profile sets it
    pub chain_waves: bool,
    /// cores per cluster (workgroups are split evenly over clusters first); empty = round-robin over `cores`
    pub clusters: Vec<u32>,
    pub uniforms: Vec<(usize, u32)>,
    pub mem: bool,
    /// the buffers the launch's memory maps (start, bytes), when known (agx_dispatch --map): the GPU-wide footprint
    /// estimate of each is capped at its size
    pub regions: Vec<(u64, u64)>,
    /// effective DRAM bandwidth of a whole dispatch (GB/s): 360 fits the streaming and reduction dispatches;
    /// steady per-core streaming (mem_probes) reaches ~410
    pub dram_gbps: f64,
    /// Representative-core path only: simulate at most this many distinct waves (first, last, middle, then 1, 3, 7,
    /// 15, ...); others are interpolated. The supplied-map path is exhaustive.
    pub max_waves: usize,
    pub max_steps: usize,
}

impl Default for Launch {
    fn default() -> Self {
        Launch {
            grid: [32, 1, 1],
            wg: [32, 1, 1],
            regs: 64,
            tg_bytes: 0,
            tg_capacity: 64 << 10,
            cores: 38,
            busiest_core_wgs_override: None,
            placed_busy: None,
            clock_mhz: 1398.0,
            launch_ns: 5600.0,
            wg_launch_ns: 100.0,
            group_launch_ns: 13.6,
            fetch_line_ns: 0.0,
            fetch_jump_line_ns: 0.0,
            stack_bytes: 0,
            stack_launch_ns: 0.0,
            stack_slot_ns: 0.0,
            icache_lines: 0,
            icache_victims: 1,
            refetch_line_ns: 64.0,
            fetch_jump_ns: 200.0,
            fetch_cold_stream_ns: 0.0,
            store_gbps: 0.0,
            store_launch_ns: 0.0,
            later_waves_warm: false,
            partial_warm: false,
            chain_waves: false,
            clusters: vec![10, 9, 9, 10],
            uniforms: vec![],
            mem: true,
            regions: Vec::new(),
            dram_gbps: std::env::var("AGX_DRAM_GBPS").ok().and_then(|v| v.parse().ok()).unwrap_or(360.0),
            max_waves: 8,
            max_steps: 20_000_000,
        }
    }
}

struct Geometry {
    dims: [u64; 3],
    workgroups: u64,
    threads: u32,
}

impl Launch {
    /// Check the model's input domain before decoding, tracing or allocating
    /// workgroup state. This is not a claim of hardware support for every input.
    pub fn validate(&self) -> Result<(), String> {
        self.geometry().map(|_| ())
    }

    fn geometry(&self) -> Result<Geometry, String> {
        if self.grid.contains(&0) { return Err("grid dimensions must be nonzero (empty dispatches are not modelled)".into()); }
        let threads = self.wg.iter().try_fold(1u32, |n, &v| n.checked_mul(v)).ok_or("workgroup size overflows")?;
        if threads == 0 || threads > 1024 { return Err("workgroup must contain 1..1024 threads with nonzero dimensions".into()); }
        if self.cores == 0 || self.clusters.contains(&0) { return Err("core and cluster counts must be nonzero".into()); }
        if !self.clock_mhz.is_finite() || self.clock_mhz <= 0.0 { return Err("clock_mhz must be finite and positive".into()); }
        if !self.dram_gbps.is_finite() || self.dram_gbps <= 0.0 { return Err("dram_gbps must be finite and positive".into()); }
        for (name, v) in [("launch_ns", self.launch_ns), ("wg_launch_ns", self.wg_launch_ns), ("group_launch_ns", self.group_launch_ns)] {
            if !v.is_finite() || v < 0.0 { return Err(format!("{} must be finite and nonnegative", name)); }
        }
        if self.uniforms.iter().any(|&(u, _)| u >= 256) { return Err("uniform register index exceeds u255".into()); }
        if self.tg_bytes > self.tg_capacity { return Err("threadgroup memory exceeds the configured per-core capacity".into()); }
        let (cap, resident) = occupancy(self);
        let gpw = threads.div_ceil(32);
        if resident == 0 { return Err(format!("workgroup of {} SIMD groups exceeds the {}-group occupancy limit", gpw, cap)); }
        let dims: [u64; 3] = std::array::from_fn(|i| self.grid[i].div_ceil(self.wg[i]) as u64);
        let workgroups = dims.iter().try_fold(1u64, |n, &d| n.checked_mul(d)).ok_or("workgroup count exceeds u64")?;
        if let Some(peak) = self.busiest_core_wgs_override {
            if peak < workgroups.div_ceil(self.cores as u64) || peak > workgroups {
                return Err("busiest_core_wgs must lie between ceil(workgroups / cores) and workgroups".into());
            }
        }
        Ok(Geometry { dims, workgroups, threads })
    }
}

fn wg_coords(dims: [u64; 3], k: u64) -> [u32; 3] {
    [(k % dims[0]) as u32, ((k / dims[0]) % dims[1]) as u32, (k / dims[0] / dims[1]) as u32]
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub workgroups: u64,
    pub groups_per_wg: u32,
    pub group_cap_per_core: u32,
    pub wgs_per_core: u32,
    pub busiest_core_wgs: u64,
    pub waves: u64,
    /// (wave index, workgroups in it, core cycles)
    pub simulated_waves: Vec<(u64, u64, f64)>,
    pub core_cycles: f64,
    pub launch_core_ns: f64,
    /// distinct 64-byte code lines the first wave executed (the fetch cost, `fetch_line_ns` each)
    pub code_lines: u64,
    pub time_ns: f64,
    pub warnings: Vec<String>,
}

/// (resident SIMD groups per core allowed by registers and workgroup size, resident workgroups per core).
/// Invalid/impossible resource declarations have zero resident workgroups; never panic on them.
pub fn occupancy(l: &Launch) -> (u32, u32) {
    let halves = l.regs.max(8) as u64;
    let mut cap = 96u32.min((2 * (3328 / (2 * halves))) as u32);
    let Some(threads) = l.wg.iter().try_fold(1u32, |n, &v| n.checked_mul(v)) else { return (0, 0); };
    if threads == 0 || threads > 1024 { return (0, 0); }
    if threads <= 32 {
        cap = cap.min(55);
    } else if threads <= 64 {
        cap = cap.min(84);
    }
    let gpw = threads.div_ceil(32);
    let mut wgs = cap / gpw;
    if l.tg_bytes > 0 {
        wgs = wgs.min(l.tg_capacity / l.tg_bytes);
    }
    (cap, wgs)
}

/// Workgroups per core guaranteed to make progress together in the bounded
/// B5 probe. This is a concurrency bound for cooperative launches, not the
/// physical occupancy used by the throughput wave model above.
pub fn co_resident_workgroups(l: &Launch) -> u32 {
    let Some(threads) = l.wg.iter().try_fold(1u32, |n, &v| n.checked_mul(v)) else { return 0; };
    if threads == 0 || threads > 1024 { return 0; }
    let halves = (l.regs.max(8) as u64).div_ceil(8) * 8;
    let cap = (2 * (1664 / halves)).min(96) as u32;
    let fit = cap / threads.div_ceil(32);
    let mut guaranteed = if fit <= 1 { fit } else { (fit - 1).min(15) };
    if l.tg_bytes > 0 {
        guaranteed = guaranteed.min(l.tg_capacity / l.tg_bytes);
    }
    guaranteed
}

/// Cold instruction fetch, ns per 64 bytes, on top of issue: 8.85 ns per 8-byte instruction of straight-line code on the M2 Max, warm, back to
/// back, from 64 KB to 4 MB of code and 1 or 12 SIMD groups alike (scripts/probe_fetch_scaling.py). A launch's kernel is
/// fetched again each launch. Off by default: the calibrated launch profiles cost the fetch per launch instead
/// (`Launch::fetch_line_ns`, 104 ns per line in the runtime profile, fitted on 56 captures). AGX_FETCH_LINE_NS=62 turns
/// this in-simulation fetch on (it stays off when the launch profile costs the fetch).
pub fn fetch_line_ns() -> f64 {
    std::env::var("AGX_FETCH_LINE_NS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0)
}

/// AGX_REFILL=1: a workgroup starts as soon as a finished one has freed its registers, in place of waves that each wait for
/// their slowest workgroup. Not established on hardware: off by default until it is compared with measured launches.
pub fn refill() -> bool {
    std::env::var("AGX_REFILL").is_ok_and(|v| v == "1")
}

/// AGX_REFILL=2: group-slot refill (see simulate_core)
pub fn group_refill() -> bool {
    std::env::var("AGX_REFILL").is_ok_and(|v| v == "2")
}

/// When `durations` (in start order) are done with `slots` of them running at once, each starting when the first slot
/// frees: list scheduling, whose result is at most the sum of the waves' slowest and at least the longest.
pub fn refill_makespan(durations: &[f64], slots: usize) -> f64 {
    let mut free = vec![0.0f64; slots.max(1)];
    let mut end = 0.0f64;
    for &d in durations {
        let (i, &t) = free.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        free[i] = t + d;
        end = end.max(free[i]);
    }
    end
}

/// The latest finish among each workgroup's SIMD groups, by workgroup (`wg_of` as `cost::simulate_groups`).
pub fn workgroup_finish(finish: &[f64], wg_of: &[u32], count: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; count];
    for (&f, &w) in finish.iter().zip(wg_of) {
        out[w as usize] = out[w as usize].max(f);
    }
    out
}

/// The instruction cache's capacity for MemModel::icache_bytes. AGX_ICACHE_BYTES overrides it.
pub fn icache_bytes() -> usize {
    std::env::var("AGX_ICACHE_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

pub fn simulate(code: &[u8], l: &Launch, p: &Params) -> Result<Report, String> {
    simulate_with(code, l, p, None)
}

/// `simulate` with the SIMD groups' paths from `tracer` (None: `cost::trace_group`).
///
/// A grid of at most one workgroup per core ends with its slowest workgroup, which need not be the first: every
/// workgroup is simulated (each alone on its core) and the slowest sets the time. Rodinia particlefilter's `kernel`
/// (8 x 128 threads, each searching the CDF for its particle: thread i loops ~i times) ran 88 us on the GPU while its
/// first workgroup alone takes 13 us. AGX_ALL_WGS=0 simulates the first workgroup only.
pub fn simulate_with(code: &[u8], l: &Launch, p: &Params, tracer: Option<&Tracer>) -> Result<Report, String> {
    let Geometry { workgroups: n, .. } = l.geometry()?;
    let (_, r) = occupancy(l);
    let cores = l.cores as u64;
    let one_per_core = l.busiest_core_wgs_override.is_none() && r > 0 && cores > 0 && n > 1 && n <= cores
        && busiest_core_wgs_resident(n, l, r) <= 1 && std::env::var("AGX_ALL_WGS").map_or(true, |v| v != "0");
    // Likewise a grid that is resident all at once (one wave) ends with its slowest core: each core's workgroups
    // (off, off + cores, ...) are simulated and the slowest core sets the time. Cycles' intersect_closest (330 x 64
    // threads, BVH traversal): 325-386 us over the cores, 335 for core 0. AGX_ALL_CORES=0: core 0 only.
    // (also when there are no more workgroups than cores but the cluster split gives one core two: llama.cpp's MMQ,
    // 38 workgroups of one resident per core, ran only workgroups 0 and 37 while the stream-k split's slowest is
    // another one; AGX_ALL_CORES=1 / 0 / "gt": "gt" keeps the old n > cores condition)
    // Grids of one round (or the one-resident grids measured, up to 136 workgroups): the workgroups each core runs
    // as the hardware places them (`placement`), every core's list simulated when the budget allows, else the
    // ones with the most traced work. AGX_PLACEMENT=0: the strided cores below
    let placed = l.busiest_core_wgs_override.is_none() && r > 0 && n > 1 && cores > 1
        && (n.div_ceil(cores) <= r as u64 || one_resident_by_memory(l, r))
        && std::env::var("AGX_PLACEMENT").map_or(true, |v| v != "0") && std::env::var("AGX_ALL_CORES").map_or(true, |v| v != "0");
    if placed {
        if let Some(lists) = placement(n, l) {
            return simulate_placed(code, l, p, tracer, lists);
        }
    }
    let all_cores = std::env::var("AGX_ALL_CORES").unwrap_or_default();
    let one_wave = l.busiest_core_wgs_override.is_none() && r > 0 && cores > 1 && n > 1 && (n > cores || all_cores != "gt")
        && n.div_ceil(cores) <= r as u64 && all_cores != "0";
    if !one_per_core && !one_wave {
        let off = std::env::var("AGX_CORE_OFF").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        return simulate_core(code, l, p, tracer, off);
    }
    // one core at a time (each simulation is parallel inside; 38 at once ran the host out of memory on heartwall).
    // The cores are sampled evenly by cost: about 2e7 simulated core cycles in all (heartwall, 15M cycles per core,
    // 60 s of simulation each: 2 cores; intersect_closest, 0.47M: all 38). AGX_CORE_CYCLE_BUDGET overrides.
    let first = simulate_core(code, l, p, tracer, 0)?;
    let budget = std::env::var("AGX_CORE_CYCLE_BUDGET").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(2e7);
    let k = n.min(wg_stride(l, r));
    let samples = ((budget / first.core_cycles.max(1.0)) as u64).clamp(2, k);
    let mut offs: Vec<u64> = (1..samples).map(|j| j * k / samples).filter(|&o| o > 0).collect();
    // When not every core can be simulated, the ones with the most work: each core's workgroups' group-0 paths are
    // traced (cheap next to the timing) and the longest ones simulated. llama.cpp's MMQ Q6_K (38 stream-k workgroups,
    // ~4M cycles each: 5 of 38 cores sampled evenly) missed its slowest workgroups. AGX_CORE_RANK=0: even sampling
    let m_core = first.busiest_core_wgs.max(1);
    if samples < k && k * m_core <= 1024 && std::env::var("AGX_CORE_RANK").map_or(true, |v| v != "0") {
        let Geometry { dims, threads, .. } = l.geometry()?;
        let prepared = tracer.is_none().then(|| cost::PreparedTrace::new(code));
        let work = |off: u64| -> Result<usize, String> {
            let mut total = 0usize;
            for i in 0..m_core {
                let wg = wg_coords(dims, (i * wg_stride(l, r) + off).min(n - 1));
                total += match tracer {
                    Some(t) => t(wg)?.first().map_or(0, |tr| tr.pcs.len()),
                    None => {
                        let ctx = GroupCtx { wg_size: l.wg, eff_size: l.wg, wg_id: wg, group: 0, core: 0, slot: 0, uniforms: l.uniforms.clone(), launch: cost::SrLaunch { tg_bytes: l.tg_bytes, regs: l.regs, ..Default::default() } };
                        prepared.as_ref().unwrap().trace_group(&ctx, l.max_steps)?.pcs.len()
                    }
                };
            }
            let _ = threads;
            Ok(total)
        };
        let cand: Vec<u64> = (1..k).collect();
        let mut w: Vec<(usize, u64)> = crate::par::map(&cand, |&o| work(o).map(|x| (x, o))).into_iter().collect::<Result<Vec<_>, _>>()?;
        w.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        offs = w.iter().take((samples - 1) as usize).map(|&(_, o)| o).collect();
    }
    let reps = std::iter::once(Ok(first)).chain(offs.iter().map(|&off| simulate_core(code, l, p, tracer, off)));
    let mut best: Option<Report> = None;
    for rep in reps {
        let rep = rep?;
        if best.as_ref().map_or(true, |b| rep.time_ns > b.time_ns) {
            best = Some(rep);
        }
    }
    Ok(best.unwrap())
}

/// The slowest of the cores' simulations, each running its own `lists` entry (see `simulate_with`).
fn simulate_placed(code: &[u8], l: &Launch, p: &Params, tracer: Option<&Tracer>, lists: Vec<Vec<u64>>) -> Result<Report, String> {
    let Geometry { dims, workgroups: n, .. } = l.geometry()?;
    let mut lists: Vec<Vec<u64>> = lists.into_iter().filter(|v| !v.is_empty()).collect();
    lists.sort();
    lists.dedup();
    // each core's work: its workgroups' group-0 path lengths (traced; cheap next to the timing)
    let prepared = tracer.is_none().then(|| cost::PreparedTrace::new(code));
    let wgs: Vec<u64> = (0..n).collect();
    // AGX_RANK_GROUPS=1 (experiment): a workgroup's work is its longest group's path, not group 0's
    let all_groups = std::env::var("AGX_RANK_GROUPS").is_ok_and(|v| v == "1");
    let gpw: u32 = if all_groups { (l.wg.iter().map(|&x| x.max(1) as u64).product::<u64>().div_ceil(32)) as u32 } else { 1 };
    let len: Vec<usize> = crate::par::map(&wgs, |&k| -> Result<usize, String> {
        let wg = wg_coords(dims, k);
        Ok(match tracer {
            Some(t) => { let ts = t(wg)?; if all_groups { ts.iter().map(|tr| tr.pcs.len()).max().unwrap_or(0) } else { ts.first().map_or(0, |tr| tr.pcs.len()) } }
            None => {
                let mut best = 0usize;
                for g in 0..gpw {
                    let ctx = GroupCtx { wg_size: l.wg, eff_size: l.wg, wg_id: wg, group: g, core: 0, slot: g, uniforms: l.uniforms.clone(), launch: cost::SrLaunch { tg_bytes: l.tg_bytes, regs: l.regs, ..Default::default() } };
                    best = best.max(prepared.as_ref().unwrap().trace_group(&ctx, l.max_steps)?.pcs.len());
                }
                best
            }
        })
    }).into_iter().collect::<Result<Vec<_>, _>>()?;
    if std::env::var("AGX_DEBUG_TIME").is_ok_and(|v| v == "1") {
        eprintln!("placed: workgroup path lengths {:?}", len);
    }
    let mut ranked: Vec<(usize, usize)> = lists.iter().enumerate().map(|(i, v)| (v.iter().map(|&k| len[k as usize]).sum(), i)).collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(lists[b.1].len().cmp(&lists[a.1].len())).then(a.1.cmp(&b.1)));
    // AGX_PLACED_BUSY (default on; 0: off): a placed core's wave shares the memory system with the cores busy at
    // that list position, not with all of them (38 one-resident workgroups: 34 cores in the first round, 4 in the
    // second; with AGX_L2_GPU the second workgroups would otherwise pay the full GPU's L2 pressure)
    let busy_l;
    let l = if std::env::var("AGX_PLACED_BUSY").map_or(true, |v| v != "0") {
        let longest = lists.iter().map(|v| v.len()).max().unwrap_or(0);
        let busy: Vec<u64> = (0..longest).map(|k| lists.iter().filter(|v| v.len() > k).count() as u64).collect();
        // the placed cores' waves are simulated one by one, not chained, each with its own busy cores (MMQ Q6_K with
        // the 6.5 MB GPU-wide L2: 7015 -> 5640 us, hw 5526; Q5_K 3222 chained with per-workgroup sharers
        // (AGX_CHAIN_SHARERS) -> 3246, hw 3703). AGX_PLACED_CHAIN=1: chained as other grids
        let chain = std::env::var("AGX_PLACED_CHAIN").map_or(false, |v| v == "1") && l.chain_waves;
        busy_l = Launch { placed_busy: Some(std::sync::Arc::new(busy)), chain_waves: chain, ..l.clone() };
        &busy_l
    } else { l };
    let first = simulate_core_list(code, l, p, tracer, 0, Some(&lists[ranked[0].1]))?;
    // AGX_PLACED_BUDGET (simulated core cycles over all the placed cores; default 2e7 = AGX_CORE_CYCLE_BUDGET's):
    // the path-length ranking does not find the slowest cores of llama.cpp's MMQ stream-k grids (Q6_K at 34
    // workgroups: group-0 paths 204.9k-206.4k instructions for all; the three slowest, 2.68-2.82 ms against
    // 2.04-2.25 for the rest, are ranked 23rd, 29th and 32nd of 34)
    let budget = std::env::var("AGX_PLACED_BUDGET").ok().and_then(|v| v.parse::<f64>().ok())
        .or_else(|| std::env::var("AGX_CORE_CYCLE_BUDGET").ok().and_then(|v| v.parse::<f64>().ok())).unwrap_or(2e7);
    // AGX_PLACED_ALL_N (default 38; 0: off): grids of at most this many workgroups simulate every core's list
    // whatever the budget (MMQ Q6_K at 38: 4156 -> 5225 us, hw 5526; Rodinia heartwall's 51 x 15M-cycle workgroups
    // keep the budget)
    let all_n: u64 = std::env::var("AGX_PLACED_ALL_N").ok().and_then(|v| v.parse().ok()).unwrap_or(38);
    let samples = if n <= all_n { ranked.len() } else { ((budget / first.core_cycles.max(1.0)) as usize).clamp(2, ranked.len()) };
    let rest: Vec<usize> = ranked[1..samples.min(ranked.len())].iter().map(|x| x.1).collect();
    let mut best = first;
    if std::env::var("AGX_DEBUG_TIME").is_ok_and(|v| v == "1") {
        eprintln!("placed: simulating lists {:?}", std::iter::once(ranked[0].1).chain(rest.iter().copied()).map(|i| lists[i].clone()).collect::<Vec<_>>());
    }
    for i in rest {
        let rep = simulate_core_list(code, l, p, tracer, 0, Some(&lists[i]))?;
        if rep.time_ns > best.time_ns { best = rep; }
    }
    Ok(best)
}

/// The workgroups each core runs, in start order, as the M2 Max (38 cores in clusters of 10, 9, 9, 10) places them:
/// chunks of 8 consecutive workgroups are dealt to clusters (cluster 0, 1, 2, 3, 3, 0, 1, 2, then 1, 0, 2, 3, 0, 1,
/// 2, 3 repeating) and a cluster's workgroups to its cores round robin. Measured with one resident workgroup per core
/// (threadgroup memory or size) and with three, 1-200 workgroups: the first round uses only 34 cores (8 of the 9-10
/// in clusters 0-2), and at 38 workgroups 34-37 share cores with 24-27 (playground
/// novel-results/2026-11-10-workgroup-placement; scripts/probe_resident_order.py). Beyond ~64 workgroups the dealing
/// is partly dynamic (the order varies run to run). None for other core layouts
pub fn placement(n: u64, l: &Launch) -> Option<Vec<Vec<u64>>> {
    if l.clusters.len() != 4 || l.clusters.iter().map(|&c| c as u64).sum::<u64>() != l.cores as u64 || n > 1 << 16 {
        return None;
    }
    let base: Vec<u64> = l.clusters.iter().scan(0u64, |a, &c| { let b = *a; *a += c as u64; Some(b) }).collect();
    let mut next = vec![0u64; 4];
    let mut lists = vec![vec![]; l.cores as usize];
    const FIRST: [usize; 8] = [0, 1, 2, 3, 3, 0, 1, 2];
    const LATER: [usize; 8] = [1, 0, 2, 3, 0, 1, 2, 3];
    for (j, chunk) in (0..n).step_by(8).enumerate() {
        let c = if j < 8 { FIRST[j] } else { LATER[(j - 8) % 8] };
        for k in chunk..(chunk + 8).min(n) {
            let core = base[c] + next[c] % l.clusters[c] as u64;
            next[c] += 1;
            lists[core as usize].push(k);
        }
    }
    Some(lists)
}

/// `simulate_with` for the busiest core holding workgroups off, off + cores, ... (off < cores)
fn simulate_core(code: &[u8], l: &Launch, p: &Params, tracer: Option<&Tracer>, core_off: u64) -> Result<Report, String> {
    simulate_core_list(code, l, p, tracer, core_off, None)
}

/// `simulate_core` for the core whose workgroups (in start order) are `list` (`placement`), else off, off + stride, ...
fn simulate_core_list(code: &[u8], l: &Launch, p: &Params, tracer: Option<&Tracer>, core_off: u64, list: Option<&[u64]>) -> Result<Report, String> {
    let Geometry { dims, workgroups: n, threads } = l.geometry()?;
    let ins = cost::decode(code, p)?;
    let prepared = tracer.is_none().then(|| cost::PreparedTrace::new(code));
    let gpw = threads.div_ceil(32);
    let (cap, r) = occupancy(l);
    // SIMD groups that end early free their registers but not their workgroup's group slots: the core holds
    // workgroups up to the 96 group slots (55 workgroups) while their live groups fit the register cap (a new one
    // needs registers for all its groups at launch). Workgroups of 8 groups of which 7 exit at once (llama.cpp's
    // rope; scripts/probe_partial_wg.py: 108 halves, cap 30 groups) run ~11 at a time, not 3: 7168 workgroups of a
    // 6400-step dependent chain in one group take 554 us, 514 with 32 halves (12 by the cap), 2342 with all 8
    // groups working. AGX_EARLY_EXIT=0: occupancy by the register cap alone
    let r = if r > 0 && cap > 0 && l.tg_bytes == 0 && std::env::var("AGX_EARLY_EXIT").map_or(true, |v| v != "0") {
        let gpw = threads.div_ceil(32) as u32;
        let wg0 = wg_coords(dims, list.map_or(core_off.min(n - 1), |v| v[0]));
        let lens: Vec<usize> = match tracer {
            Some(t) => t(wg0)?.iter().map(|tr| tr.pcs.len()).collect(),
            None => {
                let pt = prepared.as_ref().unwrap();
                let gs: Vec<u32> = (0..gpw).collect();
                crate::par::map(&gs, |&g| {
                    let ctx = GroupCtx { wg_size: l.wg, eff_size: l.wg, wg_id: wg0, group: g, core: 0, slot: g, uniforms: l.uniforms.clone(), launch: cost::SrLaunch { tg_bytes: l.tg_bytes, regs: l.regs, ..Default::default() } };
                    pt.trace_group(&ctx, l.max_steps).map(|t| t.pcs.len())
                }).into_iter().collect::<Result<Vec<_>, _>>()?
            }
        };
        let longest = lens.iter().copied().max().unwrap_or(0);
        let live = lens.iter().filter(|&&x| x * 4 > longest).count().max(1) as u32;
        if live < gpw && gpw > 1 {
            let by_regs = if cap >= gpw { (cap - gpw) / live + 1 } else { 0 };
            r.max(by_regs.min(96 / gpw).min(55))
        } else { r }
    } else { r };
    let mut rep = Report { workgroups: n, groups_per_wg: gpw, group_cap_per_core: cap, wgs_per_core: r, ..Default::default() };
    if gpw > cap {
        return Err(format!("workgroup of {} SIMD groups exceeds the {}-group occupancy limit", gpw, cap));
    }
    let cores = l.cores as u64;
    // all workgroups resident at once: static cluster split; otherwise cores take new workgroups as
    // they free slots, which balances the load (608 and 4096 workgroups: n / cores fits better)
    let m_static = busiest_core_wgs_resident(n, l, r);
    let estimated = if m_static <= r as u64 || (one_resident_by_memory(l, r) && std::env::var("AGX_ONE_RESIDENT_CORES").map_or(true, |v| v != "0")) { m_static } else { n.div_ceil(cores) };
    let m = match list { Some(v) => v.len().max(1) as u64, None => l.busiest_core_wgs_override.unwrap_or(estimated) };
    rep.busiest_core_wgs = m;
    let waves = m.div_ceil(r as u64).max(1);
    rep.waves = waves;
    // the in-simulation cold fetch (MemModel::fetch_line_ns) is off when the launch profile costs the code fetch
    // itself (`Launch::fetch_line_ns`, the runtime profile), so that the fetch is not counted twice
    let mm = MemModel { fetch_line_ns: if l.fetch_line_ns > 0.0 { 0.0 } else { fetch_line_ns() }, icache_bytes: icache_bytes(), clock_mhz: l.clock_mhz, active_cores: (cores.min(n)) as f64, warm: false, dram_gbps: l.dram_gbps, ..Default::default() };
    let device_pcs: std::collections::HashSet<usize> =
        ins.iter().filter(|i| i.name == "device_load" || i.name == "device_store").map(|i| i.pc).collect();
    let store_pcs: std::collections::HashSet<usize> = ins.iter().filter(|i| i.name == "device_store").map(|i| i.pc).collect();
    let stack_pcs: std::collections::HashSet<usize> = ins.iter().filter(|i| i.name == "stack_store").map(|i| i.pc).collect();
    // bytes per lane of each device store (`device_store 0, i32, xy, ...`: the item times the components)
    let store_lane_bytes: std::collections::HashMap<usize, f64> = ins.iter().filter(|i| i.name == "device_store").map(|i| {
        let item = if i.text.contains("i8") { 1.0 } else if i.text.contains("i16") { 2.0 } else { 4.0 };
        let comps = i.text.split(',').map(str::trim).find(|w| !w.is_empty() && w.chars().all(|c| "xyzw".contains(c)))
            .map_or(1.0, |w| w.len() as f64);
        (i.pc, item * comps)
    }).collect();
    let sector_stores = std::env::var("AGX_STORE_SECTORS").map_or(true, |v| v != "0");
    // the GPU-wide bytes the dispatch writes, from the first wave (for the store bandwidth floor)
    let written = std::sync::Mutex::new(0.0f64);
    let written_again = std::sync::Mutex::new(0.0f64);
    let wg_coords = |k| wg_coords(dims, k);
    let first_wave_lines = std::sync::Mutex::new(std::collections::HashSet::<usize>::new());
    let jump_lines = std::sync::Mutex::new(0u64);
    let jump_lines_ns = std::sync::Mutex::new(0f64);
    // the first wave's device segments, which later waves find in the caches (`partial_warm`)
    let first_wave_segs = std::sync::Mutex::new(None::<std::sync::Arc<std::collections::HashSet<u64>>>);
    let dram_share_cache = std::sync::Mutex::new(None::<f64>);
    // AGX_FAR_SHARE: per region, the factor the footprint estimate keeps after lines read by far workgroups too
    let far_cache = std::sync::Mutex::new(None::<Vec<f64>>);
    // the same block's stored lines: distinct over the sum of each workgroup's (`store_share`)
    let store_share_cache = std::sync::Mutex::new(1.0f64);
    // AGX_ATOMIC_SHARERS: per atomic word, the cores taken to hit it at once (from the dram-share block's traces)
    let atomic_sharers_cache = std::sync::Mutex::new(None::<std::sync::Arc<std::collections::HashMap<u64, f64>>>);
    let atomic_pcs: std::collections::HashSet<usize> = ins.iter().filter(|i| i.name == "atomic").map(|i| i.pc).collect();
    let partial_warm = std::env::var("AGX_PARTIAL_WARM").map_or(l.partial_warm, |v| v == "1");
    let refetched = std::sync::atomic::AtomicBool::new(false);
    let sim_wave = |w: u64| -> Result<(u64, f64, Vec<String>, Vec<f64>, Vec<Vec<f64>>, u64), String> {
        let count = (m - w * r as u64).min(r as u64);
        let build = |first: u64| -> Result<(Vec<Trace>, Vec<u32>, Vec<String>), String> {
        let mut traces = vec![];
        let mut wg_of = vec![];
        let mut warn = vec![];
        // (workgroup, group, slot) of every SIMD group; their traces are independent (emulated in parallel)
        let jobs: Vec<(u64, u32, u32)> = (0..count).flat_map(|i| (0..gpw).map(move |g| (i, g, i as u32 * gpw + g))).collect();
        let wg_at = |i: u64| {
            // A measured peak can exceed the balanced estimate. Spread its
            // representative workgroups distinctly instead of clamping every
            // extra group onto the final grid coordinate. This is a sample of
            // workgroup paths, not reconstruction of the observed placement.
            let k = if let Some(v) = list {
                v[((first + i) as usize).min(v.len() - 1)]
            } else if l.busiest_core_wgs_override.is_some() {
                (((first + i) as u128 * n as u128) / m as u128) as u64
            } else {
                (first + i).saturating_mul(wg_stride(l, r)).saturating_add(core_off).min(n - 1)
            };
            wg_coords(k)
        };
        let traced: Vec<Result<Trace, String>> = match tracer {
            Some(tr) => {
                let wgs: Vec<u64> = (0..count).collect();
                let mut out = vec![];
                for r in crate::par::map(&wgs, |&i| tr(wg_at(i))) {
                    match r {
                        Ok(ts) if ts.len() == gpw as usize => out.extend(ts.into_iter().map(Ok)),
                        Ok(ts) => return Err(format!("tracer returned {} groups for a {}-group workgroup", ts.len(), gpw)),
                        Err(e) => return Err(e),
                    }
                }
                out
            }
            None => crate::par::map(&jobs, |&(i, g, slot)| {
                let ctx = GroupCtx { wg_size: l.wg, eff_size: l.wg, wg_id: wg_at(i), group: g, core: 0, slot, uniforms: l.uniforms.clone(), launch: cost::SrLaunch { tg_bytes: l.tg_bytes, regs: l.regs, ..Default::default() } };
                prepared.as_ref().unwrap().trace_group(&ctx, l.max_steps)
            }),
        };
        for (&(i, _, _), t) in jobs.iter().zip(traced) {
            let t = t?;
            for x in &t.warnings {
                if !warn.contains(x) {
                    warn.push(x.clone());
                }
            }
            traces.push(t);
            wg_of.push(i as u32);
        }
        Ok((traces, wg_of, warn))
        };
        let (mut traces, wg_of, mut warn) = build(w * r as u64)?;
        let next_wave = |traces: &mut Vec<Trace>, warn: &mut Vec<String>| -> Result<(u64, Vec<Vec<usize>>, Vec<Vec<usize>>), String> {
        let mut starts: Vec<Vec<usize>> = vec![vec![]; traces.len()];
        let mut pc_starts: Vec<Vec<usize>> = vec![vec![]; traces.len()];
        // `chain_waves`: each slot runs this wave's workgroup and then the next wave's (the GPU starts a workgroup in
        // a slot as soon as the previous one ends, so one wave's loads run under the other's tail), simulated
        // together, half the cycles each (AGX_CHAIN_WAVES=0 / 1 overrides)
        // AGX_CHAIN_DEPTH=k (default 4): k waves per slot, 1/k of the cycles each. 2 -> 4 (2026-11-10): the many-wave
        // kernels' per-wave cost came out 20-25% high in grid sweeps (Halide f31, b+tree findK, outGPyramid1: each
        // chained wave pays its slot's fill and drain); held-out 159 launches median 7 -> 5%, mean 8.4 -> 7.5%, 36
        // better / 11 worse by >= 4 points (results/2026-11-10-sim-accuracy)
        let depth = std::env::var("AGX_CHAIN_DEPTH").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(4).max(2);
        let mut chained = 1u64;
        if std::env::var("AGX_CHAIN_WAVES").map_or(l.chain_waves, |v| v == "1") {
            while chained < depth && w + chained < waves && m - (w + chained) * r as u64 >= count {
                let (next, _, warn2) = build((w + chained) * r as u64)?;
                warn.extend(warn2);
                for (((t, t2), st), ps) in traces.iter_mut().zip(next).zip(starts.iter_mut()).zip(pc_starts.iter_mut()) {
                    st.push(t.mem.len());
                    ps.push(t.pcs.len());
                    let off = t.pcs.len() as u32;
                    t.pcs.extend(t2.pcs);
                    // (byte counts stay aligned with `mem` only while both traces carry them)
                    if t.mem_bytes.len() == t.mem.len() && t2.mem_bytes.len() == t2.mem.len() {
                        t.mem_bytes.extend(t2.mem_bytes);
                    } else {
                        t.mem_bytes.clear();
                    }
                    t.mem.extend(t2.mem.into_iter().map(|(s, v)| (s + off, v)));
                    t.device_segments.extend(t2.device_segments.into_iter().map(|(s, v)| (s + off, v)));
                    t.masked.extend(t2.masked.into_iter().map(|s| s + off));
                }
                chained += 1;
            }
        }
            Ok((chained, starts, pc_starts))
        };
        if w == 0 && std::env::var("AGX_TRACE_STATS").is_ok_and(|v| v == "1") {
            // the first wave's dynamic instruction mix (group 0) and code lines: where a kernel's work is
            let by_pc: std::collections::HashMap<usize, &cost::Instr> = ins.iter().map(|i| (i.pc, i)).collect();
            let t = &traces[0];
            let mut hist: std::collections::BTreeMap<String, u64> = Default::default();
            let mut bytes = 0usize;
            let mut changes = 0usize;
            let mut last = usize::MAX;
            let (mut jumps, mut jump_lines, mut prev_end) = (0usize, 0usize, usize::MAX);
            for &pc in &t.pcs {
                if prev_end != usize::MAX && pc != prev_end {
                    jumps += 1;
                    if pc / 64 != last { jump_lines += 1; }
                }
                if let Some(i) = by_pc.get(&pc) {
                    *hist.entry(i.name.clone()).or_default() += 1;
                    bytes += i.size;
                    prev_end = pc + i.size;
                }
                if pc / 64 != last { changes += 1; last = pc / 64; }
            }
            if let Ok(path) = std::env::var("AGX_TRACE_DUMP") {
                // group 0's executed pcs and instruction names, one per line
                let txt: String = t.pcs.iter().map(|pc| format!("{pc} {}\n", by_pc.get(pc).map_or("?", |i| i.name.as_str()))).collect();
                let _ = std::fs::write(path, txt);
            }
            // memory accesses of group 0: 64-byte segments per access (loads and stores; atomic / TG entries are words)
            let (na, ns, nmax) = t.mem.iter().fold((0usize, 0usize, 0usize), |(a, s, m), (_, v)| (a + 1, s + v.len(), m.max(v.len())));
            eprintln!("trace stats: {na} memory accesses, {ns} segments ({:.2} per access, max {nmax})", ns as f64 / na.max(1) as f64);
            let lines: std::collections::HashSet<usize> = t.pcs.iter().map(|&pc| pc / 64).collect();
            eprintln!("trace stats: {jumps} taken jumps, {jump_lines} of them to another line");
            for (gi, tg) in traces.iter().enumerate().take(gpw as usize) {
                let same = tg.pcs == t.pcs;
                let l2: std::collections::HashSet<usize> = tg.pcs.iter().map(|&pc| pc / 64).collect();
                eprintln!("  group {gi}: {} instructions, {} lines ({} shared with group 0), same path as group 0: {same}", tg.pcs.len(), l2.len(), l2.intersection(&lines).count());
            }
            let lines: std::collections::HashSet<usize> = t.pcs.iter().map(|&pc| pc / 64).collect();
            let mut v: Vec<_> = hist.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            eprintln!("trace stats (wave 0, group 0 of {}): {} instructions, {} bytes, {} distinct lines, {} line changes", traces.len(), t.pcs.len(), bytes, lines.len(), changes);
            for (k, c) in v.iter().take(30) { eprintln!("  {k:28} {c}"); }
        }
        if w == 0 {
            let mut lines = first_wave_lines.lock().unwrap();
            lines.extend(traces.iter().flat_map(|t| t.pcs.iter().map(|&pc| pc / 64)));
            // the lines group 0 first enters by a taken jump (not by running on from the line before): their cold fetch
            // is not prefetched (`fetch_jump_line_ns`)
            if let Some(t) = traces.first() {
                let sizes: std::collections::HashMap<usize, usize> = ins.iter().map(|i| (i.pc, i.size)).collect();
                let mut seen = std::collections::HashSet::new();
                let mut prev_end = usize::MAX;
                let mut jl = 0u64;
                // and what they cost by the jump (`cost::JumpFetch`, results/2026-11-25-jump-fetch)
                let mut jf = cost::JumpFetch::default();
                let mut jns = 0.0;
                for &pc in &t.pcs {
                    if seen.insert(pc / 64) {
                        if prev_end != usize::MAX && pc != prev_end && pc / 64 != (prev_end.saturating_sub(1)) / 64 {
                            jl += 1;
                            jns += jf.jump((prev_end - 1) / 64, pc / 64);
                        } else {
                            jf.run_into(pc / 64);
                        }
                    }
                    prev_end = pc + sizes.get(&pc).copied().unwrap_or(0);
                }
                *jump_lines.lock().unwrap() = jl;
                *jump_lines_ns.lock().unwrap() = jns;
            }
        }
        let seqs: Vec<&[usize]> = traces.iter().map(|t| t.pcs.as_slice()).collect();
        let mems: Vec<&[(u32, Vec<u64>)]> = traces.iter().map(|t| t.mem.as_slice()).collect();
        let masked: Vec<&[u32]> = traces.iter().map(|t| t.masked.as_slice()).collect();
        // GPU-wide device footprint: this wave's distinct segments, scaled to the busiest core's workgroups and
        // to every active core; if it fits the system-level cache, the data is taken to be resident there
        let mut distinct: std::collections::HashSet<u64> = Default::default();
        for t in &traces {
            for (step, segs) in &t.mem {
                if device_pcs.contains(&t.pcs[*step as usize]) {
                    distinct.extend(segs.iter().copied());
                }
            }
        }
        let scale = (m as f64 / count.max(1) as f64) * cores.min(n) as f64;
        let footprint = distinct.len() as f64 * 64.0 * scale;
        let mut region_lines: Vec<u64> = vec![];
        if !l.regions.is_empty() {
            // a buffer's lines cannot exceed the buffer: workgroups whose tiles overlap (halos, a downsampling
            // kernel's 2x2 reads, Halide's local_laplacian gPyramid2: 70 MiB estimated for 15.6 MiB of buffers) count
            // shared lines once per workgroup otherwise. Lines outside every region are scaled as before.
            let mut per = vec![0u64; l.regions.len() + 1];
            for &sg in &distinct {
                let a = sg << 6;
                let k = l.regions.iter().position(|&(b, len)| a >= b && a < b + len).unwrap_or(l.regions.len());
                per[k] += 1;
            }
            region_lines = per;
        }
        if w == 0 && l.store_gbps > 0.0 {
            let mut stored: std::collections::HashSet<u64> = Default::default();
            // Stores reach memory per instruction in 32-byte sectors: a store whose lanes scatter over many lines
            // writes a sector of each, not the whole line, and lines written again later are written again (Rodinia
            // hybridsort's bucketsort, 4M 4-byte stores to ~32 lines per instruction: 394 us, the sectors at 365 GB/s;
            // the distinct lines gave 252 us). A group storing again to a line it stored to recently (one of its last
            // `wcb` lines) adds nothing: Halide's non_local_means_sum s1 rewrites the same two lines in its reduction
            // loop at no cost (864 us measured; 1235 when every store counted). results/2026-11-10-sim-accuracy.
            // AGX_STORE_SECTORS=0: the distinct lines the wave stores to; AGX_STORE_WCB: lines per group (16)
            let wcb: usize = std::env::var("AGX_STORE_WCB").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
            // a group's first store to a line (`traffic`: merged with other groups' and workgroups' stores to it,
            // `store_share`) and its later ones that left the merge window (`again`: partial lines written again
            // later, each reaching memory: bucketsort)
            let (mut traffic, mut again) = (0.0f64, 0.0f64);
            let debug_stores = std::env::var("AGX_DEBUG_STORES").is_ok_and(|v| v == "1");
            for t in &traces {
                let mut recent: std::collections::VecDeque<u64> = Default::default();
                let mut seen: std::collections::HashSet<u64> = Default::default();
                for (step, segs) in &t.mem {
                    let pc = t.pcs[*step as usize];
                    if store_pcs.contains(&pc) {
                        stored.extend(segs.iter().copied());
                        let fresh: Vec<u64> = segs.iter().copied().filter(|sg| !recent.contains(sg)).collect();
                        for &sg in segs {
                            if let Some(i) = recent.iter().position(|&x| x == sg) { recent.remove(i); }
                            recent.push_back(sg);
                            if recent.len() > wcb { recent.pop_front(); }
                        }
                        if fresh.is_empty() { continue; }
                        let lines = segs.len() as f64;
                        let bytes = 32.0 * store_lane_bytes.get(&pc).copied().unwrap_or(4.0);
                        // contiguous lanes (a coalesced store, aligned or not): its bytes and a sector; scattered: a
                        // sector or two of each line
                        let per_instr = if lines * 64.0 <= bytes + 128.0 {
                            (lines * 64.0).min(bytes + 32.0)
                        } else {
                            lines * ((bytes / lines / 32.0).ceil() * 32.0).clamp(32.0, 64.0)
                        };
                        let first = fresh.iter().filter(|&&sg| seen.insert(sg)).count() as f64;
                        traffic += per_instr * first / lines;
                        again += per_instr * (fresh.len() as f64 - first) / lines;
                        if debug_stores {
                            eprintln!("store pc {pc} lines {lines} fresh {} first {first} lane_bytes {} segs {:?}", fresh.len(), bytes / 32.0, &segs[..segs.len().min(6)]);
                        }
                    }
                }
            }
            // AGX_STACK_STORE_FLOOR (experiment): stack (scratch) stores count against the GPU-wide store bandwidth
            // too: 1 = every stack store's lines, 2 = each group's distinct stack lines. llama.cpp's MMQ (1.0-1.4 KB
            // of stack per thread, ~270k stack store lines per core) slows ~30% per workgroup from 16 to 34 busy
            // cores on hw (Q5_K 1645 -> 2146 us) while the model stays flat
            let stack_floor: u32 = std::env::var("AGX_STACK_STORE_FLOOR").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            if stack_floor > 0 || debug_stores {
                let (mut all, mut distinct) = (0.0f64, 0.0f64);
                for t in &traces {
                    let mut seen: std::collections::HashSet<u64> = Default::default();
                    for (step, segs) in &t.mem {
                        if stack_pcs.contains(&t.pcs[*step as usize]) {
                            all += segs.len() as f64 * 64.0;
                            for &sg in segs { if seen.insert(sg) { distinct += 64.0; } }
                        }
                    }
                }
                if debug_stores { eprintln!("stack stores: {all:.0} B, distinct per group {distinct:.0} B (wave 0 traces)"); }
                traffic += match stack_floor { 1 => all, 2 => distinct, _ => 0.0 };
            }
            let (bytes, again) = if sector_stores { (traffic.max(stored.len() as f64 * 64.0), again) } else { (stored.len() as f64 * 64.0, 0.0) };
            let k = (m as f64 / count.max(1) as f64) * cores.min(n) as f64;
            *written.lock().unwrap() = bytes * k;
            *written_again.lock().unwrap() = again * k;
        }
        // data shared between cores: mean overlap of this core's lines with workgroups on other cores
        let mut sharing = 0.0;
        if l.mem && n > 1 {
            // (workgroups of this wave on other cores: the wave's first one on this core is (w r) cores + core_off.
            // Comparing a later wave with the grid's first workgroups found no sharing and doubled the footprint
            // estimate of Halide's stencil_chain stages from wave 1 on: 29.5 MiB against 18 MiB of buffers)
            let k0 = match list { Some(v) => v[((w * r as u64) as usize).min(v.len() - 1)], None => (w * r as u64).saturating_mul(wg_stride(l, r)).saturating_add(core_off) };
            let others: Vec<u64> = [1u64, 2, cores / 2, cores - 1].iter().map(|&d| k0 + d).filter(|&k| k < n && k > 0).collect();
            // the other workgroups are traced and compared independently: concurrently, summed in the same order
            let ovs: Vec<f64> = match tracer {
                Some(t) => crate::par::map(&others, |&k| t(wg_coords(k)).map(|tr| cost::segment_overlap(&traces, &tr, &device_pcs)))
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()?,
                None => {
                    let mut ovs = vec![];
                    for &k in &others {
                        let gs: Vec<u32> = (0..gpw).collect();
                        let tr = crate::par::map(&gs, |&g| {
                            let ctx = GroupCtx { wg_size: l.wg, eff_size: l.wg, wg_id: wg_coords(k), group: g, core: 1, slot: g, uniforms: l.uniforms.clone(), launch: cost::SrLaunch { tg_bytes: l.tg_bytes, regs: l.regs, ..Default::default() } };
                            prepared.as_ref().unwrap().trace_group(&ctx, l.max_steps)
                        }).into_iter().collect::<Result<Vec<_>, _>>()?;
                        ovs.push(cost::segment_overlap(&traces, &tr, &device_pcs));
                    }
                    ovs
                }
            };
            if !ovs.is_empty() {
                sharing = ovs.iter().sum::<f64>() / ovs.len() as f64;
            }
        }
        // DRAM traffic shared with neighbouring workgroups (usually on other cores): for a mid-grid workgroup, each
        // of its lines costs 1 / (1 + the neighbours (x +-1, y +-1) that also read it). Colsum probe with overlapping
        // columns: hardware 0.52x the private time, bandwidth-bound on distinct data (playground results/
        // 2026-11-01-gpu-written-lines). AGX_DRAM_SHARE=0: every core pays all its lines
        let dram_share = {
            let mut cached = dram_share_cache.lock().unwrap();
            if cached.is_none() {
                let mut share = 1.0;
                if l.mem && n > 1 && std::env::var("AGX_DRAM_SHARE").map_or(true, |v| v != "0") {
                    let k0 = n / 2;
                    // A contiguous run of `block` workgroups from mid-grid (they run at about the same time GPU-wide): a
                    // line that several of them read is fetched once, so the share is their distinct lines over the sum
                    // of each one's. The neighbours-only estimate (x +-1, y +-1; AGX_DRAM_SHARE_BLOCK=0) missed lines
                    // shared further away (Halide's 2x2 downsampling with halos, pyramid levels in y or z): local_laplacian
                    // gPyramid2 +33% -> +6%, f5 +54 -> +15%, 41 of 162 held-out launches better, 11 worse
                    // (results/2026-11-07-held-out)
                    let block: u64 = std::env::var("AGX_DRAM_SHARE_BLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
                    let mut ks = vec![k0];
                    if block > 1 {
                        let start = (n / 2).saturating_sub(block / 2);
                        ks = (start..(start + block).min(n)).collect();
                    } else {
                    for d in [1u64, dims[0]] {
                        if k0 >= d { ks.push(k0 - d); }
                        if k0 + d < n { ks.push(k0 + d); }
                    }
                    ks.dedup();
                    }
                    let trace_wg = |k: u64| -> Result<Vec<Trace>, String> {
                        match tracer {
                            Some(t) => t(wg_coords(k)),
                            None => {
                                let gs: Vec<u32> = (0..gpw).collect();
                                crate::par::map(&gs, |&g| {
                                    let ctx = GroupCtx { wg_size: l.wg, eff_size: l.wg, wg_id: wg_coords(k), group: g, core: 1, slot: g, uniforms: l.uniforms.clone(), launch: cost::SrLaunch { tg_bytes: l.tg_bytes, regs: l.regs, ..Default::default() } };
                                    prepared.as_ref().unwrap().trace_group(&ctx, l.max_steps)
                                }).into_iter().collect()
                            }
                        }
                    };
                    let traced: Vec<Vec<Trace>> = crate::par::map(&ks, |&k| trace_wg(k)).into_iter().collect::<Result<Vec<_>, _>>()?;
                    if block > 1 && !atomic_pcs.is_empty() && std::env::var("AGX_ATOMIC_SHARERS").is_ok_and(|v| v == "1") {
                        // AGX_ATOMIC_SHARERS=1 (experiment): a device atomic word that c of the block's workgroups
                        // touch is hit at once by ~c x (resident workgroups GPU-wide) / block of them, on as many cores
                        // (consecutive workgroups run on different cores), at most all of them: its hot-spot rate is
                        // shared by those, not by every core. Cycles' sort-partition counters, init_from_camera's
                        // per-pixel adds (one workgroup each); probe_atomic_lines.py PERWG=1
                        let mut count: std::collections::HashMap<u64, u32> = Default::default();
                        for ts in &traced {
                            let mut words = std::collections::HashSet::new();
                            for t in ts {
                                for (step, ws) in &t.mem {
                                    if atomic_pcs.contains(&t.pcs[*step as usize]) { words.extend(ws.iter().copied()); }
                                }
                            }
                            for w in words { *count.entry(w).or_default() += 1; }
                        }
                        let resident = n.min(cores * r as u64) as f64;
                        let k = ks.len().max(1) as f64;
                        let top = cores.min(n) as f64;
                        // stored as the fraction of all the cores; a word outside the block (u64::MAX: the fallback) as
                        // the block's words that not every core hits (a per-pixel or per-partition counter elsewhere in
                        // the grid), weighted by their workgroups
                        let mut map: std::collections::HashMap<u64, f64> = count.iter().map(|(&w, &c)| (w, (c as f64 * resident / k).clamp(1.0, top) / top)).collect();
                        let (mut num, mut den) = (0.0, 0.0);
                        for (w, &c) in &count { let f = map[w]; if f < 1.0 { num += f * c as f64; den += c as f64; } }
                        map.insert(u64::MAX, if den > 0.0 { num / den } else { 1.0 });
                        *atomic_sharers_cache.lock().unwrap() = Some(std::sync::Arc::new(map));
                    }
                    if block > 1 && std::env::var("AGX_STORE_SHARE").map_or(true, |v| v != "0") {
                        // Lines several workgroups of the block store to (llama.cpp's k_set_rows: 2-byte stores, 32
                        // groups and many cores writing one 64-byte line) reach memory once: the dispatch's written
                        // bytes are scaled by distinct / sum over the block (7.6 us of store floor for 128 KB of data;
                        // results/2026-11-10-sim-accuracy). AGX_STORE_SHARE=0: no scaling
                        let st: Vec<std::collections::HashSet<u64>> = traced.iter().map(|ts| {
                            let mut set = std::collections::HashSet::new();
                            for t in ts {
                                for (step, segs) in &t.mem {
                                    if store_pcs.contains(&t.pcs[*step as usize]) {
                                        set.extend(segs.iter().copied());
                                    }
                                }
                            }
                            set
                        }).collect();
                        let sum: usize = st.iter().map(|x| x.len()).sum();
                        let union: std::collections::HashSet<u64> = st.iter().flatten().copied().collect();
                        if sum > 0 { *store_share_cache.lock().unwrap() = union.len() as f64 / sum as f64; }
                    }
                    let sets: Vec<std::collections::HashSet<u64>> = traced
                        .iter()
                        .map(|ts| {
                            let mut set = std::collections::HashSet::new();
                            for t in ts {
                                for (step, segs) in &t.mem {
                                    if device_pcs.contains(&t.pcs[*step as usize]) {
                                        set.extend(segs.iter().copied());
                                    }
                                }
                            }
                            set
                        })
                        .collect();
                    if block > 1 {
                        let sum: usize = sets.iter().map(|x| x.len()).sum();
                        let union: std::collections::HashSet<u64> = sets.iter().flatten().copied().collect();
                        if sum > 0 { share = union.len() as f64 / sum as f64; }
                    } else if !sets[0].is_empty() && sets.len() > 1 {
                        share = sets[0].iter().map(|sg| 1.0 / (1.0 + sets[1..].iter().filter(|o| o.contains(sg)).count() as f64)).sum::<f64>()
                            / sets[0].len() as f64;
                    }
                }
                *cached = Some(share);
            }
            cached.unwrap()
        };
        // Lines that a workgroup half the grid away along a dimension also reads (a table every row or head reads:
        // llama.cpp soft_max's mask, read by all 14 heads) count once per that dimension's extent in the footprint
        // estimate, not once per workgroup (soft_max pp512: 28.1 MiB estimated, ~15 MiB real, its loads went to DRAM:
        // 497 -> 464 us, hw 425; held-out neutral, b+tree findK +15 -> +10%, h_conv relu +5 -> -2%; 2026-11-11).
        // AGX_FAR_SHARE=0: off
        let far: Vec<f64> = if l.mem && n > 1 && std::env::var("AGX_FAR_SHARE").map_or(true, |v| v != "0") {
            let mut cached = far_cache.lock().unwrap();
            if cached.is_none() {
                let k0 = match list { Some(v) => v[0], None => core_off };
                let c0 = wg_coords(k0);
                let trace_k = |k: u64| -> Result<Vec<Trace>, String> {
                    match tracer {
                        Some(t) => t(wg_coords(k)),
                        None => {
                            let gs: Vec<u32> = (0..gpw).collect();
                            crate::par::map(&gs, |&g| {
                                let ctx = GroupCtx { wg_size: l.wg, eff_size: l.wg, wg_id: wg_coords(k), group: g, core: 1, slot: g, uniforms: l.uniforms.clone(), launch: cost::SrLaunch { tg_bytes: l.tg_bytes, regs: l.regs, ..Default::default() } };
                                prepared.as_ref().unwrap().trace_group(&ctx, l.max_steps)
                            }).into_iter().collect()
                        }
                    }
                };
                let lines = |ts: &[Trace]| -> std::collections::HashSet<u64> {
                    let mut set = std::collections::HashSet::new();
                    for t in ts { for (step, segs) in &t.mem { if device_pcs.contains(&t.pcs[*step as usize]) { set.extend(segs.iter().copied()); } } }
                    set
                };
                let own = lines(&trace_k(k0)?);
                let mut weight: std::collections::HashMap<u64, f64> = own.iter().map(|&sg| (sg, 1.0)).collect();
                for d in 0..3 {
                    if dims[d] < 2 { continue; }
                    let mut c = c0;
                    c[d] = ((c0[d] as u64 + dims[d] / 2) % dims[d]) as u32;
                    let k = c[0] as u64 + dims[0] * (c[1] as u64 + dims[1] * c[2] as u64);
                    let other = lines(&trace_k(k)?);
                    for (sg, wt) in weight.iter_mut() { if other.contains(sg) { *wt /= dims[d] as f64; } }
                }
                let mut num = vec![0.0f64; l.regions.len() + 1];
                let mut den = vec![0.0f64; l.regions.len() + 1];
                for (&sg, &wt) in &weight {
                    let a = sg << 6;
                    let k = l.regions.iter().position(|&(b, len)| a >= b && a < b + len).unwrap_or(l.regions.len());
                    num[k] += wt;
                    den[k] += 1.0;
                }
                let f: Vec<f64> = num.iter().zip(&den).map(|(a, b)| if *b > 0.0 { a / b } else { 1.0 }).collect();
                if std::env::var("AGX_DEBUG_FOOTPRINT").is_ok_and(|v| v == "1") { eprintln!("far share factors {f:?}"); }
                *cached = Some(f);
            }
            cached.clone().unwrap()
        } else { vec![] };
        let far_f = |k: usize| far.get(k).copied().unwrap_or(1.0);
        // with sharing, the GPU-wide footprint is smaller than this core's x active cores
        let shared_by = 1.0 + (cores.min(n) as f64 - 1.0) * sharing;
        let footprint = if region_lines.is_empty() {
            footprint / shared_by * far_f(0)
        } else {
            region_lines.iter().enumerate().map(|(k, &c)| {
                let est = c as f64 * 64.0 * scale / shared_by * far_f(k);
                if k < l.regions.len() { est.min(l.regions[k].1 as f64) } else { est }
            }).sum()
        };
        if std::env::var("AGX_DEBUG_FOOTPRINT").is_ok_and(|v| v == "1") {
            eprintln!("wave {w}: distinct {} lines, scale {scale:.2} (m {m} count {count} cores {}), region lines {region_lines:?}", distinct.len(), cores.min(n));
            eprintln!("wave {w}: footprint {:.1} MiB (uncapped {:.1}, slc {:.1} MiB) sharing {sharing:.2} dram_share {dram_share:.2}", footprint / 1048576.0, distinct.len() as f64 * 64.0 * scale / shared_by / 1048576.0, mm.slc_bytes as f64 / 1048576.0);
        }
        // The SLC holds a footprint up to ~14 MiB whole and none of one beyond ~30 MiB, smoothly in between (half-way
        // ~21 MiB, playground novel-results/2026-10-18-slc): the fraction of lines still there falls linearly over
        // 14-30 MiB. The step at slc_bytes (AGX_SLC_SMOOTH=0) sent waves of Halide's conv_layer whose footprint
        // estimate straddled 19 MiB (9.8 / 19.6) to DRAM every other wave: 232k / 491k cycles.
        let (resident, frac) = if std::env::var("AGX_SLC_SMOOTH").map_or(true, |v| v != "0") {
            let mib = footprint / 1048576.0;
            let h = ((30.0 - mib) / 16.0).clamp(0.0, 1.0);
            (h > 0.0, h)
        } else {
            (footprint <= mm.slc_bytes as f64, 1.0)
        };
        // Of a wave's first touches (`first_touch_dram`) only the lines new to the whole dispatch go at the DRAM rate
        // and wait the first-touch latency: the fraction is the estimated footprint (capped by the buffers) over the
        // sum of every core's waves' lines, over the DRAM share (which already divides the rate). The others were read
        // by other cores or earlier waves and wait L2 latency (the GPU-wide L2). Held-out set (159 launches without
        // Cycles): median 9 -> 7%, within 10% 91 -> 111; Halide bilateral_grid +53 -> +27%, local_laplacian's
        // pyramid levels +20-30% -> +-10%. AGX_FIRST_TOUCH_FRAC=0: every first touch is new (round 3); 1: the fraction
        // without the L2 latency; 2: 1 with every first touch at the first-touch latency
        // AGX_RESIDENT_SHARE=1 (experiment): the DRAM share (lines several workgroups read fetched once) holds for lines
        // that come from DRAM, not for lines the SLC already holds: each core that reads such a line moves it itself.
        // Halide gPyramid4 grid sweep (results/2026-11-22-grid-sweeps): AGX_DRAM_SHARE=0 mean |err| 31 -> 12%, while
        // the colsum probe (DRAM-bound, overlapping columns) needs the share. Effective share = resident fraction +
        // (1 - resident fraction) x share.
        let dram_share = if resident && std::env::var("AGX_RESIDENT_SHARE").is_ok_and(|v| v == "1") {
            frac + (1.0 - frac) * dram_share
        } else { dram_share };
        let raw = distinct.len() as f64 * 64.0 * scale;
        let first_touch_frac = if std::env::var("AGX_FIRST_TOUCH_FRAC").map_or(true, |v| v != "0") && raw > 0.0 {
            (footprint / (raw * dram_share.clamp(0.05, 1.0))).clamp(0.0, 1.0)
        } else {
            1.0
        };
        if std::env::var("AGX_DEBUG_FOOTPRINT").is_ok_and(|v| v == "1") {
            eprintln!("wave {w}: first_touch_frac {first_touch_frac:.3}");
        }
        // A partial last wave runs on fewer cores GPU-wide (the workgroups left after every core's full waves), which
        // share the DRAM bandwidth among them: Rodinia streamcluster's compute_cost (128 workgroups of 512 threads
        // streaming 64 MiB, 3 per core at once: 14 cores run the fourth) +35% -> see results/2026-11-10-sim-accuracy.
        // AGX_TAIL_CORES=0: every wave shares with all the cores
        let active_cores = if count < r as u64 && w > 0 && std::env::var("AGX_TAIL_CORES").map_or(true, |v| v != "0") {
            let left = n.saturating_sub(w * r as u64 * cores.min(n));
            (left.div_ceil(count.max(1))).clamp(1, cores.min(n)) as f64
        } else if let (Some(b), Some(_)) = (l.placed_busy.as_ref(), list) {
            b.get((w * r as u64) as usize).copied().unwrap_or(1).max(1) as f64
        } else {
            mm.active_cores
        };
        // AGX_ATOMIC_SHARE=1 (experiment): a hot atomic word's GPU-wide rate is shared by the workgroups resident
        // GPU-wide, not by the cores: a core running 2 of 38 one-round workgroups gets 2/38 of it, not 1/38 for each
        // (probe_atomic_lines.py one word, 38 workgroups: hw 2094 us, per-core share 3672)
        let atomic_contenders = if std::env::var("AGX_ATOMIC_SHARE").is_ok_and(|v| v == "1") {
            let now = if count < r as u64 && w > 0 { n.saturating_sub(w * r as u64 * cores.min(n)) } else { n.min(cores * r as u64) };
            (now as f64 / count.max(1) as f64).max(1.0)
        } else { 0.0 };
        // AGX_STORE_DRAIN=CAP (experiment): stores leave each core at store_gbps / active cores, CAP lines waiting at most
        // (hw, pp512 kernels with their stores replaced: rms_norm 13.0 -> 18.0 us = + all 1.9 MB at 365 GB/s, cpy_scalar
        // 74.0 -> 78.8 (all), soft_max 403 -> 425 (half of 14.7 MB), unary_gated 84.9 -> 92.3 and rope 28.3 -> 33.5
        // (a quarter: their stores overlap the loads' DRAM time))
        // (default 8 since 2026-11-25, with AGX_STORE_DRAIN_ISSUE and 450 GB/s: held-out 7.5 -> 6.8%, pp 10.3 -> 8.7%;
        // AGX_STORE_DRAIN=0 restores the earlier store floor only)
        let drain_cap: f64 = std::env::var("AGX_STORE_DRAIN").ok().and_then(|v| v.parse().ok()).unwrap_or(8.0);
        // (lines several workgroups store to leave once: `store_share`)
        let ss = (*store_share_cache.lock().unwrap()).clamp(0.02, 1.0);
        // AGX_STORE_DRAIN_GBPS: the drain's GPU-wide rate (default 450: probe_hot_lines STORE16 / PRE / POST sweep, hw
        // 4.2 MB in 8-10 us)
        let drain_gbps = std::env::var("AGX_STORE_DRAIN_GBPS").ok().and_then(|v| v.parse().ok()).unwrap_or(450.0);
        let store_drain = if drain_cap > 0.0 && l.store_gbps > 0.0 { drain_gbps * 1e9 / active_cores / (l.clock_mhz * 1e6) / 64.0 / ss } else { 0.0 };
        let atomic_sharers = atomic_sharers_cache.lock().unwrap().clone();
        let mm = MemModel { resident_slc: resident, slc_resident_frac: frac, sharing, dram_share, first_touch_frac, active_cores, atomic_contenders, atomic_sharers, store_drain, store_drain_cap: drain_cap, ..mm.clone() };
        // `later_waves_warm`: the waves after the first find their data in the caches when it fits the system-level
        // cache (what the first waves and their neighbours loaded); AGX_LATER_WAVES_WARM=1 / 0 forces it
        let warm_later = std::env::var("AGX_LATER_WAVES_WARM").map_or(l.later_waves_warm, |v| v == "1");
        if w == 0 && partial_warm {
            *first_wave_segs.lock().unwrap() = Some(std::sync::Arc::new(distinct.clone()));
        }
        let mm = MemModel { first_touch_dram: partial_warm, ..mm };
        let mm = if w > 0 && mm.resident_slc && warm_later {
            let warm_only = if partial_warm { first_wave_segs.lock().unwrap().clone() } else { None };
            MemModel { warm: true, warm_only, first_touch_dram: partial_warm, ..mm }
        } else {
            mm
        };
        // code beyond the instruction cache: fetched through it in the simulation (the launch's per-line fetch is then
        // not charged, `refetched`)
        let icache_lines = std::env::var("AGX_ICACHE_LINES").ok().and_then(|v| v.parse().ok()).unwrap_or(l.icache_lines);
        let mm = if icache_lines > 0 && l.fetch_line_ns > 0.0 && {
            let lines: std::collections::HashSet<usize> = traces.iter().flat_map(|t| t.pcs.iter().map(|&pc| pc / 64)).collect();
            lines.len() > icache_lines
        } {
            refetched.store(true, std::sync::atomic::Ordering::Relaxed);
            // (a later wave's core has just run the same code: AGX_ICACHE_WARM=0 starts every wave with an empty cache)
            let icache_warm = w > 0 && std::env::var("AGX_ICACHE_WARM").map_or(true, |v| v != "0");
            MemModel { icache_lines, icache_victims: l.icache_victims, icache_warm, fetch_line_ns: std::env::var("AGX_REFETCH_LINE_NS").ok().and_then(|v| v.parse().ok()).unwrap_or(l.refetch_line_ns), fetch_jump_ns: std::env::var("AGX_FETCH_JUMP_NS").ok().and_then(|v| v.parse().ok()).unwrap_or(l.fetch_jump_ns), fetch_cold_ns: std::env::var("AGX_FETCH_COLD_NS").ok().and_then(|v| v.parse().ok()).unwrap_or(if l.fetch_cold_stream_ns > 0.0 { l.fetch_cold_stream_ns } else { l.fetch_line_ns }), fetch_cold_jump_ns: std::env::var("AGX_FETCH_COLD_JUMP_NS").ok().and_then(|v| v.parse().ok()).unwrap_or(l.fetch_jump_line_ns), icache_bytes: 0, ..mm }
        } else {
            mm
        };
        // (chained after the footprint, the written bytes and the sharing, which are this wave's)
        drop((seqs, mems, masked));
        let (chained, starts, pc_starts) = next_wave(&mut traces, &mut warn)?;
        let mm = if chained > 1 { MemModel { chain_pc_starts: Some(std::sync::Arc::new(pc_starts)), ..mm } } else { mm };
        let mm = if traces.iter().all(|t| t.mem_bytes.len() == t.mem.len()) {
            MemModel { mem_bytes: Some(std::sync::Arc::new(traces.iter().map(|t| t.mem_bytes.clone()).collect())), ..mm }
        } else {
            mm
        };
        // AGX_CHAIN_SHARERS=1 (experiment, with AGX_PLACED_BUSY): each chained workgroup's accesses see the L2 pressure
        // of the cores busy at its own list position (a 2-wave placed core: wave 1 runs while only the cores with a
        // second workgroup are busy), not wave 0's
        let mm = match (l.placed_busy.as_ref(), list) {
            (Some(b), Some(_)) if chained > 1 && std::env::var("AGX_CHAIN_SHARERS").is_ok_and(|v| v == "1") => {
                let sh: Vec<f64> = (0..chained).map(|k| if k == 0 { 0.0 } else {
                    let a = b.get(((w + k) * r as u64) as usize).copied().unwrap_or(1).max(1) as f64;
                    cost::eff_sharers_for(a, mm.sharing)
                }).collect();
                MemModel { chain_sharers: Some(std::sync::Arc::new((starts, sh))), ..mm }
            }
            _ => mm,
        };
        let seqs: Vec<&[usize]> = traces.iter().map(|t| t.pcs.as_slice()).collect();
        let mems: Vec<&[(u32, Vec<u64>)]> = traces.iter().map(|t| t.mem.as_slice()).collect();
        let masked: Vec<&[u32]> = traces.iter().map(|t| t.masked.as_slice()).collect();
        let mem = if l.mem { Some((mems.as_slice(), &mm)) } else { None };
        let (c, _, finish) = cost::simulate_groups_finish(&ins, &seqs, Some(&masked), mem, p, false, Some(&wg_of))?;
        // chained waves share a slot: each takes 1/chained of the time, as its workgroups do of their finish times
        let per_wg = workgroup_finish(&finish, &wg_of, count as usize).into_iter().map(|f| f / chained as f64).collect();
        let mut per_group = vec![vec![]; count as usize];
        for (&f, &wg) in finish.iter().zip(&wg_of) {
            per_group[wg as usize].push(f / chained as f64);
        }
        Ok((count, c / chained as f64, warn, per_wg, per_group, chained))
    };
    // the first and last waves, the middle, then densely after the first (2^k - 1): data-dependent counts put the
    // work at the start of the grid
    let mut todo: Vec<u64> = vec![0];
    let dense = (1..63).map(|k| (1u64 << k) - 1).take_while(|&w| w < waves);
    for w in [waves - 1, waves / 2].into_iter().chain(dense) {
        if !todo.contains(&w) {
            todo.push(w);
        }
    }
    todo.truncate(l.max_waves.max(1));
    let mut total = 0.0;
    // the simulated waves are independent: run them concurrently (results combined in wave order)
    // the first wave first when later waves need its segments, then the rest concurrently
    let results: Vec<_> = if partial_warm {
        let r0 = sim_wave(todo[0]);
        std::iter::once(r0).chain(crate::par::map(&todo[1..], |&w| sim_wave(w))).collect()
    } else {
        crate::par::map(&todo, |&w| sim_wave(w))
    };
    let mut chain0 = 1u64;
    let mut wave_wgs: Vec<(u64, Vec<f64>)> = vec![];
    let mut wave_groups: Vec<(u64, Vec<Vec<f64>>)> = vec![];
    for (&w, res) in todo.iter().zip(results) {
        let (count, c, warn, per_wg, per_group, chained) = res?;
        if w == 0 { chain0 = chained; }
        wave_wgs.push((w, per_wg));
        wave_groups.push((w, per_group));
        for x in warn {
            if !rep.warnings.contains(&x) {
                rep.warnings.push(x);
            }
        }
        rep.simulated_waves.push((w, count, c));
        total += c;
    }
    // a wave not simulated: linear between the nearest simulated full waves (the last one is partial when m is not
    // a multiple of r), else as the nearest one
    let mut full: Vec<(u64, f64)> =
        rep.simulated_waves.iter().filter(|&&(w, count, _)| count == r as u64 || w + 1 < waves).map(|&(w, _, c)| (w, c)).collect();
    full.sort_by_key(|&(w, _)| w);
    // between two simulated full waves s0 < s1: the k = s1 - s0 - 1 waves in between sum to
    // k c0 + (c1 - c0) (1 + ... + k) / (s1 - s0); after the last simulated full wave, as that one
    for pair in full.windows(2) {
        let ((s0, c0), (s1, c1)) = (pair[0], pair[1]);
        let k = (s1 - s0 - 1) as f64;
        total += k * c0 + (c1 - c0) * (k * (k + 1.0) / 2.0) / (s1 - s0) as f64;
    }
    if let Some(&(s_last, c_last)) = full.last() {
        let after = waves - s_last - 1 - todo.iter().filter(|&&w| w > s_last).count() as u64;
        total += c_last * after as f64;
    }
    if group_refill() && waves > 2 {
        // AGX_REFILL=2 (experiment): a SIMD group's slot is free when the group ends, not when its workgroup does; a
        // workgroup starts when `gpw` of the core's `cap` group slots are free (llama.cpp rope: 7 of 8 groups exit at
        // once, the hardware runs its 63 waves 2.6x faster than waves of whole workgroups)
        wave_groups.sort_by_key(|x| x.0);
        let mut slots = vec![0.0f64; cap.max(gpw) as usize];
        let mut end = 0.0f64;
        for w in 0..waves {
            let (_, near) = wave_groups.iter().min_by_key(|(s, _)| s.abs_diff(w)).unwrap();
            let count = (m - w * r as u64).min(r as u64) as usize;
            for i in 0..count {
                let groups = &near[i % near.len()];
                slots.sort_by(|a, b| a.total_cmp(b));
                let start = slots[gpw as usize - 1];
                for (k, &d) in groups.iter().enumerate().take(gpw as usize) {
                    slots[k] = start + d;
                    end = end.max(start + d);
                }
            }
        }
        total = total.min(end);
    }
    if refill() && r > 1 {
        // Each wave not simulated: as the nearest simulated one, whose total the interpolation above already stands for.
        wave_wgs.sort_by_key(|x| x.0);
        let mut durations = Vec::with_capacity(m as usize);
        for w in 0..waves {
            let (_, near) = wave_wgs.iter().min_by_key(|(s, _)| s.abs_diff(w)).unwrap();
            let count = (m - w * r as u64).min(r as u64) as usize;
            durations.extend((0..count).map(|i| near[i % near.len()]));
        }
        total = total.min(refill_makespan(&durations, r as usize));
    }
    // wave 0's chain ran every wave: its whole cost is the core's (the later waves' own shorter chains, averaged in
    // above, miss the earlier waves' work: 38 one-resident workgroups, a long one sharing a core with a short one,
    // came out (L + S) / 2 + S in place of L + S). AGX_CHAIN_ALL=0: the averaged waves
    if chain0 == waves && waves > 1 && std::env::var("AGX_CHAIN_ALL").map_or(true, |v| v != "0") {
        if let Some(&(_, _, c0)) = rep.simulated_waves.iter().find(|x| x.0 == 0) {
            total = c0 * waves as f64;
        }
    }
    // a fragment program (agx_dispatch --frag): hardware runs the dependent ALU loops of the probe family 1.25x slower than the compute
    // issue model predicts (see `frag::FRAGMENT_ISSUE_FACTOR`)
    if crate::frag::get().is_some() {
        total *= crate::frag::FRAGMENT_ISSUE_FACTOR;
        let note = format!("fragment issue factor {} applied (empirical, ALU-loop fragment shaders)", crate::frag::FRAGMENT_ISSUE_FACTOR);
        if !rep.warnings.contains(&note) {
            rep.warnings.push(note);
        }
    }
    rep.core_cycles = total;
    rep.launch_core_ns = (m as f64 * l.wg_launch_ns).max((m as u128 * gpw as u128) as f64 * l.group_launch_ns);
    rep.code_lines = first_wave_lines.into_inner().unwrap().len() as u64;
    // the fetch overlaps execution (the slower of the two sets the core's time): straight-line code of one group is
    // fetch-bound, a long kernel's loops hide it (llama.cpp's Q8_0 matrix-vector kernel: 138 lines, 22.8 us of work,
    // 26.2 us measured with the 2.3 us launch)
    // AGX_FETCH_LINE_NS2 / AGX_FETCH_JUMP_LINE_NS (experiment): cold lines run into / jumped to
    let jump_lines_n = jump_lines.into_inner().unwrap();
    let jl = jump_lines_n.min(rep.code_lines) as f64;
    let (fl, fj) = (std::env::var("AGX_FETCH_LINE_NS2").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(l.fetch_line_ns),
                    std::env::var("AGX_FETCH_JUMP_LINE_NS").ok().and_then(|v| v.parse::<f64>().ok())
                        .unwrap_or(if l.fetch_jump_line_ns > 0.0 { l.fetch_jump_line_ns } else { l.fetch_line_ns }));
    // the jumped-to lines by the jump (`cost::JumpFetch`) when the profile charges them apart (fetch_jump_line_ns > 0)
    // and AGX_FETCH_JUMP_LINE_NS does not set a flat cost; AGX_JUMP_FETCH=0: the flat `fetch_jump_line_ns`
    let jl_ns = if l.fetch_jump_line_ns > 0.0 && std::env::var("AGX_FETCH_JUMP_LINE_NS").is_err() && cost::JumpFetch::enabled() && (jl as u64) == jump_lines_n {
        jump_lines_ns.into_inner().unwrap()
    } else {
        jl * fj
    };
    let fetch_ns = if refetched.load(std::sync::atomic::Ordering::Relaxed) || l.fetch_line_ns == 0.0 { 0.0 } else { (rep.code_lines as f64 - jl) * fl + jl_ns };
    let stack_ns = if l.stack_bytes > 0 { l.stack_launch_ns } else { 0.0 };
    let written = written.into_inner().unwrap() * store_share_cache.into_inner().unwrap() + written_again.into_inner().unwrap();
    let writes_ns = if !store_pcs.is_empty() { l.store_launch_ns } else { 0.0 };
    let store_ns = if l.store_gbps > 0.0 { written / l.store_gbps } else { 0.0 };
    // (the stores after the workgroups' launch: 1520 x 256 threads writing 1.5 / 6 / 24 MB, 4 us of launch + the bytes
    // at 365 GB/s + 2.3 us: 10.4 / 22.7 / 72.0 us, measured 9.9 / 22.0 / 72.1)
    // (launch and stores overlap beyond that: a captured gradient kernel, 9,672 workgroups per core, 967 us of launch and
    // ~500 us of stores, measured 1036 us)
    let store_floor = if store_ns > 0.0 { store_ns + rep.launch_core_ns.min(store_ns) } else { 0.0 };
    // ... but only partly: time = max + 0.3 min of the two (one thread, 32 dependent loads to new lines with 0-120 FMAs
    // of straight-line code after each: 0.27-0.34; playground novel-results/2026-11-01-fetch-overlap). The full overlap
    // fitted the Q8_0 kernel only while threadgroup loads were wrongly deferred. AGX_FETCH_OVERLAP overrides 0.3
    let mut core_ns = total / l.clock_mhz * 1000.0;
    if l.stack_bytes > 0 {
        let slot_ns = std::env::var("AGX_STACK_SLOT_NS").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(l.stack_slot_ns);
        if slot_ns > 0.0 {
            // the slots are set up one after the other before their groups run (the first one with the command's
            // stack set-up), and the waves run after them
            let slots = m.min(r as u64) as f64 * gpw as f64;
            // (GPU work: measured at the top clock, 1398 MHz, and slower at a lower one; in-run gaussian Fan1, mostly
            // slot set-up, takes 2.8x its warm time like the compute-bound launches)
            core_ns += (slots - 1.0).max(0.0) * slot_ns * 1398.0 / l.clock_mhz;
        }
    }
    let fetch_part = std::env::var("AGX_FETCH_OVERLAP").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.3) * core_ns.min(fetch_ns);
    // AGX_STORE_ADD=a (experiment): the stores' bandwidth time does not overlap the core's work, a x the smaller of the
    // two is added (llama.cpp rms_norm pp512: no-store copy 13.0 us on hw, full 18.0 = + 1.9 MB at 365 GB/s; the model's
    // max() gave 13.2; k_bin_bcast with the uniform-form store: 17.4 -> 22.3 us)
    let store_add = std::env::var("AGX_STORE_ADD").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    let compute_ns = core_ns.max(fetch_ns) + fetch_part;
    rep.time_ns = compute_ns.max(rep.launch_core_ns).max(store_floor) + store_add * compute_ns.min(store_ns) + l.launch_ns + stack_ns + writes_ns;
    if std::env::var("AGX_DEBUG_TIME").is_ok_and(|v| v == "1") {
        eprintln!("time: core {core_ns:.0} fetch {fetch_ns:.0} (+{fetch_part:.0}) launch_core {:.0} store_floor {store_floor:.0} (written {written:.0} B) + launch {} stack {stack_ns} writes {writes_ns}", rep.launch_core_ns, l.launch_ns);
    }
    if !rep.time_ns.is_finite() { return Err("predicted time is non-finite for this launch".into()); }
    Ok(rep)
}

/// One workgroup per core (by threadgroup memory or by size: both measured) in a grid of at most 4 x 34 workgroups:
/// the range measured (1-77 workgroups of 128 threads with 40000 B of threadgroup memory, 1-39 of 1024 threads with
/// none). Larger one-resident grids keep the balanced estimate: Halide's conv_layer relu (1280 x 1024 threads) is
/// predicted +5% with n / 38 rounds and +52% with n / 34
fn one_resident_by_memory(l: &Launch, r: u32) -> bool {
    let n: u64 = (0..3).map(|i| l.grid[i].div_ceil(l.wg[i].max(1)) as u64).product();
    r == 1 && l.cores == 38 && n <= 4 * 34
}

/// The workgroup stride between one core's workgroups: the cores the GPU spreads them over (34 for one resident
/// workgroup per core, see `busiest_core_wgs_resident`)
pub fn wg_stride(l: &Launch, r: u32) -> u64 {
    let k: u64 = std::env::var("AGX_ONE_RESIDENT_CORES").ok().and_then(|v| v.parse().ok()).unwrap_or(34);
    if one_resident_by_memory(l, r) && k > 0 { k } else { l.cores as u64 }
}

/// `busiest_core_wgs` for workgroups of which `r` fit a core at once. With one per core (r = 1) the GPU places them on
/// 34 of the 38 cores: 1-34 workgroups take one round, 35-40 two, 70-77 three (a fixed-work probe with 40000 bytes of
/// threadgroup memory; playground novel-results/2026-11-10-one-resident-placement). AGX_ONE_RESIDENT_CORES overrides
/// 34 (0: off)
pub fn busiest_core_wgs_resident(n: u64, l: &Launch, r: u32) -> u64 {
    let m = busiest_core_wgs(n, l);
    let k: u64 = std::env::var("AGX_ONE_RESIDENT_CORES").ok().and_then(|v| v.parse().ok()).unwrap_or(34);
    if one_resident_by_memory(l, r) && k > 0 { m.max(n.div_ceil(k)) } else { m }
}

/// Workgroups on the busiest core: even split over clusters, then over each cluster's cores.
pub fn busiest_core_wgs(n: u64, l: &Launch) -> u64 {
    if l.cores == 0 || l.clusters.contains(&0) { return 0; }
    let k = l.clusters.len() as u64;
    if k == 0 || l.clusters.iter().map(|&c| c as u64).sum::<u64>() != l.cores as u64 {
        return n.div_ceil(l.cores as u64);
    }
    let share = n.div_ceil(k);
    let smallest = *l.clusters.iter().min().unwrap() as u64;
    share.div_ceil(smallest)
}

#[cfg(test)]
mod tests {
    #[test]
    fn refill_fills_the_gap_a_slow_workgroup_leaves() {
        let _frag = crate::frag::test_guard();
        // Two slots: waves take 10 + 10 = 20; with refill the short ones run beside the first long one and the
        // second long one starts at 2.
        assert_eq!(super::refill_makespan(&[10.0, 1.0, 1.0, 10.0], 2), 12.0);
        // One slot: the sum, as waves.
        assert_eq!(super::refill_makespan(&[3.0, 4.0], 1), 7.0);
        // Never less than the longest.
        assert_eq!(super::refill_makespan(&[5.0, 1.0], 8), 5.0);
    }

    #[test]
    fn observed_peak_controls_partial_wave_and_launch_work() {
        let _frag = crate::frag::test_guard();
        let p = Params::new().unwrap();
        let l = Launch { grid: [131072, 1, 1], wg: [128, 1, 1], mem: false, ..Default::default() };
        let base = simulate(&[0x88, 0], &l, &p).unwrap();
        let measured = simulate(&[0x88, 0], &Launch { busiest_core_wgs_override: Some(33), ..l.clone() }, &p).unwrap();
        assert_eq!((base.workgroups, base.busiest_core_wgs, base.wgs_per_core), (1024, 27, 13));
        assert_eq!((measured.busiest_core_wgs, measured.waves), (33, 3));
        // the first, the last (partial) and the middle wave
        assert_eq!(measured.simulated_waves.iter().map(|&(wave, count, _)| (wave, count)).collect::<Vec<_>>(), vec![(0, 13), (2, 7), (1, 13)]);
        assert_eq!(measured.launch_core_ns, 3300.0);
        assert!(measured.time_ns >= base.time_ns);
        let same = simulate(&[0x88, 0], &Launch { busiest_core_wgs_override: Some(27), ..l }, &p).unwrap();
        assert_eq!((same.time_ns, same.core_cycles, same.waves), (base.time_ns, base.core_cycles, base.waves));
    }

    #[test]
    fn observed_peak_rejects_impossible_counts_before_tracing() {
        let _frag = crate::frag::test_guard();
        let l = Launch { grid: [131072, 1, 1], wg: [128, 1, 1], ..Default::default() };
        for count in [0, 26, 1025] {
            let invalid = Launch { busiest_core_wgs_override: Some(count), ..l.clone() };
            let error = simulate(&[], &invalid, &Params::new().unwrap()).unwrap_err();
            assert!(error.contains("busiest_core_wgs"));
        }
        for count in [27, 33, 1024] {
            Launch { busiest_core_wgs_override: Some(count), ..l.clone() }.validate().unwrap();
        }
    }

    #[test]
    fn observed_peak_samples_distinct_workgroups_across_waves() {
        let _frag = crate::frag::test_guard();
        let l = Launch { grid: [131072, 1, 1], wg: [128, 1, 1], mem: false,
            busiest_core_wgs_override: Some(33), ..Default::default() };
        let seen = std::sync::Mutex::new(vec![]);
        let tracer = |wg| {
            seen.lock().unwrap().push(wg);
            Ok(vec![Trace { pcs: vec![0], ..Default::default() }; 4])
        };
        let r = simulate_with(&[0x88, 0], &l, &Params::new().unwrap(), Some(&tracer)).unwrap();
        let seen = seen.lock().unwrap();
        assert_eq!(r.busiest_core_wgs, 33);
        // The model samples the first, last and middle waves: 13 + 7 + 13 workgroups, all distinct (and traces
        // workgroup 0 once more for the early-exit occupancy check).
        assert_eq!(seen.len(), 34);
        assert_eq!(seen.iter().collect::<std::collections::HashSet<_>>().len(), 33);
        assert!(seen.iter().all(|w| w[0] < 1024 && w[1] == 0 && w[2] == 0));
    }
    use super::*;

    #[test]
    fn invalid_launches_fail_before_decode_or_external_trace() {
        let _frag = crate::frag::test_guard();
        let mut cases = vec![];
        for wg in [[0, 1, 1], [1, 0, 1], [1, 1, 0], [1025, 1, 1], [65536, 65536, 1]] {
            cases.push((Launch { wg, ..Default::default() }, "workgroup"));
        }
        cases.push((Launch { grid: [0, 1, 1], ..Default::default() }, "grid"));
        cases.push((Launch { grid: [u32::MAX; 3], wg: [1; 3], ..Default::default() }, "workgroup count"));
        cases.push((Launch { cores: 0, ..Default::default() }, "core"));
        cases.push((Launch { clusters: vec![0, 38], ..Default::default() }, "cluster"));
        cases.push((Launch { tg_bytes: 65537, ..Default::default() }, "threadgroup memory"));
        cases.push((Launch { regs: u32::MAX, ..Default::default() }, "occupancy"));
        cases.push((Launch { uniforms: vec![(usize::MAX, 0)], ..Default::default() }, "uniform"));
        for v in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            cases.push((Launch { clock_mhz: v, ..Default::default() }, "clock_mhz"));
            cases.push((Launch { dram_gbps: v, ..Default::default() }, "dram_gbps"));
        }
        for v in [-1.0, f64::NAN, f64::INFINITY] {
            cases.push((Launch { launch_ns: v, ..Default::default() }, "launch_ns"));
            cases.push((Launch { wg_launch_ns: v, ..Default::default() }, "wg_launch_ns"));
            cases.push((Launch { group_launch_ns: v, ..Default::default() }, "group_launch_ns"));
        }
        let p = Params::new().unwrap();
        let no_trace = |_: [u32; 3]| -> Result<Vec<Trace>, String> { panic!("invalid launch called external tracer") };
        for (l, message) in cases {
            let expected = l.validate().unwrap_err();
            assert!(expected.contains(message), "{}", expected);
            assert_eq!(simulate_with(&[0xff], &l, &p, Some(&no_trace)).unwrap_err(), expected);
        }
    }

    #[test]
    fn occupancy_keeps_retained_rules_and_never_invents_a_resident_workgroup() {
        let _frag = crate::frag::test_guard();
        // Playground occupancy finding: G14C, register-pair allocation and 64 KiB shared memory.
        for (regs, cap) in [(16, 96), (32, 96), (40, 82), (48, 68), (56, 58), (64, 52), (72, 46),
                            (80, 40), (96, 34), (128, 26), (160, 20), (192, 16), (248, 12)] {
            assert_eq!(occupancy(&Launch { regs, wg: [128, 1, 1], ..Default::default() }), (cap, cap / 4));
        }
        for (tg_bytes, resident) in [(1024, 24), (4096, 16), (12288, 5), (24576, 2), (32768, 2), (49152, 1), (65536, 1)] {
            assert_eq!(occupancy(&Launch { regs: 16, wg: [128, 1, 1], tg_bytes, ..Default::default() }), (96, resident));
        }
        for wg in [[0; 3], [u32::MAX; 3], [1025, 1, 1]] {
            assert_eq!(occupancy(&Launch { wg, ..Default::default() }), (0, 0));
        }
        assert_eq!(occupancy(&Launch { regs: u32::MAX, ..Default::default() }), (0, 0));
        assert_eq!(occupancy(&Launch { tg_bytes: 65537, ..Default::default() }).1, 0);
        assert_eq!(busiest_core_wgs(1, &Launch { cores: 0, ..Default::default() }), 0);
        assert_eq!(busiest_core_wgs(1, &Launch { clusters: vec![0, 38], ..Default::default() }), 0);
        // Keep existing custom-core fallback, zero-overhead settings and minimum-register normalization.
        let l = Launch { cores: 2, regs: 0, launch_ns: 0.0, wg_launch_ns: 0.0, group_launch_ns: 0.0, ..Default::default() };
        l.validate().unwrap();
        assert_eq!(busiest_core_wgs(5, &l), 3);
    }

    #[test]
    fn co_residency_uses_the_b5_progress_bound_without_changing_wave_occupancy() {
        let _frag = crate::frag::test_guard();
        let one_group = Launch { regs: 16, wg: [32, 1, 1], ..Default::default() };
        assert_eq!(occupancy(&one_group).1, 55);
        assert_eq!(co_resident_workgroups(&one_group), 15);
        let four_groups = Launch { regs: 64, wg: [128, 1, 1], ..Default::default() };
        assert_eq!(occupancy(&four_groups).1, 13);
        assert_eq!(co_resident_workgroups(&four_groups), 12);
        let shared = Launch { tg_bytes: 32768, ..one_group };
        assert_eq!(co_resident_workgroups(&shared), 2);
        let rounded_registers = Launch { regs: 33, wg: [512, 1, 1], ..Default::default() };
        assert_eq!(co_resident_workgroups(&rounded_registers), 4);
    }

    #[test]
    fn large_coordinates_do_not_truncate_to_u32_or_overflow_xy() {
        let _frag = crate::frag::test_guard();
        let dims = [65536, 65536, 2];
        assert_eq!(wg_coords(dims, (1u64 << 32) + 65536 + 7), [7, 1, 1]);
        for k in [0, 65535, 65536, (1u64 << 32) - 1, 1u64 << 32, (1u64 << 33) - 1] {
            let [x, y, z] = wg_coords(dims, k).map(u64::from);
            assert_eq!(x + dims[0] * (y + dims[1] * z), k);
        }
        let l = Launch { grid: [65536, 65536, 2], wg: [1; 3], cores: 1, clusters: vec![], mem: false, ..Default::default() };
        let seen = std::sync::Mutex::new(vec![]);
        let tracer = |wg| { seen.lock().unwrap().push(wg); Ok(vec![Trace { pcs: vec![0], ..Default::default() }]) };
        let report = simulate_with(&[0x88, 0], &l, &Params::new().unwrap(), Some(&tracer)).unwrap();
        assert_eq!(report.workgroups, 1u64 << 33);
        assert_eq!(report.simulated_waves.len(), 8);
        assert!(seen.lock().unwrap().iter().any(|w| w[2] == 1));
        assert!(report.time_ns.is_finite()); // synthetic coordinate check, not hardware timing validation
    }

    #[test]
    fn finite_inputs_cannot_silently_serialize_an_infinite_time() {
        let _frag = crate::frag::test_guard();
        let l = Launch { clock_mhz: f64::MIN_POSITIVE, mem: false, ..Default::default() };
        assert!(simulate(&[0x88, 0], &l, &Params::new().unwrap()).unwrap_err().contains("non-finite"));
    }
}

