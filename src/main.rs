#![no_std]
#![no_main]

#[macro_use]
pub mod argon_core;
pub mod api;

use core::arch::asm;
use core::sync::atomic::{AtomicUsize, Ordering};
use limine::BaseRevision;
use limine::mp::Cpu;
use limine::request::{MpRequest, RequestsEndMarker, RequestsStartMarker};

use crate::api::{
    MOTOR_LEFT_SPIKES, MOTOR_RIGHT_SPIKES, NeuronShard, REWARD, SENSOR_LEFT_DRIVE,
    SENSOR_RIGHT_DRIVE, SHARD_SIZE, SHARDS, SYNAPTOGENESIS_PERIOD,
};
use crate::argon_core::{
    CORE_LOCAL_TS, LOOKAHEAD_WINDOW, MAX_CORES, SIM_DURATION_TICKS,
    START_SIMULATION, SerialPort, TARGET_TICK_NS, TELEMETRY_QUEUES, TSC_PER_SIM_TICK, TSC_ZERO,
    TelemetryEvent, calibrate_tsc_hz, compute_gvt, current_sim_ts, idle_loop,
    isolate_and_enable_simd, read_tsc,
};

// ===================================================================== //
// 1. МАРКЕРЫ И ЗАПРОСЫ ЗАГРУЗЧИКА LIMINE                                //
// ===================================================================== //
#[used]
#[unsafe(link_section = ".requests_start_marker")]
static _START_MARKER: RequestsStartMarker = RequestsStartMarker::new();

#[used]
#[unsafe(link_section = ".requests")]
static BASE_REVISION: BaseRevision = BaseRevision::new();

#[used]
#[unsafe(link_section = ".requests")]
static MP_REQUEST: MpRequest = MpRequest::new();

#[used]
#[unsafe(link_section = ".requests_end_marker")]
static _END_MARKER: RequestsEndMarker = RequestsEndMarker::new();

// ===================================================================== //
// 2. СЕНСОМОТОРНЫЙ МОСТ И СЕРВИСНОЕ ЯДРО СРЕДЫ (500 ТАКТОВ + ПРУНИНГ)    //
// ===================================================================== //
fn run_environment_and_telemetry(env_core_idx: usize, snn_cores: usize) -> ! {
    let tsc_zero = TSC_ZERO.load(Ordering::Acquire);
    let tsc_per_tick = TSC_PER_SIM_TICK.load(Ordering::Acquire);
    let mut last_env_ts: u32 = u32::MAX;
    let mut angle: i32 = 15;
    let mut angular_vel: i32 = 2;
    let mut acc_left: i32 = 0;
    let mut acc_right: i32 = 0;
    let mut logged_spikes: u64 = 0;
    let mut born_count: u64 = 0;
    let mut died_count: u64 = 0;

    kprintln!(
        "[ENV/IO] Core #{} запущен (TSC_PER_TICK={} тактов = {} нс)",
        env_core_idx,
        tsc_per_tick,
        TARGET_TICK_NS
    );

    loop {
        let now_ts = current_sim_ts(tsc_zero, tsc_per_tick);
        if now_ts >= SIM_DURATION_TICKS {
            break;
        }

        for c in 0..snn_cores {
            while let Some(ev) = TELEMETRY_QUEUES[c].pop() {
                match ev.kind {
                    1 => logged_spikes += 1,
                    2 => born_count += 1,
                    3 => {
                        died_count += 1;
                        if died_count <= 8 {
                            kprintln!(
                                "   [SYN-] t={:03} Core #{} умер синапс: #{} -> #{}",
                                ev.sim_ts,
                                ev.core_id,
                                ev.value,
                                ev.neuron_id
                            );
                        }
                    }
                    4 => {
                        if ev.sim_ts % 100 == 0 {
                            kprintln!(
                                "   [HOMEO] t={:03} Core #{} ср. порог={}",
                                ev.sim_ts,
                                ev.core_id,
                                ev.value
                            );
                        }
                    }
                    _ => {}
                }
            }
        }

        if now_ts != last_env_ts {
            last_env_ts = now_ts;

            let left_act = MOTOR_LEFT_SPIKES.swap(0, Ordering::AcqRel) as i32;
            let right_act = MOTOR_RIGHT_SPIKES.swap(0, Ordering::AcqRel) as i32;
            acc_left += left_act;
            acc_right += right_act;

            let force = (right_act - left_act) * 2;

            angular_vel += (angle / 16) - force;
            angle += angular_vel;

            let pred_angle = angle + angular_vel * 2;
            let r = if (pred_angle > 0 && force > 0) || (pred_angle < 0 && force < 0) {
                1
            } else if force != 0 {
                -1
            } else {
                0
            };
            REWARD.store(r, Ordering::Release);

            if pred_angle < -2 {
                SENSOR_LEFT_DRIVE.store(3, Ordering::Release);
                SENSOR_RIGHT_DRIVE.store(0, Ordering::Release);
            } else if pred_angle > 2 {
                SENSOR_LEFT_DRIVE.store(0, Ordering::Release);
                SENSOR_RIGHT_DRIVE.store(3, Ordering::Release);
            } else {
                SENSOR_LEFT_DRIVE.store(1, Ordering::Release);
                SENSOR_RIGHT_DRIVE.store(1, Ordering::Release);
            }

            if now_ts % 50 == 0 {
                kprintln!(
                    "[TSC t={:03}] Угол={:+3}, Скор={:+3} | Моторы(L={:2}, R={:2}) | Reward={:+2}",
                    now_ts,
                    angle,
                    angular_vel,
                    acc_left,
                    acc_right,
                    r
                );
                acc_left = 0;
                acc_right = 0;
            }

            if angle.abs() > 90 {
                angle = if angle > 0 { -15 } else { 15 };
                angular_vel = 0;
            }
        }

        core::hint::spin_loop();
    }

    let mut gvt_guard: u32 = 0;
    while compute_gvt(snn_cores) < SIM_DURATION_TICKS {
        gvt_guard = gvt_guard.wrapping_add(1);
        if gvt_guard > 10_000_000 {
            kprintln!("[WARN] Таймаут ожидания GVT — принудительное завершение!");
            break;
        }
        core::hint::spin_loop();
    }

    for c in 0..snn_cores {
        while let Some(ev) = TELEMETRY_QUEUES[c].pop() {
            match ev.kind {
                1 => logged_spikes += 1,
                2 => born_count += 1,
                3 => died_count += 1,
                _ => {}
            }
        }
    }

    let total_tsc = read_tsc().saturating_sub(tsc_zero);
    kprintln!("==================================================");
    kprintln!(
        "[DONE] Симуляция ({} тактов) завершена! Многослойная SNN + Прунинг ОК.",
        SIM_DURATION_TICKS
    );
    kprintln!(
        "[STATS] Спайков: {} | Синапсов рождено: +{} / умерло: -{}",
        logged_spikes,
        born_count,
        died_count
    );
    kprintln!(
        "[PERF] Всего тактов CPU: {} (~{} тактов/тик)",
        total_tsc,
        total_tsc / (SIM_DURATION_TICKS as u64)
    );

    idle_loop();
}

// ===================================================================== //
// 3. ИЗОЛИРОВАННЫЙ SNN-ВОРКЕР (3-СЛОЙНАЯ МЕЖЪЯДЕРНАЯ ТОПОЛОГИЯ)          //
// ===================================================================== //
fn run_isolated_snn_worker(core_idx: usize, snn_cores: usize) -> ! {
    let shard: &mut NeuronShard = unsafe { &mut *core::ptr::addr_of_mut!(SHARDS[core_idx]) };
    shard.init_identity(core_idx);

    if core_idx == 0 {
        // Слой 1 (Сенсоры 0, 1) -> слабый прямой рефлекс + проекция в ассоциативный Core #1
        shard.set_outgoing(0, 48, 1, 1);
        shard.set_outgoing(1, 49, 1, 1);
        shard.set_outgoing(0, 51, 2, 1);
        shard.set_outgoing(1, 51, 2, 1);
        shard.set_outgoing(51, 48, -1, 2);
        shard.set_outgoing(51, 49, -1, 2);

        shard.register_incoming(48, 0, 1);
        shard.register_incoming(49, 1, 1);
        shard.register_incoming(48, 51, -1);
        shard.register_incoming(49, 51, -1);

        if snn_cores > 1 {
            let core1_base = SHARD_SIZE as u32;
            shard.set_outgoing(0, core1_base, 2, 1);
            shard.set_outgoing(1, core1_base + 1, 2, 1);
        }
    } else if core_idx == 1 {
        // Слой 2 (Ассоциативный Core #1) -> Слой 3 на Core #2 и коррекция моторов
        if snn_cores > 2 {
            let core2_base = (SHARD_SIZE * 2) as u32;
            shard.set_outgoing(0, core2_base, 2, 1);
            shard.set_outgoing(1, core2_base + 1, 2, 1);
        }
        shard.set_outgoing(0, 48, 2, 1);
        shard.set_outgoing(1, 49, 2, 1);
        shard.set_outgoing(0, (SHARD_SIZE + 51) as u32, 2, 1);
        shard.set_outgoing(51, 0, -1, 1);
        shard.set_outgoing(51, 1, -1, 1);
    } else if core_idx == 2 {
        // Слой 3 (Глубокий интегратор Core #2) -> Моторы Core #0 (48, 49) и торможение #51
        shard.set_outgoing(0, 48, 2, 1);
        shard.set_outgoing(1, 49, 2, 1);
        shard.set_outgoing(0, (SHARD_SIZE * 2 + 51) as u32, 2, 1);
        shard.set_outgoing(51, 0, -1, 1);
        shard.set_outgoing(51, 1, -1, 1);
    }

    while !START_SIMULATION.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }

    let tsc_zero = TSC_ZERO.load(Ordering::Acquire);
    let tsc_per_tick = TSC_PER_SIM_TICK.load(Ordering::Acquire);
    let mut last_tick: u32 = u32::MAX;

    loop {
        let raw_ts = current_sim_ts(tsc_zero, tsc_per_tick);

        let gvt = compute_gvt(snn_cores);
        if raw_ts > gvt + LOOKAHEAD_WINDOW {
            CORE_LOCAL_TS[core_idx]
                .0
                .store(gvt + LOOKAHEAD_WINDOW, Ordering::Release);
            core::hint::spin_loop();
            continue;
        }

        CORE_LOCAL_TS[core_idx].0.store(raw_ts, Ordering::Release);

        if raw_ts >= SIM_DURATION_TICKS {
            break;
        }

        let reward = REWARD.load(Ordering::Acquire);

        shard.drain_weight_updates(snn_cores);

        if raw_ts != last_tick {
            last_tick = raw_ts;

            unsafe {
                shard.bank.avx2_homeostasis_and_decay_sweep(raw_ts);
            }

            if raw_ts > 0 && raw_ts % 100 == 0 {
                let sum: i32 = shard.bank.thresholds.iter().map(|&t| t as i32).sum();
                let avg_thresh = sum / (SHARD_SIZE as i32);
                let _ = TELEMETRY_QUEUES[core_idx].push(TelemetryEvent {
                    sim_ts: raw_ts,
                    core_id: core_idx as u8,
                    kind: 4,
                    neuron_id: 0,
                    value: avg_thresh,
                    _pad: [0; 4],
                });
            }

            if raw_ts > 0 && raw_ts % SYNAPTOGENESIS_PERIOD == 0 {
                shard.run_structural_synaptogenesis(raw_ts, snn_cores, reward);
            }

            if core_idx == 0 {
                let s_left = SENSOR_LEFT_DRIVE.load(Ordering::Acquire);
                let s_right = SENSOR_RIGHT_DRIVE.load(Ordering::Acquire);
                if s_left > 0 {
                    shard.inject_and_propagate(0, u32::MAX, raw_ts, s_left, snn_cores, reward);
                }
                if s_right > 0 {
                    shard.inject_and_propagate(1, u32::MAX, raw_ts, s_right, snn_cores, reward);
                }
            }
        }

        shard.process_until(raw_ts, snn_cores, reward);
    }

    CORE_LOCAL_TS[core_idx]
        .0
        .store(SIM_DURATION_TICKS, Ordering::Release);
    idle_loop();
}

// ===================================================================== //
// 4. ТОЧКИ ВХОДА SMP (BSP + AP)                                        //
// ===================================================================== //
static ONLINE_CORES: AtomicUsize = AtomicUsize::new(0);
static TOTAL_CORES: AtomicUsize = AtomicUsize::new(1);

unsafe extern "C" fn ap_entry(cpu: &Cpu) -> ! {
    unsafe {
        isolate_and_enable_simd();
    }

    let core_idx = ONLINE_CORES.fetch_add(1, Ordering::AcqRel);
    assert!(core_idx < MAX_CORES, "Превышен лимит MAX_CORES!");

    while !START_SIMULATION.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }

    let total_cpus = TOTAL_CORES.load(Ordering::Acquire);
    if total_cpus >= 2 && core_idx == total_cpus - 1 {
        let snn_cores = total_cpus - 1;
        run_environment_and_telemetry(core_idx, snn_cores);
    } else {
        let snn_cores = if total_cpus >= 2 { total_cpus - 1 } else { 1 };
        let _ = cpu.id;
        run_isolated_snn_worker(core_idx, snn_cores);
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn _start() -> ! {
    unsafe {
        isolate_and_enable_simd();
    }

    SerialPort::new(0x3F8).init();
    assert!(
        BASE_REVISION.is_supported(),
        "Limine Base Revision не поддерживается!"
    );

    let bsp_idx = ONLINE_CORES.fetch_add(1, Ordering::AcqRel);
    kprintln!("==================================================");
    kprintln!("🚀 ARGON EXOKERNEL (Modular: Core + API + Main)");
    kprintln!("==================================================");

    let tsc_hz = calibrate_tsc_hz();
    let tsc_per_tick = ((tsc_hz / 1_000_000) * TARGET_TICK_NS) / 1_000;
    TSC_PER_SIM_TICK.store(tsc_per_tick.max(1000), Ordering::Release);
    kprintln!(
        "[TSC] Частота: {} МГц | Шаг тика ({} нс): {} тактов TSC",
        tsc_hz / 1_000_000,
        TARGET_TICK_NS,
        tsc_per_tick
    );

    let mut total_cpus = 1;
    if let Some(mp_response) = MP_REQUEST.get_response() {
        let cpus = mp_response.cpus();
        total_cpus = cpus.len();
        assert!(total_cpus <= MAX_CORES, "Слишком много ядер для матриц SPSC!");
        TOTAL_CORES.store(total_cpus, Ordering::Release);

        for cpu in cpus {
            if cpu.id == mp_response.bsp_lapic_id() {
                continue;
            }
            unsafe {
                cpu.goto_address.write(ap_entry);
            }
        }

        while ONLINE_CORES.load(Ordering::Acquire) < total_cpus {
            core::hint::spin_loop();
        }
    } else {
        TOTAL_CORES.store(1, Ordering::Release);
    }

    let snn_cores = if total_cpus >= 2 { total_cpus - 1 } else { 1 };
    kprintln!(
        "[BOOT] Изолированных SNN-ядер: {} (AVX2 + CLI) | Ядро среды/IO: {}",
        snn_cores,
        if total_cpus >= 2 { total_cpus - 1 } else { 0 }
    );

    TSC_ZERO.store(read_tsc(), Ordering::Release);
    START_SIMULATION.store(true, Ordering::Release);

    run_isolated_snn_worker(bsp_idx, snn_cores);
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    kprintln!("\n🚨 [KERNEL PANIC] {}", info);
    loop {
        unsafe {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}
