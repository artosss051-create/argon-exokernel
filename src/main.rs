#![no_std]
#![no_main]

mod api;
mod argon_core;

use core::arch::asm;
use core::sync::atomic::Ordering;
use limine::BaseRevision;
use limine::mp::Cpu;
use limine::request::{MpRequest, RequestsEndMarker, RequestsStartMarker};

use crate::api::{
    MOTOR_LEFT_SPIKES, MOTOR_RIGHT_SPIKES, NeuronShard, REWARD, SENSOR_LEFT_DRIVE,
    SENSOR_RIGHT_DRIVE, SHARD_SIZE, SHARDS, SYNAPTOGENESIS_PERIOD,
};
use crate::argon_core::{
    CORE_LOCAL_TS, FINISHED_SNN_CORES, LOOKAHEAD_WINDOW, MAX_CORES, ONLINE_CORES,
    SIM_DURATION_TICKS, START_SIMULATION, TARGET_TICK_NS, TELEMETRY_QUEUES, TOTAL_CORES,
    TOTAL_ELAPSED_TSC, TOTAL_SPIKES, TOTAL_SYN_BORN, TOTAL_SYN_DIED, TSC_HZ, TSC_PER_TICK,
    TSC_ZERO, TelemetryEvent, calibrate_tsc_hz, compute_gvt, current_sim_ts, idle_loop,
    isolate_and_enable_simd, read_tsc,
};

// ===================================================================== //
// 1. LIMINE BOOTLOADER REQUESTS                                         //
// ===================================================================== //

#[used]
#[unsafe(link_section = ".requests")]
static BASE_REVISION: BaseRevision = BaseRevision::new();

#[used]
#[unsafe(link_section = ".requests")]
static MP_REQUEST: MpRequest = MpRequest::new();

#[used]
#[unsafe(link_section = ".requests_start_marker")]
static _START_MARKER: RequestsStartMarker = RequestsStartMarker::new();

#[used]
#[unsafe(link_section = ".requests_end_marker")]
static _END_MARKER: RequestsEndMarker = RequestsEndMarker::new();

// ===================================================================== //
// 2. ЯДРО СРЕДЫ, ТЕЛЕМЕТРИИ И ВВОДА-ВЫВОДА (ENVIRONMENT & IO CORE)       //
// ===================================================================== //
fn run_environment_and_telemetry(env_core_idx: usize, snn_cores: usize) -> ! {
    CORE_LOCAL_TS[env_core_idx]
        .0
        .store(u32::MAX, Ordering::Release);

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
        TSC_PER_TICK.load(Ordering::Acquire),
        TARGET_TICK_NS
    );

    loop {
        let now_ts = current_sim_ts();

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
                                ev.arg0,
                                ev.arg1
                            );
                        }
                    }
                    4 => {
                        if ev.sim_ts % 50 == 0 {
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
                SENSOR_LEFT_DRIVE.store(4, Ordering::Release);
                SENSOR_RIGHT_DRIVE.store(0, Ordering::Release);
            } else if pred_angle > 2 {
                SENSOR_LEFT_DRIVE.store(0, Ordering::Release);
                SENSOR_RIGHT_DRIVE.store(4, Ordering::Release);
            } else {
                SENSOR_LEFT_DRIVE.store(2, Ordering::Release);
                SENSOR_RIGHT_DRIVE.store(2, Ordering::Release);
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
                angle = if angle > 0 { -28 } else { 28 };


                angular_vel = 0;
            }
        }

        if FINISHED_SNN_CORES.load(Ordering::Acquire) >= snn_cores {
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

            let total_tsc = TOTAL_ELAPSED_TSC.load(Ordering::Acquire);
            let spikes = TOTAL_SPIKES.load(Ordering::Acquire).max(logged_spikes);
            let born = TOTAL_SYN_BORN.load(Ordering::Acquire).max(born_count);
            let died = TOTAL_SYN_DIED.load(Ordering::Acquire).max(died_count);

            kprintln!("==================================================");
            kprintln!(
                "[DONE] Симуляция ({} тактов, {} нейронов) завершена! AVX2 + Битовая маска ОК.",
                SIM_DURATION_TICKS,
                snn_cores * SHARD_SIZE
            );
            kprintln!(
                "[STATS] Спайков: {} | Синапсов рождено: +{} / умерло: -{}",
                spikes,
                born,
                died
            );
            kprintln!(
                "[PERF] Всего тактов CPU: {} (~{} тактов/тик)",
                total_tsc,
                total_tsc / (SIM_DURATION_TICKS as u64).max(1)
            );
            idle_loop();
        }

        core::hint::spin_loop();
    }
}

// ===================================================================== //
// 3. ИЗОЛИРОВАННЫЙ НЕЙРОМОРФНЫЙ ВОРКЕР (SNN CORE — БЕЗ I/O И ПРЕРЫВАНИЙ) //
// ===================================================================== //
fn run_isolated_snn_worker(core_idx: usize, snn_cores: usize) -> ! {
    let shard: &mut NeuronShard = unsafe { &mut SHARDS[core_idx] };

    // Тормозной интернейрон #410 (первый при EXCITATORY_COUNT = 410)
    if core_idx == 0 {
        shard.set_outgoing(0, 48, 1, 1);
        shard.set_outgoing(1, 49, 1, 1);
        shard.set_outgoing(0, 410, 2, 1);
        shard.set_outgoing(1, 410, 2, 1);
        shard.set_outgoing(410, 48, -1, 2);
        shard.set_outgoing(410, 49, -1, 2);

        shard.register_incoming(48, 0, 1);
        shard.register_incoming(49, 1, 1);
        shard.register_incoming(48, 410, -1);
        shard.register_incoming(49, 410, -1);

        if snn_cores > 1 {
            let core1_base = SHARD_SIZE as u32;
            shard.set_outgoing(0, core1_base, 2, 1);
            shard.set_outgoing(1, core1_base + 1, 2, 1);
        }
    } else if core_idx == 1 {
        if snn_cores > 2 {
            let core2_base = (SHARD_SIZE * 2) as u32;
            shard.set_outgoing(0, core2_base, 2, 1);
            shard.set_outgoing(1, core2_base + 1, 2, 1);
        }
        shard.set_outgoing(0, 48, 2, 1);
        shard.set_outgoing(1, 49, 2, 1);
        shard.set_outgoing(0, (SHARD_SIZE + 410) as u32, 2, 1);
        shard.set_outgoing(410, 0, -1, 1);
        shard.set_outgoing(410, 1, -1, 1);
    } else if core_idx == 2 {
        shard.set_outgoing(0, 48, 2, 1);
        shard.set_outgoing(1, 49, 2, 1);
        shard.set_outgoing(0, (SHARD_SIZE * 2 + 410) as u32, 2, 1);
        shard.set_outgoing(410, 0, -1, 1);
        shard.set_outgoing(410, 1, -1, 1);
    }

    while !START_SIMULATION.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }

    let t_start = read_tsc();
    let mut last_tick: u32 = u32::MAX;

    loop {
        let raw_ts = current_sim_ts();
        if raw_ts >= SIM_DURATION_TICKS {
            break;
        }

        let gvt = compute_gvt(snn_cores);
        if raw_ts > gvt.saturating_add(LOOKAHEAD_WINDOW) {
            core::hint::spin_loop();
            continue;
        }

        shard.poll_incoming_rings(snn_cores);

        if raw_ts != last_tick {
            last_tick = raw_ts;

            // Очищаем битовую маску спайков [u64; 8] на старте нового тика
            shard.bank.clear_spike_bitmap();

            unsafe {
                shard.bank.avx2_homeostasis_and_decay_sweep(raw_ts);
            }

            if raw_ts > 0 && (raw_ts % SYNAPTOGENESIS_PERIOD) == 0 {
                shard.try_synaptogenesis(raw_ts, snn_cores);
            }

            if raw_ts > 0 && (raw_ts % 50) == 0 {
                let _ = TELEMETRY_QUEUES[core_idx].push(TelemetryEvent {
                    sim_ts: raw_ts,
                    core_id: core_idx as u16,
                    kind: 4,
                    arg0: 0,
                    arg1: 0,
                    value: shard.bank.average_threshold(),
                });
            }

            if core_idx == 0 {
                let s_left = SENSOR_LEFT_DRIVE.load(Ordering::Acquire);
                let s_right = SENSOR_RIGHT_DRIVE.load(Ordering::Acquire);
                if s_left > 0 {
                    shard.inject_external(0, s_left, raw_ts, snn_cores);
                }
                if s_right > 0 {
                    shard.inject_external(1, s_right, raw_ts, snn_cores);
                }
            }
        }

        let reward = REWARD.load(Ordering::Acquire);
        shard.process_until(raw_ts, snn_cores, reward);

        CORE_LOCAL_TS[core_idx].0.store(raw_ts, Ordering::Release);
        core::hint::spin_loop();
    }

    let elapsed = read_tsc().saturating_sub(t_start);
    if core_idx == 0 {
        TOTAL_ELAPSED_TSC.store(elapsed, Ordering::Release);
    }
    CORE_LOCAL_TS[core_idx]
        .0
        .store(u32::MAX, Ordering::Release);
    FINISHED_SNN_CORES.fetch_add(1, Ordering::AcqRel);

    idle_loop();
}

// ===================================================================== //
// 4. ТОЧКИ ВХОДА SMP (AP И BSP)                                         //
// ===================================================================== //
unsafe extern "C" fn ap_entry(cpu: &Cpu) -> ! {
    unsafe {
        isolate_and_enable_simd();
    }

    let core_idx = cpu.id as usize;
    ONLINE_CORES.fetch_add(1, Ordering::AcqRel);

    while !START_SIMULATION.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }

    let total = TOTAL_CORES.load(Ordering::Acquire);
    let snn_cores = if total >= 2 { total - 1 } else { 1 };

    if total >= 2 && core_idx == total - 1 {
        run_environment_and_telemetry(core_idx, snn_cores);
    } else {
        run_isolated_snn_worker(core_idx, snn_cores);
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn _start() -> ! {
    unsafe {
        isolate_and_enable_simd();
    }

    let port = argon_core::SerialPort;
    port.init();

    assert!(BASE_REVISION.is_supported(), "Limine Base Revision mismatch");

    kprintln!("==================================================");
    kprintln!("🚀 ARGON EXOKERNEL (8x Scale: 1536 Neurons + Bitmask)");
    kprintln!("==================================================");

    let tsc_hz = calibrate_tsc_hz();
    TSC_HZ.store(tsc_hz, Ordering::Release);
    let tsc_per_tick = ((tsc_hz as u128 * TARGET_TICK_NS as u128) / 1_000_000_000u128) as u64;
    TSC_PER_TICK.store(tsc_per_tick.max(1), Ordering::Release);

    kprintln!(
        "[TSC] Частота: {} МГц | Шаг тика ({} нс): {} тактов TSC",
        tsc_hz / 1_000_000,
        TARGET_TICK_NS,
        tsc_per_tick
    );

    let mut bsp_idx: usize = 0;
    if let Some(mp_response) = MP_REQUEST.get_response() {
        bsp_idx = mp_response.bsp_lapic_id() as usize;
    }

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
            cpu.goto_address.write(ap_entry);
        }

        while ONLINE_CORES.load(Ordering::Acquire) < total_cpus {
            core::hint::spin_loop();
        }
    } else {
        TOTAL_CORES.store(1, Ordering::Release);
    }

    let snn_cores = if total_cpus >= 2 { total_cpus - 1 } else { 1 };
    kprintln!(
        "[BOOT] Изолированных SNN-ядер: {} ({} нейронов, AVX2 + CLI) | Ядро среды/IO: {}",
        snn_cores,
        snn_cores * SHARD_SIZE,
        if total_cpus >= 2 { total_cpus - 1 } else { 0 }
    );

    TSC_ZERO.store(read_tsc(), Ordering::Release);
    START_SIMULATION.store(true, Ordering::Release);

    run_isolated_snn_worker(bsp_idx, snn_cores);
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    kprintln!("
🔥 [KERNEL PANIC] {}", info);
    loop {
        unsafe {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}
