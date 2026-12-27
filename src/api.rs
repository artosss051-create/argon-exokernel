use core::sync::atomic::{AtomicI8, AtomicUsize, Ordering};

use crate::argon_core::{
    INTER_CORE_DELAY, MAX_CORES, SPIKE_MATRIX, SpikePacket, TELEMETRY_QUEUES, TelemetryEvent,
    WEIGHT_SYNC_MATRIX, WeightSyncPacket,
};

// ===================================================================== //
// 1. КОНСТАНТЫ НЕЙРОМОРФНОГО API (8x: 512 НЕЙРОНОВ/ЯДРО = 1536 ВСЕГО)    //
// ===================================================================== //
pub const SHARD_SIZE: usize = 512;
/// 80% возбуждающих (0..409), 20% тормозных интернейронов (410..511)
pub const EXCITATORY_COUNT: usize = 410;

pub const EVENT_HEAP_CAP: usize = 1024;
pub const MAX_FAN_OUT: usize = 16;
pub const MAX_FAN_IN: usize = 16;
pub const SYNAPTOGENESIS_PERIOD: u32 = 4;
pub const PRUNE_WINDOW_SIZE: usize = 32;

// Фиксированная точка Q8.8 (256 = 1.0)
pub const FP_SHIFT: u32 = 8;
pub const FP_ONE: i32 = 1 << FP_SHIFT; // 256

// Пороги R-STDP и структурного синаптогенеза
const ACC_LIMIT: i16 = 768;             // ±3.0
const THRESH_ACTIVE: i16 = 358;         // ±1.4 (созревание прото-синапса в рабочий)
const THRESH_PRUNE: i16 = 210;          // ±0.82 (строгая деактивация без подкрепления)
const THRESH_DEATH: i16 = 140;          // ±0.55 (отмирание и удаление слота синапса)

// Шаги фоновой деградации за один проход скользящего окна (каждые 64 тика)
const DECAY_ACTIVE_STEP: i16 = 45;      // активный прото-синапс затухает за ~3 круга (~192 тика)
const DECAY_INACTIVE_STEP: i16 = 80;    // неактивный синапс удаляется за 1 круг (64 тика)

// Параметры гомеостаза (Intrinsic Plasticity / Адаптивный порог)
const BASE_THRESHOLD: i16 = 3 * FP_ONE as i16; // 768 (3.0)
const MIN_THRESHOLD: i16 = 2 * FP_ONE as i16;  // 512 (2.0 — максимальная возбудимость)
const MAX_THRESHOLD: i16 = 6 * FP_ONE as i16;  // 1536 (6.0 — защита от перевозбуждения)
const HOMEOSTASIS_UP_STEP: i16 = 48;           // +0.1875 при каждом выстреле
const HOMEOSTASIS_DOWN_STEP: i16 = 16;         // -0.0625 релаксация порога при молчании

// Глобальные сенсомоторные каналы для Ядра среды (Core #3)
pub static SENSOR_LEFT_DRIVE: AtomicI8 = AtomicI8::new(0);
pub static SENSOR_RIGHT_DRIVE: AtomicI8 = AtomicI8::new(0);
pub static MOTOR_LEFT_SPIKES: AtomicUsize = AtomicUsize::new(0);
pub static MOTOR_RIGHT_SPIKES: AtomicUsize = AtomicUsize::new(0);
pub static REWARD: AtomicI8 = AtomicI8::new(0);

// Таблица экспоненциального затухания (235/256)^dt в Q8.8
const DECAY_LUT: [i32; 32] = [
    256, 235, 216, 198, 182, 167, 153, 141, 129, 118, 109, 100, 92, 84, 77, 71, 65, 60, 55, 50, 46,
    42, 39, 36, 33, 30, 28, 25, 23, 21, 20, 18,
];

const REFRACTORY_TICKS: u32 = 2;

// ===================================================================== //
// 2. ДЕТЕРМИНИРОВАННЫЙ ГЕНЕРАТОР ПСЕВДОСЛУЧАЙНЫХ ЧИСЕЛ (XORSHIFT64)       //
// ===================================================================== //
pub struct Xorshift64 {
    state: u64,
}

impl Xorshift64 {
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E3779B97F4A7C15 } else { seed },
        }
    }

    #[inline(always)]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        (x >> 32) as u32
    }
}

// ===================================================================== //
// 3. ЧИСТАЯ SoA-РАСКЛАДКА СИНАПТИЧЕСКИХ БАНКОВ (OUT & IN)               //
// ===================================================================== //
#[repr(C, align(64))]
pub struct OutSynapseSoA {
    pub target_global: [[u32; MAX_FAN_OUT]; SHARD_SIZE],
    pub weight: [[i8; MAX_FAN_OUT]; SHARD_SIZE],
    pub delay: [[u8; MAX_FAN_OUT]; SHARD_SIZE],
    pub active: [[u8; MAX_FAN_OUT]; SHARD_SIZE],
    pub acc: [[i16; MAX_FAN_OUT]; SHARD_SIZE],
}

impl OutSynapseSoA {
    pub const fn new() -> Self {
        Self {
            target_global: [[u32::MAX; MAX_FAN_OUT]; SHARD_SIZE],
            weight: [[0; MAX_FAN_OUT]; SHARD_SIZE],
            delay: [[1; MAX_FAN_OUT]; SHARD_SIZE],
            active: [[0; MAX_FAN_OUT]; SHARD_SIZE],
            acc: [[0; MAX_FAN_OUT]; SHARD_SIZE],
        }
    }

    #[inline(always)]
    pub fn clear_slot(&mut self, neuron: usize, slot: usize) {
        self.target_global[neuron][slot] = u32::MAX;
        self.weight[neuron][slot] = 0;
        self.delay[neuron][slot] = 1;
        self.active[neuron][slot] = 0;
        self.acc[neuron][slot] = 0;
    }
}

#[repr(C, align(64))]
pub struct InSynapseSoA {
    pub pre_global: [[u32; MAX_FAN_IN]; SHARD_SIZE],
    pub weight: [[i8; MAX_FAN_IN]; SHARD_SIZE],
    pub active: [[u8; MAX_FAN_IN]; SHARD_SIZE],
    pub acc: [[i16; MAX_FAN_IN]; SHARD_SIZE],
}

impl InSynapseSoA {
    pub const fn new() -> Self {
        Self {
            pre_global: [[u32::MAX; MAX_FAN_IN]; SHARD_SIZE],
            weight: [[0; MAX_FAN_IN]; SHARD_SIZE],
            active: [[0; MAX_FAN_IN]; SHARD_SIZE],
            acc: [[0; MAX_FAN_IN]; SHARD_SIZE],
        }
    }
}

// ===================================================================== //
// 4. СТАТИЧЕСКАЯ MIN-HEAP КУЧА СОБЫТИЙ БЕЗ АЛЛОКАТОРА                   //
// ===================================================================== //
pub struct StaticEventMinHeap<const CAP: usize> {
    len: usize,
    items: [SpikePacket; CAP],
}

impl<const CAP: usize> StaticEventMinHeap<CAP> {
    pub const fn new() -> Self {
        Self {
            len: 0,
            items: [crate::argon_core::ZERO_SPIKE; CAP],
        }
    }

    #[inline(always)]
    pub fn push(&mut self, pkt: SpikePacket) -> bool {
        if self.len >= CAP {
            return false;
        }
        let mut idx = self.len;
        self.items[idx] = pkt;
        self.len += 1;
        while idx > 0 {
            let parent = (idx - 1) >> 1;
            if self.items[idx].timestamp < self.items[parent].timestamp {
                self.items.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
        true
    }

    #[inline(always)]
    pub fn peek_ts(&self) -> Option<u32> {
        if self.len == 0 {
            None
        } else {
            Some(self.items[0].timestamp)
        }
    }

    #[inline(always)]
    pub fn pop(&mut self) -> Option<SpikePacket> {
        if self.len == 0 {
            return None;
        }
        let top = self.items[0];
        self.len -= 1;
        if self.len > 0 {
            self.items[0] = self.items[self.len];
            let mut idx = 0;
            loop {
                let left = (idx << 1) + 1;
                let right = left + 1;
                let mut smallest = idx;
                if left < self.len && self.items[left].timestamp < self.items[smallest].timestamp {
                    smallest = left;
                }
                if right < self.len && self.items[right].timestamp < self.items[smallest].timestamp
                {
                    smallest = right;
                }
                if smallest != idx {
                    self.items.swap(idx, smallest);
                    idx = smallest;
                } else {
                    break;
                }
            }
        }
        Some(top)
    }
}

// ===================================================================== //
// 5. AVX2 НЕЙРОННЫЙ БАНК (512 НЕЙРОНОВ + БИТОВАЯ МАСКА [u64; 8] В L1D)   //
// ===================================================================== //
#[repr(C, align(32))]
pub struct Avx2NeuronBank {
    pub potentials: [i16; SHARD_SIZE],
    pub thresholds: [i16; SHARD_SIZE],
    pub last_ts: [u32; SHARD_SIZE],
    pub last_spike_ts: [u32; SHARD_SIZE],
    pub is_inhibitory: [u8; SHARD_SIZE],
    pub spike_bitmap: [u64; SHARD_SIZE / 64],
}

impl Avx2NeuronBank {
    pub const fn new() -> Self {
        let mut inhib = [0u8; SHARD_SIZE];
        let mut i = EXCITATORY_COUNT;
        while i < SHARD_SIZE {
            inhib[i] = 1;
            i += 1;
        }
        Self {
            potentials: [0; SHARD_SIZE],
            thresholds: [BASE_THRESHOLD; SHARD_SIZE],
            last_ts: [0; SHARD_SIZE],
            last_spike_ts: [0; SHARD_SIZE],
            is_inhibitory: inhib,
            spike_bitmap: [0; SHARD_SIZE / 64],
        }
    }

    #[inline(always)]
    pub fn clear_spike_bitmap(&mut self) {
        self.spike_bitmap = [0; SHARD_SIZE / 64];
    }

    #[inline(always)]
    pub fn record_spike_bit(&mut self, local_idx: usize) {
        self.spike_bitmap[local_idx >> 6] |= 1u64 << (local_idx & 63);
    }

    /// Аппаратный 256-битный AVX2 свип по всем 512 нейронам (1024 байта на массив)
    pub unsafe fn avx2_homeostasis_and_decay_sweep(&mut self, current_ts: u32) {
        #[repr(C, align(32))]
        struct Align32([i16; 16]);

        static STEP_DOWN: Align32 = Align32([HOMEOSTASIS_DOWN_STEP; 16]);
        static MIN_THRESH: Align32 = Align32([MIN_THRESHOLD; 16]);
        static DECAY_FACTOR: Align32 = Align32([30080; 16]);

        let mut save_ymm = [0u8; 160];

        unsafe {
            core::arch::asm!(
                "vmovdqu [{save}], ymm0",
                "vmovdqu [{save} + 32], ymm1",
                "vmovdqu [{save} + 64], ymm2",
                "vmovdqu [{save} + 96], ymm3",
                "vmovdqu [{save} + 128], ymm4",

                "vmovdqa ymm2, [{step}]",
                "vmovdqa ymm3, [{min_t}]",
                "vmovdqa ymm4, [{decay}]",

                "xor {idx}, {idx}",
                "2:",
                "vmovdqa ymm0, [{thr} + {idx}]",
                "vpsubsw ymm0, ymm0, ymm2",
                "vpmaxsw ymm0, ymm0, ymm3",
                "vmovdqa [{thr} + {idx}], ymm0",

                "vmovdqa ymm1, [{pot} + {idx}]",
                "vpmulhrsw ymm1, ymm1, ymm4",
                "vmovdqa [{pot} + {idx}], ymm1",

                "add {idx}, 32",
                "cmp {idx}, 1024",
                "jne 2b",

                "vmovdqu ymm0, [{save}]",
                "vmovdqu [{save} + 32], ymm1",
                "vmovdqu [{save} + 64], ymm2",
                "vmovdqu [{save} + 96], ymm3",
                "vmovdqu [{save} + 128], ymm4",
                "vzeroupper",

                save = in(reg) save_ymm.as_mut_ptr(),
                thr = in(reg) self.thresholds.as_mut_ptr(),
                pot = in(reg) self.potentials.as_mut_ptr(),
                step = in(reg) STEP_DOWN.0.as_ptr(),
                min_t = in(reg) MIN_THRESH.0.as_ptr(),
                decay = in(reg) DECAY_FACTOR.0.as_ptr(),
                idx = out(reg) _,
                options(nostack, preserves_flags)
            );
        }

        for ts in &mut self.last_ts {
            if *ts < current_ts {
                *ts = current_ts;
            }
        }
    }

    #[inline(always)]
    pub fn receive_spike(&mut self, local_idx: usize, weight: i8, ts: u32) -> bool {
        let last_sp = self.last_spike_ts[local_idx];
        if last_sp != 0 && ts.saturating_sub(last_sp) < REFRACTORY_TICKS {
            return false;
        }

        let dt = ts.saturating_sub(self.last_ts[local_idx]) as usize;
        let mut pot = self.potentials[local_idx];
        if dt > 0 {
            if dt < DECAY_LUT.len() {
                let decay = DECAY_LUT[dt];
                pot = ((pot as i32 * decay) >> FP_SHIFT) as i16;
            } else {
                pot = 0;
            }
            self.last_ts[local_idx] = ts;
        }

        let delta = (weight as i32) << FP_SHIFT;
        pot = (pot as i32 + delta).clamp(i16::MIN as i32, i16::MAX as i32) as i16;

        let thresh = self.thresholds[local_idx];
        if pot >= thresh {
            self.potentials[local_idx] = 0;
            self.last_spike_ts[local_idx] = ts;
            self.thresholds[local_idx] = (thresh + HOMEOSTASIS_UP_STEP).min(MAX_THRESHOLD);
            self.record_spike_bit(local_idx);
            true
        } else {
            self.potentials[local_idx] = pot;
            false
        }
    }

    #[inline(always)]
    pub fn average_threshold(&self) -> i32 {
        let mut sum: i32 = 0;
        for &t in &self.thresholds {
            sum += t as i32;
        }
        sum / (SHARD_SIZE as i32)
    }
}

// ===================================================================== //
// 6. SHARD ЯДРА SNN (SoA-БАНКИ + СКОЛЬЗЯЩИЙ ПРУНИНГ ПО 32 НЕЙРОНАМ)     //
// ===================================================================== //
#[repr(C, align(64))]
pub struct NeuronShard {
    pub bank: Avx2NeuronBank,
    pub core_id: usize,
    pub base_neuron_id: u32,
    pub prune_cursor: usize,
    pub out_soa: OutSynapseSoA,
    pub in_soa: InSynapseSoA,
    pub event_heap: StaticEventMinHeap<EVENT_HEAP_CAP>,
    pub rng: Xorshift64,
    pub synapses_born: u32,
    pub synapses_died: u32,
}

impl NeuronShard {
    pub const fn new(core_id: usize) -> Self {
        Self {
            bank: Avx2NeuronBank::new(),
            core_id,
            base_neuron_id: (core_id * SHARD_SIZE) as u32,
            prune_cursor: 0,
            out_soa: OutSynapseSoA::new(),
            in_soa: InSynapseSoA::new(),
            event_heap: StaticEventMinHeap::new(),
            rng: Xorshift64::new(0x1337_CAFE_BABE_0001u64 ^ ((core_id as u64) << 32)),
            synapses_born: 0,
            synapses_died: 0,
        }
    }

    #[inline(always)]
    pub fn is_neuron_inhibitory(&self, local_idx: usize) -> bool {
        self.bank.is_inhibitory[local_idx] != 0
    }

    #[inline(always)]
    fn sign_for_neuron(&self, local_idx: usize) -> i8 {
        if self.is_neuron_inhibitory(local_idx) {
            -1
        } else {
            1
        }
    }

    #[inline(always)]
    pub fn set_outgoing(&mut self, src_local: usize, dst_global: u32, weight: i8, delay: u8) -> bool {
        let sign = self.sign_for_neuron(src_local);
        let mag = weight.unsigned_abs().max(1) as i8;
        let signed_w = sign * mag;

        for slot in 0..MAX_FAN_OUT {
            if self.out_soa.target_global[src_local][slot] == u32::MAX {
                self.out_soa.target_global[src_local][slot] = dst_global;
                self.out_soa.weight[src_local][slot] = signed_w;
                self.out_soa.delay[src_local][slot] = delay.max(1);
                self.out_soa.active[src_local][slot] = 1;
                // Врожденным рефлекторным связям задаем максимальный запас прочности ACC_LIMIT (768)
                self.out_soa.acc[src_local][slot] = (sign as i16) * ACC_LIMIT;
                return true;
            }
        }
        false
    }

    #[inline(always)]
    pub fn register_incoming(&mut self, dst_local: usize, pre_global: u32, weight: i8) -> bool {
        for slot in 0..MAX_FAN_IN {
            if self.in_soa.pre_global[dst_local][slot] == pre_global {
                self.in_soa.weight[dst_local][slot] = weight;
                self.in_soa.active[dst_local][slot] = 1;
                return true;
            }
        }
        for slot in 0..MAX_FAN_IN {
            if self.in_soa.pre_global[dst_local][slot] == u32::MAX {
                self.in_soa.pre_global[dst_local][slot] = pre_global;
                self.in_soa.weight[dst_local][slot] = weight;
                self.in_soa.active[dst_local][slot] = 1;
                self.in_soa.acc[dst_local][slot] = (weight as i16) * (FP_ONE as i16);
                return true;
            }
        }
        false
    }

    #[inline(always)]
    pub fn inject_external(&mut self, local_idx: usize, drive: i8, ts: u32, snn_cores: usize) {
        if local_idx < SHARD_SIZE && self.bank.receive_spike(local_idx, drive, ts) {
            let src_global = self.base_neuron_id + (local_idx as u32);
            self.emit_spike(local_idx, src_global, ts, snn_cores);
        }
    }

    #[inline(always)]
    pub fn emit_spike(&mut self, local_idx: usize, src_global: u32, ts: u32, snn_cores: usize) {
        crate::argon_core::TOTAL_SPIKES.fetch_add(1, Ordering::Relaxed);
        let _ = TELEMETRY_QUEUES[self.core_id].push(TelemetryEvent {
            sim_ts: ts,
            core_id: self.core_id as u16,
            kind: 1,
            arg0: src_global,
            arg1: 0,
            value: 1,
        });

        if self.core_id == 0 {
            if local_idx == 48 {
                MOTOR_LEFT_SPIKES.fetch_add(1, Ordering::AcqRel);
            } else if local_idx == 49 {
                MOTOR_RIGHT_SPIKES.fetch_add(1, Ordering::AcqRel);
            }
        }

        // Читаем только горячие массивы SoA без подгрузки холодного `acc` в кэш
        let targets = &self.out_soa.target_global[local_idx];
        let actives = &self.out_soa.active[local_idx];
        let weights = &self.out_soa.weight[local_idx];
        let delays = &self.out_soa.delay[local_idx];

        for slot in 0..MAX_FAN_OUT {
            let dst_global = targets[slot];
            if dst_global != u32::MAX && actives[slot] != 0 && weights[slot] != 0 {
                let dst_core = (dst_global as usize) / SHARD_SIZE;
                if dst_core == self.core_id {
                    let pkt = SpikePacket {
                        timestamp: ts + (delays[slot] as u32),
                        src_global,
                        dst_global,
                        weight: weights[slot],
                        _pad: [0; 3],
                    };
                    let _ = self.event_heap.push(pkt);
                } else if dst_core < snn_cores {
                    let delay = (delays[slot] as u32).max(INTER_CORE_DELAY);
                    let pkt = SpikePacket {
                        timestamp: ts + delay,
                        src_global,
                        dst_global,
                        weight: weights[slot],
                        _pad: [0; 3],
                    };
                    let _ = SPIKE_MATRIX[self.core_id][dst_core].push(pkt);
                }
            }
        }
    }

    #[inline(always)]
    pub fn poll_incoming_rings(&mut self, snn_cores: usize) {
        for src_core in 0..snn_cores {
            if src_core == self.core_id {
                continue;
            }
            while let Some(pkt) = SPIKE_MATRIX[src_core][self.core_id].pop() {
                let dst_local = (pkt.dst_global as usize) % SHARD_SIZE;
                self.register_incoming(dst_local, pkt.src_global, pkt.weight);
                let _ = self.event_heap.push(pkt);
            }
            while let Some(wsync) = WEIGHT_SYNC_MATRIX[src_core][self.core_id].pop() {
                let src_local = (wsync.src_global as usize) % SHARD_SIZE;
                for slot in 0..MAX_FAN_OUT {
                    if self.out_soa.target_global[src_local][slot] == wsync.dst_global {
                        if wsync.new_weight == 0 {
                            self.out_soa.clear_slot(src_local, slot);
                        } else {
                            self.out_soa.weight[src_local][slot] = wsync.new_weight;
                            self.out_soa.active[src_local][slot] = 1;
                            // Подкрепление от R-STDP восстанавливает аккумулятор связи
                            let sign = self.sign_for_neuron(src_local) as i16;
                            self.out_soa.acc[src_local][slot] =
                                (self.out_soa.acc[src_local][slot] + sign * 128)
                                    .clamp(-ACC_LIMIT, ACC_LIMIT);
                        }
                        break;
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub fn apply_rstdp(&mut self, post_local: usize, post_ts: u32, reward: i8, snn_cores: usize) {
        if reward == 0 {
            return;
        }
        let post_sign = self.sign_for_neuron(post_local);

        for slot in 0..MAX_FAN_IN {
            let pre_global = self.in_soa.pre_global[post_local][slot];
            if pre_global == u32::MAX {
                continue;
            }
            let pre_core = (pre_global as usize) / SHARD_SIZE;
            let pre_local = (pre_global as usize) % SHARD_SIZE;

            let pre_ts = if pre_core == self.core_id {
                self.bank.last_spike_ts[pre_local]
            } else {
                post_ts.saturating_sub(2)
            };

            if pre_ts != 0 && post_ts >= pre_ts && (post_ts - pre_ts) <= 8 {
                let pre_sign: i8 = if pre_local < EXCITATORY_COUNT { 1 } else { -1 };
                let elig: i16 = if pre_sign > 0 && post_sign > 0 { 1 } else { -1 };
                let delta_acc: i16 = elig * (reward as i16) * 64;

                let new_acc = (self.in_soa.acc[post_local][slot] + delta_acc)
                    .clamp(-ACC_LIMIT, ACC_LIMIT);
                self.in_soa.acc[post_local][slot] = new_acc;

                if new_acc.abs() >= THRESH_ACTIVE {
                    self.in_soa.active[post_local][slot] = 1;
                    let mag = ((new_acc.abs() >> 8) as i8).clamp(1, 3);
                    let new_w = pre_sign * mag;
                    if new_w != self.in_soa.weight[post_local][slot] {
                        self.in_soa.weight[post_local][slot] = new_w;
                        self.sync_weight_to_pre(pre_global, post_local, new_w, snn_cores);
                    }
                } else if new_acc.abs() < THRESH_PRUNE {
                    self.in_soa.active[post_local][slot] = 0;
                }
            }
        }
    }

    pub fn try_synaptogenesis(&mut self, ts: u32, snn_cores: usize) {
        // 1. УСКОРЕННЫЙ СКОЛЬЗЯЩИЙ ПРУНИНГ: сканируем окно из PRUNE_WINDOW_SIZE (32) нейронов подряд
        let window_start = self.prune_cursor;
        for offset in 0..PRUNE_WINDOW_SIZE {
            let n_idx = (window_start + offset) & (SHARD_SIZE - 1);
            let n_sign = self.sign_for_neuron(n_idx) as i16;

            for slot in 0..MAX_FAN_OUT {
                let dst_global = self.out_soa.target_global[n_idx][slot];
                if dst_global == u32::MAX {
                    continue;
                }

                if self.out_soa.active[n_idx][slot] == 0 {
                    let next_acc = (self.out_soa.acc[n_idx][slot] - n_sign * DECAY_INACTIVE_STEP)
                        .clamp(-ACC_LIMIT, ACC_LIMIT);
                    self.out_soa.acc[n_idx][slot] = next_acc;

                    if next_acc.abs() < THRESH_DEATH {
                        self.out_soa.clear_slot(n_idx, slot);
                        self.synapses_died += 1;
                        crate::argon_core::TOTAL_SYN_DIED.fetch_add(1, Ordering::Relaxed);
                        let _ = TELEMETRY_QUEUES[self.core_id].push(TelemetryEvent {
                            sim_ts: ts,
                            core_id: self.core_id as u16,
                            kind: 3,
                            arg0: self.base_neuron_id + (n_idx as u32),
                            arg1: dst_global,
                            value: -1,
                        });
                    }
                } else {
                    let next_acc = (self.out_soa.acc[n_idx][slot] - n_sign * DECAY_ACTIVE_STEP)
                        .clamp(-ACC_LIMIT, ACC_LIMIT);
                    self.out_soa.acc[n_idx][slot] = next_acc;

                    if next_acc.abs() < THRESH_PRUNE {
                        self.out_soa.active[n_idx][slot] = 0;
                    }
                }
            }
        }
        self.prune_cursor = (window_start + PRUNE_WINDOW_SIZE) & (SHARD_SIZE - 1);

        // 2. СИНАПТОГЕНЕЗ: рождение нового прото-синапса для случайного нейрона
        let src_local = (self.rng.next_u32() as usize) & (SHARD_SIZE - 1);
        let sign = self.sign_for_neuron(src_local);

        let mut free_idx = None;
        for slot in 0..MAX_FAN_OUT {
            if self.out_soa.target_global[src_local][slot] == u32::MAX {
                free_idx = Some(slot);
                break;
            }
        }

        if let Some(idx) = free_idx {
            let target_core = if snn_cores > 1 && (self.rng.next_u32() & 1) == 0 {
                (self.core_id + 1 + (self.rng.next_u32() as usize % (snn_cores - 1))) % snn_cores
            } else {
                self.core_id
            };
            let dst_local = (self.rng.next_u32() as usize) & (SHARD_SIZE - 1);
            if target_core == self.core_id && dst_local == src_local {
                return;
            }
            let dst_global = (target_core * SHARD_SIZE + dst_local) as u32;

            for slot in 0..MAX_FAN_OUT {
                if self.out_soa.target_global[src_local][slot] == dst_global {
                    return;
                }
            }

            let init_w = sign * 1;
            self.out_soa.target_global[src_local][idx] = dst_global;
            self.out_soa.weight[src_local][idx] = init_w;
            self.out_soa.delay[src_local][idx] = if target_core == self.core_id { 1 } else { 2 };
            self.out_soa.active[src_local][idx] = 1;
            self.out_soa.acc[src_local][idx] = (sign as i16) * (THRESH_ACTIVE - 40);

            self.synapses_born += 1;
            crate::argon_core::TOTAL_SYN_BORN.fetch_add(1, Ordering::Relaxed);

            let _ = TELEMETRY_QUEUES[self.core_id].push(TelemetryEvent {
                sim_ts: ts,
                core_id: self.core_id as u16,
                kind: 2,
                arg0: self.base_neuron_id + (src_local as u32),
                arg1: dst_global,
                value: init_w as i32,
            });
        }
    }

    #[inline(always)]
    fn sync_weight_to_pre(
        &mut self,
        pre_global: u32,
        post_local: usize,
        new_weight: i8,
        snn_cores: usize,
    ) {
        let pre_core = (pre_global as usize) / SHARD_SIZE;
        let dst_global = self.base_neuron_id + (post_local as u32);
        if pre_core == self.core_id {
            let pre_local = (pre_global as usize) % SHARD_SIZE;
            for slot in 0..MAX_FAN_OUT {
                if self.out_soa.target_global[pre_local][slot] == dst_global {
                    self.out_soa.weight[pre_local][slot] = new_weight;
                    self.out_soa.active[pre_local][slot] = 1;
                    let sign = self.sign_for_neuron(pre_local) as i16;
                    self.out_soa.acc[pre_local][slot] =
                        (self.out_soa.acc[pre_local][slot] + sign * 128)
                            .clamp(-ACC_LIMIT, ACC_LIMIT);
                    break;
                }
            }
        } else if pre_core < snn_cores {
            let pkt = WeightSyncPacket {
                src_global: pre_global,
                dst_global,
                new_weight,
                _pad: [0; 3],
            };
            let _ = WEIGHT_SYNC_MATRIX[self.core_id][pre_core].push(pkt);
        }
    }

    pub fn process_until(&mut self, safe_ts: u32, snn_cores: usize, reward: i8) {
        while let Some(next_ts) = self.event_heap.peek_ts() {
            if next_ts > safe_ts {
                break;
            }
            let pkt = self.event_heap.pop().unwrap();
            let local_idx = (pkt.dst_global as usize) % SHARD_SIZE;
            if self.bank.receive_spike(local_idx, pkt.weight, pkt.timestamp) {
                self.emit_spike(local_idx, pkt.dst_global, pkt.timestamp, snn_cores);
                self.apply_rstdp(local_idx, pkt.timestamp, reward, snn_cores);
            }
        }
    }
}

pub static mut SHARDS: [NeuronShard; MAX_CORES] = [
    NeuronShard::new(0),
    NeuronShard::new(1),
    NeuronShard::new(2),
    NeuronShard::new(3),
    NeuronShard::new(4),
    NeuronShard::new(5),
    NeuronShard::new(6),
    NeuronShard::new(7),
];
