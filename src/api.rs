use core::sync::atomic::{AtomicI8, AtomicUsize, Ordering};

use crate::argon_core::{
    INTER_CORE_DELAY, MAX_CORES, SPIKE_MATRIX, SpikePacket, TELEMETRY_QUEUES, TelemetryEvent,
    WEIGHT_SYNC_MATRIX, WeightSyncPacket,
};

// ===================================================================== //
// 1. КОНСТАНТЫ НЕЙРОМОРФНОГО API, ПЛАСТИЧНОСТИ И ГОМЕОСТАЗА             //
// ===================================================================== //
pub const SHARD_SIZE: usize = 64;
/// 80% возбуждающих (0..50), 20% тормозных интернейронов (51..63)
pub const EXCITATORY_COUNT: usize = 51;

pub const EVENT_HEAP_CAP: usize = 256;
pub const MAX_FAN_OUT: usize = 16;
pub const MAX_FAN_IN: usize = 16;
pub const SYNAPTOGENESIS_PERIOD: u32 = 8;

// Фиксированная точка Q8.8 (256 = 1.0)
pub const FP_SHIFT: u32 = 8;
pub const FP_ONE: i32 = 1 << FP_SHIFT; // 256

// Пороги R-STDP и структурного синаптогенеза
const ACC_LIMIT: i16 = 768;             // ±3.0
const THRESH_ACTIVE: i16 = 358;         // ±1.4 (созревание прото-синапса в рабочий)
const THRESH_PRUNE: i16 = 102;          // ±0.4 (деактивация)
const THRESH_DEATH: i16 = 25;           // ±0.1 (полная смерть и удаление слота синапса)

// Параметры гомеостаза (Intrinsic Plasticity / Адаптивный порог)
const BASE_THRESHOLD: i16 = 3 * FP_ONE as i16; // 768 (3.0)
const MIN_THRESHOLD: i16 = 2 * FP_ONE as i16;  // 512 (2.0 — максимальная возбудимость)
const MAX_THRESHOLD: i16 = 6 * FP_ONE as i16;  // 1536 (6.0 — защита от перевозбуждения)
const HOMEOSTASIS_UP_STEP: i16 = 48;           // +0.1875 при каждом выстреле
const HOMEOSTASIS_DOWN_STEP: i16 = 16;         // -0.0625 релаксация порога при молчании

// Глобальные сенсомоторные каналы связи между Средой и SNN
pub static REWARD: AtomicI8 = AtomicI8::new(0);
pub static SENSOR_LEFT_DRIVE: AtomicI8 = AtomicI8::new(0);
pub static SENSOR_RIGHT_DRIVE: AtomicI8 = AtomicI8::new(0);
pub static MOTOR_LEFT_SPIKES: AtomicUsize = AtomicUsize::new(0);
pub static MOTOR_RIGHT_SPIKES: AtomicUsize = AtomicUsize::new(0);

// ===================================================================== //
// 2. ДЕТЕРМИНИРОВАННЫЙ PRNG (XORSHIFT64)                                 //
// ===================================================================== //
pub struct Xorshift64 {
    state: u64,
}

impl Xorshift64 {
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }
}

// ===================================================================== //
// 3. СТАТИЧЕСКАЯ MIN-HEAP ОЧЕРЕДЬ СОБЫТИЙ (ТОЧНАЯ ХРОНОЛОГИЯ)            //
// ===================================================================== //
pub struct StaticEventMinHeap<const CAP: usize> {
    len: usize,
    heap: [SpikePacket; CAP],
}

impl<const CAP: usize> StaticEventMinHeap<CAP> {
    pub const fn new() -> Self {
        Self {
            len: 0,
            heap: [SpikePacket {
                timestamp: u32::MAX,
                source_id: 0,
                target_id: 0,
                weight: 0,
                _pad: [0; 3],
            }; CAP],
        }
    }

    #[inline(always)]
    fn is_earlier(a: &SpikePacket, b: &SpikePacket) -> bool {
        (a.timestamp, a.source_id, a.target_id) < (b.timestamp, b.source_id, b.target_id)
    }

    #[inline]
    pub fn push(&mut self, pkt: SpikePacket) -> bool {
        if self.len >= CAP {
            return false;
        }
        let mut idx = self.len;
        self.heap[idx] = pkt;
        self.len += 1;

        while idx > 0 {
            let parent = (idx - 1) >> 1;
            if Self::is_earlier(&self.heap[idx], &self.heap[parent]) {
                self.heap.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
        true
    }

    #[inline]
    pub fn pop_if_due(&mut self, current_ts: u32) -> Option<SpikePacket> {
        if self.len == 0 || self.heap[0].timestamp > current_ts {
            return None;
        }

        let top = self.heap[0];
        self.len -= 1;
        if self.len > 0 {
            self.heap[0] = self.heap[self.len];
            let mut idx = 0;
            loop {
                let left = (idx << 1) + 1;
                if left >= self.len {
                    break;
                }
                let right = left + 1;
                let mut smallest = left;
                if right < self.len && Self::is_earlier(&self.heap[right], &self.heap[left]) {
                    smallest = right;
                }
                if Self::is_earlier(&self.heap[smallest], &self.heap[idx]) {
                    self.heap.swap(idx, smallest);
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
// 4. AVX2 ВЕКТОРНЫЙ БАНК НЕЙРОНОВ + ГОМЕОСТАЗ                           //
// ===================================================================== //
const DECAY_LUT: [u16; 64] = {
    let mut table = [0u16; 64];
    let mut val: u32 = 256;
    let mut i = 0;
    while i < 64 {
        table[i] = val as u16;
        val = (val * 235) >> 8;
        i += 1;
    }
    table
};

#[repr(C, align(32))]
pub struct Avx2NeuronBank {
    pub potentials: [i16; SHARD_SIZE],
    pub thresholds: [i16; SHARD_SIZE],
    pub last_ts: [u32; SHARD_SIZE],
    pub last_spike_ts: [u32; SHARD_SIZE],
    pub is_inhibitory: [u8; SHARD_SIZE],
}

impl Avx2NeuronBank {
    pub const REFRACTORY_TICKS: u32 = 2;

    pub const fn new() -> Self {
        let mut is_inh = [0u8; SHARD_SIZE];
        let mut i = EXCITATORY_COUNT;
        while i < SHARD_SIZE {
            is_inh[i] = 1;
            i += 1;
        }
        Self {
            potentials: [0; SHARD_SIZE],
            thresholds: [BASE_THRESHOLD; SHARD_SIZE],
            last_ts: [0; SHARD_SIZE],
            last_spike_ts: [u32::MAX; SHARD_SIZE],
            is_inhibitory: is_inh,
        }
    }

    pub unsafe fn avx2_homeostasis_and_decay_sweep(&mut self, current_ts: u32) {
        #[repr(C, align(32))]
        struct Align32([i16; 16]);

        static STEP_DOWN: Align32 = Align32([HOMEOSTASIS_DOWN_STEP; 16]);
        static MIN_THRESH: Align32 = Align32([MIN_THRESHOLD; 16]);
        static DECAY_FACTOR: Align32 = Align32([30080; 16]);

        let mut save_ymm = [0u8; 192]; // 6 * 32 байта (ymm0..ymm5)

        unsafe {
            core::arch::asm!(
                // 1. Сохраняем ymm0..ymm5 один раз
                "vmovdqu [{save}], ymm0",
                "vmovdqu [{save} + 32], ymm1",
                "vmovdqu [{save} + 64], ymm2",
                "vmovdqu [{save} + 96], ymm3",
                "vmovdqu [{save} + 128], ymm4",
                "vmovdqu [{save} + 160], ymm5",

                // 2. Загружаем константы в регистры один раз
                "vmovdqa ymm3, [{step}]",
                "vmovdqa ymm4, [{min_t}]",
                "vmovdqa ymm5, [{decay}]",
                "vpxor ymm2, ymm2, ymm2",

                // 3. Обрабатываем все 128 байт (4 * 32 байта) за один проход
                ".irp off, 0, 32, 64, 96",
                    "vmovdqa ymm0, [{thr} + \\off]",
                    "vpsubsw ymm0, ymm0, ymm3",
                    "vpmaxsw ymm0, ymm0, ymm4",
                    "vmovdqa [{thr} + \\off], ymm0",

                    "vmovdqa ymm1, [{pot} + \\off]",
                    "vpcmpgtw ymm0, ymm1, ymm2",
                    "vpmulhrsw ymm1, ymm1, ymm5",
                    "vpand ymm1, ymm1, ymm0",
                    "vmovdqa [{pot} + \\off], ymm1",
                ".endr",

                // 4. Восстанавливаем регистры один раз
                "vmovdqu ymm0, [{save}]",
                "vmovdqu ymm1, [{save} + 32]",
                "vmovdqu ymm2, [{save} + 64]",
                "vmovdqu ymm3, [{save} + 96]",
                "vmovdqu ymm4, [{save} + 128]",
                "vmovdqu ymm5, [{save} + 160]",
                "vzeroupper",

                save = in(reg) save_ymm.as_mut_ptr(),
                thr = in(reg) self.thresholds.as_mut_ptr(),
                pot = in(reg) self.potentials.as_mut_ptr(),
                step = in(reg) STEP_DOWN.0.as_ptr(),
                min_t = in(reg) MIN_THRESH.0.as_ptr(),
                decay = in(reg) DECAY_FACTOR.0.as_ptr(),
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
    pub fn receive_spike(&mut self, local_idx: usize, ts: u32, weight: i8) -> bool {
        let last_spk = self.last_spike_ts[local_idx];
        if last_spk != u32::MAX && ts.saturating_sub(last_spk) < Self::REFRACTORY_TICKS {
            return false;
        }

        let dt = ts.saturating_sub(self.last_ts[local_idx]) as usize;
        let mut pot = self.potentials[local_idx];
        if dt > 0 {
            if dt >= DECAY_LUT.len() {
                pot = 0;
            } else {
                let decay = DECAY_LUT[dt] as i32;
                pot = ((pot as i32 * decay) >> FP_SHIFT) as i16;
            }
            self.last_ts[local_idx] = ts;
        }

        let thresh = self.thresholds[local_idx];
        let delta = (weight as i32) << FP_SHIFT;
        pot = (pot as i32 + delta).clamp(-(thresh as i32), thresh as i32) as i16;
        self.potentials[local_idx] = pot;

        if pot >= thresh {
            self.potentials[local_idx] = 0;
            self.last_spike_ts[local_idx] = ts;
            self.thresholds[local_idx] = (thresh + HOMEOSTASIS_UP_STEP).min(MAX_THRESHOLD);
            return true;
        }
        false
    }
}

// ===================================================================== //
// 5. СИНАПСЫ, СТРУКТУРНЫЙ СИНАПТОГЕНЕЗ И ШАРД НЕЙРОНОВ                   //
// ===================================================================== //
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OutSynapse {
    pub target_global: u32,
    pub weight: i8,
    pub delay: u8,
    pub _pad: [u8; 2],
}

impl OutSynapse {
    pub const EMPTY: Self = Self {
        target_global: u32::MAX,
        weight: 0,
        delay: 1,
        _pad: [0; 2],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InSynapse {
    pub source_global: u32,
    pub last_pre_ts: u32,
    pub acc: i16,
    pub weight: i8,
    pub _pad: u8,
}

impl InSynapse {
    pub const EMPTY: Self = Self {
        source_global: u32::MAX,
        last_pre_ts: u32::MAX,
        acc: 0,
        weight: 0,
        _pad: 0,
    };
}

#[repr(C, align(32))]
pub struct NeuronShard {
    pub bank: Avx2NeuronBank, // Смещение 0 (гарантированное выравнивание 32 байта)
    pub core_id: usize,
    pub base_neuron_id: u32,
    pub out_slots: [[OutSynapse; MAX_FAN_OUT]; SHARD_SIZE],
    pub in_slots: [[InSynapse; MAX_FAN_IN]; SHARD_SIZE],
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
            out_slots: [[OutSynapse::EMPTY; MAX_FAN_OUT]; SHARD_SIZE],
            in_slots: [[InSynapse::EMPTY; MAX_FAN_IN]; SHARD_SIZE],
            event_heap: StaticEventMinHeap::new(),
            rng: Xorshift64::new(0x1234_5678_9ABC_DEF0),
            synapses_born: 0,
            synapses_died: 0,
        }
    }

    pub fn init_identity(&mut self, core_id: usize) {
        self.core_id = core_id;
        self.base_neuron_id = (core_id * SHARD_SIZE) as u32;
        self.rng = Xorshift64::new(
            0x9E37_79B9_7F4A_7C15 ^ ((core_id as u64 + 1) * 0xBF58_476D_1CE4_E5B9),
        );
    }

    pub fn set_outgoing(&mut self, src_local: usize, target_global: u32, raw_weight: i8, delay: u8) {
        let is_inh = self.bank.is_inhibitory[src_local] != 0;
        let enforced_weight = if raw_weight == 0 {
            0
        } else if is_inh {
            -(raw_weight.abs())
        } else {
            raw_weight.abs()
        };

        let dst_core = (target_global as usize) / SHARD_SIZE;
        let min_delay = if dst_core == self.core_id {
            1
        } else {
            INTER_CORE_DELAY as u8
        };
        let safe_delay = delay.max(min_delay);

        let slots = &mut self.out_slots[src_local];
        let mut free_idx = None;
        for (i, slot) in slots.iter_mut().enumerate() {
            if slot.weight != 0 && slot.target_global == target_global {
                if enforced_weight == 0 {
                    *slot = OutSynapse::EMPTY;
                } else {
                    slot.weight = enforced_weight;
                    slot.delay = safe_delay;
                }
                return;
            }
            if slot.weight == 0 && free_idx.is_none() {
                free_idx = Some(i);
            }
        }

        if enforced_weight != 0 {
            if let Some(idx) = free_idx {
                slots[idx] = OutSynapse {
                    target_global,
                    weight: enforced_weight,
                    delay: safe_delay,
                    _pad: [0; 2],
                };
            }
        }
    }

    pub fn register_incoming(&mut self, post_local: usize, source_global: u32, weight: i8) {
        let slots = &mut self.in_slots[post_local];
        for s in slots.iter_mut() {
            if s.source_global == source_global || s.source_global == u32::MAX {
                *s = InSynapse {
                    source_global,
                    last_pre_ts: u32::MAX,
                    acc: (weight as i16) * 360,
                    weight,
                    _pad: 0,
                };
                return;
            }
        }
    }

    pub fn run_structural_synaptogenesis(
        &mut self,
        now_ts: u32,
        active_snn_cores: usize,
        reward: i8,
    ) {
        let post_local = (self.rng.next_u64() as usize) % SHARD_SIZE;

        let free_slot = match self.in_slots[post_local]
            .iter()
            .position(|s| s.source_global == u32::MAX)
        {
            Some(idx) => idx,
            None => return,
        };

        let src_core = (self.rng.next_u64() as usize) % active_snn_cores;
        let src_local = (self.rng.next_u64() as usize) % SHARD_SIZE;
        let source_global = (src_core * SHARD_SIZE + src_local) as u32;
        let post_global = self.base_neuron_id + post_local as u32;

        if source_global == post_global {
            return;
        }

        if self.in_slots[post_local]
            .iter()
            .any(|s| s.source_global == source_global)
        {
            return;
        }

        let is_src_inh = src_local >= EXCITATORY_COUNT;
        let init_weight: i8 = if is_src_inh { -1 } else { 1 };
        let init_acc: i16 = if is_src_inh {
            -THRESH_ACTIVE
        } else {
            THRESH_ACTIVE
        };
        let delay: u8 = if src_core == self.core_id {
            1 + ((self.rng.next_u64() & 1) as u8)
        } else {
            INTER_CORE_DELAY as u8
        };

        self.in_slots[post_local][free_slot] = InSynapse {
            source_global,
            last_pre_ts: u32::MAX,
            acc: init_acc + (reward as i16) * 32,
            weight: init_weight,
            _pad: 0,
        };
        self.synapses_born += 1;

        if src_core == self.core_id {
            self.set_outgoing(src_local, post_global, init_weight, delay);
        } else {
            let _ = WEIGHT_SYNC_MATRIX[self.core_id][src_core].push(WeightSyncPacket {
                src_global: source_global,
                target_global: post_global,
                new_weight: init_weight,
                delay,
                _pad: [0; 6],
            });
        }

        let _ = TELEMETRY_QUEUES[self.core_id].push(TelemetryEvent {
            sim_ts: now_ts,
            core_id: self.core_id as u8,
            kind: 2, // SynBorn
            neuron_id: post_global as u16,
            value: source_global as i32,
            _pad: [0; 4],
        });
    }

    #[inline]
    fn on_presynaptic_arrival(
        &mut self,
        post_local: usize,
        source_global: u32,
        ts: u32,
        weight: i8,
        reward: i8,
    ) {
        let post_last_spike = self.bank.last_spike_ts[post_local];
        let post_global = self.base_neuron_id + post_local as u32;

        for idx in 0..MAX_FAN_IN {
            if self.in_slots[post_local][idx].source_global == source_global {
                self.in_slots[post_local][idx].last_pre_ts = ts;

                if post_last_spike != u32::MAX && ts > post_last_spike {
                    let dt = (ts - post_last_spike) as usize;
                    if dt <= 8 && reward != 0 {
                        let ltd_mag = (DECAY_LUT[dt * 2] as i16) >> 1;
                        let delta = if reward > 0 { -ltd_mag } else { ltd_mag };
                        self.apply_plasticity_and_pruning(post_local, idx, post_global, ts, delta);
                    }
                }
                return;
            }
        }

        self.register_incoming(post_local, source_global, weight);
        if let Some(syn) = self.in_slots[post_local]
            .iter_mut()
            .find(|s| s.source_global == source_global)
        {
            syn.last_pre_ts = ts;
        }
    }

    #[inline]
    fn on_postsynaptic_fire(&mut self, post_local: usize, t_post: u32, reward: i8) {
        if reward == 0 {
            return;
        }
        let post_global = self.base_neuron_id + post_local as u32;
        for idx in 0..MAX_FAN_IN {
            let src = self.in_slots[post_local][idx].source_global;
            let t_pre = self.in_slots[post_local][idx].last_pre_ts;
            if src == u32::MAX || t_pre == u32::MAX {
                continue;
            }
            if t_post >= t_pre {
                let dt = (t_post - t_pre) as usize;
                if dt <= 8 {
                    let ltp_mag = DECAY_LUT[dt * 2] as i16;
                    let delta = if reward > 0 { ltp_mag } else { -ltp_mag };
                    self.apply_plasticity_and_pruning(post_local, idx, post_global, t_post, delta);
                }
            }
        }
    }

    #[inline]
    fn apply_plasticity_and_pruning(
        &mut self,
        post_local: usize,
        slot_idx: usize,
        post_global: u32,
        now_ts: u32,
        delta: i16,
    ) {
        let syn = &mut self.in_slots[post_local][slot_idx];
        let is_inh =
            syn.weight < 0 || (syn.source_global as usize % SHARD_SIZE) >= EXCITATORY_COUNT;
        syn.acc = (syn.acc + delta).clamp(-ACC_LIMIT, ACC_LIMIT);

        let old_w = syn.weight;
        let src_global = syn.source_global;

        if syn.acc.abs() < THRESH_DEATH {
            *syn = InSynapse::EMPTY;
            self.synapses_died += 1;

            let pre_core = (src_global as usize) / SHARD_SIZE;
            if pre_core == self.core_id {
                let src_local = (src_global - self.base_neuron_id) as usize;
                if src_local < SHARD_SIZE {
                    self.set_outgoing(src_local, post_global, 0, 1);
                }
            } else if pre_core < MAX_CORES {
                let _ = WEIGHT_SYNC_MATRIX[self.core_id][pre_core].push(WeightSyncPacket {
                    src_global,
                    target_global: post_global,
                    new_weight: 0,
                    delay: 1,
                    _pad: [0; 6],
                });
            }

            let _ = TELEMETRY_QUEUES[self.core_id].push(TelemetryEvent {
                sim_ts: now_ts,
                core_id: self.core_id as u8,
                kind: 3, // SynDied
                neuron_id: post_global as u16,
                value: src_global as i32,
                _pad: [0; 4],
            });
            return;
        }

        let new_w = if syn.acc.abs() < THRESH_PRUNE {
            0
        } else if syn.acc.abs() >= THRESH_ACTIVE {
            if is_inh { -2 } else { 2 }
        } else {
            old_w
        };

        syn.weight = new_w;
        if new_w != old_w {
            let pre_core = (src_global as usize) / SHARD_SIZE;
            if pre_core == self.core_id {
                let src_local = (src_global - self.base_neuron_id) as usize;
                if src_local < SHARD_SIZE {
                    self.set_outgoing(src_local, post_global, new_w, 1);
                }
            } else if pre_core < MAX_CORES {
                let _ = WEIGHT_SYNC_MATRIX[self.core_id][pre_core].push(WeightSyncPacket {
                    src_global,
                    target_global: post_global,
                    new_weight: new_w,
                    delay: INTER_CORE_DELAY as u8,
                    _pad: [0; 6],
                });
            }
        }
    }

    pub fn inject_and_propagate(
        &mut self,
        target_local: usize,
        source_global: u32,
        ts: u32,
        weight: i8,
        active_snn_cores: usize,
        reward: i8,
    ) {
        if source_global != u32::MAX {
            self.on_presynaptic_arrival(target_local, source_global, ts, weight, reward);
        }

        if self.bank.receive_spike(target_local, ts, weight) {
            let global_src = self.base_neuron_id + target_local as u32;
            self.on_postsynaptic_fire(target_local, ts, reward);

            if self.core_id == 0 {
                if target_local == 48 {
                    MOTOR_LEFT_SPIKES.fetch_add(1, Ordering::Relaxed);
                } else if target_local == 49 {
                    MOTOR_RIGHT_SPIKES.fetch_add(1, Ordering::Relaxed);
                }
            }

            let _ = TELEMETRY_QUEUES[self.core_id].push(TelemetryEvent {
                sim_ts: ts,
                core_id: self.core_id as u8,
                kind: 1, // Spike
                neuron_id: global_src as u16,
                value: self.bank.thresholds[target_local] as i32,
                _pad: [0; 4],
            });

            for syn in &self.out_slots[target_local] {
                if syn.weight == 0 {
                    continue;
                }
                let dst_core = (syn.target_global as usize) / SHARD_SIZE;
                if dst_core >= active_snn_cores {
                    continue;
                }

                let pkt = SpikePacket {
                    timestamp: ts + (syn.delay as u32),
                    source_id: global_src,
                    target_id: syn.target_global,
                    weight: syn.weight,
                    _pad: [0; 3],
                };

                if dst_core == self.core_id {
                    let _ = self.event_heap.push(pkt);
                } else {
                    let _ = SPIKE_MATRIX[self.core_id][dst_core].push(pkt);
                }
            }
        }
    }

    pub fn drain_weight_updates(&mut self, active_snn_cores: usize) {
        for post_core in 0..active_snn_cores {
            while let Some(upd) = WEIGHT_SYNC_MATRIX[post_core][self.core_id].pop() {
                let src_local = (upd.src_global - self.base_neuron_id) as usize;
                if src_local < SHARD_SIZE {
                    self.set_outgoing(src_local, upd.target_global, upd.new_weight, upd.delay);
                }
            }
        }
    }

    pub fn process_until(&mut self, now_ts: u32, active_snn_cores: usize, reward: i8) {
        for src_core in 0..active_snn_cores {
            if src_core == self.core_id {
                continue;
            }
            while let Some(pkt) = SPIKE_MATRIX[src_core][self.core_id].pop() {
                let _ = self.event_heap.push(pkt);
            }
        }

        while let Some(pkt) = self.event_heap.pop_if_due(now_ts) {
            let local_idx = (pkt.target_id - self.base_neuron_id) as usize;
            if local_idx < SHARD_SIZE {
                self.inject_and_propagate(
                    local_idx,
                    pkt.source_id,
                    pkt.timestamp,
                    pkt.weight,
                    active_snn_cores,
                    reward,
                );
            }
        }
    }
}

pub static mut SHARDS: [NeuronShard; MAX_CORES] = [const { NeuronShard::new(0) }; MAX_CORES];
