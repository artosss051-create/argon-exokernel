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
                "vmovdqu ymm1, [{save} + 32]",
                "vmovdqu ymm2, [{save} + 64]",
                "vmovdqu ymm3, [{save} + 96]",
                "vmovdqu ymm4, [{save} + 128]",
                "vzeroupper",

                save = in(reg) save_ymm.as_mut_ptr(),
                thr = in(reg) self.thresholds.as_mut_ptr(),
                pot = in(reg) self.potentials.as_mut_ptr(),
                step = in(reg) STEP_DOWN.0.as_ptr(),
                min_t = in(reg) MIN_THRESH.0.as_ptr(),
                decay = in(reg) DECAY_FACTOR.0.as_ptr(),
                idx = out(reg) _,
                options(nostack),
            );
        }

        for ts in self.last_ts.iter_mut() {
            *ts = current_ts;
        }
    }
}
