use core::arch::asm;
use core::cell::UnsafeCell;
use core::fmt::{self, Write};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};

// ===================================================================== //
// 1. ГЛОБАЛЬНЫЕ КОНСТАНТЫ ЯДРА И БАЗОВЫЕ СТРУКТУРЫ ДАННЫХ               //
// ===================================================================== //
pub const MAX_CORES: usize = 8;
pub const SPIKE_RING_CAP: usize = 1024;
pub const WEIGHT_RING_CAP: usize = 256;
pub const TELEMETRY_RING_CAP: usize = 512;

/// Настройки виртуального времени (500 тактов по 0.5 мс = 0.25 сек в QEMU)
pub const TARGET_TICK_NS: u64 = 500_000;
pub const SIM_DURATION_TICKS: u32 = 500;
pub const LOOKAHEAD_WINDOW: u32 = 4;
pub const INTER_CORE_DELAY: u32 = 1;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SpikePacket {
    pub timestamp: u32,
    pub src_global: u32,
    pub dst_global: u32,
    pub weight: i8,
    pub _pad: [u8; 3],
}

pub const ZERO_SPIKE: SpikePacket = SpikePacket {
    timestamp: 0,
    src_global: 0,
    dst_global: 0,
    weight: 0,
    _pad: [0; 3],
};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct WeightSyncPacket {
    pub src_global: u32,
    pub dst_global: u32,
    pub new_weight: i8,
    pub _pad: [u8; 3],
}

pub const ZERO_WEIGHT_SYNC: WeightSyncPacket = WeightSyncPacket {
    src_global: 0,
    dst_global: 0,
    new_weight: 0,
    _pad: [0; 3],
};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct TelemetryEvent {
    pub sim_ts: u32,
    pub core_id: u16,
    /// 1 = спайк, 2 = рождение синапса [SYN+], 3 = гибель синапса [SYN-], 4 = гомеостаз [HOMEO]
    pub kind: u16,
    pub arg0: u32,
    pub arg1: u32,
    pub value: i32,
}

pub const ZERO_TELEMETRY: TelemetryEvent = TelemetryEvent {
    sim_ts: 0,
    core_id: 0,
    kind: 0,
    arg0: 0,
    arg1: 0,
    value: 0,
};

// ===================================================================== //
// 2. LOCK-FREE SERIAL PORT (COM1 0x3F8) ДЛЯ ЯДРА ВВОДА/ВЫВОДА           //
// ===================================================================== //
pub struct SerialPort;

impl SerialPort {
    pub fn init(&self) {
        unsafe {
            outb(0x3F8 + 1, 0x00);
            outb(0x3F8 + 3, 0x80);
            outb(0x3F8 + 0, 0x03);
            outb(0x3F8 + 1, 0x00);
            outb(0x3F8 + 3, 0x03);
            outb(0x3F8 + 2, 0xC7);
            outb(0x3F8 + 4, 0x0B);
        }
    }

    #[inline(always)]
    pub fn write_byte(&self, byte: u8) {
        unsafe {
            while (inb(0x3F8 + 5) & 0x20) == 0 {
                core::hint::spin_loop();
            }
            outb(0x3F8, byte);
        }
    }
}

impl Write for SerialPort {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for b in s.bytes() {
            if b == b'\n' {
                self.write_byte(b'\r');
            }
            self.write_byte(b);
        }
        Ok(())
    }
}

pub fn _print(args: fmt::Arguments) {
    let mut port = SerialPort;
    let _ = port.write_fmt(args);
}

#[macro_export]
macro_rules! kprint {
    ($($arg:tt)*) => ($crate::argon_core::_print(format_args!($($arg)*)));
}

#[macro_export]
macro_rules! kprintln {
    () => ($crate::kprint!("\n"));
    ($($arg:tt)*) => ($crate::kprint!("{}\n", format_args!($($arg)*)));
}

#[inline(always)]
pub unsafe fn outb(port: u16, val: u8) {
    unsafe {
        asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
    }
}

#[inline(always)]
pub unsafe fn inb(port: u16) -> u8 {
    let ret: u8;
    unsafe {
        asm!("in al, dx", out("al") ret, in("dx") port, options(nomem, nostack, preserves_flags));
    }
    ret
}

// ===================================================================== //
// 3. АППАРАТНЫЙ ТАЙМЕР TSC + PIT КАЛИБРОВКА                             //
// ===================================================================== //
pub static TSC_HZ: AtomicU64 = AtomicU64::new(2_000_000_000);
pub static TSC_PER_TICK: AtomicU64 = AtomicU64::new(10_000);
pub static TSC_ZERO: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
pub fn read_tsc() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!("rdtsc", out("eax") lo, out("edx") hi, options(nomem, nostack, preserves_flags));
    }
    ((hi as u64) << 32) | (lo as u64)
}

pub fn calibrate_tsc_hz() -> u64 {
    unsafe {
        let gate = inb(0x61);
        outb(0x61, (gate & 0xFD) | 0x01);
        outb(0x43, 0xB0);
        let ticks_10ms: u16 = 11932;
        outb(0x42, (ticks_10ms & 0xFF) as u8);
        outb(0x42, (ticks_10ms >> 8) as u8);

        let tsc_start = read_tsc();
        while (inb(0x61) & 0x20) == 0 {
            core::hint::spin_loop();
        }
        let tsc_end = read_tsc();
        outb(0x61, gate);

        let delta = tsc_end.saturating_sub(tsc_start);
        if delta > 100_000 {
            delta * 100
        } else {
            2_500_000_000
        }
    }
}

#[inline(always)]
pub fn current_sim_ts() -> u32 {
    let zero = TSC_ZERO.load(Ordering::Acquire);
    let step = TSC_PER_TICK.load(Ordering::Acquire).max(1);
    let now = read_tsc();
    (now.saturating_sub(zero) / step) as u32
}

// ===================================================================== //
// 4. АППАРАТНАЯ ИЗОЛЯЦИЯ ЯДРА И ВКЛЮЧЕНИЕ AVX2 (CR0/CR4/XCR0 + CLI)     //
// ===================================================================== //
pub unsafe fn isolate_and_enable_simd() {
    unsafe {
        asm!("cli", options(nomem, nostack));

        let mut cr0: u64;
        asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack));
        cr0 &= !(1 << 2);
        cr0 |= 1 << 1;
        asm!("mov cr0, {}", in(reg) cr0, options(nomem, nostack));

        let mut cr4: u64;
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack));
        cr4 |= (1 << 9) | (1 << 18);
        asm!("mov cr4, {}", in(reg) cr4, options(nomem, nostack));

        asm!(
            "xor ecx, ecx",
            "xgetbv",
            "or eax, 0b111",
            "xsetbv",
            out("eax") _,
            out("edx") _,
            out("ecx") _,
            options(nomem, nostack)
        );
    }
}

pub fn idle_loop() -> ! {
    loop {
        unsafe {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}

// ===================================================================== //
// 5. LOCK-FREE SPSC RING BUFFER И GVT (SAFE TIME WINDOW)                //
// ===================================================================== //
#[repr(align(64))]
pub struct CacheAlignedIndex(pub AtomicUsize);

#[repr(align(64))]
pub struct CacheAlignedU32(pub AtomicU32);

pub struct SpscRing<T: Copy, const N: usize> {
    head: CacheAlignedIndex,
    tail: CacheAlignedIndex,
    buf: [UnsafeCell<T>; N],
}

unsafe impl<T: Copy + Send, const N: usize> Sync for SpscRing<T, N> {}

impl<T: Copy, const N: usize> SpscRing<T, N> {
    pub const fn new(_zero: T) -> Self {
        Self {
            head: CacheAlignedIndex(AtomicUsize::new(0)),
            tail: CacheAlignedIndex(AtomicUsize::new(0)),
            buf: unsafe { core::mem::zeroed() },
        }
    }

    #[inline(always)]
    pub fn push(&self, item: T) -> bool {
        let head = self.head.0.load(Ordering::Relaxed);
        let next_head = (head + 1) & (N - 1);
        if next_head == self.tail.0.load(Ordering::Acquire) {
            return false;
        }
        unsafe {
            *self.buf[head].get() = item;
        }
        self.head.0.store(next_head, Ordering::Release);
        true
    }

    #[inline(always)]
    pub fn pop(&self) -> Option<T> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        if tail == self.head.0.load(Ordering::Acquire) {
            return None;
        }
        let item = unsafe { *self.buf[tail].get() };
        let next_tail = (tail + 1) & (N - 1);
        self.tail.0.store(next_tail, Ordering::Release);
        Some(item)
    }
}

pub static ONLINE_CORES: AtomicUsize = AtomicUsize::new(1);
pub static TOTAL_CORES: AtomicUsize = AtomicUsize::new(1);
pub static START_SIMULATION: AtomicBool = AtomicBool::new(false);
pub static FINISHED_SNN_CORES: AtomicUsize = AtomicUsize::new(0);

pub static TOTAL_SPIKES: AtomicU64 = AtomicU64::new(0);
pub static TOTAL_SYN_BORN: AtomicU64 = AtomicU64::new(0);
pub static TOTAL_SYN_DIED: AtomicU64 = AtomicU64::new(0);
pub static TOTAL_ELAPSED_TSC: AtomicU64 = AtomicU64::new(0);

pub static CORE_LOCAL_TS: [CacheAlignedU32; MAX_CORES] =
    [const { CacheAlignedU32(AtomicU32::new(0)) }; MAX_CORES];

#[inline(always)]
pub fn compute_gvt(snn_cores: usize) -> u32 {
    let mut min_ts = u32::MAX;
    for i in 0..snn_cores {
        let ts = CORE_LOCAL_TS[i].0.load(Ordering::Acquire);
        if ts < min_ts {
            min_ts = ts;
        }
    }
    min_ts
}

// ===================================================================== //
// 6. МЕЖЪЯДЕРНЫЕ МАТРИЦЫ КАНАЛОВ SPSC                                   //
// ===================================================================== //
pub static SPIKE_MATRIX: [[SpscRing<SpikePacket, SPIKE_RING_CAP>; MAX_CORES]; MAX_CORES] =
    [const { [const { SpscRing::new(ZERO_SPIKE) }; MAX_CORES] }; MAX_CORES];

pub static WEIGHT_SYNC_MATRIX: [[SpscRing<WeightSyncPacket, WEIGHT_RING_CAP>; MAX_CORES];
    MAX_CORES] = [const { [const { SpscRing::new(ZERO_WEIGHT_SYNC) }; MAX_CORES] }; MAX_CORES];

pub static TELEMETRY_QUEUES: [SpscRing<TelemetryEvent, TELEMETRY_RING_CAP>; MAX_CORES] =
    [const { SpscRing::new(ZERO_TELEMETRY) }; MAX_CORES];
