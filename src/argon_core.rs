use core::arch::asm;
use core::fmt::{self, Write};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

// ===================================================================== //
// 1. КОНСТАНТЫ ЯДРА И ВИРТУАЛЬНОГО ВРЕМЕНИ (500 ТАКТОВ)                  //
// ===================================================================== //
pub const MAX_CORES: usize = 8;
pub const TARGET_TICK_NS: u64 = 500_000;     // 0.5 мс на виртуальный тик
pub const SIM_DURATION_TICKS: u32 = 500;     // Длинный прогон обучения: 500 тактов
pub const LOOKAHEAD_WINDOW: u32 = 4;
pub const INTER_CORE_DELAY: u32 = 1;

pub const SPIKE_RING_CAP: usize = 1024;
pub const WEIGHT_RING_CAP: usize = 256;
pub const TELEMETRY_RING_CAP: usize = 1024;

// ===================================================================== //
// 2. ДРАЙВЕР ПОСЛЕДОВАТЕЛЬНОГО ПОРТА COM1 (0x3F8) И МАКРОС ВЫВОДА       //
// ===================================================================== //
pub struct SerialPort {
    base: u16,
}

impl SerialPort {
    pub const fn new(base: u16) -> Self {
        Self { base }
    }

    #[inline(always)]
    unsafe fn outb(port: u16, val: u8) {
        unsafe {
            asm!("out dx, al", in("dx") port, in("al") val, options(nomem, nostack, preserves_flags));
        }
    }

    #[inline(always)]
    unsafe fn inb(port: u16) -> u8 {
        let mut val: u8;
        unsafe {
            asm!("in al, dx", in("dx") port, out("al") val, options(nomem, nostack, preserves_flags));
        }
        val
    }

    pub fn init(&self) {
        unsafe {
            Self::outb(self.base + 1, 0x00);
            Self::outb(self.base + 3, 0x80);
            Self::outb(self.base + 0, 0x03);
            Self::outb(self.base + 1, 0x00);
            Self::outb(self.base + 3, 0x03);
            Self::outb(self.base + 2, 0xC7);
            Self::outb(self.base + 4, 0x0B);
        }
    }

    #[inline]
    pub fn write_byte(&self, b: u8) {
        unsafe {
            while (Self::inb(self.base + 5) & 0x20) == 0 {
                core::hint::spin_loop();
            }
            Self::outb(self.base, b);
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

#[macro_export]
macro_rules! kprint {
    ($($arg:tt)*) => {{
        use core::fmt::Write;
        let mut serial = $crate::argon_core::SerialPort::new(0x3F8);
        let _ = write!(serial, $($arg)*);
    }};
}

#[macro_export]
macro_rules! kprintln {
    () => ($crate::kprint!("\n"));
    ($($arg:tt)*) => ($crate::kprint!("{}\n", format_args!($($arg)*)));
}

// ===================================================================== //
// 3. АППАРАТНАЯ ИЗОЛЯЦИЯ CPU, ВКЛЮЧЕНИЕ AVX2 И КАЛИБРОВКА TSC           //
// ===================================================================== //
#[inline(always)]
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

        let mut xcr0_lo: u32;
        let xcr0_hi: u32;
        asm!("xor ecx, ecx; xgetbv", out("eax") xcr0_lo, out("edx") xcr0_hi, out("ecx") _, options(nomem, nostack));
        xcr0_lo |= 0b111;
        asm!("xor ecx, ecx; xsetbv", in("eax") xcr0_lo, in("edx") xcr0_hi, out("ecx") _, options(nomem, nostack));
    }
}

#[inline(always)]
pub fn read_tsc() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!("lfence; rdtsc", out("eax") lo, out("edx") hi, options(nomem, nostack));
    }
    ((hi as u64) << 32) | (lo as u64)
}

pub fn calibrate_tsc_hz() -> u64 {
    unsafe {
        let mut gate: u8;
        asm!("in al, 0x61", out("al") gate, options(nomem, nostack));
        gate = (gate & 0xFD) | 0x01;
        asm!("out 0x61, al", in("al") gate, options(nomem, nostack));

        asm!("mov al, 0xB0; out 0x43, al", out("al") _, options(nomem, nostack));
        let count: u16 = 11932; // ~10 мс при частоте PIT 1.193182 МГц
        asm!("out 0x42, al", in("al") (count & 0xFF) as u8, options(nomem, nostack));
        asm!("out 0x42, al", in("al") (count >> 8) as u8, options(nomem, nostack));

        let start = read_tsc();
        loop {
            let status: u8;
            asm!("in al, 0x61", out("al") status, options(nomem, nostack));
            if (status & 0x20) != 0 {
                break;
            }
            core::hint::spin_loop();
        }
        let end = read_tsc();
        end.saturating_sub(start) * 100
    }
}

#[inline(always)]
pub fn current_sim_ts(tsc_zero: u64, tsc_per_tick: u64) -> u32 {
    let elapsed = read_tsc().saturating_sub(tsc_zero);
    (elapsed / tsc_per_tick) as u32
}

pub fn idle_loop() -> ! {
    loop {
        unsafe {
            asm!("hlt", options(nomem, nostack));
        }
    }
}

// ===================================================================== //
// 4. ГЛОБАЛЬНАЯ СИНХРОНИЗАЦИЯ ВРЕМЕНИ (GVT) И LOCK-FREE SPSC ОЧЕРЕДИ    //
// ===================================================================== //
#[repr(align(64))]
pub struct CachePaddedU32(pub AtomicU32);

pub static START_SIMULATION: AtomicBool = AtomicBool::new(false);
pub static TSC_ZERO: AtomicU64 = AtomicU64::new(0);
pub static TSC_PER_SIM_TICK: AtomicU64 = AtomicU64::new(10_000);
pub static CORE_LOCAL_TS: [CachePaddedU32; MAX_CORES] =
    [const { CachePaddedU32(AtomicU32::new(0)) }; MAX_CORES];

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

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpikePacket {
    pub timestamp: u32,
    pub source_id: u32,
    pub target_id: u32,
    pub weight: i8,
    pub _pad: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct WeightSyncPacket {
    pub src_global: u32,
    pub target_global: u32,
    pub new_weight: i8,
    pub delay: u8,
    pub _pad: [u8; 6],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TelemetryEvent {
    pub sim_ts: u32,
    pub core_id: u8,
    pub kind: u8,
    pub neuron_id: u16,
    pub value: i32,
    pub _pad: [u8; 4],
}

#[repr(align(64))]
pub struct SpscRing<T: Copy, const N: usize> {
    head: AtomicU32,
    _pad1: [u8; 60],
    tail: AtomicU32,
    _pad2: [u8; 60],
    buf: [core::cell::UnsafeCell<T>; N],
}

unsafe impl<T: Copy + Send, const N: usize> Sync for SpscRing<T, N> {}

impl<T: Copy, const N: usize> SpscRing<T, N> {
    pub const fn new(zero: T) -> Self {
        Self {
            head: AtomicU32::new(0),
            _pad1: [0; 60],
            tail: AtomicU32::new(0),
            _pad2: [0; 60],
            buf: [const { core::cell::UnsafeCell::new(zero) }; N],
        }
    }

    #[inline]
    pub fn push(&self, item: T) -> bool {
        let head = self.head.load(Ordering::Relaxed);
        let next = (head + 1) & ((N as u32) - 1);
        if next == self.tail.load(Ordering::Acquire) {
            return false;
        }
        unsafe {
            *self.buf[head as usize].get() = item;
        }
        self.head.store(next, Ordering::Release);
        true
    }

    #[inline]
    pub fn pop(&self) -> Option<T> {
        let tail = self.tail.load(Ordering::Relaxed);
        if tail == self.head.load(Ordering::Acquire) {
            return None;
        }
        let item = unsafe { *self.buf[tail as usize].get() };
        let next = (tail + 1) & ((N as u32) - 1);
        self.tail.store(next, Ordering::Release);
        Some(item)
    }
}

const ZERO_SPIKE: SpikePacket = SpikePacket {
    timestamp: 0,
    source_id: 0,
    target_id: 0,
    weight: 0,
    _pad: [0; 3],
};

const ZERO_WEIGHT: WeightSyncPacket = WeightSyncPacket {
    src_global: 0,
    target_global: 0,
    new_weight: 0,
    delay: 1,
    _pad: [0; 6],
};

const ZERO_TELEMETRY: TelemetryEvent = TelemetryEvent {
    sim_ts: 0,
    core_id: 0,
    kind: 0,
    neuron_id: 0,
    value: 0,
    _pad: [0; 4],
};

pub static SPIKE_MATRIX: [[SpscRing<SpikePacket, SPIKE_RING_CAP>; MAX_CORES]; MAX_CORES] =
    [const { [const { SpscRing::new(ZERO_SPIKE) }; MAX_CORES] }; MAX_CORES];

pub static WEIGHT_SYNC_MATRIX: [[SpscRing<WeightSyncPacket, WEIGHT_RING_CAP>; MAX_CORES];
    MAX_CORES] = [const { [const { SpscRing::new(ZERO_WEIGHT) }; MAX_CORES] }; MAX_CORES];

pub static TELEMETRY_QUEUES: [SpscRing<TelemetryEvent, TELEMETRY_RING_CAP>; MAX_CORES] =
    [const { SpscRing::new(ZERO_TELEMETRY) }; MAX_CORES];
