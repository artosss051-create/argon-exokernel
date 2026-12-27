use core::arch::asm;
use core::cell::UnsafeCell;
use core::fmt::{self, Write};
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use x86_64::instructions::port::Port;

// ===================================================================== //
// 1. КОНСТАНТЫ ЭКЗОЯДРА И СИНХРОНИЗАЦИИ                                 //
// ===================================================================== //
pub const MAX_CORES: usize = 8;
pub const QUEUE_CAP: usize = 128;
pub const CTRL_QUEUE_CAP: usize = 64;
pub const LOG_QUEUE_CAP: usize = 128;

pub const TARGET_TICK_NS: u64 = 500_000;     // 0.5 мс (500 тактов пройдут за 0.25 сек)
pub const SIM_DURATION_TICKS: u32 = 500;     // Длинный прогон обучения: 500 тактов
pub const LOOKAHEAD_WINDOW: u32 = 4;
pub const INTER_CORE_DELAY: u32 = 1;


// ===================================================================== //
// 2. АППАРАТНАЯ ИЗОЛЯЦИЯ ЯДРА И ВКЛЮЧЕНИЕ AVX2 (CR0 / CR4 / XCR0)       //
// ===================================================================== //
#[inline(always)]
pub unsafe fn isolate_and_enable_simd() {
    unsafe {
        asm!("cli", options(nomem, nostack));

        let mut cr0: u64;
        asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack));
        cr0 &= !(1 << 2); // EM = 0
        cr0 |= 1 << 1;    // MP = 1
        asm!("mov cr0, {}", in(reg) cr0, options(nomem, nostack));

        let mut cr4: u64;
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack));
        cr4 |= (1 << 9) | (1 << 18); // OSFXSR | OSXSAVE
        asm!("mov cr4, {}", in(reg) cr4, options(nomem, nostack));

        asm!(
            "xor ecx, ecx",
            "xgetbv",
            "or eax, 7",
            "xsetbv",
            out("eax") _,
            out("edx") _,
            out("ecx") _,
            options(nomem, nostack)
        );
    }
}

#[inline(always)]
pub fn idle_loop() -> ! {
    loop {
        unsafe {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}

// ===================================================================== //
// 3. ДРАЙВЕР ПОСЛЕДОВАТЕЛЬНОГО ПОРТА COM1 (0x3F8)                        //
// ===================================================================== //
pub struct SerialPort {
    base: u16,
}

impl SerialPort {
    pub const fn new(base: u16) -> Self {
        Self { base }
    }

    pub fn init(&self) {
        unsafe {
            Port::<u8>::new(self.base + 1).write(0x00);
            Port::<u8>::new(self.base + 3).write(0x80);
            Port::<u8>::new(self.base + 0).write(0x03);
            Port::<u8>::new(self.base + 1).write(0x00);
            Port::<u8>::new(self.base + 3).write(0x03);
            Port::<u8>::new(self.base + 2).write(0xC7);
            Port::<u8>::new(self.base + 4).write(0x0B);
        }
    }

    pub fn write_byte(&self, byte: u8) {
        unsafe {
            let mut line_status = Port::<u8>::new(self.base + 5);
            while (line_status.read() & 0x20) == 0 {
                core::hint::spin_loop();
            }
            Port::<u8>::new(self.base).write(byte);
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
    let mut serial = SerialPort::new(0x3F8);
    let _ = serial.write_fmt(args);
}

#[macro_export]
macro_rules! kprint {
    ($($arg:tt)*) => ($crate::argon_core::_print(format_args!($($arg)*)));
}

#[macro_export]
macro_rules! kprintln {
    () => ($crate::kprint!("
"));
    ($($arg:tt)*) => ($crate::kprint!("{}
", format_args!($($arg)*)));
}

// ===================================================================== //
// 4. АППАРАТНЫЙ ТАЙМЕР RDTSC + КАЛИБРОВКА ПО PIT                        //
// ===================================================================== //
#[inline(always)]
pub fn read_tsc() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        asm!(
            "lfence",
            "rdtsc",
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack)
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

pub fn calibrate_tsc_hz() -> u64 {
    const PIT_FREQ: u64 = 1_193_182;
    const CALIBRATION_MS: u64 = 10;
    const PIT_TICKS: u16 = ((PIT_FREQ * CALIBRATION_MS) / 1000) as u16;

    unsafe {
        let mut port_61 = Port::<u8>::new(0x61);
        let mut port_43 = Port::<u8>::new(0x43);
        let mut port_42 = Port::<u8>::new(0x42);

        let gate = port_61.read();
        port_61.write((gate & 0xFC) | 0x01);

        port_43.write(0xB0);
        port_42.write((PIT_TICKS & 0xFF) as u8);
        port_42.write((PIT_TICKS >> 8) as u8);

        let start_tsc = read_tsc();
        while (port_61.read() & 0x20) == 0 {
            core::hint::spin_loop();
        }
        let end_tsc = read_tsc();

        port_61.write(gate & 0xFC);

        let elapsed = end_tsc.saturating_sub(start_tsc);
        if elapsed < 100_000 {
            return 2_500_000_000;
        }
        elapsed * (1000 / CALIBRATION_MS)
    }
}

pub static TSC_ZERO: AtomicU64 = AtomicU64::new(0);
pub static TSC_PER_SIM_TICK: AtomicU64 = AtomicU64::new(10_000);
pub static START_SIMULATION: AtomicBool = AtomicBool::new(false);

#[inline(always)]
pub fn current_sim_ts(tsc_zero: u64, tsc_per_tick: u64) -> u32 {
    let now = read_tsc();
    (now.saturating_sub(tsc_zero) / tsc_per_tick) as u32
}

// ===================================================================== //
// 5. LOCK-FREE SPSC RING BUFFER И СЕТЕВЫЕ МАТРИЦЫ ЯДЕР                  //
// ===================================================================== //
#[repr(align(64))]
pub struct CachePadded<T>(pub T);

pub struct SpscQueue<T, const N: usize> {
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    buffer: [UnsafeCell<MaybeUninit<T>>; N],
}

unsafe impl<T: Send, const N: usize> Sync for SpscQueue<T, N> {}

impl<T: Copy, const N: usize> SpscQueue<T, N> {
    pub const fn new() -> Self {
        Self {
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            buffer: [const { UnsafeCell::new(MaybeUninit::uninit()) }; N],
        }
    }

    #[inline(always)]
    pub fn push(&self, item: T) -> Result<(), T> {
        let head = self.head.0.load(Ordering::Relaxed);
        let next_head = (head + 1) & (N - 1);
        if next_head == self.tail.0.load(Ordering::Acquire) {
            return Err(item);
        }
        unsafe {
            (*self.buffer[head].get()).write(item);
        }
        self.head.0.store(next_head, Ordering::Release);
        Ok(())
    }

    #[inline(always)]
    pub fn pop(&self) -> Option<T> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        if tail == self.head.0.load(Ordering::Acquire) {
            return None;
        }
        let item = unsafe { (*self.buffer[tail].get()).assume_init_read() };
        let next_tail = (tail + 1) & (N - 1);
        self.tail.0.store(next_tail, Ordering::Release);
        Some(item)
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct SpikePacket {
    pub timestamp: u32,
    pub source_id: u32,
    pub target_id: u32,
    pub weight: i8,
    pub _pad: [u8; 3],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct WeightSyncPacket {
    pub src_global: u32,
    pub target_global: u32,
    pub new_weight: i8,
    pub delay: u8,
    pub _pad: [u8; 6],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct TelemetryEvent {
    pub sim_ts: u32,
    pub core_id: u8,
    pub kind: u8, // 1 = Spike, 2 = SynBorn, 3 = SynDied, 4 = HomeostasisThresh
    pub neuron_id: u16,
    pub value: i32,
    pub _pad: [u8; 4],
}

pub static SPIKE_MATRIX: [[SpscQueue<SpikePacket, QUEUE_CAP>; MAX_CORES]; MAX_CORES] =
    [const { [const { SpscQueue::new() }; MAX_CORES] }; MAX_CORES];

pub static WEIGHT_SYNC_MATRIX: [[SpscQueue<WeightSyncPacket, CTRL_QUEUE_CAP>; MAX_CORES]; MAX_CORES] =
    [const { [const { SpscQueue::new() }; MAX_CORES] }; MAX_CORES];

pub static TELEMETRY_QUEUES: [SpscQueue<TelemetryEvent, LOG_QUEUE_CAP>; MAX_CORES] =
    [const { SpscQueue::new() }; MAX_CORES];

// ===================================================================== //
// 6. ГЛОБАЛЬНОЕ ВИРТУАЛЬНОЕ ВРЕМЯ (GVT)                                 //
// ===================================================================== //
pub static CORE_LOCAL_TS: [CachePadded<AtomicU32>; MAX_CORES] =
    [const { CachePadded(AtomicU32::new(0)) }; MAX_CORES];

#[inline]
pub fn compute_gvt(active_snn_cores: usize) -> u32 {
    let mut min_ts = u32::MAX;
    for i in 0..active_snn_cores {
        let ts = CORE_LOCAL_TS[i].0.load(Ordering::Acquire);
        if ts < min_ts {
            min_ts = ts;
        }
    }
    min_ts
}
