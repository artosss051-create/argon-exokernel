use core::arch::asm;
use core::cell::UnsafeCell;
use core::fmt::{self, Write};
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use x86_64::instructions::port::Port;

// ===================================================================== //
// 1. КОНСТАНТЫ ЭКЗОЯДРА И СИНХРОНИЗАЦИИ                                //
// ===================================================================== //
pub const MAX_CORES: usize = 8;
pub const QUEUE_CAP: usize = 128;
pub const CTRL_QUEUE_CAP: usize = 64;
pub const LOG_QUEUE_CAP: usize = 128;

pub const TARGET_TICK_NS: u64 = 5_000;
pub const INTER_CORE_DELAY: u32 = 2;
pub const LOOKAHEAD_WINDOW: u32 = 4;
pub const SIM_DURATION_TICKS: u32 = 50;

// ===================================================================== //
// 2. ИНИЦИАЛИЗАЦИЯ CPU (SSE, AVX/AVX2, XCR0, CLI) И КАЛИБРОВКА TSC       //
// ===================================================================== //

/// Включает SSE/SSE2, AVX/AVX2 (через XCR0) и отключает прерывания (`cli`) на ядре.
#[inline(always)]
pub unsafe fn isolate_and_enable_simd() {
    unsafe {
        asm!(
            "cli",                // Жёсткая изоляция ядра от прерываний
            "mov rax, cr0",
            "and ax, 0xFFFB",     // Сбрасываем CR0.EM (бит 2)
            "or ax, 0x2",         // Устанавливаем CR0.MP (бит 1)
            "mov cr0, rax",

            "mov rax, cr4",
            "or eax, (3 << 9) | (1 << 18)", // OSFXSR (9) + OSXMMEXCPT (10) + OSXSAVE (18)
            "mov cr4, rax",

            // Включаем x87 (бит 0), SSE (бит 1) и AVX 256-bit YMM (бит 2) в XCR0
            "xor ecx, ecx",
            "xgetbv",
            "or eax, 0x7",
            "xsetbv",
            out("rax") _,
            out("rcx") _,
            out("rdx") _,
            options(nomem, nostack, preserves_flags)
        );
    }
}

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
            options(nomem, nostack, preserves_flags)
        );
    }
    ((hi as u64) << 32) | (lo as u64)
}

/// Калибрует частоту TSC по PIT 8254 (10 мс), с откатом на 3.0 ГГц для QEMU
pub fn calibrate_tsc_hz() -> u64 {
    const PIT_FREQ_HZ: u64 = 1_193_182;
    const CALIBRATION_MS: u64 = 10;
    const PIT_TICKS: u16 = ((PIT_FREQ_HZ * CALIBRATION_MS) / 1000) as u16;

    unsafe {
        let mut gate_port = Port::<u8>::new(0x61);
        let mut cmd_port = Port::<u8>::new(0x43);
        let mut ch2_port = Port::<u8>::new(0x42);

        let gate = (gate_port.read() & 0xFD) | 0x01;
        gate_port.write(gate);

        cmd_port.write(0xB0);
        ch2_port.write((PIT_TICKS & 0xFF) as u8);
        ch2_port.write((PIT_TICKS >> 8) as u8);

        let val = gate_port.read();
        gate_port.write(val & 0xFE);
        gate_port.write(val | 0x01);

        let tsc_start = read_tsc();

        let mut guard: u32 = 0;
        while (gate_port.read() & 0x20) == 0 {
            guard = guard.wrapping_add(1);
            if guard > 50_000_000 {
                return 3_000_000_000;
            }
            core::hint::spin_loop();
        }

        let tsc_end = read_tsc();
        let delta_tsc = tsc_end.saturating_sub(tsc_start);
        let measured_hz = delta_tsc * (1000 / CALIBRATION_MS);

        if (500_000_000..=10_000_000_000).contains(&measured_hz) {
            measured_hz
        } else {
            3_000_000_000
        }
    }
}

#[inline(always)]
pub fn idle_loop() -> ! {
    loop {
        unsafe {
            asm!("hlt", options(nomem, nostack, preserves_flags));
        }
    }
}

// ===================================================================== //
// 3. ДРАЙВЕР ПОСЛЕДОВАТЕЛЬНОГО ПОРТА (COM1)                             //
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
            while (Port::<u8>::new(self.base + 5).read() & 0x20) == 0 {
                core::hint::spin_loop();
            }
            Port::<u8>::new(self.base).write(byte);
        }
    }
}

impl Write for SerialPort {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for byte in s.bytes() {
            self.write_byte(byte);
        }
        Ok(())
    }
}

#[repr(align(64))]
pub struct CachePadded<T>(pub T);

static UART_LOCK: CachePadded<AtomicBool> = CachePadded(AtomicBool::new(false));

pub fn kprint_boot(args: fmt::Arguments) {
    while UART_LOCK
        .0
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
    let _ = SerialPort::new(0x3F8).write_fmt(args);
    UART_LOCK.0.store(false, Ordering::Release);
}

#[macro_export]
macro_rules! kprintln {
    () => ($crate::argon_core::kprint_boot(format_args!("
")));
    ($($arg:tt)*) => ($crate::argon_core::kprint_boot(format_args!("{}
", format_args!($($arg)*))));
}

// ===================================================================== //
// 4. LOCK-FREE МЕЖЪЯДЕРНЫЙ ТРАНСПОРТ (SPSC QUEUE И ПАКЕТЫ)               //
// ===================================================================== //

/// Пакет спайка: ровно 16 байт
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct SpikePacket {
    pub timestamp: u32,
    pub source_id: u32,
    pub target_id: u32,
    pub weight: i8,
    pub _pad: [u8; 3],
}
const _: () = assert!(core::mem::size_of::<SpikePacket>() == 16);

/// Пакет структурной синхронизации (рождение, изменение веса или смерть синапса): 16 байт
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct WeightSyncPacket {
    pub src_global: u32,
    pub target_global: u32,
    pub new_weight: i8, // 0 = смерть синапса (удалить), != 0 = рождение/обновление веса
    pub delay: u8,
    pub _pad: [u8; 6],
}
const _: () = assert!(core::mem::size_of::<WeightSyncPacket>() == 16);

/// Lock-free событие телеметрии: 16 байт
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct TelemetryEvent {
    pub sim_ts: u32,
    pub core_id: u8,
    pub kind: u8,       // 1 = Spike, 2 = SynBorn, 3 = SynDied, 4 = HomeostasisThresh
    pub neuron_id: u16,
    pub value: i32,
    pub _pad: [u8; 4],
}
const _: () = assert!(core::mem::size_of::<TelemetryEvent>() == 16);

pub struct SpscQueue<T: Copy, const CAP: usize> {
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    buffer: [UnsafeCell<MaybeUninit<T>>; CAP],
}

unsafe impl<T: Copy + Send, const CAP: usize> Sync for SpscQueue<T, CAP> {}

impl<T: Copy, const CAP: usize> SpscQueue<T, CAP> {
    pub const fn new() -> Self {
        assert!(CAP.is_power_of_two(), "CAP должен быть степенью двойки");
        Self {
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            buffer: [const { UnsafeCell::new(MaybeUninit::uninit()) }; CAP],
        }
    }

    #[inline]
    pub fn push(&self, item: T) -> Result<(), T> {
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        if head.wrapping_sub(tail) == CAP {
            return Err(item);
        }
        let idx = head & (CAP - 1);
        unsafe {
            (*self.buffer[idx].get()).write(item);
        }
        self.head.0.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    #[inline]
    pub fn pop(&self) -> Option<T> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        if tail == head {
            return None;
        }
        let idx = tail & (CAP - 1);
        let item = unsafe { (*self.buffer[idx].get()).assume_init_read() };
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Some(item)
    }
}

pub static SPIKE_MATRIX: [[SpscQueue<SpikePacket, QUEUE_CAP>; MAX_CORES]; MAX_CORES] =
    [const { [const { SpscQueue::new() }; MAX_CORES] }; MAX_CORES];

pub static WEIGHT_SYNC_MATRIX: [[SpscQueue<WeightSyncPacket, CTRL_QUEUE_CAP>; MAX_CORES]; MAX_CORES] =
    [const { [const { SpscQueue::new() }; MAX_CORES] }; MAX_CORES];

pub static TELEMETRY_QUEUES: [SpscQueue<TelemetryEvent, LOG_QUEUE_CAP>; MAX_CORES] =
    [const { SpscQueue::new() }; MAX_CORES];

// ===================================================================== //
// 5. ГЛОБАЛЬНОЕ ВРЕМЯ TSC И GVT                                         //
// ===================================================================== //
pub static TSC_ZERO: AtomicU64 = AtomicU64::new(0);
pub static TSC_PER_SIM_TICK: AtomicU64 = AtomicU64::new(15_000);
pub static START_SIMULATION: AtomicBool = AtomicBool::new(false);

pub static CORE_LOCAL_TS: [CachePadded<AtomicU32>; MAX_CORES] =
    [const { CachePadded(AtomicU32::new(0)) }; MAX_CORES];

#[inline(always)]
pub fn current_sim_ts(tsc_zero: u64, tsc_per_tick: u64) -> u32 {
    let elapsed = read_tsc().saturating_sub(tsc_zero);
    (elapsed / tsc_per_tick) as u32
}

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
