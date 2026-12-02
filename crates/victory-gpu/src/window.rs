//! Reservations in a window of addresses (the title's [4 GiB, 2^37), the low
//! 4 GiB), placed at an address our own walk of the window found and never
//! by the system's search of it.
//!
//! The system's search for room under an address ceiling
//! (`VirtualAlloc2` with `MEM_ADDRESS_REQUIREMENTS`) runs in the kernel
//! (`nt!MiSelectUserAddress` -> `MiFindEmptyAddressRange` ->
//! `RtlFindClearBitsEx`) holding the process's address-space lock. In a
//! full, broken-up window it can run without end:
//!
//! - an earlier fork's issue #3765 (also #2737): 27 s for the title's 3.9 GB
//!   placeholder on a second start; `dxgmms2` waited for that lock under its
//!   own, every program's GPU allocations behind it, and the PC needed its
//!   power button. Our own walk for the title's `XMemVirtualAlloc`
//!   (`VICTORY_XMEM_OWN_SEARCH`) came of it, but a request it found no room
//!   for still went to the system's search, as did the spares, `XMemAlloc`'s
//!   large blocks and the upload arenas;
//! - SandBar #6 and a kernel dump of the same hang on 0.3.0 (RTX 4070 Ti,
//!   Windows 11 build 26300, Series X, 2026-12-02): the title's 6.5 GB heap
//!   found 6143 MB in 5 free runs of its window, our walk found no room, the
//!   system refused it at once and the spare was given back. Three seconds
//!   later a 64 KiB request in [4 GiB, 2^37) went to the system's search
//!   and never came back: one thread 13 minutes at 100% in
//!   `RtlFindClearBitsEx`, holding the lock; the title's threads, then the
//!   ones Task Manager ended, waiting for it in `LOCK_ADDRESS_SPACE`. The
//!   game froze, its window could not be closed, and Windows could not
//!   restart.
//!
//! A walk of the regions (`VirtualQuery`, a few thousand at most) holds no
//! lock between its calls, and an address given to the system is not
//! searched for. A window with no room is said as
//! `ERROR_NOT_ENOUGH_MEMORY`, as the system's search says it when it does
//! end. `VICTORY_XMEM_OWN_SEARCH=0`: the system's search, as before.
#![cfg(windows)]

use std::ffi::c_void;
use std::sync::OnceLock;

use windows_sys::Win32::Foundation::{ERROR_NOT_ENOUGH_MEMORY, SetLastError};
use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualAlloc2, VirtualQuery};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The system's allocation granularity, the least alignment of a reservation.
const GRANULARITY: usize = 64 << 10;
/// `MEM_TOP_DOWN`: from the window's top.
const MEM_TOP_DOWN: u32 = 0x10_0000;
/// Tries at a place found free, as another thread (ours, or the driver's,
/// which takes room from the bottom up) may take it between the walk and the
/// call.
const TRIES: usize = 8;

/// Whether reservations in a window are placed by our own walk of it
/// (`VICTORY_XMEM_OWN_SEARCH=0`: the system's search, as before).
pub fn own_search() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_XMEM_OWN_SEARCH").is_some_and(|v| v == "0"))
}

/// The first address from `from` at which `size` bytes, `align`ed (64 KiB at
/// least, the allocation granularity), fit inside one free region of
/// `regions` (start, length, free; in address order) and end by `highest`
/// (the window's last address, inclusive). Regions are read only as far as
/// the first that holds it.
pub fn first_fit(
    regions: impl IntoIterator<Item = (usize, usize, bool)>,
    from: usize,
    highest: usize,
    size: usize,
    align: usize,
) -> Option<usize> {
    let align = align.max(GRANULARITY).next_power_of_two();
    let limit = highest.saturating_add(1);
    regions.into_iter().filter(|&(_, _, free)| free).find_map(|(start, len, _)| {
        let end = start.saturating_add(len).min(limit);
        let at = start.max(from).checked_add(align - 1)? & !(align - 1);
        (at < end && end - at >= size).then_some(at)
    })
}

/// As [`first_fit`], the highest such address instead: from the window's
/// top, as `MEM_TOP_DOWN` asks. Every region is read.
pub fn last_fit(
    regions: impl IntoIterator<Item = (usize, usize, bool)>,
    from: usize,
    highest: usize,
    size: usize,
    align: usize,
) -> Option<usize> {
    let align = align.max(GRANULARITY).next_power_of_two();
    let limit = highest.saturating_add(1);
    regions
        .into_iter()
        .filter(|&(_, _, free)| free)
        .filter_map(|(start, len, _)| {
            let end = start.saturating_add(len).min(limit);
            let at = end.checked_sub(size)? & !(align - 1);
            (at >= start.max(from)).then_some(at)
        })
        .last()
}

/// This process's regions of addresses from `from` up to `highest`: start,
/// length and whether free, in address order, each asked for as it is read.
pub fn regions(from: usize, highest: usize) -> impl Iterator<Item = (usize, usize, bool)> {
    let mut at = from;
    std::iter::from_fn(move || {
        if at > highest {
            return None;
        }
        // SAFETY: plain data, filled by the call.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is an out-parameter of the right size.
        let n = unsafe { VirtualQuery(at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        let start = info.BaseAddress as usize;
        let next = start.saturating_add(info.RegionSize);
        if n == 0 || info.RegionSize == 0 || next <= at {
            return None;
        }
        at = next;
        Some((start, info.RegionSize, info.State == MEM_FREE))
    })
}

/// Reserves (or reserves and commits, as `kind` says) `size` bytes in
/// [`lowest`, `highest`] at the first place [`first_fit`] finds there, or the
/// last [`last_fit`] finds with `MEM_TOP_DOWN` in `kind`; the address given
/// to the system, so that it searches nothing. Tried again past a place
/// taken in between. Null when nothing fits or every try was refused, with
/// `ERROR_NOT_ENOUGH_MEMORY` as the thread's last error: the system's search
/// is never asked.
pub fn reserve(lowest: usize, highest: usize, size: usize, align: usize, kind: u32, protect: u32) -> *mut c_void {
    let step = align.max(GRANULARITY).next_power_of_two();
    let top_down = kind & MEM_TOP_DOWN != 0;
    // (Not a placement bit with an address: the system refuses it there.)
    let kind = kind & !MEM_TOP_DOWN;
    // Not from 0 (the 32-bit window's start): a null address is the system's
    // to choose, anywhere.
    let (mut from, mut highest) = (lowest.max(step), highest);
    for _ in 0..TRIES {
        let found = if top_down {
            last_fit(regions(from, highest), from, highest, size, align)
        } else {
            first_fit(regions(from, highest), from, highest, size, align)
        };
        let Some(at) = found else { break };
        // SAFETY: a free range of our own addresses, as the walk just found
        // it; the system refuses it if it has been taken since.
        let got = unsafe { VirtualAlloc2(GetCurrentProcess(), at as *const c_void, size, kind, protect, std::ptr::null_mut(), 0) };
        if !got.is_null() {
            return got;
        }
        // On past the place taken: up from it, or down from its end.
        if top_down {
            let Some(below) = (at + size).checked_sub(step + 1) else { break };
            highest = below;
        } else {
            from = at.saturating_add(step);
        }
    }
    // SAFETY: plain call.
    unsafe { SetLastError(ERROR_NOT_ENOUGH_MEMORY) };
    std::ptr::null_mut()
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualFree};

    const PAGE: usize = 64 << 10;
    const M2: usize = 2 << 20;
    /// The title's window, as `victory-hle`'s `xmem` gives it.
    const WINDOW: (usize, usize) = (1 << 32, (1 << 37) - 1);

    fn release(p: *mut c_void) {
        // SAFETY: a reservation of this test's, nothing in it.
        assert!(unsafe { VirtualFree(p, 0, MEM_RELEASE) } != 0);
    }

    /// The first free region that holds the size from an aligned start, in
    /// the window: taken regions and gaps too small are passed over, the
    /// start is aligned up, and nothing past the window's end is used.
    #[test]
    fn our_own_search_takes_the_first_aligned_room_in_the_window() {
        let regions = [
            (0x1_0000_0000, 0x1000_0000, false), // taken
            (0x1_1000_0000, 0x10_0000, true),    // 1 MiB free: too small
            (0x1_1010_0000, 0x1000_0000, false), // taken
            (0x1_2010_0000, 0x4000_0000, true),  // 1 GiB free, not 2 MiB aligned
        ];
        let fit = |from, highest, size, align| first_fit(regions, from, highest, size, align);
        // 64 KiB (or no alignment asked): the second free region, at its start.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x2000_0000, PAGE), Some(0x1_2010_0000));
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x2000_0000, 0), Some(0x1_2010_0000));
        // 2 MiB: its start rounded up.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x2000_0000, M2), Some(0x1_2020_0000));
        // The 1 MiB gap holds 512 KiB.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8_0000, PAGE), Some(0x1_1000_0000));
        // Bigger than any free region: nothing.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8000_0000, PAGE), None);
        // A window that ends inside the free region: only what fits before its end.
        assert_eq!(fit(0x1_0000_0000, 0x1_2010_0000 + 0x2000_0000 - 1, 0x2000_0000, PAGE), Some(0x1_2010_0000));
        assert_eq!(fit(0x1_0000_0000, 0x1_2010_0000 + 0x1000_0000 - 1, 0x2000_0000, PAGE), None);
        // Searching on from further in (a retry): past the first place.
        assert_eq!(fit(0x1_2010_0000 + PAGE, usize::MAX, 0x2000_0000, PAGE), Some(0x1_2011_0000));
    }

    /// From the top: the highest aligned place in the last free region that
    /// holds the size, ending by the window's end; a region too small, or
    /// one whose aligned place would start before it or before `from`, is
    /// passed over.
    #[test]
    fn our_own_search_from_the_top_takes_the_last_aligned_room_in_the_window() {
        let regions = [
            (0x1_0000_0000, 0x4000_0000, true),  // 1 GiB free
            (0x1_4000_0000, 0x1000_0000, false), // taken
            (0x1_5000_0000, 0x10_0000, true),    // 1 MiB free
            (0x1_5010_0000, 0x1000_0000, false), // taken
        ];
        let fit = |from, highest, size, align| last_fit(regions, from, highest, size, align);
        // 512 KiB: the end of the 1 MiB gap.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8_0000, PAGE), Some(0x1_5008_0000));
        // 2 MiB aligned 512 KiB: rounded down to the gap's 2 MiB-aligned start.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8_0000, M2), Some(0x1_5000_0000));
        // 2 MiB aligned 2 MiB: not in the gap, so the top of the 1 GiB region.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, M2, M2), Some(0x1_3fe0_0000));
        // 256 MiB: only the 1 GiB region holds it, at its top.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x1000_0000, PAGE), Some(0x1_3000_0000));
        // A window that ends inside the 1 GiB region: up to its end.
        assert_eq!(fit(0x1_0000_0000, 0x1_1fff_ffff, 0x1000_0000, PAGE), Some(0x1_1000_0000));
        // Bigger than any free region, or not above `from`: nothing.
        assert_eq!(fit(0x1_0000_0000, usize::MAX, 0x8000_0000, PAGE), None);
        assert_eq!(fit(0x1_3800_0000, usize::MAX, 0x1000_0000, PAGE), None);
    }

    /// On this process's own addresses: a reservation lands in the window,
    /// aligned, at the first room the walk finds, and one made after it at
    /// that room is placed elsewhere. A window with no room gives null and
    /// says `ERROR_NOT_ENOUGH_MEMORY`, without the system's search.
    #[test]
    fn our_own_search_places_reservations_in_the_window() {
        let (lowest, highest) = WINDOW;
        let take = |size| reserve(lowest, highest, size, M2, MEM_RESERVE, PAGE_NOACCESS);
        let a = take(8 * M2);
        assert!(!a.is_null(), "room in the title's window");
        let at = a as usize;
        assert!(at >= lowest && at + 8 * M2 - 1 <= highest && at.is_multiple_of(M2), "{at:#x}");
        // The walk sees it taken: a window that is only `a` has no room.
        assert_eq!(regions(at, at).next(), Some((at, 8 * M2, false)));
        assert!(reserve(at, at + 8 * M2 - 1, M2, M2, MEM_RESERVE, PAGE_NOACCESS).is_null());
        assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(ERROR_NOT_ENOUGH_MEMORY as i32));
        let b = take(8 * M2);
        assert!(!b.is_null(), "more room in the title's window");
        assert!(b as usize >= at + 8 * M2 || (b as usize) + 8 * M2 <= at, "{b:p} overlaps {a:p}");
        release(b);
        release(a);
    }

    /// From the top: the reservation lies in the window, above one made from
    /// the bottom, and a full window from the top gives null as well.
    #[test]
    fn our_own_search_places_reservations_from_the_top() {
        let (lowest, highest) = WINDOW;
        let low = reserve(lowest, highest, M2, M2, MEM_RESERVE, PAGE_NOACCESS);
        let high = reserve(lowest, highest, M2, M2, MEM_RESERVE | MEM_TOP_DOWN, PAGE_NOACCESS);
        assert!(!low.is_null() && !high.is_null());
        let at = high as usize;
        assert!(at >= lowest && at + M2 - 1 <= highest && at.is_multiple_of(M2), "{at:#x}");
        assert!(at > low as usize, "{high:p} not above {low:p}");
        assert!(reserve(at, at + M2 - 1, PAGE, PAGE, MEM_RESERVE | MEM_TOP_DOWN, PAGE_NOACCESS).is_null());
        release(high);
        release(low);
    }
}
