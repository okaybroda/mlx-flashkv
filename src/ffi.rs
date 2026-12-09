use crate::{IoRequest, MacKvEngine};
use std::ffi::CStr;
use std::os::raw::{c_char, c_void};
use std::path::PathBuf;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MfkEngineStats {
    pub block_bytes: u64,
    pub cache_slots: u64,
    pub live_cache_entries: u64,
    pub writeback_pinned_slots: u64,
    pub allocated_blocks: u64,
    pub capacity_blocks: u64,
    pub max_capacity_blocks: u64,
    pub file_bytes: u64,
    pub max_bytes: u64,
    pub peak_rss_bytes: u64,
    pub total_hits: u64,
    pub total_misses: u64,
    pub total_writes: u64,
}

#[no_mangle]
pub extern "C" fn mfk_engine_open(
    path_cstr: *const c_char,
    block_bytes: u32,
    cache_slots: u32,
    max_disk_bytes: u64,
) -> *mut c_void {
    if path_cstr.is_null() || block_bytes == 0 || cache_slots < 4 {
        return std::ptr::null_mut();
    }
    let path_str = match unsafe { CStr::from_ptr(path_cstr) }.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    match MacKvEngine::open(
        PathBuf::from(path_str),
        block_bytes as usize,
        cache_slots as usize,
        max_disk_bytes,
    ) {
        Ok(engine) => Box::into_raw(Box::new(engine)) as *mut c_void,
        Err(e) => {
            eprintln!("mfk_engine_open failed: {e}");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_open_external_pool(
    path_cstr: *const c_char,
    block_bytes: u32,
    cache_slots: u32,
    max_disk_bytes: u64,
    external_ptr: *mut u8,
    external_bytes: usize,
) -> *mut c_void {
    if path_cstr.is_null() || block_bytes == 0 || cache_slots < 4 || external_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let path_str = match unsafe { CStr::from_ptr(path_cstr) }.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    match MacKvEngine::open_with_external_pool(
        PathBuf::from(path_str),
        block_bytes as usize,
        cache_slots as usize,
        max_disk_bytes,
        external_ptr,
        external_bytes,
    ) {
        Ok(engine) => Box::into_raw(Box::new(engine)) as *mut c_void,
        Err(e) => {
            eprintln!("mfk_engine_open_external_pool failed: {e}");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_close(raw: *mut c_void) {
    if !raw.is_null() {
        unsafe {
            let _ = Box::from_raw(raw as *mut MacKvEngine);
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_pool_ptr(raw: *const c_void) -> *mut u8 {
    if raw.is_null() {
        return std::ptr::null_mut();
    }
    let eng = unsafe { &*(raw as *const MacKvEngine) };
    eng.pool_ptr()
}

#[no_mangle]
pub extern "C" fn mfk_engine_pool_bytes(raw: *const c_void) -> usize {
    if raw.is_null() {
        return 0;
    }
    let eng = unsafe { &*(raw as *const MacKvEngine) };
    eng.pool_bytes()
}

#[no_mangle]
pub extern "C" fn mfk_engine_block_bytes(raw: *const c_void) -> u32 {
    if raw.is_null() {
        return 0;
    }
    let eng = unsafe { &*(raw as *const MacKvEngine) };
    eng.block_bytes as u32
}

#[no_mangle]
pub extern "C" fn mfk_engine_cache_slots(raw: *const c_void) -> u32 {
    if raw.is_null() {
        return 0;
    }
    let eng = unsafe { &*(raw as *const MacKvEngine) };
    eng.planner.capacity() as u32
}

#[no_mangle]
pub extern "C" fn mfk_engine_alloc_blocks(
    raw: *mut c_void,
    count: u32,
    out_block_ids: *mut u64,
) -> i32 {
    if raw.is_null() || (count > 0 && out_block_ids.is_null()) {
        return -22; // EINVAL
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    match eng.alloc_blocks(count as usize) {
        Ok(ids) => {
            if !ids.is_empty() {
                unsafe {
                    std::ptr::copy_nonoverlapping(ids.as_ptr(), out_block_ids, ids.len());
                }
            }
            0
        }
        Err(e) => {
            eprintln!("mfk_engine_alloc_blocks failed: {e}");
            -28 // ENOSPC
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_free_blocks(
    raw: *mut c_void,
    block_ids: *const u64,
    count: u32,
) -> i32 {
    if raw.is_null() || (count > 0 && block_ids.is_null()) {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    let slice = if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(block_ids, count as usize) }
    };
    eng.free_blocks(slice);
    0
}

#[no_mangle]
pub extern "C" fn mfk_engine_plan_and_submit_reads(
    raw: *mut c_void,
    block_ids: *const u64,
    count: u32,
    out_slots: *mut u32,
    out_hits: *mut u32,
    out_misses: *mut u32,
) -> i32 {
    if raw.is_null() || (count > 0 && (block_ids.is_null() || out_slots.is_null())) {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    let reqs = if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(block_ids, count as usize) }
    };
    match eng.plan_and_submit_reads(reqs) {
        Ok((slots, hits, misses)) => {
            if !slots.is_empty() {
                unsafe {
                    std::ptr::copy_nonoverlapping(slots.as_ptr(), out_slots, slots.len());
                }
            }
            if !out_hits.is_null() {
                unsafe { *out_hits = hits as u32 };
            }
            if !out_misses.is_null() {
                unsafe { *out_misses = misses as u32 };
            }
            0
        }
        Err(e) => {
            eprintln!("mfk_engine_plan_and_submit_reads failed: {e}");
            -5
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_finish_reads(raw: *mut c_void) -> i32 {
    if raw.is_null() {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    match eng.finish_reads() {
        Ok(()) => 0,
        Err(e) => -e.abs(),
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_fetch_qsa_blocks(
    raw: *mut c_void,
    unique_global_ids: *const u64,
    unique_page_count: u32,
    block_page_idx: *const u32,
    block_halves: *const u8,
    qsa_block_count: u32,
    num_kv_heads: u32,
    head_dim: u32,
    dst_k: *mut u8,
    dst_v: *mut u8,
    out_hits: *mut u32,
    out_misses: *mut u32,
) -> i32 {
    if raw.is_null() {
        return -22;
    }
    if unique_page_count > 0 && unique_global_ids.is_null() {
        return -22;
    }
    if qsa_block_count > 0
        && (unique_global_ids.is_null()
            || block_page_idx.is_null()
            || block_halves.is_null()
            || dst_k.is_null()
            || dst_v.is_null())
    {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    let uniq_slice = if unique_page_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(unique_global_ids, unique_page_count as usize) }
    };
    let pidx_slice = if qsa_block_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(block_page_idx, qsa_block_count as usize) }
    };
    let halves_slice = if qsa_block_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(block_halves, qsa_block_count as usize) }
    };
    match eng.fetch_qsa_blocks(
        uniq_slice,
        pidx_slice,
        halves_slice,
        num_kv_heads as usize,
        head_dim as usize,
        dst_k,
        dst_v,
    ) {
        Ok((hits, misses)) => {
            if !out_hits.is_null() {
                unsafe { *out_hits = hits as u32 };
            }
            if !out_misses.is_null() {
                unsafe { *out_misses = misses as u32 };
            }
            0
        }
        Err(e) => {
            eprintln!("mfk_engine_fetch_qsa_blocks failed: {e}");
            -5
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_fetch_pages_kv(
    raw: *mut c_void,
    global_ids: *const u64,
    page_count: u32,
    num_kv_heads: u32,
    head_dim: u32,
    dst_k: *mut u8,
    dst_v: *mut u8,
    out_hits: *mut u32,
    out_misses: *mut u32,
) -> i32 {
    if raw.is_null() {
        return -22;
    }
    if page_count > 0 && (global_ids.is_null() || dst_k.is_null() || dst_v.is_null()) {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    let ids_slice = if page_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(global_ids, page_count as usize) }
    };
    match eng.fetch_pages_kv(
        ids_slice,
        num_kv_heads as usize,
        head_dim as usize,
        dst_k,
        dst_v,
    ) {
        Ok((hits, misses)) => {
            if !out_hits.is_null() {
                unsafe { *out_hits = hits as u32 };
            }
            if !out_misses.is_null() {
                unsafe { *out_misses = misses as u32 };
            }
            0
        }
        Err(e) => {
            eprintln!("mfk_engine_fetch_pages_kv failed: {e}");
            -5
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_plan_and_read_qsa_slots(
    raw: *mut c_void,
    unique_global_ids: *const u64,
    unique_page_count: u32,
    block_page_idx: *const u32,
    qsa_block_count: u32,
    out_block_slots: *mut u32,
    out_hits: *mut u32,
    out_misses: *mut u32,
) -> i32 {
    if raw.is_null() {
        return -22;
    }
    if unique_page_count > 0 && unique_global_ids.is_null() {
        return -22;
    }
    if qsa_block_count > 0
        && (unique_global_ids.is_null() || block_page_idx.is_null() || out_block_slots.is_null())
    {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    let uniq_slice = if unique_page_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(unique_global_ids, unique_page_count as usize) }
    };
    let pidx_slice = if qsa_block_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(block_page_idx, qsa_block_count as usize) }
    };
    let out_slice = if qsa_block_count == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_block_slots, qsa_block_count as usize) }
    };
    match eng.plan_and_read_qsa_slots(uniq_slice, pidx_slice, out_slice) {
        Ok((hits, misses)) => {
            if !out_hits.is_null() {
                unsafe { *out_hits = hits as u32 };
            }
            if !out_misses.is_null() {
                unsafe { *out_misses = misses as u32 };
            }
            0
        }
        Err(e) => {
            eprintln!("mfk_engine_plan_and_read_qsa_slots failed: {e}");
            -5
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_plan_and_read_page_slots(
    raw: *mut c_void,
    global_ids: *const u64,
    page_count: u32,
    out_page_slots: *mut u32,
    out_hits: *mut u32,
    out_misses: *mut u32,
) -> i32 {
    if raw.is_null() {
        return -22;
    }
    if page_count > 0 && (global_ids.is_null() || out_page_slots.is_null()) {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    let ids_slice = if page_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(global_ids, page_count as usize) }
    };
    let out_slice = if page_count == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_page_slots, page_count as usize) }
    };
    match eng.plan_and_read_page_slots(ids_slice, out_slice) {
        Ok((hits, misses)) => {
            if !out_hits.is_null() {
                unsafe { *out_hits = hits as u32 };
            }
            if !out_misses.is_null() {
                unsafe { *out_misses = misses as u32 };
            }
            0
        }
        Err(e) => {
            eprintln!("mfk_engine_plan_and_read_page_slots failed: {e}");
            -5
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_submit_writes(
    raw: *mut c_void,
    block_ids: *const u64,
    slots: *const u32,
    count: u32,
) -> i32 {
    if raw.is_null() || (count > 0 && (block_ids.is_null() || slots.is_null())) {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    let b_slice = if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(block_ids, count as usize) }
    };
    let s_slice = if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(slots, count as usize) }
    };
    let reqs: Vec<IoRequest> = b_slice
        .iter()
        .zip(s_slice.iter())
        .map(|(&block_id, &dst_slot)| IoRequest {
            block_id,
            dst_slot,
            _pad: 0,
        })
        .collect();
    match eng.submit_writes(&reqs) {
        Ok(_) => 0,
        Err(e) => {
            eprintln!("mfk_engine_submit_writes failed: {e}");
            -5
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_is_write_done(raw: *const c_void) -> i32 {
    if raw.is_null() {
        return -22;
    }
    let eng = unsafe { &*(raw as *const MacKvEngine) };
    if eng.is_write_done() {
        1
    } else {
        0
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_finish_writes(raw: *mut c_void) -> i32 {
    if raw.is_null() {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    match eng.finish_writes() {
        Ok(()) => 0,
        Err(e) => -e.abs(),
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_write_blocks_from_ptr(
    raw: *mut c_void,
    block_ids: *const u64,
    src_ptr: *const u8,
    count: u32,
) -> i32 {
    if raw.is_null() || (count > 0 && (block_ids.is_null() || src_ptr.is_null())) {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    let slice = if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(block_ids, count as usize) }
    };
    match eng.write_blocks_from_ptr(slice, src_ptr) {
        Ok(()) => 0,
        Err(e) => -e.abs(),
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_write_blocks_warm(
    raw: *mut c_void,
    block_ids: *const u64,
    src_ptr: *const u8,
    count: u32,
    out_slots: *mut u32,
) -> i32 {
    if raw.is_null()
        || (count > 0 && (block_ids.is_null() || src_ptr.is_null() || out_slots.is_null()))
    {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    let ids_slice = if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(block_ids, count as usize) }
    };
    let out_slice = if count == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_slots, count as usize) }
    };
    match eng.write_blocks_warm(ids_slice, src_ptr, out_slice) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("mfk_engine_write_blocks_warm failed: {e}");
            -5
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_plan_and_read_qsa_raw(
    raw: *mut c_void,
    raw_qsa_ids: *const i32,
    raw_count: u32,
    layer_ssd_pages: *const u64,
    ssd_page_count: u32,
    qsa_per_page: u32,
    out_slots: *mut u32,
    out_sub_idx: *mut u32,
    out_page_idx: *mut u32,
    out_valid_count: *mut u32,
    out_hits: *mut u32,
    out_misses: *mut u32,
) -> i32 {
    if raw.is_null() {
        return -22;
    }
    if (raw_count > 0
        && (raw_qsa_ids.is_null()
            || out_slots.is_null()
            || out_sub_idx.is_null()
            || out_page_idx.is_null()))
        || (ssd_page_count > 0 && layer_ssd_pages.is_null())
    {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    let raw_slice = if raw_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(raw_qsa_ids, raw_count as usize) }
    };
    let pages_slice = if ssd_page_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(layer_ssd_pages, ssd_page_count as usize) }
    };
    let slots_slice = if raw_count == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_slots, raw_count as usize) }
    };
    let sub_slice = if raw_count == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_sub_idx, raw_count as usize) }
    };
    let pidx_slice = if raw_count == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_page_idx, raw_count as usize) }
    };
    match eng.plan_and_read_qsa_raw(
        raw_slice,
        pages_slice,
        qsa_per_page as usize,
        slots_slice,
        sub_slice,
        pidx_slice,
    ) {
        Ok((valid_count, hits, misses)) => {
            if !out_valid_count.is_null() {
                unsafe { *out_valid_count = valid_count as u32 };
            }
            if !out_hits.is_null() {
                unsafe { *out_hits = hits as u32 };
            }
            if !out_misses.is_null() {
                unsafe { *out_misses = misses as u32 };
            }
            0
        }
        Err(e) => {
            eprintln!("mfk_engine_plan_and_read_qsa_raw failed: {e}");
            -5
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_prefetch_blocks(
    raw: *mut c_void,
    global_ids: *const u64,
    count: u32,
    out_submitted: *mut u32,
) -> i32 {
    if raw.is_null() || (count > 0 && global_ids.is_null()) {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    let slice = if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(global_ids, count as usize) }
    };
    match eng.prefetch_blocks(slice) {
        Ok(submitted) => {
            if !out_submitted.is_null() {
                unsafe { *out_submitted = submitted as u32 };
            }
            0
        }
        Err(e) => {
            eprintln!("mfk_engine_prefetch_blocks failed: {e}");
            -5
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_prefetch_qsa_raw(
    raw: *mut c_void,
    raw_qsa_ids: *const i32,
    raw_count: u32,
    layer_ssd_pages: *const u64,
    ssd_page_count: u32,
    qsa_per_page: u32,
    out_submitted: *mut u32,
) -> i32 {
    if raw.is_null() || qsa_per_page == 0 {
        return -22;
    }
    if (raw_count > 0 && raw_qsa_ids.is_null()) || (ssd_page_count > 0 && layer_ssd_pages.is_null())
    {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    let raw_slice = if raw_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(raw_qsa_ids, raw_count as usize) }
    };
    let pages_slice = if ssd_page_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(layer_ssd_pages, ssd_page_count as usize) }
    };
    match eng.prefetch_qsa_raw(raw_slice, pages_slice, qsa_per_page as usize) {
        Ok(submitted) => {
            if !out_submitted.is_null() {
                unsafe { *out_submitted = submitted as u32 };
            }
            0
        }
        Err(e) => {
            eprintln!("mfk_engine_prefetch_qsa_raw failed: {e}");
            -5
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_attach_block_to_slot(
    raw: *mut c_void,
    b2s_ptr: *mut u32,
    b2s_len: u32,
) -> i32 {
    if raw.is_null() || (b2s_len > 0 && b2s_ptr.is_null()) {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    match eng.attach_block_to_slot(b2s_ptr, b2s_len as usize) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("mfk_engine_attach_block_to_slot failed: {e}");
            -5
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_ensure_qsa_resident(
    raw: *mut c_void,
    raw_qsa_ids: *const i32,
    raw_count: u32,
    layer_ssd_pages: *const u64,
    ssd_page_count: u32,
    qsa_per_page: u32,
    out_hits: *mut u32,
    out_misses: *mut u32,
) -> i32 {
    if raw.is_null() || qsa_per_page == 0 {
        return -22;
    }
    if (raw_count > 0 && raw_qsa_ids.is_null()) || (ssd_page_count > 0 && layer_ssd_pages.is_null())
    {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    let raw_slice = if raw_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(raw_qsa_ids, raw_count as usize) }
    };
    let pages_slice = if ssd_page_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(layer_ssd_pages, ssd_page_count as usize) }
    };
    match eng.ensure_qsa_resident(raw_slice, pages_slice, qsa_per_page as usize) {
        Ok((hits, misses)) => {
            if !out_hits.is_null() {
                unsafe { *out_hits = hits as u32 };
            }
            if !out_misses.is_null() {
                unsafe { *out_misses = misses as u32 };
            }
            0
        }
        Err(e) => {
            eprintln!("mfk_engine_ensure_qsa_resident failed: {e}");
            -5
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_eviction_count(raw: *const c_void) -> u64 {
    if raw.is_null() {
        return 0;
    }
    let eng = unsafe { &*(raw as *const MacKvEngine) };
    eng.eviction_count()
}

#[no_mangle]
pub extern "C" fn mfk_engine_checkpoint(raw: *mut c_void, full_fsync: i32) -> i32 {
    if raw.is_null() {
        return -22;
    }
    let eng = unsafe { &mut *(raw as *mut MacKvEngine) };
    match eng.checkpoint(full_fsync != 0) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("mfk_engine_checkpoint failed: {e}");
            -5
        }
    }
}

#[no_mangle]
pub extern "C" fn mfk_engine_stats(raw: *const c_void, out_stats: *mut MfkEngineStats) -> i32 {
    if raw.is_null() || out_stats.is_null() {
        return -22;
    }
    let eng = unsafe { &*(raw as *const MacKvEngine) };
    let st = eng.stats();
    unsafe { *out_stats = st };
    0
}
