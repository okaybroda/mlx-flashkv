#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static const char* kMslSource = R"(
#include <metal_stdlib>
using namespace metal;

kernel void dummy_layer_compute(
    device float* buf [[buffer(0)]],
    constant uint& iters [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    float x = buf[tid] + 1.0f;
    float a = 1.00001f;
    float b = 0.99999f;
    for (uint i = 0; i < iters; ++i) {
        x = fma(x, a, 0.0001f);
        x = fma(x, b, -0.0001f);
    }
    buf[tid] = x;
}

kernel void verify_kv_blocks(
    device const uchar* kv_pool [[buffer(0)]],
    device const ulong* dst_offsets [[buffer(1)]],
    device const ulong2* expected_tags [[buffer(2)]],
    constant uint& block_bytes [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    device atomic_uint* err_count [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= count) return;
    ulong base = dst_offsets[tid];
    ulong2 expected = expected_tags[tid];
    device const ulong* head = (device const ulong*)(kv_pool + base);
    device const ulong* tail = (device const ulong*)(kv_pool + base + (ulong)(block_bytes - 8));
    if (*head != expected.x || *tail != expected.y) {
        atomic_fetch_add_explicit(err_count, 1u, memory_order_relaxed);
    }
}
)";

static constexpr uint32_t kMaxVerifyBlocks = 4096;
static constexpr uint32_t kDummyThreads = 16384; // 64 KiB float buffer

struct MfkMetalCtx {
    id<MTLDevice> device;
    id<MTLCommandQueue> cmdQueue;
    id<MTLIOCommandQueue> ioQueue;
    id<MTLComputePipelineState> dummyPso;
    id<MTLComputePipelineState> verifyPso;
    id<MTLBuffer> dummyBuf;
    id<MTLBuffer> verifyOffsetsBuf;
    id<MTLBuffer> verifyTagsBuf;
    id<MTLBuffer> verifyErrBuf;
};

struct MfkIoToken {
    std::vector<id<MTLIOCommandBuffer>> cbs;
};

struct MfkGpuToken {
    id<MTLCommandBuffer> cb;
};

extern "C" {

void* mfk_metal_ctx_create(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "mfk_metal_ctx_create: MTLCreateSystemDefaultDevice returned nil\n");
            return nullptr;
        }
        id<MTLCommandQueue> cmdQueue = [device newCommandQueue];
        if (!cmdQueue) {
            std::fprintf(stderr, "mfk_metal_ctx_create: newCommandQueue failed\n");
            return nullptr;
        }

        MTLIOCommandQueueDescriptor* ioDesc = [[MTLIOCommandQueueDescriptor alloc] init];
        ioDesc.type = MTLIOCommandQueueTypeConcurrent;
        ioDesc.priority = MTLIOPriorityHigh;
        ioDesc.maxCommandBufferCount = 64;
        NSError* err = nil;
        id<MTLIOCommandQueue> ioQueue = [device newIOCommandQueueWithDescriptor:ioDesc error:&err];
        if (!ioQueue) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                std::fprintf(stderr, "mfk_metal_ctx_create: MTLIOCommandQueue unavailable (%s); continuing without MTLIO\n",
                             err ? err.localizedDescription.UTF8String : "unknown");
            }
        }

        NSString* src = [NSString stringWithUTF8String:kMslSource];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            std::fprintf(stderr, "mfk_metal_ctx_create: MSL compile failed: %s\n",
                         err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }

        id<MTLFunction> dummyFn = [lib newFunctionWithName:@"dummy_layer_compute"];
        id<MTLFunction> verifyFn = [lib newFunctionWithName:@"verify_kv_blocks"];
        if (!dummyFn || !verifyFn) {
            std::fprintf(stderr, "mfk_metal_ctx_create: missing MSL kernel functions\n");
            return nullptr;
        }

        id<MTLComputePipelineState> dummyPso = [device newComputePipelineStateWithFunction:dummyFn error:&err];
        if (!dummyPso) {
            std::fprintf(stderr, "mfk_metal_ctx_create: dummyPso failed: %s\n",
                         err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }

        id<MTLComputePipelineState> verifyPso = [device newComputePipelineStateWithFunction:verifyFn error:&err];
        if (!verifyPso) {
            std::fprintf(stderr, "mfk_metal_ctx_create: verifyPso failed: %s\n",
                         err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }

        id<MTLBuffer> dummyBuf = [device newBufferWithLength:kDummyThreads * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
        if (dummyBuf) {
            std::memset(dummyBuf.contents, 0, kDummyThreads * sizeof(float));
        }
        id<MTLBuffer> verifyOffsetsBuf = [device newBufferWithLength:kMaxVerifyBlocks * sizeof(uint64_t)
                                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> verifyTagsBuf = [device newBufferWithLength:kMaxVerifyBlocks * 2 * sizeof(uint64_t)
                                                         options:MTLResourceStorageModeShared];
        id<MTLBuffer> verifyErrBuf = [device newBufferWithLength:sizeof(uint32_t)
                                                        options:MTLResourceStorageModeShared];

        if (!dummyBuf || !verifyOffsetsBuf || !verifyTagsBuf || !verifyErrBuf) {
            std::fprintf(stderr, "mfk_metal_ctx_create: scratch buffer allocation failed\n");
            return nullptr;
        }

        MfkMetalCtx* ctx = new MfkMetalCtx{
            device, cmdQueue, ioQueue, dummyPso, verifyPso,
            dummyBuf, verifyOffsetsBuf, verifyTagsBuf, verifyErrBuf
        };
        return static_cast<void*>(ctx);
    }
}

void mfk_metal_ctx_destroy(void* raw_ctx) {
    if (!raw_ctx) return;
    @autoreleasepool {
        MfkMetalCtx* ctx = static_cast<MfkMetalCtx*>(raw_ctx);
        delete ctx;
    }
}

int32_t mfk_metal_device_name(void* raw_ctx, char* out_buf, size_t cap) {
    if (!raw_ctx || !out_buf || cap == 0) return -1;
    @autoreleasepool {
        MfkMetalCtx* ctx = static_cast<MfkMetalCtx*>(raw_ctx);
        const char* name = ctx->device.name.UTF8String;
        if (!name) return -1;
        std::snprintf(out_buf, cap, "%s", name);
        return 0;
    }
}

void* mfk_buf_alloc_shared(void* raw_ctx, size_t bytes) {
    if (!raw_ctx || bytes == 0) return nullptr;
    @autoreleasepool {
        MfkMetalCtx* ctx = static_cast<MfkMetalCtx*>(raw_ctx);
        id<MTLBuffer> buf = [ctx->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) return nullptr;
        return (__bridge_retained void*)buf;
    }
}

void mfk_buf_free(void* raw_buf) {
    if (!raw_buf) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)raw_buf;
        (void)buf;
    }
}

uint8_t* mfk_buf_ptr(void* raw_buf) {
    if (!raw_buf) return nullptr;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)raw_buf;
    return static_cast<uint8_t*>(buf.contents);
}

void* mfk_io_file_open(void* raw_ctx, const char* path_cstr) {
    if (!raw_ctx || !path_cstr) return nullptr;
    @autoreleasepool {
        MfkMetalCtx* ctx = static_cast<MfkMetalCtx*>(raw_ctx);
        NSString* nsPath = [NSString stringWithUTF8String:path_cstr];
        if (!nsPath) return nullptr;
        NSURL* url = [NSURL fileURLWithPath:nsPath];
        NSError* err = nil;
        id<MTLIOFileHandle> fh = [ctx->device newIOFileHandleWithURL:url error:&err];
        if (!fh) {
            std::fprintf(stderr, "mfk_io_file_open(%s) failed: %s\n", path_cstr,
                         err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }
        return (__bridge_retained void*)fh;
    }
}

void mfk_io_file_close(void* raw_fh) {
    if (!raw_fh) return;
    @autoreleasepool {
        id<MTLIOFileHandle> fh = (__bridge_transfer id<MTLIOFileHandle>)raw_fh;
        (void)fh;
    }
}

void* mfk_mtlio_submit_async(
    void* raw_ctx,
    void* raw_fh,
    void* raw_dst_buf,
    const uint64_t* file_offsets,
    const uint64_t* dst_offsets,
    uint32_t block_bytes,
    uint32_t count,
    uint32_t num_cbs)
{
    if (!raw_ctx || !raw_fh || !raw_dst_buf || !file_offsets || !dst_offsets || count == 0) {
        return nullptr;
    }
    @autoreleasepool {
        MfkMetalCtx* ctx = static_cast<MfkMetalCtx*>(raw_ctx);
        if (!ctx->ioQueue) {
            return nullptr;
        }
        id<MTLIOFileHandle> fh = (__bridge id<MTLIOFileHandle>)raw_fh;
        id<MTLBuffer> dstBuf = (__bridge id<MTLBuffer>)raw_dst_buf;

        uint32_t actual_cbs = num_cbs == 0 ? 1 : num_cbs;
        if (actual_cbs > count) actual_cbs = count;
        if (actual_cbs > 32) actual_cbs = 32;

        MfkIoToken* tok = new MfkIoToken();
        tok->cbs.reserve(actual_cbs);

        uint32_t per_cb = (count + actual_cbs - 1) / actual_cbs;
        for (uint32_t c = 0; c < actual_cbs; ++c) {
            uint32_t start = c * per_cb;
            if (start >= count) break;
            uint32_t end = start + per_cb;
            if (end > count) end = count;

            id<MTLIOCommandBuffer> cb = [ctx->ioQueue commandBuffer];
            if (!cb) {
                delete tok;
                return nullptr;
            }
            for (uint32_t i = start; i < end; ++i) {
                [cb loadBuffer:dstBuf
                        offset:static_cast<NSUInteger>(dst_offsets[i])
                          size:static_cast<NSUInteger>(block_bytes)
                  sourceHandle:fh
            sourceHandleOffset:static_cast<NSUInteger>(file_offsets[i])];
            }
            [cb commit];
            tok->cbs.push_back(cb);
        }
        return static_cast<void*>(tok);
    }
}

int32_t mfk_mtlio_wait(void* raw_tok) {
    if (!raw_tok) return -1;
    @autoreleasepool {
        MfkIoToken* tok = static_cast<MfkIoToken*>(raw_tok);
        int32_t rc = 0;
        for (id<MTLIOCommandBuffer> cb : tok->cbs) {
            [cb waitUntilCompleted];
            if (cb.status != MTLIOStatusComplete) {
                rc = -2;
            }
        }
        delete tok;
        return rc;
    }
}

int32_t mfk_mtlio_read_batch(
    void* raw_ctx,
    void* raw_fh,
    void* raw_dst_buf,
    const uint64_t* file_offsets,
    const uint64_t* dst_offsets,
    uint32_t block_bytes,
    uint32_t count,
    uint32_t num_cbs)
{
    void* tok = mfk_mtlio_submit_async(raw_ctx, raw_fh, raw_dst_buf, file_offsets, dst_offsets,
                                       block_bytes, count, num_cbs);
    if (!tok) return -1;
    return mfk_mtlio_wait(tok);
}

void* mfk_gpu_dummy_submit(void* raw_ctx, uint32_t work_iters) {
    if (!raw_ctx) return nullptr;
    @autoreleasepool {
        MfkMetalCtx* ctx = static_cast<MfkMetalCtx*>(raw_ctx);
        id<MTLCommandBuffer> cb = [ctx->cmdQueue commandBuffer];
        if (!cb) return nullptr;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->dummyPso];
        [enc setBuffer:ctx->dummyBuf offset:0 atIndex:0];
        [enc setBytes:&work_iters length:sizeof(uint32_t) atIndex:1];

        NSUInteger tgWidth = std::min<NSUInteger>(ctx->dummyPso.maxTotalThreadsPerThreadgroup, 256);
        MTLSize gridSize = MTLSizeMake(kDummyThreads, 1, 1);
        MTLSize tgSize = MTLSizeMake(tgWidth, 1, 1);
        [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
        [enc endEncoding];
        [cb commit];

        MfkGpuToken* tok = new MfkGpuToken{cb};
        return static_cast<void*>(tok);
    }
}

int32_t mfk_gpu_dummy_wait(void* raw_tok, uint64_t* out_gpu_ns) {
    if (!raw_tok) return -1;
    @autoreleasepool {
        MfkGpuToken* tok = static_cast<MfkGpuToken*>(raw_tok);
        [tok->cb waitUntilCompleted];
        int32_t rc = (tok->cb.status == MTLCommandBufferStatusCompleted) ? 0 : -2;
        if (out_gpu_ns) {
            CFTimeInterval dt = tok->cb.GPUEndTime - tok->cb.GPUStartTime;
            *out_gpu_ns = (dt > 0.0) ? static_cast<uint64_t>(dt * 1e9) : 0;
        }
        delete tok;
        return rc;
    }
}

int32_t mfk_gpu_verify_kv_blocks(
    void* raw_ctx,
    void* raw_kv_buf,
    const uint64_t* dst_offsets,
    const uint64_t* expected_tags,
    uint32_t block_bytes,
    uint32_t count,
    uint32_t* out_errors)
{
    if (!raw_ctx || !raw_kv_buf || !dst_offsets || !expected_tags || !out_errors) return -1;
    if (count == 0) {
        *out_errors = 0;
        return 0;
    }
    if (count > kMaxVerifyBlocks) return -3;

    @autoreleasepool {
        MfkMetalCtx* ctx = static_cast<MfkMetalCtx*>(raw_ctx);
        id<MTLBuffer> kvBuf = (__bridge id<MTLBuffer>)raw_kv_buf;

        std::memcpy(ctx->verifyOffsetsBuf.contents, dst_offsets, count * sizeof(uint64_t));
        std::memcpy(ctx->verifyTagsBuf.contents, expected_tags, count * 2 * sizeof(uint64_t));
        uint32_t zero = 0;
        std::memcpy(ctx->verifyErrBuf.contents, &zero, sizeof(uint32_t));

        id<MTLCommandBuffer> cb = [ctx->cmdQueue commandBuffer];
        if (!cb) return -1;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->verifyPso];
        [enc setBuffer:kvBuf offset:0 atIndex:0];
        [enc setBuffer:ctx->verifyOffsetsBuf offset:0 atIndex:1];
        [enc setBuffer:ctx->verifyTagsBuf offset:0 atIndex:2];
        [enc setBytes:&block_bytes length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&count length:sizeof(uint32_t) atIndex:4];
        [enc setBuffer:ctx->verifyErrBuf offset:0 atIndex:5];

        NSUInteger tgWidth = std::min<NSUInteger>(ctx->verifyPso.maxTotalThreadsPerThreadgroup, 64);
        if (tgWidth > count) tgWidth = count;
        [enc dispatchThreads:MTLSizeMake(count, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(tgWidth, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (cb.status != MTLCommandBufferStatusCompleted) return -2;
        uint32_t errs = 0;
        std::memcpy(&errs, ctx->verifyErrBuf.contents, sizeof(uint32_t));
        *out_errors = errs;
        return 0;
    }
}

int32_t mfk_gpu_run_dummy_and_verify(
    void* raw_ctx,
    uint32_t work_iters,
    void* raw_kv_buf,
    const uint64_t* dst_offsets,
    const uint64_t* expected_tags,
    uint32_t block_bytes,
    uint32_t count,
    uint64_t* out_gpu_ns,
    uint32_t* out_errors)
{
    void* tok = mfk_gpu_dummy_submit(raw_ctx, work_iters);
    if (!tok) return -1;
    int32_t rc1 = mfk_gpu_dummy_wait(tok, out_gpu_ns);
    if (rc1 != 0) return rc1;
    return mfk_gpu_verify_kv_blocks(raw_ctx, raw_kv_buf, dst_offsets, expected_tags,
                                    block_bytes, count, out_errors);
}

} // extern "C"
