// ============================================================================
// gpu/cl_runtime.h —— OpenCL 运行时封装（动态加载，零头文件零 import 库）
// ============================================================================
// 探针（probe_opencl.cpp）证明了：运行时 LoadLibrary("OpenCL.dll") + GetProcAddress
// 就能调 OpenCL，不用装 CUDA Toolkit、不用 cl.h、不用 OpenCL.lib。这里把这套做法
// 扩成一个可用的最小运行时：
//   - 自己声明用到的 OpenCL 类型/常量/函数签名（照 Khronos cl.h，仅取所需）。
//   - 首次使用时加载 DLL、解析全部函数指针（ClApi 单例）。
//   - RAII 包装 context / queue / program / kernel / buffer，出作用域自动释放。
//
// 只覆盖做 GEMM 等算子需要的 API 子集；后续要新功能再往 ClApi 加符号即可。
// 延续项目"零依赖、自己声明"的一贯风格。
// ============================================================================

#pragma once

#include <windows.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <stdexcept>

namespace ttr { namespace cl {

// ---- 最小 OpenCL 类型 ------------------------------------------------------
typedef void*              cl_platform_id;
typedef void*              cl_device_id;
typedef void*              cl_context;
typedef void*              cl_command_queue;
typedef void*              cl_mem;
typedef void*              cl_program;
typedef void*              cl_kernel;
typedef void*              cl_event;
typedef std::int32_t       cl_int;
typedef std::uint32_t      cl_uint;
typedef std::uint64_t      cl_ulong;
typedef std::uint64_t      cl_bitfield;
typedef cl_bitfield        cl_mem_flags;
typedef cl_bitfield        cl_device_type;
typedef cl_uint            cl_bool;
typedef cl_uint            cl_program_build_info;
typedef cl_uint            cl_device_info;
typedef intptr_t           cl_context_properties;

// ---- 常量（取自 cl.h）------------------------------------------------------
#define TTR_CL_SUCCESS                    0
#define TTR_CL_DEVICE_TYPE_GPU            (1 << 2)
#define TTR_CL_DEVICE_TYPE_ALL            0xFFFFFFFF
#define TTR_CL_MEM_READ_WRITE             (1 << 0)
#define TTR_CL_MEM_READ_ONLY              (1 << 2)
#define TTR_CL_MEM_WRITE_ONLY             (1 << 1)
#define TTR_CL_TRUE                       1
#define TTR_CL_FALSE                      0
#define TTR_CL_PROGRAM_BUILD_LOG          0x1183
#define TTR_CL_DEVICE_NAME                0x102B

// ---- 函数指针签名 ----------------------------------------------------------
typedef cl_int (*fn_clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
typedef cl_int (*fn_clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
typedef cl_int (*fn_clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*);
typedef cl_context (*fn_clCreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*,
                                         void*, void*, cl_int*);
typedef cl_command_queue (*fn_clCreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int*);
typedef cl_mem (*fn_clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*);
typedef cl_program (*fn_clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
typedef cl_int (*fn_clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
typedef cl_int (*fn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*);
typedef cl_kernel (*fn_clCreateKernel)(cl_program, const char*, cl_int*);
typedef cl_int (*fn_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
typedef cl_int (*fn_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*,
                                            const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
typedef cl_int (*fn_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*,
                                         cl_uint, const cl_event*, cl_event*);
typedef cl_int (*fn_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*,
                                          cl_uint, const cl_event*, cl_event*);
typedef cl_int (*fn_clFinish)(cl_command_queue);
typedef cl_int (*fn_clReleaseMemObject)(cl_mem);
typedef cl_int (*fn_clReleaseKernel)(cl_kernel);
typedef cl_int (*fn_clReleaseProgram)(cl_program);
typedef cl_int (*fn_clReleaseCommandQueue)(cl_command_queue);
typedef cl_int (*fn_clReleaseContext)(cl_context);

// ---- 函数指针表：加载 DLL 后一次性解析 -------------------------------------
struct ClApi {
    HMODULE dll = nullptr;
    fn_clGetPlatformIDs           clGetPlatformIDs = nullptr;
    fn_clGetDeviceIDs             clGetDeviceIDs = nullptr;
    fn_clGetDeviceInfo            clGetDeviceInfo = nullptr;
    fn_clCreateContext            clCreateContext = nullptr;
    fn_clCreateCommandQueue       clCreateCommandQueue = nullptr;
    fn_clCreateBuffer             clCreateBuffer = nullptr;
    fn_clCreateProgramWithSource  clCreateProgramWithSource = nullptr;
    fn_clBuildProgram             clBuildProgram = nullptr;
    fn_clGetProgramBuildInfo      clGetProgramBuildInfo = nullptr;
    fn_clCreateKernel             clCreateKernel = nullptr;
    fn_clSetKernelArg             clSetKernelArg = nullptr;
    fn_clEnqueueNDRangeKernel     clEnqueueNDRangeKernel = nullptr;
    fn_clEnqueueReadBuffer        clEnqueueReadBuffer = nullptr;
    fn_clEnqueueWriteBuffer       clEnqueueWriteBuffer = nullptr;
    fn_clFinish                   clFinish = nullptr;
    fn_clReleaseMemObject         clReleaseMemObject = nullptr;
    fn_clReleaseKernel            clReleaseKernel = nullptr;
    fn_clReleaseProgram           clReleaseProgram = nullptr;
    fn_clReleaseCommandQueue      clReleaseCommandQueue = nullptr;
    fn_clReleaseContext           clReleaseContext = nullptr;

    void load() {
        dll = LoadLibraryA("OpenCL.dll");
        if (!dll) throw std::runtime_error("无法加载 OpenCL.dll");
        auto get = [&](const char* name) -> void* {
            void* p = (void*)GetProcAddress(dll, name);
            if (!p) throw std::runtime_error(std::string("缺少 OpenCL 符号: ") + name);
            return p;
        };
        clGetPlatformIDs          = (fn_clGetPlatformIDs)          get("clGetPlatformIDs");
        clGetDeviceIDs            = (fn_clGetDeviceIDs)            get("clGetDeviceIDs");
        clGetDeviceInfo           = (fn_clGetDeviceInfo)           get("clGetDeviceInfo");
        clCreateContext           = (fn_clCreateContext)           get("clCreateContext");
        clCreateCommandQueue      = (fn_clCreateCommandQueue)      get("clCreateCommandQueue");
        clCreateBuffer            = (fn_clCreateBuffer)            get("clCreateBuffer");
        clCreateProgramWithSource = (fn_clCreateProgramWithSource) get("clCreateProgramWithSource");
        clBuildProgram            = (fn_clBuildProgram)            get("clBuildProgram");
        clGetProgramBuildInfo     = (fn_clGetProgramBuildInfo)     get("clGetProgramBuildInfo");
        clCreateKernel            = (fn_clCreateKernel)            get("clCreateKernel");
        clSetKernelArg            = (fn_clSetKernelArg)            get("clSetKernelArg");
        clEnqueueNDRangeKernel    = (fn_clEnqueueNDRangeKernel)    get("clEnqueueNDRangeKernel");
        clEnqueueReadBuffer       = (fn_clEnqueueReadBuffer)       get("clEnqueueReadBuffer");
        clEnqueueWriteBuffer      = (fn_clEnqueueWriteBuffer)      get("clEnqueueWriteBuffer");
        clFinish                  = (fn_clFinish)                  get("clFinish");
        clReleaseMemObject        = (fn_clReleaseMemObject)        get("clReleaseMemObject");
        clReleaseKernel           = (fn_clReleaseKernel)           get("clReleaseKernel");
        clReleaseProgram          = (fn_clReleaseProgram)          get("clReleaseProgram");
        clReleaseCommandQueue     = (fn_clReleaseCommandQueue)     get("clReleaseCommandQueue");
        clReleaseContext          = (fn_clReleaseContext)          get("clReleaseContext");
    }
};

inline ClApi& api() {
    static ClApi a;
    if (!a.dll) a.load();
    return a;
}

inline void check(cl_int err, const char* what) {
    if (err != TTR_CL_SUCCESS)
        throw std::runtime_error(std::string("OpenCL 错误 ") + std::to_string(err) + " @ " + what);
}

// ----------------------------------------------------------------------------
// Device：选第一块 GPU，建 context + queue。RAII 释放。
// ----------------------------------------------------------------------------
class Device {
public:
    Device() {
        ClApi& a = api();
        cl_uint nplat = 0;
        check(a.clGetPlatformIDs(0, nullptr, &nplat), "GetPlatformIDs count");
        if (nplat == 0) throw std::runtime_error("无 OpenCL 平台");
        std::vector<cl_platform_id> plats(nplat);
        check(a.clGetPlatformIDs(nplat, plats.data(), nullptr), "GetPlatformIDs");

        // 找第一块 GPU 设备
        for (cl_uint i = 0; i < nplat && !dev_; ++i) {
            cl_uint ndev = 0;
            if (a.clGetDeviceIDs(plats[i], TTR_CL_DEVICE_TYPE_GPU, 0, nullptr, &ndev) != TTR_CL_SUCCESS || ndev == 0)
                continue;
            std::vector<cl_device_id> devs(ndev);
            a.clGetDeviceIDs(plats[i], TTR_CL_DEVICE_TYPE_GPU, ndev, devs.data(), nullptr);
            dev_ = devs[0];
        }
        if (!dev_) throw std::runtime_error("无 GPU 设备");

        char name[256] = {0};
        a.clGetDeviceInfo(dev_, TTR_CL_DEVICE_NAME, sizeof(name), name, nullptr);
        name_ = name;

        cl_int err = 0;
        ctx_ = a.clCreateContext(nullptr, 1, &dev_, nullptr, nullptr, &err);
        check(err, "CreateContext");
        queue_ = a.clCreateCommandQueue(ctx_, dev_, 0, &err);
        check(err, "CreateCommandQueue");
    }
    ~Device() {
        ClApi& a = api();
        if (queue_) a.clReleaseCommandQueue(queue_);
        if (ctx_)   a.clReleaseContext(ctx_);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    cl_device_id      device() const { return dev_; }
    cl_context        context() const { return ctx_; }
    cl_command_queue  queue() const { return queue_; }
    const std::string& name() const { return name_; }
    void finish() { api().clFinish(queue_); }

private:
    cl_device_id     dev_ = nullptr;
    cl_context       ctx_ = nullptr;
    cl_command_queue queue_ = nullptr;
    std::string      name_;
};

// ----------------------------------------------------------------------------
// Buffer：设备内存 + 读写。
// ----------------------------------------------------------------------------
class Buffer {
public:
    Buffer(Device& d, size_t bytes, cl_mem_flags flags = TTR_CL_MEM_READ_WRITE)
        : dev_(&d), bytes_(bytes) {
        cl_int err = 0;
        mem_ = api().clCreateBuffer(d.context(), flags, bytes, nullptr, &err);
        check(err, "CreateBuffer");
    }
    ~Buffer() { if (mem_) api().clReleaseMemObject(mem_); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& o) noexcept : dev_(o.dev_), mem_(o.mem_), bytes_(o.bytes_) { o.mem_ = nullptr; }

    void write(const void* host, size_t bytes) {
        check(api().clEnqueueWriteBuffer(dev_->queue(), mem_, TTR_CL_TRUE, 0, bytes, host, 0, nullptr, nullptr),
              "WriteBuffer");
    }
    void read(void* host, size_t bytes) {
        check(api().clEnqueueReadBuffer(dev_->queue(), mem_, TTR_CL_TRUE, 0, bytes, host, 0, nullptr, nullptr),
              "ReadBuffer");
    }
    cl_mem mem() const { return mem_; }
    size_t bytes() const { return bytes_; }

private:
    Device* dev_;
    cl_mem  mem_ = nullptr;
    size_t  bytes_ = 0;
};

// ----------------------------------------------------------------------------
// Program：编译 .cl 源码字符串。构建失败时抛出编译日志（GPU kernel 调试关键）。
// ----------------------------------------------------------------------------
class Program {
public:
    Program(Device& d, const std::string& src, const std::string& options = "") : dev_(&d) {
        ClApi& a = api();
        const char* csrc = src.c_str();
        size_t len = src.size();
        cl_int err = 0;
        prog_ = a.clCreateProgramWithSource(d.context(), 1, &csrc, &len, &err);
        check(err, "CreateProgramWithSource");
        cl_device_id dev = d.device();
        err = a.clBuildProgram(prog_, 1, &dev, options.empty() ? nullptr : options.c_str(), nullptr, nullptr);
        if (err != TTR_CL_SUCCESS) {
            size_t log_size = 0;
            a.clGetProgramBuildInfo(prog_, dev, TTR_CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
            std::string log(log_size, '\0');
            a.clGetProgramBuildInfo(prog_, dev, TTR_CL_PROGRAM_BUILD_LOG, log_size, &log[0], nullptr);
            throw std::runtime_error("OpenCL kernel 编译失败:\n" + log);
        }
    }
    ~Program() { if (prog_) api().clReleaseProgram(prog_); }
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;

    cl_kernel kernel(const char* name) {
        cl_int err = 0;
        cl_kernel k = api().clCreateKernel(prog_, name, &err);
        check(err, "CreateKernel");
        return k;
    }

private:
    Device* dev_;
    cl_program prog_ = nullptr;
};

// ----------------------------------------------------------------------------
// Kernel：设参数 + 派发（1D/2D global/local range）。RAII 释放。
// ----------------------------------------------------------------------------
class Kernel {
public:
    Kernel(Program& p, const char* name) : k_(p.kernel(name)) {}
    ~Kernel() { if (k_) api().clReleaseKernel(k_); }
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    void arg(cl_uint idx, const Buffer& b) {
        cl_mem m = b.mem();
        check(api().clSetKernelArg(k_, idx, sizeof(cl_mem), &m), "SetKernelArg(buf)");
    }
    template <typename T>
    void arg(cl_uint idx, T value) {
        check(api().clSetKernelArg(k_, idx, sizeof(T), &value), "SetKernelArg(val)");
    }

    // 2D 派发。local 传 nullptr 让驱动自选。
    void run2d(Device& d, size_t gx, size_t gy, size_t lx = 0, size_t ly = 0) {
        size_t global[2] = {gx, gy};
        size_t local[2]  = {lx, ly};
        check(api().clEnqueueNDRangeKernel(d.queue(), k_, 2, nullptr, global,
              (lx && ly) ? local : nullptr, 0, nullptr, nullptr), "EnqueueNDRange");
    }

private:
    cl_kernel k_ = nullptr;
};

}}  // namespace ttr::cl
