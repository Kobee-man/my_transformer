// ============================================================================
// gpu/probe_opencl.cpp —— OpenCL 可行性探针（gpu-opencl 分支第一步）
// ============================================================================
// 目的：在写任何 GPU 算子之前，先验证三件事——
//   1. MinGW g++ 能编译/链接这段程序；
//   2. 运行时能加载系统的 OpenCL.dll（ICD loader）；
//   3. ICD 能解析到 NVIDIA 驱动，枚举出那块 RTX 4060。
//
// 不需要 CL/cl.h 头文件，也不需要 OpenCL.lib：全部用 LoadLibrary + GetProcAddress
// 在运行时拿函数指针，自己声明最小的类型和函数签名。这样零安装即可试探。
// ============================================================================

#include <windows.h>
#include <cstdio>
#include <cstddef>

// ---- 最小 OpenCL 类型/常量声明（照 cl.h，仅探测所需）----------------------
typedef void*        cl_platform_id;
typedef void*        cl_device_id;
typedef int          cl_int;
typedef unsigned int cl_uint;
typedef unsigned long long cl_ulong;
typedef cl_uint      cl_device_info;
typedef cl_uint      cl_platform_info;
typedef cl_ulong     cl_device_type;

#define CL_SUCCESS                        0
#define CL_DEVICE_TYPE_ALL                0xFFFFFFFFull
#define CL_PLATFORM_NAME                  0x0902
#define CL_DEVICE_NAME                    0x102B
#define CL_DEVICE_GLOBAL_MEM_SIZE         0x101F
#define CL_DEVICE_MAX_COMPUTE_UNITS       0x1002
#define CL_DEVICE_MAX_CLOCK_FREQUENCY     0x100C

// ---- 函数指针类型 ----------------------------------------------------------
typedef cl_int (*pfn_clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
typedef cl_int (*pfn_clGetPlatformInfo)(cl_platform_id, cl_platform_info, size_t, void*, size_t*);
typedef cl_int (*pfn_clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
typedef cl_int (*pfn_clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void*, size_t*);

int main() {
    HMODULE dll = LoadLibraryA("OpenCL.dll");
    if (!dll) { printf("FAIL: 无法加载 OpenCL.dll\n"); return 1; }
    printf("OK: OpenCL.dll 已加载\n");

    auto clGetPlatformIDs  = (pfn_clGetPlatformIDs)  GetProcAddress(dll, "clGetPlatformIDs");
    auto clGetPlatformInfo = (pfn_clGetPlatformInfo) GetProcAddress(dll, "clGetPlatformInfo");
    auto clGetDeviceIDs    = (pfn_clGetDeviceIDs)    GetProcAddress(dll, "clGetDeviceIDs");
    auto clGetDeviceInfo   = (pfn_clGetDeviceInfo)   GetProcAddress(dll, "clGetDeviceInfo");
    if (!clGetPlatformIDs || !clGetDeviceIDs || !clGetDeviceInfo || !clGetPlatformInfo) {
        printf("FAIL: 缺少 OpenCL 函数符号\n"); return 1;
    }
    printf("OK: 函数符号解析成功\n");

    cl_uint nplat = 0;
    if (clGetPlatformIDs(0, nullptr, &nplat) != CL_SUCCESS || nplat == 0) {
        printf("FAIL: 没有 OpenCL 平台（ICD 未注册或无驱动）\n"); return 1;
    }
    printf("OK: 找到 %u 个 OpenCL 平台\n", nplat);

    cl_platform_id plats[8];
    if (nplat > 8) nplat = 8;
    clGetPlatformIDs(nplat, plats, nullptr);

    char buf[1024];
    for (cl_uint i = 0; i < nplat; ++i) {
        clGetPlatformInfo(plats[i], CL_PLATFORM_NAME, sizeof(buf), buf, nullptr);
        printf("\n平台 %u: %s\n", i, buf);

        cl_uint ndev = 0;
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_ALL, 0, nullptr, &ndev) != CL_SUCCESS || ndev == 0) {
            printf("  (无设备)\n"); continue;
        }
        cl_device_id devs[8];
        if (ndev > 8) ndev = 8;
        clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_ALL, ndev, devs, nullptr);
        for (cl_uint d = 0; d < ndev; ++d) {
            clGetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(buf), buf, nullptr);
            cl_ulong mem = 0; clGetDeviceInfo(devs[d], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem), &mem, nullptr);
            cl_uint cu = 0;   clGetDeviceInfo(devs[d], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, nullptr);
            cl_uint mhz = 0;  clGetDeviceInfo(devs[d], CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(mhz), &mhz, nullptr);
            printf("  设备 %u: %s\n", d, buf);
            printf("    显存 %.1f GB, 计算单元 %u, 频率 %u MHz\n",
                   mem / (1024.0 * 1024.0 * 1024.0), cu, mhz);
        }
    }

    FreeLibrary(dll);
    printf("\n=== OpenCL 可用，可以继续做 GPU 算子 ===\n");
    return 0;
}
