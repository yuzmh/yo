//===- CPUDevice.cpp - The processor as a device --------------------------===//
//
// Part of the YoPi project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "yopi/Runtime/Device.h"
#include <cstring>
#include "yopi/Support/Error.h"
#include "yopi/Support/Host.h"
#include "yopi/Runtime/ThreadPool.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/Host.h"

using namespace llvm;

namespace yopi {

namespace {

using llvm::orc::LLJIT;

/// Report \p Error as the last error.
void reportLLVMError(Error Error)
{
    (void)reportError("LLVM cannot load a kernel: %s",
            toString(std::move(Error)).c_str());
}

struct CPUCode : LoadedCode {
    std::vector<StepFn *> Steps;
};

struct CPUDevice : Device {
    Heap TheHeap;
    std::unique_ptr<LLJIT> Loader;
    unsigned Loaded = 0;

    CPUDevice();

    void *allocate(size_t Size) final { return TheHeap.allocate(Size); }

    void release(void *Memory, size_t Size) final
    {
        TheHeap.release(Memory, Size);
    }

    LogicalResult write(void *To, const void *From, size_t Size) final
    {
        return copy(To, From, Size);
    }

    LogicalResult read(void *To, const void *From, size_t Size) final
    {
        return copy(To, From, Size);
    }

    LogicalResult copy(void *To, const void *From, size_t Size) final
    {
        memcpy(To, From, Size);
        return success();
    }

    LogicalResult wait() final { return success(); }

    std::unique_ptr<LoadedCode> load(ArrayRef<char> Object,
                               ArrayRef<std::string> Names) final;

    LogicalResult run(LoadedCode &Code, unsigned Step, ArrayRef<void *> Pointers,
            ArrayRef<int64_t> Scalars, StepExtent Extent) final
    {
        // Waking the other threads takes longer than such a step.
        constexpr int64_t Small = 10000;
        StepFn *F = static_cast<CPUCode &>(Code).Steps[Step];

        if (Extent.Work < Small)
            F(Pointers.data(), Scalars.data(), 0, Extent.Units);
        else
            runInParallel(F, Pointers.data(), Scalars.data(), Extent.Units);

        return success();
    }
};

/// Load the functions of the C library for vectors, so that kernels find them.
/// Return whether there are all that LLVM may call.
bool loadVectorMath()
{
#ifdef __GLIBC__
    using sys::DynamicLibrary;

    DynamicLibrary::getPermanentLibrary("libm.so.6");
    auto Library = DynamicLibrary::getPermanentLibrary("libmvec.so.1");

    // These belong to the last ones that were added.
#ifdef __aarch64__
    const char *Name = "_ZGVnN4vv_powf";
#else
    const char *Name = "_ZGVbN4v_tanf";
#endif

    return Library.isValid() && Library.getAddressOfSymbol(Name);
#else
    return false;
#endif
}

CPUDevice::CPUDevice()
{
    StringMap<bool> All = sys::getHostCPUFeatures();
    std::vector<std::string> List;

    for (auto &Entry : All)
        List.push_back((Entry.second ? "+" : "-") + Entry.first().str());
    sort(List);

    Target.IsGPU = false;
    Target.Triple = sys::getProcessTriple();
    Target.CPU = sys::getHostCPUName().str();
    Target.Features = join(List, ",");

    bool Wide = All.lookup("avx512f");
    Target.VectorBits = Wide ? 512 : All.lookup("avx2") ? 256 : 128;
    Target.NumRegisters = Wide || !Triple(Target.Triple).isX86() ? 32 : 16;
    Target.HasVectorMath = loadVectorMath();

    size_t L1Bytes = getCacheSize(1), L2Bytes = getCacheSize(2);
    Target.L1Bytes = L1Bytes ? L1Bytes : 32 << 10;
    Target.L2Bytes = L2Bytes ? L2Bytes : 512 << 10;
    Target.NumCores = unsigned(getNumCores());
}

std::unique_ptr<LoadedCode> CPUDevice::load(ArrayRef<char> Object,
                                ArrayRef<std::string> Names)
{
    if (!Loader) {
        InitializeNativeTarget();
        InitializeNativeTargetAsmPrinter();
        auto Made = orc::LLJITBuilder().create();
        if (!Made)
            return reportLLVMError(Made.takeError()), nullptr;
        Loader = std::move(*Made);
    }

    auto Library = Loader->createJITDylib("kernel" + std::to_string(Loaded++));
    if (!Library)
        return reportLLVMError(Library.takeError()), nullptr;

    // Kernels may call the C library.
    auto Process =
        orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
            Loader->getDataLayout().getGlobalPrefix());
    if (!Process)
        return reportLLVMError(Process.takeError()), nullptr;
    Library->addGenerator(std::move(*Process));

    auto Bytes = MemoryBuffer::getMemBufferCopy(
        StringRef(Object.data(), Object.size()));
    if (auto Error = Loader->addObjectFile(*Library, std::move(Bytes)))
        return reportLLVMError(std::move(Error)), nullptr;

    auto Code = std::make_unique<CPUCode>();
    for (const std::string &Name : Names) {
        auto Found = Loader->lookup(*Library, Name);
        if (!Found)
            return reportLLVMError(Found.takeError()), nullptr;
        Code->Steps.push_back(Found->toPtr<StepFn *>());
    }

    return Code;
}

} // namespace

std::unique_ptr<Device> openCPU()
{
    return std::make_unique<CPUDevice>();
}

} // namespace yopi
