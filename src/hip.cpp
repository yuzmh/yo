/* The functions of HIP, the runtime of ROCm.
   SPDX-License-Identifier: MIT  */

#include "hip.h"

#include <cstdlib>
#include <cstring>

#include "err.h"

namespace yo {

namespace {

/* The code for a computer without a GPU.  */
constexpr int hipnodevice = 100;

/* HIP, or the reason why there is none.  */
struct Opened {
    Hip hip = {};
    std::string error;

    Opened();

    void find(Library &l);
    bool start(int code);
};

/* Look up all functions in L.  */
void Opened::find(Library &l)
{
    l.find(hip.init, "hipInit");
    l.find(hip.getdevicecount, "hipGetDeviceCount");
    l.find(hip.getdevice, "hipGetDevice");
    l.find(hip.setdevice, "hipSetDevice");
    l.find(hip.getattribute, "hipDeviceGetAttribute");
    l.find(hip.getproperties, "hipGetDevicePropertiesR0600");

    l.find(hip.malloc, "hipMalloc");
    l.find(hip.free, "hipFree");
    l.find(hip.hostmalloc, "hipHostMalloc");
    l.find(hip.hostfree, "hipHostFree");

    l.find(hip.upload, "hipMemcpyHtoDAsync");
    l.find(hip.download, "hipMemcpyDtoHAsync");
    l.find(hip.copy, "hipMemcpyDtoDAsync");

    l.find(hip.newstream, "hipStreamCreateWithFlags");
    l.find(hip.freestream, "hipStreamDestroy");
    l.find(hip.waitstream, "hipStreamSynchronize");

    l.find(hip.newevent, "hipEventCreateWithFlags");
    l.find(hip.freeevent, "hipEventDestroy");
    l.find(hip.record, "hipEventRecord");
    l.find(hip.waitevent, "hipEventSynchronize");

    l.find(hip.loadmodule, "hipModuleLoadData");
    l.find(hip.freemodule, "hipModuleUnload");
    l.find(hip.getfunction, "hipModuleGetFunction");
    l.find(hip.launch, "hipModuleLaunchKernel");
    l.find(hip.errortext, "hipGetErrorString");
}

/* Return whether CODE is not an error.  */
bool Opened::start(int code)
{
    if (!code)
        return true;

    const char *text = hip.errortext(code);
    error = std::string("HIP does not start: ") + (text ? text : "?");
    if (code == hipnodevice)
        error += "; is there a GPU, and may this user open /dev/kfd?";

    return false;
}

Opened::Opened()
{
    Library library({
#ifdef _WIN32
        "amdhip64_7.dll", "amdhip64_6.dll"
#else
        "libamdhip64.so.7", "libamdhip64.so.6"
#endif
    });

    if (library.error.empty())
        find(library);

    if (!library.error.empty()) {
        error = "cannot open HIP, the runtime of ROCm: " + library.error;
        return;
    }

    if (start(hip.init(0)))
        start(hip.getdevicecount(&hip.count));
}

} // namespace

Library::Library(llvm::ArrayRef<const char *> names)
{
#ifdef __APPLE__
    error = "ROCm does not exist for macOS";
    return;
#endif

    /* The folder that the user wants comes first.  Then come the places of the
       system, where a library that this process has already is found again.  */
    if (const char *root = getenv("ROCM_PATH")) {
        for (const char *name : names) {
            if (open(std::string(root) + "/lib/" + name) ||
                open(std::string(root) + "/bin/" + name))
                return;
        }
    }

    /* What follows tells more than a wrong folder.  */
    error.clear();

    for (const char *name : names) {
        if (open(name))
            return;
    }

    for (const char *name : names) {
        if (open(std::string("/opt/rocm/lib/") + name))
            return;
    }
}

/* Open the library PATH.  Return whether it worked.  */
bool Library::open(const std::string &path)
{
    std::string text;

    library = llvm::sys::DynamicLibrary::getLibrary(path.c_str(), &text);

    if (library.isValid())
        error.clear();
    else if (error.empty())
        error = text;

    return library.isValid();
}

/* Return the address of the function NAME.  */
void *Library::address(const char *name)
{
    void *found = library.getAddressOfSymbol(name);

    if (!found && error.empty())
        error = std::string("this version of ROCm has no ") + name;

    return found;
}

int Hip::check(int code, const char *what) const
{
    if (!code)
        return 0;

    const char *text = errortext(code);

    return yo_fail("HIP cannot %s: %s", what, text ? text : "unknown error");
}

int Hip::chipname(int index, std::string &name) const
{
    /* The structure hipDeviceProp_tR0600 has 1472 bytes, and the name is at
       byte 1160.  A new layout would get a new name.  */
    constexpr size_t at = 1160, most = 256;
    alignas(16) char bytes[8192] = {};

    if (check(getproperties(bytes, index), "read the properties of the GPU"))
        return -1;

    name.assign(bytes + at, strnlen(bytes + at, most));

    return 0;
}

const Hip *openhip()
{
    static const Opened opened;

    if (opened.error.empty())
        return &opened.hip;

    yo_fail("%s", opened.error.c_str());

    return nullptr;
}

} // namespace yo
