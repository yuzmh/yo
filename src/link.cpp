/* From an object file to a file that HIP loads.
   SPDX-License-Identifier: MIT

   LLVM writes relocatable objects, while ROCm loads shared ones.  The library
   amd_comgr links them.  HIP needs it too, so it is wherever HIP is.  */

#include "link.h"

#include <cstdint>

#include "err.h"
#include "hip.h"

namespace yo {

namespace {

/* Objects of the library are numbers.  */
using Handle = uint64_t;

/* The version of the library that the following numbers belong to.  */
constexpr size_t wantmajor = 3;

/* The action that links relocatable objects to a shared one.  */
constexpr int linkaction = 7;

/* Kinds of data.  */
enum Kind : int { Log = 5, Relocatable = 7, Executable = 8 };

/* The functions of amd_comgr, or the reason why there are none.  */
struct Comgr {
    void (*getversion)(size_t *major, size_t *minor);
    int (*statustext)(int code, const char **text);

    int (*newdata)(int kind, Handle *data);
    int (*freedata)(Handle data);
    int (*setdata)(Handle data, size_t size, const char *bytes);
    int (*setname)(Handle data, const char *name);
    int (*getdata)(Handle data, size_t *size, char *bytes);

    int (*newset)(Handle *set);
    int (*freeset)(Handle set);
    int (*addtoset)(Handle set, Handle data);
    int (*getfromset)(Handle set, int kind, size_t index, Handle *data);

    int (*newaction)(Handle *action);
    int (*freeaction)(Handle action);
    int (*setchip)(Handle action, const char *name);
    int (*setlogging)(Handle action, bool on);
    int (*run)(int kind, Handle action, Handle input, Handle output);

    std::string error;

    Comgr();

    void find(Library &l);
    int check(int code) const;
};

/* Look up all functions in L.  */
void Comgr::find(Library &l)
{
    l.find(getversion, "amd_comgr_get_version");
    l.find(statustext, "amd_comgr_status_string");

    l.find(newdata, "amd_comgr_create_data");
    l.find(freedata, "amd_comgr_release_data");
    l.find(setdata, "amd_comgr_set_data");
    l.find(setname, "amd_comgr_set_data_name");
    l.find(getdata, "amd_comgr_get_data");

    l.find(newset, "amd_comgr_create_data_set");
    l.find(freeset, "amd_comgr_destroy_data_set");
    l.find(addtoset, "amd_comgr_data_set_add");
    l.find(getfromset, "amd_comgr_action_data_get_data");

    l.find(newaction, "amd_comgr_create_action_info");
    l.find(freeaction, "amd_comgr_destroy_action_info");
    l.find(setchip, "amd_comgr_action_info_set_isa_name");
    l.find(setlogging, "amd_comgr_action_info_set_logging");
    l.find(run, "amd_comgr_do_action");
}

Comgr::Comgr()
{
    Library library({
#ifdef _WIN32
        "amd_comgr_3.dll", "amd_comgr.dll"
#else
        "libamd_comgr.so.3"
#endif
    });

    if (library.error.empty())
        find(library);

    if (!library.error.empty()) {
        error = "cannot open amd_comgr, the linker of ROCm: " + library.error;
        return;
    }

    size_t major = 0, minor = 0;
    getversion(&major, &minor);
    if (major != wantmajor)
        error = "amd_comgr has version " + std::to_string(major) + "." +
                std::to_string(minor) + ", but YoPi needs version " +
                std::to_string(wantmajor);
}

/* Return 0 if CODE is 0.  Otherwise, set the error and return -1.  */
int Comgr::check(int code) const
{
    if (!code)
        return 0;

    const char *text = nullptr;
    statustext(code, &text);

    return yo_fail("amd_comgr cannot link a kernel: %s",
                   text ? text : "unknown error");
}

/* An object of the library that is freed at the end.  */
struct Owned {
    int (*release)(Handle);
    Handle raw = 0;

    explicit Owned(int (*release)(Handle)) : release(release) {}
    Owned(const Owned &) = delete;
    Owned &operator=(const Owned &) = delete;

    ~Owned()
    {
        if (raw)
            release(raw);
    }
};

/* Set BYTES to the first data of KIND in SET.  Return 0 or -1.  */
int getfirst(const Comgr &c, const Owned &set, Kind kind,
             std::vector<char> &bytes)
{
    Owned data(c.freedata);
    size_t size = 0;

    if (c.check(c.getfromset(set.raw, kind, 0, &data.raw)) ||
        c.check(c.getdata(data.raw, &size, nullptr)))
        return -1;

    bytes.resize(size);

    return c.check(c.getdata(data.raw, &size, bytes.data()));
}

/* Set the error for a link that ended with CODE, and return -1.  */
int faillink(const Comgr &c, const Owned &output, int code)
{
    std::vector<char> log;

    if (getfirst(c, output, Log, log) || log.empty())
        return c.check(code);

    return yo_fail("amd_comgr cannot link a kernel: %.*s", int(log.size()),
                   log.data());
}

} // namespace

int link(llvm::ArrayRef<char> object, const std::string &chip,
         std::vector<char> &image)
{
    static const Comgr c;

    if (!c.error.empty())
        return yo_fail("%s", c.error.c_str());

    std::string name = "amdgcn-amd-amdhsa--" + chip;
    Owned input(c.freeset), output(c.freeset);
    Owned data(c.freedata), action(c.freeaction);

    if (c.check(c.newset(&input.raw)) || c.check(c.newset(&output.raw)) ||
        c.check(c.newdata(Relocatable, &data.raw)) ||
        c.check(c.newaction(&action.raw)))
        return -1;

    if (c.check(c.setdata(data.raw, object.size(), object.data())) ||
        c.check(c.setname(data.raw, "kernel.o")) ||
        c.check(c.addtoset(input.raw, data.raw)) ||
        c.check(c.setchip(action.raw, name.c_str())) ||
        c.check(c.setlogging(action.raw, true)))
        return -1;

    if (int code = c.run(linkaction, action.raw, input.raw, output.raw))
        return faillink(c, output, code);

    return getfirst(c, output, Executable, image);
}

} // namespace yo
